"""Route protocol observations before collating or invoking a policy."""
from __future__ import annotations

from enum import IntEnum
from itertools import product

import numpy as np

from sts2env.protocol import DecisionKind


class Role(IntEnum):
    C = 0
    P = 1


class Mode(IntEnum):
    COMBAT = 0
    RUN = 1


_MODE_NAMES = {"combat": Mode.COMBAT, "run": Mode.RUN}
_TERMINAL = frozenset({DecisionKind.GAME_OVER, DecisionKind.STUCK})
_COMBAT_ONLY = _TERMINAL | {DecisionKind.COMBAT}
_REVIEWED = {
    "STUCK", "COMBAT", "CARD_SELECT", "CARD_REWARD", "BUNDLE", "REWARDS",
    "EVENT", "REST_SITE", "SHOP", "TREASURE", "MINIGAME", "MAP", "GAME_OVER",
}
if {kind.name for kind in DecisionKind} != _REVIEWED:
    raise RuntimeError("The protocol decision enum changed. Review the bprl routing rules.")

ROUTING_TABLE = {
    (mode, kind, in_combat): (
        Role.P if mode is Mode.RUN and not in_combat and kind not in _COMBAT_ONLY else Role.C
    )
    for mode, kind, in_combat in product(Mode, DecisionKind, (False, True))
}
_DECISION_IDS = np.array([int(kind) for kind in DecisionKind])


def route(mode: str | int, kind: int, in_combat: bool | int) -> Role:
    if in_combat not in (0, 1):
        raise ValueError(f"Invalid in_combat value: {in_combat!r}")
    try:
        return ROUTING_TABLE[(_MODE_NAMES[mode] if isinstance(mode, str) else Mode(mode),
                              DecisionKind(kind), bool(in_combat))]
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Unknown routing input: mode={mode!r}, kind={kind!r}") from exc


def route_batch(modes, kinds, in_combat) -> np.ndarray:
    modes, kinds, in_combat = np.broadcast_arrays(modes, kinds, in_combat)
    if modes.dtype.kind in "US":
        combat, run = modes == "combat", modes == "run"
    else:
        combat, run = modes == Mode.COMBAT, modes == Mode.RUN
    if not np.all(combat | run):
        raise ValueError("Unknown observation mode")
    if not np.isin(kinds, _DECISION_IDS).all():
        raise ValueError("Unknown DecisionKind")
    if not np.isin(in_combat, [0, 1]).all():
        raise ValueError("Invalid in_combat values")
    return (run & (in_combat == 0) & ~np.isin(kinds, list(_COMBAT_ONLY))).astype(np.int8)


def action_rows(kinds, candidate_counts) -> np.ndarray:
    """Return the rows allowed into a forward pass, retaining terminal routing separately."""
    kinds, counts = np.broadcast_arrays(kinds, candidate_counts)
    if not np.isin(kinds, _DECISION_IDS).all():
        raise ValueError("Unknown DecisionKind")
    terminal = np.isin(kinds, list(_TERMINAL))
    if np.any(counts < 0) or np.any(terminal & (counts != 0)):
        raise ValueError("Invalid candidate counts for decision")
    return ~terminal & (counts > 0)
