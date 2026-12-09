"""Advantages and value targets on the full two-network timeline.

On a run trajectory the values array holds the value recorded at collection by the network
that owned each step: V_C on C rows, V_P on P rows. AD's single network produces the same
layout, with value_mlp on combat rows and value_mlp_m on macro rows, so the targets come
from AD's pure functions unchanged, called in the order of sts2rl/train.py:1103–1131
(e1a0f3c) with the active Ironclad settings:

- combat_fight_boot, combat_fight_boot_map and combat_fight_center on;
- explore_offpolicy on, so every step carries logp_mu and no step is "legacy";
- combat_explore_cut off: forced exploration cuts only at P steps;
- luck_cv off, macro_cross_segment off, macro_seg_adv off;
- gamma 1, lam 0.95, macro_lam 0.95.

The consequences for the two networks, all of which the tests check by hand:

- The last C step of a fight bootstraps, through the reward and card screens, from V_P of
  the first MAP after the fight, or from V_C of the next fight's first step when a fight
  follows directly (A3 boss pair, event fights).
- Each P step's advantage runs along the P chain only; every reward between two P steps,
  including a whole fight played by C, goes to the earlier P step.
- A non-final run segment ends right before a MAP frame (actor.py:1191), so its boot is
  V_P of that MAP. A final segment and a practice fight end with boot 0.

Nothing here evaluates a network. Advantage normalization (separately for C and P rows,
as AD does for combat and macro rows) belongs to the learner.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sts2env.protocol import DecisionKind
from sts2rl.train import fight_cuts, fight_end_center, gae, gae_macro

from .routing import Mode, Role, route_batch

_TERMINAL_KINDS = (int(DecisionKind.GAME_OVER), int(DecisionKind.STUCK))
_HEADER_COLUMNS = 24        # fight_cuts and fight_spans read columns 1, 6, 7, 11 and 23


@dataclass(frozen=True)
class ReturnSettings:
    gamma: float = 1.0
    lam: float = 0.95
    macro_lam: float = 0.95
    center_min_fights: int = 32     # fight_end_center: an act with fewer finished fights in the batch is not centered
    act3_chain_cut: bool = True     # cut C's advantage between the two act-3 bosses, as AD does


@dataclass
class Timeline:
    """One emitted piece of one game: a non-final run segment, a final run segment, or a whole practice fight.

    Steps are the frames on which an action was taken, in timeline order. The frame after
    the last step (the MAP that starts the next segment, or the terminal frame) is not a step.
    """
    mode: int               # Mode.RUN for a run, Mode.COMBAT for a practice fight
    header: np.ndarray      # Ragged.header rows of the steps
    route: np.ndarray       # Role recorded by the actor for each step
    values: np.ndarray      # value recorded at collection by the step's own network
    rewards: np.ndarray
    forced: np.ndarray      # the action was changed by forced exploration
    boot: float             # value of the frame after the last step; 0 when terminal
    boot_owner: Role | None # Role.P for a non-final run segment; None when terminal
    terminal: bool


@dataclass
class Targets:
    adv: list[np.ndarray]
    ret: list[np.ndarray]
    cuts: list[np.ndarray]
    fight_end: dict = field(default_factory=dict)   # {act: [fights, mean last-step advantage before centering]}


class _HeaderOnly:
    """fight_end_center reads only item["ragged"].header."""
    def __init__(self, header):
        self.header = header


def validate(t: Timeline) -> None:
    n = len(t.header)
    if n < 1:
        raise ValueError("Empty timeline")
    if t.header.ndim != 2 or t.header.shape[1] < _HEADER_COLUMNS:
        raise ValueError(f"Header must have at least {_HEADER_COLUMNS} columns")
    for name in ("route", "values", "rewards", "forced"):
        if len(getattr(t, name)) != n:
            raise ValueError(f"{name} has {len(getattr(t, name))} entries for {n} steps")
    mode = Mode(t.mode)
    kinds, in_combat = t.header[:, 1], t.header[:, 11]
    if np.isin(kinds, _TERMINAL_KINDS).any():
        raise ValueError("A terminal frame is a step")
    expected = route_batch(np.full(n, int(mode)), kinds, (in_combat != 0).astype(np.int64))
    if not np.array_equal(np.asarray(t.route, np.int64), expected.astype(np.int64)):
        raise ValueError("Recorded routes disagree with the headers")
    if not (np.isfinite(t.values).all() and np.isfinite(t.rewards).all() and np.isfinite(t.boot)):
        raise ValueError("Nonfinite value, reward or boot")
    if t.terminal:
        if t.boot != 0.0 or t.boot_owner is not None:
            raise ValueError("A terminal timeline has boot 0 and no boot owner")
    else:
        if mode is not Mode.RUN:
            raise ValueError("A practice fight is always sent whole and terminal")
        if t.boot_owner is not Role.P:
            raise ValueError("A non-final run segment ends before a MAP frame, so P owns its boot")


def act3_chain(header: np.ndarray) -> np.ndarray:
    """Steps that sit between the two act-3 bosses, where fight_cuts would otherwise break the span.

    AD cuts C's advantage after every fight and bootstraps from the post-fight value. Between the act-3
    bosses that is the wrong boundary: the two are one encounter for the player, and the run arrives at
    boss 2 carrying whatever boss 1 cost it. With the cut in place, HP and potions spent in boss 1 are
    charged to a span that has already ended, so nothing in boss 1 feels the cost of arriving at boss 2
    on 43% health. Column 6 is the act, 24:26 is (bosses won, bosses left) for this act: a step after
    the first act-3 boss and before the run ends has won == 1 and left >= 1.
    """
    if len(header) == 0 or header.shape[1] < 26:
        return np.zeros(len(header), bool)
    return (header[:, 6] == 2) & (header[:, 24] >= 1) & (header[:, 25] >= 1)


def compute_targets(timelines: list[Timeline], settings: ReturnSettings = ReturnSettings()) -> Targets:
    """Advantages and value targets for one learner batch, exactly as AD computes them."""
    for t in timelines:
        validate(t)
    advs, rets, cuts = [], [], []
    for t in timelines:
        values = np.asarray(t.values, np.float32)
        rewards = np.asarray(t.rewards, np.float32)
        forced = np.asarray(t.forced, bool)
        macro = np.asarray(t.route) == Role.P         # equals actor.is_macro on run frames; empty in practice
        cut = forced & macro                          # combat_explore_cut off
        if t.mode == Mode.RUN:                        # combat_fight_boot (+ _map)
            fights = fight_cuts(t.header, at_map=True)
            if not settings.act3_chain_cut:
                fights = fights & ~act3_chain(t.header)
            cut = cut | fights
        adv, ret = gae(values, rewards, settings.gamma, settings.lam, cut, float(t.boot))
        gae_macro(values, rewards, macro, settings.macro_lam, adv, ret, forced, float(t.boot))
        advs.append(adv); rets.append(ret); cuts.append(cut)
    items = [{"mode": int(t.mode), "ragged": _HeaderOnly(t.header)} for t in timelines]
    stats = fight_end_center(items, advs, rets, cuts, settings.gamma * settings.lam, settings.center_min_fights)
    return Targets(advs, rets, cuts, stats)
