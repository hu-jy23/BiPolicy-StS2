"""Validated rollout envelope shared by the future actor and learner."""
from __future__ import annotations

from dataclasses import dataclass
import math

from sts2env.protocol import DecisionKind, Obs

from .routing import Role


def _revision(value: int, field: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")


@dataclass(frozen=True)
class Step:
    """One scored decision. The caller must route with the reset mode before construction.

    The wire observation exposes the decision kind and combat flag, but the
    actor supplies the reset mode from its session metadata.
    """

    obs: Obs
    action: int
    reward: float
    route: Role
    value: float
    value_owner: Role
    behavior_logp: float
    bundle_version: int
    c_revision: int
    p_revision: int
    forced: bool = False

    def __post_init__(self):
        if not isinstance(self.route, Role) or not isinstance(self.value_owner, Role):
            raise ValueError("Route and value owner must be explicit roles")
        if self.route is not self.value_owner:
            raise ValueError("The acting network must own the value")
        if self.obs.done or self.obs.stuck or self.obs.decision in (DecisionKind.GAME_OVER, DecisionKind.STUCK):
            raise ValueError("Terminal observations cannot carry an action step")
        if type(self.action) is not int or not 0 <= self.action < len(self.obs.cand_ints):
            raise ValueError("An action step requires a valid candidate")
        if not all(math.isfinite(x) for x in (self.reward, self.value, self.behavior_logp)):
            raise ValueError("Nonfinite reward, value or behavior log-probability")
        if self.behavior_logp > 0:
            raise ValueError("Behavior log-probability exceeds zero")
        for key in ("bundle_version", "c_revision", "p_revision"):
            _revision(getattr(self, key), key)
        if max(self.c_revision, self.p_revision) > self.bundle_version:
            raise ValueError("Network revision exceeds its bundle version")


@dataclass(frozen=True)
class Segment:
    game_id: str
    steps: tuple[Step, ...]
    boot_value: float
    boot_owner: Role | None
    boot_version: int | None
    terminal: bool

    def __post_init__(self):
        if not self.game_id or not self.steps:
            raise ValueError("Segment requires a game identifier and action steps")
        if self.terminal:
            if self.boot_value != 0 or self.boot_owner is not None or self.boot_version is not None:
                raise ValueError("Terminal bootstrap must be 0 without a network owner or bundle")
        else:
            if not isinstance(self.boot_owner, Role) or not math.isfinite(self.boot_value):
                raise ValueError("Nonterminal bootstrap requires a role and finite value")
            _revision(self.boot_version, "boot_version")
            if self.boot_version < self.steps[-1].bundle_version:
                raise ValueError("Bootstrap precedes the last action bundle")
