"""Numeric rollout payload used by both local and remote actors."""
from dataclasses import dataclass

import numpy as np
from sts2rl.features import Ragged

from .returns import Timeline
from .routing import Role


@dataclass
class Rollout:
    frames: Ragged
    mode: int
    actions: np.ndarray
    routes: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    policy_logp: np.ndarray
    behavior_logp: np.ndarray
    forced: np.ndarray
    versions: np.ndarray
    revisions: np.ndarray
    boot: float
    boot_version: int | None
    aux: np.ndarray
    future_mask: np.ndarray
    future: np.ndarray
    rank: int
    collector_epoch: int
    game_id: str
    start: int
    terminal: bool
    win: bool
    stuck: bool
    slot: str | None
    boot_frame: Ragged | None = None
    run_metrics: dict | None = None

    def timeline(self):
        return Timeline(self.mode, self.frames.header, self.routes, self.values, self.rewards,
                        self.forced, self.boot, None if self.terminal else Role.P, self.terminal)

    def fresh(self, version, max_lag, long_keep_steps):
        # sts2rl/train.py:1065–1068 @ e1a0f3c. The exemption belongs to
        # the whole segment, even when its C and P rows are split later.
        lag = version - self.versions
        fresh = (lag >= 0) & (lag <= max_lag)
        if long_keep_steps and len(self.frames) >= long_keep_steps:
            fresh = lag >= 0
        return fresh
