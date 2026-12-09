"""Training metrics with separate intake counts and nullable optimizer fields."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from sts2env.protocol import DecisionKind

from .routing import Mode, Role

TRAINING_FIELDS = (
    "kl", "entropy", "ev", "grad_norm", "clip_fraction", "adam_lr", "muon_lr", "future_lr",
    "optimizer_steps", "optimizer_steps_per_epoch", "rows_per_step", "epochs_run", "early_stop",
    "nonfinite_skips", "ema_revision", "value_groups", "choices",
)
_KIND_ROWS = 2 * (max(int(k) for k in DecisionKind) + 1)


def append(path, row):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def skip(stats, reason, *, retain_errors=False):
    for key in TRAINING_FIELDS:
        if retain_errors and key == "nonfinite_skips":
            continue
        stats[key] = None
    stats["skipped"] = reason
    return stats


def value_groups(frames, role, values, targets):
    modes, acts = frames.modes(), frames.header[:, 6]
    groups = {"P": np.ones(len(values), dtype=bool)} if role is Role.P else {
        "run-C": modes == Mode.RUN, "practice-C": modes == Mode.COMBAT,
    }
    results = {}
    for group, rows in groups.items():
        for key, keep in [(group, rows), *((f"{group}/act{a + 1}", rows & (acts == a)) for a in range(3))]:
            if not keep.any():
                results[key] = {"n": 0, "mse": None, "ev": None}
                continue
            y, value = targets[keep], values[keep]
            variance = y.var()
            results[key] = {"n": int(keep.sum()), "mse": float(np.square(y - value).mean()),
                            "ev": float(1.0 - (y - value).var() / variance) if variance else None}
    return results


class Choices:
    """Reduce the first pass on fresh rows without per-sample host transfers."""

    def __init__(self, frames, device):
        counts = np.diff(frames.cand_off)
        kinds = 2 * frames.header[:, 1] + (frames.header[:, 11] != 0)
        self.groups = np.where(counts == 1, _KIND_ROWS, kinds)
        self.counts = counts
        self.totals = torch.zeros((_KIND_ROWS + 1, 4), device=device)

    @torch.no_grad()
    def record(self, ix, logits, entropy):
        device = logits.device
        n = torch.as_tensor(self.counts[ix], device=device, dtype=torch.float32)
        groups = torch.as_tensor(self.groups[ix], device=device, dtype=torch.int64)
        maximum = torch.exp(logits.float().log_softmax(-1).amax(-1))
        data = torch.stack((torch.ones_like(n), entropy, maximum, n), 1)
        finite = torch.isfinite(data).all(dim=1, keepdim=True)
        self.totals.index_add_(0, groups, torch.where(finite, data, 0.))

    def summarize(self):
        result = {}
        for key, (n, h, p, c) in enumerate(self.totals.tolist()):
            if n:
                name = "single" if key == _KIND_ROWS else f"{DecisionKind(key // 2).name}|{key % 2}"
                result[name] = {"n": int(n), "entropy": h / n, "max_probability": p / n, "candidates": c / n}
        return result


def segment_summary(segments):
    boots, deck = Counter(), Counter()
    outcomes = {"run": Counter(), "practice": Counter()}
    runs = 0
    for s in segments:
        boots["terminal" if s.terminal else "P"] += 1
        if not s.terminal:
            continue
        counts = outcomes["run" if s.mode == Mode.RUN else "practice"]
        if s.stuck:
            counts["stuck"] += 1
        else:
            counts["completed"] += 1
            counts["wins"] += int(s.win)
        if s.run_metrics is None:
            continue
        runs += int(not s.stuck)
        if s.stuck:
            continue
        for key, value in s.run_metrics.items():
            if key == "choices":
                for action, count in value.items():
                    deck[f"choice/{action}"] += count
            elif value is not None:
                deck[key] += value
    sample_outcomes = {mode: {"completed": counts["completed"], "wins": counts["wins"],
                              "stuck": counts["stuck"], "win_rate": counts["wins"] / counts["completed"]
                              if counts["completed"] else None} for mode, counts in outcomes.items()}
    return {"boot_owner": dict(boots), "training_sample": sample_outcomes,
            "completed_runs": runs, "run_totals": dict(deck),
            "run_means": {k: v / runs for k, v in deck.items()} if runs else {}}


class Intake:
    """Lagged live actor counters and exact learner acceptance for every iteration."""

    def __init__(self):
        self.current = {}
        self.previous = {}
        self.downloads = []

    def feed(self, rank, data):
        if data.get("event") == "bundle":
            self.downloads.append(data)
        else:
            self.current[rank] = data

    def summarize(self, source, seconds):
        buckets = {h: {r: {"raw_per_s": None, "accepted_per_s": source.get(h, {}).get(r, {}).get("fresh", 0) / seconds}
                       for r in ("C", "P")} for h in ("local", "remote")}
        actors = {}
        for rank, current in self.current.items():
            past = self.previous.get(rank)
            elapsed = current["time"] - past["time"] if past else 0
            actor = {"sample_at": current["time"], "first_bundle_seconds": current["first_bundle_seconds"],
                     "queue_wait_fraction": None, "reload_fraction": None}
            if elapsed > 0 and min(current[r] - past[r] for r in ("C", "P")) >= 0:
                for role in ("C", "P"):
                    metric = buckets["remote" if rank >= 100 else "local"][role]
                    metric["raw_per_s"] = (metric["raw_per_s"] or 0) + (current[role] - past[role]) / elapsed
                actor["queue_wait_fraction"] = (current["queue_seconds"] - past["queue_seconds"]) / elapsed
                actor["reload_fraction"] = (current["reload_seconds"] - past["reload_seconds"]) / elapsed
            actors[rank] = actor
        self.previous = self.current.copy()
        downloads, self.downloads = self.downloads, []
        return {"hosts": buckets, "actors": actors, "bundle_downloads": downloads}
