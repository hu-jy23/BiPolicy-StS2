"""Opt-in one-update CPU profiling without changing asynchronous preparation. Codex, 2026-12-09."""
from collections import defaultdict
from contextlib import ExitStack
import cProfile
from functools import wraps
import json
import os
from pathlib import Path
import shutil
from threading import Lock, get_ident
from time import perf_counter
from unittest.mock import patch


class AsyncProbe:
    def __init__(self, directory, at):
        self.directory, self.at = Path(directory), int(at)
        if not self.directory.is_absolute() or self.at < 1:
            raise ValueError("Probe needs an absolute directory and a positive update number")
        self.done = False

    @classmethod
    def from_env(cls):
        directory = os.environ.get("BPRL_INFRA_PROBE_DIR")
        return cls(directory, os.environ.get("BPRL_INFRA_PROBE_AT", "3")) if directory else None

    def matches(self, update):
        return not self.done and update == self.at

    def run(self, learner, segments, run_dir):
        # A probe never retries an update: the optimizer may already have advanced.
        self.done = True
        destination = self.directory / f"v{learner.version:010d}-e{learner.collector_epoch:05d}"
        try:
            destination.mkdir(parents=True, exist_ok=False)
            if shutil.disk_usage(destination).free < 6 * (1 << 30):
                raise OSError("Probe requires 6 GiB free before retaining a batch")
            from .update_profile import capture_replay
            capture_replay(learner, segments, destination)
            local = Path(run_dir) / "local.json"
            if local.is_file():
                shutil.copyfile(local, destination / "local.json")
        except (OSError, ValueError) as exc:
            result = learner.update(segments)
            result["infra_probe"] = {"state": "capture_failed", "error": str(exc)[:300]}
            return result
        result, report = measured_update(learner, segments, destination)
        result["infra_probe"] = {
            "state": "complete", "directory": str(destination),
            "profiled_update_seconds": report["wall_seconds"],
        }
        return result


def measured_update(learner, segments, destination, *, profile_main=False):
    """Time asynchronous phases; profile either worker collation or the main thread, never both."""
    import torch
    from . import learner as module
    from .training_io import PendingTransfer

    samples = defaultdict(list)
    lock = Lock()
    sampled = set()
    errors = []
    active_role = ["update"]
    forwards = dict(learner.forwards)
    main_thread = get_ident()

    def save_profile(profile, name):
        try:
            profile.dump_stats(str(destination / f"{name}.pstats"))
        except OSError as exc:
            errors.append(str(exc)[:300])

    def timed(name, function, *, collate=False):
        @wraps(function)
        def wrapped(*args, **kwargs):
            role = args[1].name if collate else active_role[0]
            label = f"{role}.{name}"
            profile = None
            if collate and not profile_main and get_ident() != main_thread:
                with lock:
                    if label not in sampled:
                        sampled.add(label)
                        profile = cProfile.Profile()
            start = perf_counter()
            try:
                return profile.runcall(function, *args, **kwargs) if profile else function(*args, **kwargs)
            finally:
                with lock:
                    samples[label].append(perf_counter() - start)
                if profile:
                    save_profile(profile, label)
        return wrapped

    original_role = learner._update_role

    def role_update(role, *args, **kwargs):
        active_role[0] = role.name
        try:
            return timed("whole_role", original_role)(role, *args, **kwargs)
        finally:
            active_role[0] = "update"

    with ExitStack() as stack:
        for owner, name, label in (
            (module.returns, "compute_targets", "returns"),
            (learner, "select", "select_frames"),
            (module.Ragged, "concat", "concat_frames"),
            (module, "stage_learner_batch", "stage_transfer"),
            (PendingTransfer, "consume", "consume_transfer"),
            (learner, "loss", "loss"),
            (module, "guarded_step", "optimizer_step"),
            (torch.Tensor, "backward", "backward_host"),
        ):
            stack.enter_context(patch.object(owner, name, timed(label, getattr(owner, name))))
        stack.enter_context(patch.object(module, "collate_role", timed("collate", module.collate_role, collate=True)))
        stack.enter_context(patch.object(learner, "_update_role", role_update))
        stack.enter_context(patch.dict(learner.forwards, {
            role: timed("forward_host", function) for role, function in forwards.items()
        }))
        main = cProfile.Profile() if profile_main else None
        start = perf_counter()
        result = main.runcall(learner.update, segments) if main else learner.update(segments)
        elapsed = perf_counter() - start
    if main:
        save_profile(main, "main")
    report = {
        "signature": "Codex/Infra", "wall_seconds": elapsed,
        "prepare_workers": learner.prepare_workers, "transfer_overlap": learner.transfer_overlap,
        "overlapping_wall_times_not_additive": True,
        "cpu_profiled_diagnostic_not_a_throughput_sample": True,
        "profile_main": profile_main,
        "seconds": {name: {"calls": len(values), "sum": sum(values), "max": max(values)}
                    for name, values in samples.items()},
        "write_errors": errors,
    }
    try:
        (destination / "async-phases.json").write_text(json.dumps(report, indent=2) + "\n")
    except OSError as exc:
        errors.append(str(exc)[:300])
    return result, report
