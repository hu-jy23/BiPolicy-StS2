"""Diagnostic-only synchronized phase timings for one warmed production update."""

from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
import cProfile
import hashlib
import os
import json
from time import perf_counter
from unittest.mock import patch

import torch

from . import learner as module


def capture_replay(learner, segments, directory):
    """Keep one exact, local, checksummed mature batch for paired learner ablations."""
    from sts2rl.bridge import encode
    from .checkpoint import save_checkpoint

    dest = directory / "replay"
    dest.mkdir(mode=0o700)
    digest = hashlib.sha256()
    rows = 0
    with (dest / "batch.tmp").open("xb") as stream:
        for segment in segments:
            packet = encode(vars(segment))
            if stream.tell() + len(packet) > 2 * 1024**3:
                raise OSError("Paired replay would exceed its 2 GiB batch budget")
            digest.update(packet)
            stream.write(packet)
            rows += len(segment.frames)
        stream.flush()
        os.fsync(stream.fileno())
    (dest / "batch.tmp").replace(dest / "batch.bin")
    save_checkpoint(dest / "checkpoint.pt", learner)
    metadata = dict(version=learner.version, collector_epoch=learner.collector_epoch,
                    segments=len(segments), rows=rows, sha256=digest.hexdigest())
    (dest / "manifest.json").write_text(json.dumps(metadata) + "\n")


def measure(learner, segments, directory, *, retain_batch=False):
    if retain_batch:
        capture_replay(learner, segments, directory)
    phases = defaultdict(list)
    widths = defaultdict(list)
    operators = {}
    seen = defaultdict(int)
    current_role = None
    devices = {p.device for n in learner.networks.values() for p in n.model.parameters() if p.is_cuda}

    def sync():
        for d in devices:
            torch.cuda.synchronize(d)

    def capture(name, fn, args, kwargs):
        # Only one warmed forward and backward per role. Never replay a
        # minibatch on profiler failure; its optimizer state may have advanced.
        if not devices or seen[name] != 2 or not name.endswith((".forward", ".backward")):
            return fn(*args, **kwargs)
        try:
            from torch.profiler import profile, ProfilerActivity, supported_activities

            if ProfilerActivity.CUDA not in supported_activities():
                raise RuntimeError("CUDA activity not supported")
            prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            prof.start()
        except (RuntimeError, ImportError) as exc:
            operators[name] = {"unavailable": str(exc)}
            return fn(*args, **kwargs)
        try:
            return fn(*args, **kwargs)
        finally:
            try:
                prof.stop()
                events = sorted(prof.key_averages(), key=lambda e: e.self_device_time_total, reverse=True)
                operators[name] = [
                    dict(
                        op=e.key,
                        calls=e.count,
                        cpu_us=e.self_cpu_time_total,
                        device_us=e.self_device_time_total,
                    )
                    for e in events[:25]
                ]
            except RuntimeError as exc:
                operators[name] = {"unavailable": str(exc)}

    def timed(name, fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            sync()
            start = perf_counter()
            label = current_role + ".backward" if current_role and name == "Tensor.backward" else name
            seen[label] += 1
            result = capture(label, fn, args, kwargs)
            if hasattr(fn, "last_gn"):
                wrapped.last_gn = fn.last_gn
            sync()
            phases[name].append(perf_counter() - start)
            return result

        return wrapped

    def sample(role, fn):
        forward = timed(role.name + ".forward", fn)

        def wrapped(public, extra):
            nonlocal current_role
            current_role = role.name
            widths[role.name].append(
                [
                    len(public["core_idx"]),
                    len(public["tok_ints"]),
                    len(public["cand_ints"]),
                    int(public["width"]),
                ]
            )
            return forward(public, extra)

        return wrapped

    from .batches import CriticExtras, PublicBatch

    if learner.prepare_workers:
        raise ValueError("Phase profiler requires serial CPU preparation")
    with ExitStack() as stack:
        for owner, name in (
            (module.returns, "compute_targets"),
            (module, "collate_role"),
            (PublicBatch, "to"),
            (CriticExtras, "to"),
            (module, "guarded_step"),
            (torch.Tensor, "backward"),
            (learner, "loss"),
            (learner, "select"),
        ):
            label = getattr(owner, "__name__", type(owner).__name__) + "." + name
            stack.enter_context(patch.object(owner, name, timed(label, getattr(owner, name))))
        stack.enter_context(
            patch.dict(learner.forwards, {r: sample(r, fn) for r, fn in learner.forwards.items()})
        )
        pr = cProfile.Profile()
        wall = timed("whole_update", lambda: pr.runcall(learner.update, segments))
        result = wall()
        pr.dump_stats(str(directory / "learner.pstats"))
    (directory / "phases.json").write_text(
        json.dumps(
            {
                "seconds": {k: {"calls": len(v), "sum": sum(v), "max": max(v)} for k, v in phases.items()},
                "batch_shapes_rows_tokens_candidates_width": widths,
                "operator_samples": operators,
                "synchronized_diagnostic_only": True,
            }
        )
        + "\n"
    )
    return result
