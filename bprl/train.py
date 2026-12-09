"""Two-network learner and remote-collector entry points."""
import argparse
from contextlib import contextmanager, nullcontext
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import threading
import time

import torch
from sts2rl.bridge import load_token
from sts2rl.model import use_tf32

from . import bridge, checkpoint, metrics as telemetry
from .actor import run_actor
from .config import ResetConfig, RunConfig
from .intake import BufferedIntake, update_arrivals
from .learner import Learner
from .retention import Retention
from .routing import Role


@contextmanager
def actors(config, settings, weights, *, rank0, errors, phase=None):
    ctx = mp.get_context("spawn")
    out, stop = ctx.Queue(maxsize=config.intake_queue_items), ctx.Event()
    workers = []
    try:
        rank = rank0
        for group in settings.get("groups", [settings]):
            for _ in range(group["actors"]):
                local = settings | group
                if phase is not None and phase.enabled and rank in phase.ranks:
                    local["_borrow_gate"] = phase
                proc = ctx.Process(target=run_actor, args=(rank, config, local, weights, out, stop))
                proc.start()
                workers.append(proc)
                rank += 1
        yield out, workers
    finally:
        stop.set()
        # One shared grace period: actors close their engines in parallel, and a
        # loaded 30-actor host (cluster6, 6-8 engines each) needs more than 8 s.
        # Never shorter than the old per-actor 8 s for the first actor.
        deadline = time.monotonic() + 38
        for proc in workers:
            proc.join(timeout=max(0.0, deadline - time.monotonic()))
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
                errors.append(f"Actor {proc.pid} did not exit cleanly")
            elif proc.exitcode:
                errors.append(f"Actor {proc.pid} exited with {proc.exitcode}")
        out.close()
        out.cancel_join_thread()


def run(args):
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    config = RunConfig.load(args.config)
    if config.reset != ResetConfig():
        raise ValueError("Unsupported reset configuration")
    settings = json.loads(args.settings.read_text())
    from .training_io import configure_thread_scheduling
    actual_switch_interval_us = configure_thread_scheduling(settings)
    settings["run_dir"] = str(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    errors = []
    if args.command == "remote":
        token = load_token(args.token)
        weights = args.out / "bundle.pt"
        weights.unlink(missing_ok=True)
        class FeedTrace:
            def __init__(self, stream, out):
                self.stream, self.out = stream, out

            def write(self, line):
                self.stream.write(line)
                if '"event": "bundle"' in line:
                    try:
                        self.out.put_nowait(("actor_stats", 100, json.loads(line)))
                    except queue.Full:
                        pass

        def io_task(name, target, *values):
            if not settings.get("feed_trace"):
                target(*values)
                return
            with (args.out / f"feed-{name}.jsonl").open("a", encoding="utf-8", buffering=1) as trace:
                target(*values, trace=FeedTrace(trace, out) if name == "pull" and settings.get("live_metrics") else trace)

        with actors(config, settings, weights, rank0=100, errors=errors) as (out, workers):
            io = [threading.Thread(target=io_task, args=("pull", bridge.pull, args.port, token, weights, config, stopping, out), daemon=True),
                  threading.Thread(target=io_task, args=("push", bridge.push, args.port, token, out, stopping), daemon=True)]
            for thread in io:
                thread.start()
            while not stopping.wait(1):
                if any(p.exitcode is not None for p in workers) or not all(thread.is_alive() for thread in io):
                    raise RuntimeError("A remote collection worker stopped unexpectedly")
        if errors:
            raise RuntimeError("; ".join(errors))
        return

    if settings.get("learner_cpus"):
        os.sched_setaffinity(0, settings["learner_cpus"])
    torch.set_num_threads(settings["learner_threads"])
    use_tf32()
    learner = Learner(config, prepare_workers=settings.get("prepare_workers", 0),
                      shared_indices=settings.get("shared_indices", False),
                      compile_loss=settings.get("compile_loss", False),
                      feature_cache=settings.get("feature_cache", False),
                      cache_on_device=settings.get("cache_on_device", False),
                      transfer_overlap=settings.get("transfer_overlap", False),
                      compact_refs=settings.get("compact_refs", False),
                      learner_recycle_reuse=settings.get("learner_recycle_reuse", False))
    learner.dump_dir = args.out / "nan_batches"
    # Explicit environment-only diagnostic; no checkpoint/config fields change. Codex/Infra.
    from .async_probe import AsyncProbe
    infra_probe = AsyncProbe.from_env()
    if settings.get("audit_placement"):
        telemetry.append(args.out / "placement.jsonl", {"group": "learner", "pid": os.getpid(),
                         "threads": torch.get_num_threads(),
                         "devices": [str(n.model.hl_beta.device) for n in learner.networks.values()]})
    retention = Retention(args.out, settings["retention"]) if "retention" in settings else None
    metrics = args.out / "metrics.jsonl"
    if args.resume:
        source = args.resume
        if str(source) == "auto":
            if retention is None:
                raise ValueError("Automatic resume needs checkpoint retention settings")
            retention.newest(config, lambda path, exc: print(f"Skipping checkpoint {path}: {exc}", flush=True),
                             restore=learner.restore)
        else:
            learner.restore(source)
        if retention is not None and metrics.exists():
            # A fallback can select a checkpoint from an older generation.
            # Use a new epoch even if newer checkpoint files were corrupted.
            with metrics.open() as stream:
                rows = (json.loads(line) for line in stream if line.endswith("\n"))
                previous = [row["collector_epoch"] for row in rows if row["event"] == "collector_start"]
            if previous:
                learner.collector_epoch = max(learner.collector_epoch, max(previous) + 1)
    weights = args.out / "bundle.pt"
    final = args.out / "final.pt"
    learner.publish(weights)

    def log(row):
        with metrics.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    log({"event": "collector_start", "collector_epoch": learner.collector_epoch, "version": learner.version,
         "in_flight_discarded": bool(args.resume), "time": time.time(),
         "learner_switch_interval_us": actual_switch_interval_us})
    updates = 0
    intake = telemetry.Intake()
    server = None
    phase, samples = None, nullcontext()
    if settings.get("borrow_learner_gpu") or settings.get("measure_bubble"):
        from .gpu_lease import GpuSampler, PhaseLease
        phase = PhaseLease.for_training(config, settings)
        if settings.get("measure_bubble"):
            samples = GpuSampler(args.out)
    try:
        with samples, actors(config, settings, weights, rank0=0, errors=errors, phase=phase) as (out, workers), (
            BufferedIntake(out, config.intake_rows, config.intake_bytes) if config.intake_rows else nullcontext()
        ) as buffer:
            try:
                if args.port:
                    server = bridge.Bridge(args.port, load_token(args.token), weights, out, stopping,
                                           (lambda row: telemetry.append(args.out / "bridge-wait.jsonl", row))
                                           if settings.get("feed_trace") else None)
                while (not stopping.is_set() and learner.total_steps < learner.ad.total_steps
                       and (not args.updates or updates < args.updates)):
                    segments, fresh = [], 0
                    overlapped = [] if buffer is not None else None
                    start = time.monotonic()
                    collect_start = time.time()
                    cpu_start = time.process_time()
                    if phase is not None:
                        phase.start_collect((learner.collector_epoch, learner.version,
                                             *(learner.networks[role].revision for role in Role)))
                    wait_until = start + 600
                    while fresh < config.batch_steps and not stopping.is_set():
                        try:
                            buffered_during_update = False
                            if buffer is None:
                                kind, rank, item = out.get(timeout=.5)
                            else:
                                (kind, rank, item), buffered_during_update = buffer.get(timeout=.5)
                        except queue.Empty:
                            if any(p.exitcode is not None for p in workers):
                                raise RuntimeError("A local actor exited")
                            if time.monotonic() > wait_until:
                                raise RuntimeError("Timed out waiting for actor data")
                            continue
                        wait_until = time.monotonic() + 120
                        if kind == "actor_stats":
                            intake.feed(rank, item)
                            continue
                        if kind == "fatal":
                            raise RuntimeError(f"Actor {rank}: {item}")
                        if kind != "rollout":
                            log({"event": kind, "rank": rank, "detail": item, "time": time.time()})
                            continue
                        if item.collector_epoch != learner.collector_epoch:
                            log({"event": "old_collector_epoch", "rank": rank, "rows": len(item.frames), "time": time.time()})
                            continue
                        segments.append(item)
                        keep = learner.fresh(item)
                        fresh += int(keep.sum())
                        if buffered_during_update:
                            overlapped.append((item, keep))
                    lease_stats = phase.end_collect() if phase is not None else None
                    if stopping.is_set():
                        break
                    collected = time.monotonic()
                    update_started = time.time()
                    arrival_metrics = update_arrivals(overlapped, learner.version) if overlapped is not None else None
                    update_cpu = time.process_time()
                    with buffer.updating() if buffer is not None else nullcontext():
                        if infra_probe is not None and infra_probe.matches(updates + 1):
                            stats = infra_probe.run(learner, segments, args.out)
                        elif settings.get("profile_update") == updates + 1:
                            from .update_profile import measure
                            stats = measure(learner, segments, args.out, retain_batch=settings.get("capture_replay", False))
                        else:
                            stats = learner.update(segments)
                        update_finished = time.time()
                        update_cpu_seconds = time.process_time() - update_cpu
                        publish_started = time.monotonic()
                        learner.publish(weights)
                        publish_seconds = time.monotonic() - publish_started
                    if buffer is not None:
                        stats["intake_buffer"] = {**buffer.stats(), "update_arrivals": arrival_metrics}
                    if lease_stats is not None:
                        stats["borrowed_gpu"] = lease_stats
                    elapsed = time.monotonic() - start
                    updates += 1
                    log({"event": "update", "time": time.time(), "version": learner.version,
                         "collector_epoch": learner.collector_epoch, "total_steps": learner.total_steps,
                         "collect_seconds": collected - start, "update_seconds": time.monotonic() - collected,
                         "progress": learner.progress, "bridge": server.stats() if server else None,
                         "collect_started": collect_start, "update_started": update_started, "update_finished": update_finished,
                         "learner_collect_cpu_seconds": update_cpu - cpu_start,
                         "learner_update_cpu_seconds": update_cpu_seconds,
                         "publish_seconds": publish_seconds, "learner_pid": os.getpid(),
                         "throughput": intake.summarize(stats["source"], elapsed), **stats})
                    if retention:
                        if row := retention.save(learner):
                            log(row)
                    elif learner.version % learner.ad.save_every == 0:
                        checkpoint.save_checkpoint(args.out / "latest.pt", learner)
            finally:
                stopping.set()
                try:
                    if phase is not None:
                        phase.end_collect()
                finally:
                    if server:
                        server.close()
                # Complete the active update, or discard a merely accumulated batch.
                # Verify the new checkpoint before replacing any previous final file.
                if retention:
                    log(retention.save(learner, final=True))
                else:
                    checkpoint.save_checkpoint(final, learner)
                log({"event": "final_saved", "time": time.time(), "version": learner.version,
                     "collector_epoch": learner.collector_epoch, "updates": updates})
    finally:
        if errors:
            print("\n".join(errors), flush=True)
    if errors:
        raise RuntimeError("Actor shutdown failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "remote"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--token", type=Path)
    parser.add_argument("--updates", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if (args.command == "remote" or args.port) and not (args.port and args.token):
        parser.error("Remote collection needs a port and token file")
    run(args)


if __name__ == "__main__":
    main()
