"""Hand idle learner compute to fixed local actor ranks only during collection."""
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import threading
import time

import torch

from .routing import Role


def identity(pair):
    return pair.epoch, pair.version, *pair.revisions


class BorrowedPair:
    def __init__(self, target_reader):
        self.reader = target_reader

    def choose(self, primary, weights):
        if not self.reader.models or identity(self.reader) != identity(primary):
            self.reader.refresh(weights)
        if self.reader.models and identity(self.reader) == identity(primary):
            return self.reader.models
        return None


FIELDS = ("batches", "c_rows", "p_rows", "misses", "mismatches", "refresh_errors",
          "refresh_seconds", "score_seconds", "return_bytes", "return_submit_seconds",
          "first_work_started", "last_work_ended", "version_min", "version_max")


class PhaseLease:
    def __init__(self, ranks, device, enabled):
        ctx = mp.get_context("spawn")
        self.ranks = tuple(ranks)
        self.device, self.enabled = str(device), enabled
        self.condition = ctx.Condition()
        self.failed = ctx.Value("b", False, lock=False)
        # open, active, peak and then epoch, version, C revision, P revision.
        self.state = ctx.Array("q", 7, lock=False)
        self.counts = ctx.Array("d", len(FIELDS) * len(ranks), lock=False)

    @classmethod
    def for_training(cls, config, settings):
        if not (settings.get("measure_bubble") or settings.get("borrow_learner_gpu")):
            return None
        target = config.combat.device
        enabled = bool(settings.get("borrow_learner_gpu"))
        ranks, devices = [], set()
        rank = 0
        for group in settings.get("groups", [settings]):
            dev = torch.device(group["device"])
            if group["actors"] and dev not in devices:
                ranks.append(rank)
                devices.add(dev)
            rank += group["actors"]
        if enabled:
            # A default CUDA device resolves to zero in the launcher.
            learner_devices = {torch.device(config.network(r).device) for r in Role}
            if len(learner_devices) != 1 or torch.device(target).type != "cuda":
                raise ValueError("Borrowing requires both learner networks on a single CUDA device")
            target = f"cuda:{torch.device(target).index or 0}"
            if not devices or any(d.type != "cuda" or d.index is None or str(d) == target for d in devices):
                raise ValueError("Borrowers need separate explicitly indexed CUDA actor devices")
            if any((settings | g).get("actor_compile") or (settings | g).get("actor_graph_shapes")
                   for g in settings.get("groups", [settings])):
                raise ValueError("Borrowed inference requires eager actor networks")
        return cls(ranks, target, enabled)

    def start_collect(self, expected):
        with self.condition:
            if self.failed.value:
                raise RuntimeError("A borrower previously failed to hand back the GPU")
            if self.state[0] or self.state[1]:
                raise RuntimeError("Previous GPU lease is still open")
            self.counts[:] = [0.] * len(self.counts)
            self.state[:] = (1, 0, 0, *expected)
            self.opened_at = time.time()

    def enter(self, slot, key):
        with self.condition:
            if not self.enabled or not self.state[0] or self.failed.value:
                return False
            if tuple(self.state[3:]) != key:
                self.add(slot, "misses", 1)
                self.add(slot, "mismatches", 1)
                return False
            self.state[1] += 1
            self.state[2] = max(self.state[2], self.state[1])
            return True

    def add(self, slot, field, value):
        self.counts[slot * len(FIELDS) + FIELDS.index(field)] += value

    def leave(self, slot, work_start, version, info, *, failed=False):
        with self.condition:
            if failed:
                self.failed.value = True
            offset = slot * len(FIELDS)
            first = offset + FIELDS.index("first_work_started")
            if self.counts[first] == 0:
                self.counts[first] = work_start
            self.counts[offset + FIELDS.index("last_work_ended")] = time.time()
            if info.get("batches"):
                prev = self.counts[offset + FIELDS.index("batches")]
                for key, fn in (("version_min", min), ("version_max", max)):
                    idx = offset + FIELDS.index(key)
                    self.counts[idx] = fn(self.counts[idx], version) if prev else version
            for key, value in info.items():
                self.add(slot, key, value)
            self.state[1] -= 1
            if not self.state[0] and self.state[1] == 0:
                self.condition.notify_all()

    def end_collect(self, timeout=40):
        with self.condition:
            if not self.state[0]:
                if self.state[1] or self.failed.value:
                    raise RuntimeError("GPU lease did not drain cleanly")
                return None
            self.state[0] = 0
            closed, drain_start = time.time(), time.monotonic()
            active = self.state[1]
            if not self.condition.wait_for(lambda: self.state[1] == 0, timeout=timeout):
                raise RuntimeError(f"{self.state[1]} actor(s) failed to release learner GPU before update")
            if self.failed.value:
                raise RuntimeError("Actor scoring or CUDA synchronization failed before learner update")
            return dict(requested=self.enabled, opened_at=self.opened_at, closed_at=closed,
                        drained_at=time.time(), drain_seconds=time.monotonic() - drain_start,
                        active_at_close=active, max_inflight=self.state[2], active_at_return=self.state[1],
                        expected=list(self.state[3:]), ranks={str(rank): dict(zip(
                            FIELDS, self.counts[i * len(FIELDS):(i + 1) * len(FIELDS)], strict=True))
                            for i, rank in enumerate(self.ranks)})


class ActorLoan:
    def __init__(self, gate, rank, reader, home):
        self.gate, self.slot = gate, gate.ranks.index(rank)
        self.mirror = BorrowedPair(reader)
        self.device, self.home = torch.device(gate.device), home

    def try_score(self, score, primary, weights, obs, modes, options):
        if not self.gate.enter(self.slot, identity(primary)):
            return None
        started = time.time()
        info, failed = {}, False
        try:
            reader = self.mirror.reader
            errors = reader.load_errors
            refresh = time.monotonic()
            models = self.mirror.choose(primary, weights)
            info.update(refresh_seconds=time.monotonic() - refresh, refresh_errors=reader.load_errors - errors)
            if models is None:
                info.update(misses=1, mismatches=1)
                return None
            timed = time.monotonic()
            timing = {"return_bytes": 0, "return_submit_seconds": 0.}
            scored = score(models, obs, modes, self.device, sampling_device=self.home,
                           transfer_stats=timing, **options)
            info.update(batches=1, c_rows=int((scored.routes == Role.C).sum()),
                        p_rows=int((scored.routes == Role.P).sum()), **timing)
            info["score_seconds"] = time.monotonic() - timed
            return scored
        except BaseException:
            failed = True
            raise
        finally:
            # No GPU0 work can leak past the barrier, even if a bundle load fails.
            try:
                torch.cuda.synchronize(self.device)
            except BaseException:
                failed = True
                raise
            finally:
                self.gate.leave(self.slot, started, primary.version, info, failed=failed)


class GpuSampler:
    def __init__(self, run_dir):
        self.file = Path(run_dir) / "bubble-gpu.jsonl"
        self.stop = threading.Event()

    def __enter__(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def run(self):
        command = ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"]
        with self.file.open("a", encoding="utf-8", buffering=1) as stream:
            while not self.stop.is_set():
                start, now = time.time(), time.monotonic()
                try:
                    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=3)
                    rows = [line.split(",") for line in result.stdout.splitlines() if line.strip()]
                    gpu = [dict(index=int(i), utilization=int(util), memory_mib=int(mem)) for i, util, mem in rows]
                    record = {"gpu": gpu}
                except (OSError, subprocess.SubprocessError, ValueError) as exc:
                    record = {"error": str(exc)}
                stream.write(json.dumps(dict(start=start, end=time.time(), **record)) + "\n")
                self.stop.wait(max(0., 1 - (time.monotonic() - now)))
