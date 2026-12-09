"""Versioned synchronous saves and validated recovery."""
import json
import os
import pickle
import re
from pathlib import Path
import shutil
import time

from . import checkpoint

_NAME = re.compile(r"v(\d+)-e(\d+)\.pt$")


def generation(path):
    version, epoch = _NAME.fullmatch(path.name).groups()
    return int(epoch), int(version)


class Retention:
    def __init__(self, root, settings):
        self.root = Path(root)
        self.period = float(settings.get("checkpoint_minutes", 30)) * 60
        self.snapshot_period = float(settings.get("snapshot_minutes", 120)) * 60
        self.keep = int(settings.get("keep_checkpoints", 3))
        if min(self.period, self.snapshot_period, self.keep) <= 0:
            raise ValueError("Checkpoint schedule must be positive")
        self.snapshot_on_exit = bool(settings.get("snapshot_on_exit", False))
        self.reserve_bytes = int(settings.get("min_disk_free_bytes", 0))
        self.periodic = self.root / "checkpoints"
        self.snapshots = self.root / "snapshots"
        started = time.time()
        log = self.root / "metrics.jsonl"
        if log.is_file():
            with log.open(encoding="utf-8") as stream:
                line = stream.readline()
            if line.endswith("\n"):
                first = json.loads(line)
                if first.get("event") == "collector_start":
                    started = first["time"]
        self.last = self._last(self.periodic, started)
        self.last_snapshot = self._last(self.snapshots, started)

    @staticmethod
    def _last(directory, started):
        return max((p.stat().st_mtime for p in directory.glob("*.pt")), default=started)

    def save(self, learner, *, final=False):
        now = time.time()
        due = now - self.last >= self.period
        snapshot = now - self.last_snapshot >= self.snapshot_period or (final and self.snapshot_on_exit and learner.version > 0)
        if not (due or snapshot or final):
            return None
        start = time.monotonic()
        name = f"v{learner.version:010}-e{learner.collector_epoch:05}.pt"
        folder = self.snapshots if snapshot else self.periodic
        path = folder / name
        if not path.exists():
            # A full T007 checkpoint is about 500 MiB. This conservative bound
            # also covers atomic replacement of the existing final link.
            estimate = max((p.stat().st_size for p in self.periodic.glob("*.pt")), default=505 * (1 << 20))
            if self.reserve_bytes and shutil.disk_usage(self.root).free < self.reserve_bytes + estimate + (8 << 20):
                raise OSError("Insufficient disk reserve for a full checkpoint")
            checkpoint.save_checkpoint(path, learner)
        else:
            checkpoint.check_checkpoint(path, learner.config)
        if due:
            self._link(path, self.periodic / name)
            self.last = now
        if snapshot:
            self.last_snapshot = now
        if final:
            self._link(path, self.root / "final.pt")
        if due or final:
            for p in sorted(self._named(self.periodic), key=generation, reverse=True)[self.keep:]:
                p.unlink()
        return {"event": "checkpoint", "time": time.time(), "seconds": time.monotonic() - start,
                "path": str(path), "snapshot": snapshot, "version": learner.version}

    @staticmethod
    def _link(path, destination):
        if path == destination:
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        staged = destination.with_name(f".{destination.name}.{os.getpid()}.link")
        try:
            staged.unlink(missing_ok=True)
            os.link(path, staged)
            os.replace(staged, destination)
        finally:
            staged.unlink(missing_ok=True)

    @staticmethod
    def _named(directory):
        return [p for p in directory.glob("v*-e*.pt") if _NAME.fullmatch(p.name)]

    def newest(self, config, invalid=None, *, restore=None):
        paths = [*self._named(self.periodic), *self._named(self.snapshots)]
        paths.sort(key=generation, reverse=True)
        final = self.root / "final.pt"
        if final.exists():
            paths.append(final)
        seen = set()
        for path in paths:
            stat = path.stat()
            inode = (stat.st_dev, stat.st_ino)
            if inode in seen:
                continue
            seen.add(inode)
            try:
                if restore is None:
                    checkpoint.check_checkpoint(path, config)
                else:
                    restore(path)
            except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError, EOFError, pickle.UnpicklingError) as exc:
                if invalid is not None:
                    invalid(path, exc)
            else:
                return path
        raise ValueError(f"No valid checkpoint in {self.root}")
