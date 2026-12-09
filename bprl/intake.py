"""Bounded FIFO between transport and the learner, including during PPO."""
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import is_dataclass
from queue import Empty
import sys
from threading import Condition, Thread
import time

import numpy as np

from .routing import Role


def payload_bytes(value):
    """Conservative in-memory accounting for a rollout or telemetry message."""
    size = sys.getsizeof(value)
    if isinstance(value, np.ndarray):
        return size + value.nbytes  # also counts backing storage for views
    if is_dataclass(value):
        return size + payload_bytes(vars(value))
    if isinstance(value, dict):
        return size + sum(payload_bytes(k) + payload_bytes(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return size + sum(payload_bytes(v) for v in value)
    return size


class BufferedIntake:
    def __init__(self, source, rows, byte_limit):
        self.source, self.row_limit, self.byte_limit = source, rows, byte_limit
        self.condition = Condition()
        self.items = deque()
        self.rows = self.bytes = self.peak_rows = self.peak_bytes = 0
        self.during_update = self.closed = False
        self.error = None
        self.worker = Thread(target=self._read, name="bprl-intake", daemon=True)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *args):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.worker.join(timeout=5)
        if self.worker.is_alive():
            raise RuntimeError("Intake thread did not stop within its shutdown budget")

    def _read(self):
        try:
            while not self.closed:
                try:
                    message = self.source.get(timeout=.25)
                except Empty:
                    continue
                kind, _, item = message
                rows = len(item.frames) if kind == "rollout" else 0
                size = payload_bytes(message)
                if rows > self.row_limit or size > self.byte_limit:
                    raise ValueError(f"One {kind} exceeds intake limits ({rows} rows, {size} bytes)")
                # A single decoded message may wait here for space. No second
                # message is drained while it waits, so backpressure is bounded.
                with self.condition:
                    self.condition.wait_for(lambda: self.closed or
                                            (self.rows + rows <= self.row_limit and self.bytes + size <= self.byte_limit))
                    if self.closed:
                        break
                    self.items.append((message, self.during_update, rows, size))
                    self.rows += rows
                    self.bytes += size
                    self.peak_rows = max(self.rows, self.peak_rows)
                    self.peak_bytes = max(self.bytes, self.peak_bytes)
                    self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()

    def get(self, timeout):
        with self.condition:
            if not self.condition.wait_for(lambda: self.items or self.error or self.closed, timeout):
                raise Empty
            if self.error is not None:
                raise RuntimeError("Learner intake failed") from self.error
            if not self.items:
                raise Empty
            message, during_update, rows, size = self.items.popleft()
            self.rows -= rows
            self.bytes -= size
            self.condition.notify_all()
            return message, during_update

    @contextmanager
    def updating(self):
        with self.condition:
            self.during_update = True
        try:
            yield
        finally:
            with self.condition:
                self.during_update = False

    def stats(self):
        with self.condition:
            return {"rows": self.rows, "bytes": self.bytes, "peak_rows": self.peak_rows,
                    "peak_bytes": self.peak_bytes, "row_limit": self.row_limit, "byte_limit": self.byte_limit}


def update_arrivals(segments, version):
    """Lag and acceptance at consumption, for messages queued during prior PPO."""
    result = {}
    for role in Role:
        all_lags, fresh_lags = Counter(), Counter()
        for item, fresh in segments:
            rows = item.routes == role
            lag = version - item.versions
            for selected, target in ((rows, all_lags), (rows & fresh, fresh_lags)):
                for age, count in zip(*np.unique(lag[selected], return_counts=True)):
                    target[int(age)] += int(count)
        result[role.name] = {"received": dict(all_lags), "fresh": dict(fresh_lags)}
    return result
