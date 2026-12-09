"""Optional data movement paths. No policy, optimizer or RNG state lives here."""

from collections import deque
from dataclasses import dataclass, fields
from itertools import islice
import sys

import numpy as np
import torch

from sts2rl.features import Ragged
from .batches import CriticExtras, PublicBatch


def configure_thread_scheduling(settings):
    """Execution-only CPython handoff interval; zero preserves the interpreter default. Codex/Infra."""
    interval = settings.get("learner_switch_interval_us", 0)
    if type(interval) is not int or not 0 <= interval <= 50000:
        raise ValueError("learner_switch_interval_us must be an integer in 0..50000")
    if interval:
        sys.setswitchinterval(interval / 1_000_000)
    return round(sys.getswitchinterval() * 1_000_000)


def select_frames(frames, indices):
    """Build one row index per offset table, shared by all its columns."""
    if len(indices) == len(frames) and np.array_equal(indices, np.arange(len(frames))):
        return frames

    def gather(offsets):
        lengths = offsets[indices + 1] - offsets[indices]
        selected = np.empty(len(indices) + 1, dtype=np.int64)
        selected[0] = 0
        np.cumsum(lengths, out=selected[1:])
        rows = np.arange(selected[-1]) + np.repeat(offsets[indices] - selected[:-1], lengths)
        return rows, selected

    tokens, tok_off = gather(frames.tok_off)
    candidates, cand_off = gather(frames.cand_off)
    return Ragged(
        frames.header[indices],
        frames.tok_ints[tokens],
        frames.tok_feats[tokens],
        frames.tok_priv[tokens],
        tok_off,
        frames.cand_ints[candidates],
        frames.cand_feats[candidates],
        cand_off,
        frames.modes()[indices],
    )


def ordered_prepare(indices, prepare, pool, depth):
    """At most depth pending CPU batches. Consumption stays in optimizer order."""
    if pool is None:
        yield from map(prepare, indices)
        return
    source = iter(indices)
    pending = deque(pool.submit(prepare, ix) for ix in islice(source, depth))
    try:
        while pending:
            batch = pending.popleft().result()
            ix = next(source, None)
            if ix is not None:
                pending.append(pool.submit(prepare, ix))
            yield batch
    finally:
        for future in pending:
            future.cancel()


def _transfer(public, extras, rows, device, *, pinned):
    """Transfer small arrays together by dtype. Views own their parent tensor."""
    roots = []
    groups = public["groups"]
    data = {("public", key): value for key, value in public.items() if key != "groups"}
    data.update({("group", i): idx for i, (idx, _) in enumerate(groups)})
    data.update({("critic", f.name): getattr(extras, f.name) for f in fields(extras)})
    data.update({("row", key): value for key, value in rows.items()})
    by_dtype = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray):
            by_dtype.setdefault(value.dtype, []).append(key)
    for keys in by_dtype.values():
        # Match the alignment of independently allocated CUDA tensors. cuBLAS
        # can pick a different TF32 implementation for an unaligned operand.
        alignment = 256 // data[keys[0]].dtype.itemsize
        offsets = {}
        end = 0
        for key in keys:
            start = (end + alignment - 1) // alignment * alignment
            offsets[key] = start
            end = start + data[key].size
        dtype = data[keys[0]].dtype
        if pinned:
            host = torch.empty(end, dtype=torch.from_numpy(np.empty(0, dtype=dtype)).dtype, pin_memory=True)
            cpu = host.numpy()
        else:
            cpu = np.empty(end, dtype=dtype)
            host = torch.from_numpy(cpu)
        for key, start in offsets.items():
            value = data[key]
            cpu[start : start + value.size] = value.reshape(-1)
        block = host.to(device, non_blocking=True)
        roots.append(block)
        for key, start in offsets.items():
            value = data[key]
            data[key] = block.narrow(0, start, value.size).view(value.shape)
    batch = {k: v for (part, k), v in data.items() if part == "public"}
    batch["groups"] = [(data["group", i], width) for i, (_, width) in enumerate(groups)]
    private = CriticExtras(**{f.name: data["critic", f.name] for f in fields(extras)})
    return PublicBatch(public.role, batch), private, {k: data["row", k] for k in rows}, roots


def transfer_actor_batch(public, extras, device):
    public, private, _, _ = _transfer(public, extras, {}, device, pinned=False)
    return public, private


@dataclass
class PendingTransfer:
    batch: tuple
    buffers: list
    done: torch.cuda.Event

    def consume(self, device):
        stream = torch.cuda.current_stream(device)
        stream.wait_event(self.done)
        for buffer in self.buffers:
            buffer.record_stream(stream)
        return self.batch


def stage_learner_batch(public, extras, rows, device, copy_stream):
    # Only the CPU preparation worker enters this stream. PyTorch's pinned
    # allocator fences its source allocation for each nonblocking copy.
    with torch.cuda.device(device), torch.cuda.stream(copy_stream):
        public, private, rows, roots = _transfer(public, extras, rows, device, pinned=True)
        done = copy_stream.record_event()
    return PendingTransfer((public, private, rows), roots, done)
