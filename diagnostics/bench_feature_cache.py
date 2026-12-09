"""CPU preparation microbenchmark for two PPO epochs on captured or recorded game frames."""

import argparse
from dataclasses import fields
import json
from pathlib import Path
import resource
from statistics import median
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools/bipolicy/tests")]
from bprl.batches import collate_role
from bprl.feature_cache import RoleFeatureCache
from bprl.routing import Role
from bprl.training_io import select_frames
from check_t007_learner import read_rollouts, role_batch


def check_arrays(left, right):
    if isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right, strict=True)
    elif isinstance(left, (list, tuple)):
        for x, y in zip(left, right, strict=True):
            check_arrays(x, y)
    else:
        assert left == right


def check_frame_batch(cache, raw, indices, packed, compact):
    opts = {"packed": packed, "compact_refs": compact}
    expected, expected_priv = collate_role(
        select_frames(raw, indices), cache.role, attend=cache.attend, **opts
    )
    actual, actual_priv = cache.batch(indices, **opts)
    assert actual.keys() == expected.keys()
    for k, v in expected.items():
        check_arrays(v, actual[k])
    for f in fields(expected_priv):
        check_arrays(getattr(expected_priv, f.name), getattr(actual_priv, f.name))


def compare(role, source, batch_size, chunks, repeats):
    n = batch_size * chunks
    # Distinct physical rows to avoid tiny fixtures fitting the CPU cache.
    raw = select_frames(source, np.arange(n) % len(source))
    attend = role is Role.P
    rng = np.random.default_rng(8817)
    validation = np.r_[np.arange(min(len(source), n) - 1, -1, -1), [0, 0]]
    tiny = select_frames(raw, validation)
    for macro in (False, True):
        probe = RoleFeatureCache(tiny, role, attend=macro, shard_rows=17)
        for packed, compact in ((False, False), (True, False), (True, True)):
            pick = rng.integers(len(tiny), size=len(tiny) * 2)
            check_frame_batch(probe, tiny, pick, packed, compact)
    all_times = {"control": [], "shared_select": [], "cache": []}
    cache_bytes = None
    for repetition in range(repeats):
        plans = [np.array_split(rng.permutation(n), chunks) for _ in range(2)]
        methods = list(all_times)
        methods = methods[repetition % 3 :] + methods[: repetition % 3]
        for method in methods:
            start = perf_counter()
            cache = (
                RoleFeatureCache(raw, role, attend=attend)
                if method == "cache"
                else None
            )
            setup = perf_counter() - start
            if cache is not None:
                cache_bytes = cache.nbytes
            epochs = []
            for plan in plans:
                epoch = perf_counter()
                for ix in plan:
                    if cache is not None:
                        public, private = cache.batch(ix, packed=True)
                    else:
                        rows = (
                            raw.select(ix)
                            if method == "control"
                            else select_frames(raw, ix)
                        )
                        public, private = collate_role(
                            rows, role, attend=attend, packed=True
                        )
                        del rows
                    assert len(private.draw_wsum) == len(ix) == len(public["core_idx"])
                    del public, private
                epochs.append(perf_counter() - epoch)
            del cache
            all_times[method].append(
                {
                    "build_s": setup,
                    "epochs_s": epochs,
                    "total_s": perf_counter() - start,
                }
            )
    checked = RoleFeatureCache(raw, role, attend=attend)
    check_frame_batch(
        checked, raw, rng.permutation(n)[:batch_size], packed=True, compact=False
    )
    return {
        "role": role.name,
        "distinct_source_rows": len(source),
        "physical_rows": n,
        "minibatch_size": batch_size,
        "cache_bytes": cache_bytes,
        "median_cpu_seconds": {
            m: median(row["total_s"] for row in rows) for m, rows in all_times.items()
        },
        "repetitions": all_times,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--captured",
        type=Path,
        help="Production capture directory with manifest.json and batch.bin",
    )
    p.add_argument(
        "--chunks", type=int, default=2, help="Minibatches per role per epoch"
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--c-batch", type=int, default=4096)
    p.add_argument("--p-batch", type=int, default=2048)
    args = p.parse_args()
    if min(args.chunks, args.repeats, args.c_batch, args.p_batch) < 1:
        p.error("Counts must be positive")
    if args.captured:
        from replay_speed_batch import load_batch

        _, segments = load_batch(args.captured)
        source = "captured batch"
    else:
        folder = ROOT / "tools/bipolicy/tests/fixtures"
        segments = read_rollouts(folder / "t007-rollouts.bin") + read_rollouts(
            folder / "t007-elite-rollouts.bin"
        )
        source = "recorded test game frames, tiled to physical row count"
    results = []
    for role, size in ((Role.C, args.c_batch), (Role.P, args.p_batch)):
        raw, _ = role_batch(segments, role, "cpu")
        results.append(compare(role, raw, size, args.chunks, args.repeats))
    print(
        json.dumps(
            {
                "source": source,
                "max_process_rss_kib_linux": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss,
                "roles": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
