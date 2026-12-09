"""Paired mature-batch timing and full post-update state checks. Signed Codex/Infra, 2026-12-09."""
import argparse
from dataclasses import asdict
import errno
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch

from replay_speed_batch import load_batch, rng_digest, settings


def require_exclusive_replay(live=Path('/root/autodl-tmp/bipolicy-main'),
                             measuring=Path('/root/bipolicy/MEASURING'),
                             processes=Path('/proc')):
    """Refuse GPU replay during production or unreadable process state. Codex/Infra."""
    if not (live / 'PAUSED').is_file() or not measuring.is_file():
        raise RuntimeError('Need an explicitly paused run and the exclusive measurement marker')
    for p in processes.glob('[0-9]*/cmdline'):
        try:
            args = p.read_bytes().split(b'\0')
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ESRCH):
                continue  # A process can exit between enumeration and reading.
            raise RuntimeError(f'Cannot verify process state: {p}') from exc
        if (any(a.endswith(b'train_pilot.py') for a in args) or
                any(a == b'bprl.train' and args[i + 1:i + 2] in ([b'train'], [b'remote'])
                    for i, a in enumerate(args))):
            raise RuntimeError('A production learner or collector is still running')


def digest(tree):
    import torch
    h = hashlib.sha256()
    def add(value):
        if isinstance(value, torch.Tensor):
            h.update(str((value.dtype, tuple(value.shape))).encode())
            h.update(memoryview(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()))
        elif isinstance(value, dict):
            h.update(b"dict")
            for key in sorted(value, key=repr):
                add(key); add(value[key])
        elif isinstance(value, (list, tuple)):
            h.update(str((type(value).__name__, len(value))).encode())
            for item in value:
                add(item)
        else:
            h.update(repr((type(value).__name__, value)).encode())
        h.update(b"\0")
    add(tree)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", default="overlap")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        raise ValueError("At least one warmup and measured update are required")
    require_exclusive_replay()
    # Apply the captured production CPU set before allocating the large input arrays.
    # This preserves the allowed affinity; it does not enforce a single NUMA node.
    local = json.loads((args.replay.parent / "local.json").read_text())
    os.sched_setaffinity(0, local["learner_cpus"])
    import torch
    from bprl import checkpoint
    from bprl.config import RunConfig
    from bprl.learner import Learner
    from bprl.routing import Role
    from sts2rl.model import use_tf32

    meta, segments = load_batch(args.replay)
    torch.set_num_threads(local["learner_threads"])
    path = args.replay / "checkpoint.pt"
    saved = checkpoint.read(path)
    cfg = RunConfig.from_dict(saved["config"])
    assert torch.cuda.device_count() == 1
    assert all(cfg.network(role).device == "cuda:0" for role in Role)
    rng = {**saved["learner"]["rng"], "cuda": saved["learner"]["rng"]["cuda"][:1]}
    start_rng = rng_digest(rng)
    del saved
    use_tf32()
    learner = Learner(cfg, **settings(args.variant))
    original_restore = checkpoint.restore_rng
    role_times = {}
    update_role = learner._update_role
    def timed_role(role, *values, **kwargs):
        began = time.perf_counter()
        result = update_role(role, *values, **kwargs)
        role_times[role.name] = time.perf_counter() - began
        return result
    learner._update_role = timed_role
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(signature="Codex/Infra", variant=args.variant, flags=settings(args.variant),
                  batch=meta, start_rng=start_rng, torch=torch.__version__,
                  threads=local["learner_threads"], trials=[])
    def save():
        temporary = args.out / "result.tmp"
        temporary.write_text(json.dumps(report, indent=2))
        temporary.replace(args.out / "result.json")
    for i in range(args.warmup + args.repeats):
        with patch.object(checkpoint, "restore_rng", lambda state: original_restore({**state,"cuda":state["cuda"][:1]})):
            learner.restore(path)
        learner.collector_epoch = meta["collector_epoch"]
        learner.consecutive_skips = {role: 0 for role in Role}
        assert learner.version == meta["version"] and rng_digest(checkpoint.rng_state()) == start_rng
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        began=time.perf_counter();stats=learner.update(segments);torch.cuda.synchronize()
        elapsed=time.perf_counter()-began
        result=dict(warmup=i < args.warmup, seconds=elapsed, roles=role_times.copy(),
                    used=sum(stats[r]["used"] for r in ("c","p")),
                    post_rng=rng_digest(checkpoint.rng_state()),
                    peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                    stats={role: {key: stats[role][key] for key in ("used","stale","optimizer_steps","epochs_run","early_stop","nonfinite_skips","kl","entropy","grad_norm","rows_per_step")} for role in ("c","p")})
        report["trials"].append(result);save()
        print(json.dumps(dict(variant=args.variant, trial=i, seconds=elapsed, warmup=result["warmup"])),flush=True)
    report["median_seconds"]=median(t["seconds"] for t in report["trials"] if not t["warmup"])
    report["model_hashes"]={role.name:digest(network.model.state_dict()) for role,network in learner.networks.items()}
    report["ema_hashes"]={role.name:digest(network.ema) for role,network in learner.networks.items()}
    state=learner.training_state()
    report["optimizer_hashes"]={role:digest(value) for role,value in state["networks"].items()}
    report["future_sd_hash"]=digest(state["future_sd"])
    if args.reference:
        ref=json.loads(args.reference.read_text())
        keys=("model_hashes","ema_hashes","optimizer_hashes","future_sd_hash")
        report["reference_comparison"]={key:report[key]==ref[key] for key in keys}
        report["reference_comparison"]["same_post_rng"]=all(t["post_rng"]==ref["trials"][-1]["post_rng"] for t in report["trials"])
        report["reference_comparison"]["same_step_schedule"]=all(
            t["stats"][role][key]==ref["trials"][-1]["stats"][role][key]
            for t in report["trials"] for role in ("c","p")
            for key in ("used","stale","optimizer_steps","epochs_run","early_stop","nonfinite_skips","rows_per_step"))
        report["reference_speedup"]=ref["median_seconds"]/report["median_seconds"]
    save()


if __name__ == "__main__":
    main()
