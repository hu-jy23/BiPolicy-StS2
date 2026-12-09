"""Evaluate new permanent snapshots on BPMON1, locally or on a designated host."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from eval_run import ACTIVE, ROOT, read_rows, sha256
sys.path.insert(0, str(ACTIVE / "tools/bipolicy/diagnostics"))
from t007_run import DLL, THREADS, remote


def evaluate(snapshot, digest, args, host=None):
    job_name = f"{snapshot.stem}-{digest[:12]}"
    if host:
        repo = Path(args.remote_root or host["repo_path"])
        work = args.remote_out / job_name
        staged = work / "checkpoint.pt"
        out = work / "eval"
        # Ship a checkpoint onto the chosen evaluation machine, using the
        # same SSH inventory. The completed archive stays on the training host.
        qdir, qdest = shlex.quote(str(work)), shlex.quote(str(staged))
        remote(host, f"umask 077; mkdir -p {qdir}")
        existing = remote(host, f"if test -f {qdest}; then sha256sum {qdest}; fi").split()
        if not existing or existing[0] != digest:
            free = int(remote(host, f"df -B1 --output=avail {qdir} | tail -1"))
            if free < 3 * (1 << 30) + snapshot.stat().st_size:
                raise OSError("Evaluation host has insufficient disk reserve")
            temp = shlex.quote(str(work / f".checkpoint-{os.getpid()}.part"))
            action = f"umask 077; cat > {temp} && printf '%s  %s\\n' {digest} {temp} | sha256sum -c - && mv -f {temp} {qdest}"
            with snapshot.open("rb") as source:
                proc = subprocess.run([*host["ssh"], action], stdin=source, capture_output=True, timeout=1800)
                if proc.returncode:
                    remote(host, f"rm -f -- {temp}")
                    raise RuntimeError("Snapshot transfer or verification failed")
        python, active, dll = host["venv_python"], repo / ACTIVE.name, Path(host["repo_path"]) / DLL
    else:
        active, python = ACTIVE, sys.executable
        staged, out = snapshot, args.out / job_name
        dll = args.dll
    command = [python, str(active / "tools/bipolicy/eval/eval_run.py"), "run",
               "--policy", "BipolicyNet", "--checkpoint", str(staged), "--obs-format", "29",
               "--seeds", str(active.parent / "seeds/bipolicy/BPMON1.json"),
               "--flags", str(active / "tools/bipolicy/eval/flags/bipolicy_eval.json"),
               "--device", args.device, "--processes", str(args.processes),
               "--engines-per-process", str(args.engines), "--out", str(out)]
    if dll:
        command.extend(["--dll", str(dll)])
    logfile = args.out / f"{job_name}.log"
    with logfile.open("ab") as log:
        if host:
            cmd = ["env", f"CUDA_VISIBLE_DEVICES={args.gpu}", *(f"{k}={v}" for k, v in THREADS.items()), *command]
            proc = subprocess.run([*host["ssh"], shlex.join(cmd)], stdout=log, stderr=subprocess.STDOUT)
        else:
            proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                  env={**os.environ, **THREADS, "CUDA_VISIBLE_DEVICES": str(args.gpu)})
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"BPMON1 worker exited {proc.returncode}; see {logfile}")
    if host:
        result = json.loads(remote(host, f"cat {shlex.quote(str(out / 'summary.json'))}"))
        remote(host, f"rm -f -- {qdest}")
    else:
        result = json.loads((out / "summary.json").read_text())
    if result["runs"] != 2000:
        raise ValueError("BPMON1 evaluation has incomplete coverage")
    return {"snapshot": snapshot.name, "sha256": digest, "host": host["name"] if host else "local",
            "runs": result["runs"], "wins": result["wins"], "wilson95": result["wilson95"],
            "engine_errors": result["engine_errors"], "stuck": result["stuck"],
            "unknown_vocabulary_max": result["unknown_vocabulary_max"],
            "result_path": str(out), "completed_at": time.time()}


def scan(args, host):
    ledger = args.out / "results.jsonl"
    done = {r["sha256"] for r in read_rows(ledger, repair_tail=True)}
    remaining = sorted(args.snapshot_dir.glob("v*-e*.pt"))
    for path in remaining:
        digest = sha256(path)
        if digest in done:
            continue
        result = evaluate(path, digest, args, host)
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result) + "\n")
        done.add(digest)
    view = ["snapshot\thost\twins\truns\tWilson95-low\tWilson95-high\tengine_errors\tstuck\tunknown_max"]
    for row in read_rows(ledger):
        lo, hi = row["wilson95"]
        view.append(f"{row['snapshot']}\t{row['host']}\t{row['wins']}\t{row['runs']}\t{lo:.6f}\t{hi:.6f}\t{row['engine_errors']}\t{row['stuck']}\t{row['unknown_vocabulary_max']}")
    temp = args.out / ".results.tsv.tmp"
    temp.write_text("\n".join(view) + "\n")
    temp.replace(args.out / "results.tsv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hosts", type=Path, default=Path("/root/bipolicy/hosts.json"))
    parser.add_argument("--host")
    parser.add_argument("--remote-root", type=Path)
    parser.add_argument("--remote-out", type=Path, default=Path("/root/bipolicy/eval-snapshots"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--engines", type=int, default=4)
    parser.add_argument("--interval", type=float, default=60)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dll", type=Path)
    args = parser.parse_args()
    if min(args.processes, args.engines, args.interval) <= 0:
        parser.error("Counts and interval must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    host = None
    if args.host:
        host = next(h for h in json.loads(args.hosts.read_text())["hosts"] if h["name"] == args.host)
        if host["status"] != "active" or not host["ssh"]:
            raise ValueError("Evaluation host is not active and reachable")
        if args.device == "cuda" and args.gpu not in {g["index"] for g in host["gpus"]}:
            raise ValueError("Evaluation GPU is missing from host inventory")
    import fcntl
    with (args.out / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                scan(args, host)
            except (OSError, RuntimeError) as exc:
                if args.once:
                    raise
                print(f"Evaluation will retry: {exc}", file=sys.stderr, flush=True)
            if args.once:
                break
            time.sleep(args.interval)
