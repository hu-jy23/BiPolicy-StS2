"""Launch the pilot learner and supervise the owned SSH reverse tunnel."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent / "diagnostics"))
from t007_run import CODE, DLL, FLAG, THREADS, launch, measuring, metrics, remote, stop, stop_remote
from bprl.config import RunConfig
from bprl.metrics import append

RESERVE = 3 * (1 << 30)
ACTOR_SWITCHES = {"actor_reuse", "actor_pack", "actor_indices", "actor_defer_outputs", "actor_graph_shapes", "actor_compile"}
LEARNER_SWITCHES = {
    "prepare_workers", "transfer_overlap", "shared_indices", "compile_loss", "compact_refs",
    "learner_recycle_reuse", "feature_cache", "cache_on_device", "borrow_learner_gpu",
    "learner_switch_interval_us",
}
INTEGER_LIMITS = {"prepare_workers": 2, "actor_graph_shapes": 16, "learner_switch_interval_us": 50000}


def performance_settings(values, cfg):
    """Resolve opt-in execution switches; actor settings travel with every collector."""
    if not isinstance(values, dict):
        raise ValueError("performance must be a JSON object")
    unknown = values.keys() - ACTOR_SWITCHES - LEARNER_SWITCHES
    if unknown:
        raise ValueError(f"Unknown performance switches: {sorted(unknown)}")
    for key, value in values.items():
        if key in INTEGER_LIMITS:
            if type(value) is not int or not 0 <= value <= INTEGER_LIMITS[key]:
                raise ValueError(f"performance.{key} must be an integer in 0..{INTEGER_LIMITS[key]}")
        elif type(value) is not bool:
            raise ValueError(f"performance.{key} must be a Boolean")
    if values.get("transfer_overlap") and values.get("prepare_workers") != 1:
        raise ValueError("performance.transfer_overlap requires performance.prepare_workers=1")
    if values.get("cache_on_device") and not values.get("feature_cache"):
        raise ValueError("performance.cache_on_device requires performance.feature_cache")
    if values.get("compact_refs") and not (cfg.learner_fast and cfg.learner_direct_flash):
        raise ValueError("performance.compact_refs requires packed DirectFlash training")
    return ({k: v for k,v in values.items() if k in ACTOR_SWITCHES},
            {k: v for k,v in values.items() if k in LEARNER_SWITCHES})


def collector_launch(command, directory, port):
    pidfile = shlex.quote(str(directory / "collector.pid"))
    guard = shlex.quote(str(directory / "collector.launch.lock"))
    logfile = shlex.quote(str(directory / "collector.out"))
    remote_run = shlex.quote(f"--out {directory} ")
    exact = shlex.quote(f"--out {directory} --port {port} ")
    # A proxy may drop the reply after starting the worker. Repeated requests
    # for the same tunnel must recover its PID instead of duplicating ranks.
    return f"""set -eu
(
    flock -x 9
    pid=$(cat {pidfile} 2>/dev/null || true)
    case "$pid" in
        ''|*[!0-9]*) ;;
        *)
            identity=$(tr '\\0' ' ' 2>/dev/null <"/proc/$pid/cmdline" || true)
            case "$identity" in
                *"bprl.train remote "*{exact}*) printf '%s\\n' "$pid"; exit 0;;
                *"bprl.train remote "*{remote_run}*) echo 'Previous collector still active' >&2; exit 73;;
            esac;;
    esac
    nohup {shlex.join(command)} >>{logfile} 2>&1 </dev/null 9>&- &
    pid=$!
    printf '%s\\n' "$pid" >{pidfile}.tmp
    mv -f {pidfile}.tmp {pidfile}
    printf '%s\\n' "$pid"
) 9>{guard}"""


def load_plan(path, inventory=None, directory=None):
    path = Path(path)
    data = json.loads(path.read_text())
    allowed = {"hosts", "layout", "run_dir", "training", "retention", "performance"}
    if data.keys() - allowed:
        raise ValueError(f"Unknown pilot fields: {sorted(data.keys() - allowed)}")
    inventory = Path(inventory or data["hosts"])
    book = json.loads(inventory.read_text())
    records = {h["name"]: h for h in book["hosts"]}
    layout = data["layout"]
    if isinstance(layout, str):
        layout = json.loads((path.parent / layout).read_text())
    if layout.keys() - {"learner", "local_actor", "remote_actor"}:
        raise ValueError("Unknown layout key")
    learn = layout["learner"]
    main = records[learn["host"]]
    if not main["local"] or main["status"] != "active":
        raise ValueError("Start the pilot on its designated learner host")
    remote_layout = layout.get("remote_actor")
    worker = records[remote_layout["host"]] if remote_layout else None
    if worker and (worker["local"] or worker["status"] != "active" or not worker["ssh"]):
        raise ValueError("Invalid remote collector in host inventory")

    def device(host, index):
        if index is None:
            index = host["gpus"][0]["index"]
        if index not in {g["index"] for g in host["gpus"]}:
            raise ValueError(f"GPU {index} is unavailable on {host['name']}")
        return f"cuda:{index}"

    def bound_cpus(host, spec):
        if "numa" not in spec:
            return []
        nodes = {n["node"]: n["cpus"] for n in host["numa_nodes"]}
        if spec["numa"] not in nodes or not nodes[spec["numa"]]:
            raise ValueError(f"Unknown NUMA node on {host['name']}")
        return nodes[spec["numa"]]

    def actor_placement(host, group):
        if "device" not in group:
            if "cpus" in group:
                raise ValueError("Explicit CPU core lists require device=cpu")
            return {"device": device(host, group.get("gpu")), "cpus": bound_cpus(host, group)}
        if group["device"] != "cpu" or "gpu" in group:
            raise ValueError("Use only device=cpu for CPU actors, or gpu=<index> for CUDA actors")
        if any(type(group.get(k, 1)) is not int for k in ("actors", "envs_per_actor", "threads")):
            raise ValueError("CPU group sizes and thread counts must be positive integers")
        if type(group.get("numa")) is not int:
            raise ValueError("CPU actors require a NUMA node and an explicit cpus list")
        cpus = group.get("cpus")
        if not isinstance(cpus, list) or not cpus or any(type(c) is not int or c < 0 for c in cpus):
            raise ValueError("cpus must list nonnegative integer CPU IDs")
        ids = set(cpus)
        if len(ids) != len(cpus) or not ids.issubset(bound_cpus(host, group)):
            raise ValueError(f"CPU IDs must be unique and on NUMA {group['numa']} at {host['name']}")
        if host["local"]:
            if not ids.issubset(os.sched_getaffinity(0)):
                raise ValueError(f"CPU IDs outside the launcher's allowed CPU set on {host['name']}")
            if learner_perf.get("borrow_learner_gpu"):
                raise ValueError("Local CPU actors are incompatible with borrow_learner_gpu")
        # CUDA-only actor specializations apply only to GPU ranks in mixed layouts.
        placement = {"device": "cpu", "cpus": list(cpus)}
        for key, off in (("actor_compile", False), ("actor_graph_shapes", 0), ("actor_pack", False)):
            if actor_perf.get(key):
                placement[key] = off
        return placement

    def group_settings(host, actor):
        groups = actor.get("groups", [actor])
        if not groups or not 0 < sum(g["actors"] for g in groups) <= 100:
            raise ValueError("Actor ranks for one host must fit in a 100-rank block")
        ready = []
        for g in groups:
            if g.keys() - {"actors", "envs_per_actor", "threads", "gpu", "numa", "host", "device", "cpus"}:
                raise ValueError("Unknown actor layout field")
            if min(g["actors"], g["envs_per_actor"], g.get("threads", 1)) <= 0:
                raise ValueError("Actor counts and threads must be positive")
            ready.append({"actors": g["actors"], "envs_per_actor": g["envs_per_actor"],
                          "threads": g.get("threads", 1), **actor_placement(host, g)})
        return {**actor_perf, "groups": ready, "count_raw": True, "feed_trace": True, "live_metrics": True,
                "dll": str(Path(host["repo_path"]) / DLL)}

    cfg = RunConfig.from_dict(data.get("training", {}))
    cfg = replace(cfg, combat=replace(cfg.combat, device=device(main, learn.get("c_gpu", learn.get("gpu")))),
                  planner=replace(cfg.planner, device=device(main, learn.get("p_gpu", learn.get("gpu")))))
    actor_perf, learner_perf = performance_settings(data.get("performance", {}), cfg)
    settings = group_settings(main, layout["local_actor"])
    settings.update(learner_perf)
    retention = data.get("retention", {})
    if retention.keys() - {"checkpoint_minutes", "snapshot_minutes", "keep_checkpoints"}:
        raise ValueError("Unknown checkpoint schedule field")
    for value in retention.values():
        if type(value) not in (int, float) or not 0 < value < float("inf"):
            raise ValueError("Invalid checkpoint schedule value")
    settings.update(learner_threads=int(learn["threads"]), learner_cpus=bound_cpus(main, learn),
                    retention={**retention, "min_disk_free_bytes": RESERVE})
    return (main, worker, cfg, settings, group_settings(worker, remote_layout) if worker else None,
            Path(directory or data["run_dir"]).resolve())


def run(args):
    main, worker, cfg, local, worker_settings, out = load_plan(args.config, args.hosts, args.out)
    out.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out).free < RESERVE + 700 * (1 << 20):
        raise OSError("The run would violate the project disk reserve")
    profile, settings, key = (out / name for name in ("training.json", "local.json", "bridge.key"))
    if args.measure:
        local["retention"]["snapshot_on_exit"] = not args.resume and worker is not None

    remote_out = out / "remote"
    supervisor_log = out / "supervisor.jsonl"

    def note(event, **extra):
        append(supervisor_log, {"event": event, "time": time.time(), **extra})

    with ExitStack() as stack:
        lock = stack.enter_context((out / "pilot.lock").open("a"))
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume and (out / "metrics.jsonl").exists():
            raise ValueError("Existing training run. Use --resume or a different run directory.")
        profile.write_text(json.dumps(asdict(cfg)) + "\n")
        settings.write_text(json.dumps(local) + "\n")
        if args.measure:
            for host in (main, worker):
                if host:
                    measuring(stack, host, f"T008 {out.name}")
        port = 0
        if worker:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            key.unlink(missing_ok=True)
            with open(key, "x", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
                stream.write(secrets.token_hex(32))
            stack.callback(key.unlink, missing_ok=True)
        command = [main["venv_python"], "-m", "bprl.train", "train", "--config", str(profile),
                   "--settings", str(settings), "--out", str(out)]
        if port:
            command += ["--port", str(port), "--token", str(key)]
        if args.resume:
            command += ["--resume", "auto"]
        if args.updates:
            command += ["--updates", str(args.updates)]
        learner = launch(stack, command, out / f"learner-{time.time_ns()}.out",
                         {**os.environ, **THREADS, "PYTHONPATH": str(CODE / "python")})
        note("learner_started", pid=learner.pid, start_ticks=Path(f"/proc/{learner.pid}/stat").read_text().rsplit(")", 1)[-1].split()[19],
             resume=args.resume)
        tunnel = None
        remote_pid = None
        retry_at = 0.
        check_remote_at = 0.
        start = stop_at = None
        held_until = 0.
        injected = False
        timed_window = bool(args.measure and not args.updates)
        base_count = sum(r["event"] == "update" for r in metrics(out / "metrics.jsonl")) if timed_window else 0
        startup_deadline = time.monotonic() + 600 if args.measure else float("inf")
        began = time.monotonic()
        log = stack.enter_context((out / "tunnel.log").open("ab"))

        def cleanup():
            if remote_pid:
                try:
                    stop_remote(worker, remote_pid, str(remote_out))
                except RuntimeError as exc:
                    note("remote_cleanup_failed", error=str(exc))
            if tunnel:
                stop(tunnel)

        stack.callback(cleanup)
        while True:
            if learner.poll() is not None:
                note("learner_exited", status=learner.returncode)
                if learner.returncode or not args.updates:
                    raise RuntimeError(f"Learner exited with {learner.returncode}")
                return
            now = time.monotonic()
            if worker and now >= retry_at and now >= held_until:
                if tunnel is None or tunnel.poll() is not None:
                    if tunnel is not None:
                        note("tunnel_disconnected", status=tunnel.returncode)
                    argv = [worker["ssh"][0], "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
                            "-o", "ServerAliveCountMax=3", "-N", "-R", f"127.0.0.1:{port}:127.0.0.1:{port}", *worker["ssh"][1:]]
                    tunnel = subprocess.Popen(argv, stdout=log, stderr=log, start_new_session=True)
                    retry_at = now + 5
                    note("tunnel_started", pid=tunnel.pid)
                elif remote_pid is None:
                    try:
                        quoted = shlex.quote(str(remote_out))
                        remote(worker, f"umask 077; mkdir -p {quoted}; df -P {quoted}", timeout=15)
                        for name, contents in (("training.json", profile.read_bytes()), ("settings.json", json.dumps(worker_settings).encode()),
                                               ("bridge.key", key.read_bytes())):
                            target = shlex.quote(str(remote_out / name))
                            remote(worker, f"umask 077; cat > {target}.tmp && mv -f {target}.tmp {target}", contents, timeout=15)
                        code = (args.remote_checkout or Path(worker["repo_path"])) / "game-v0.114.0/python"
                        cmd = ["env", *(f"{k}={v}" for k, v in THREADS.items()), f"PYTHONPATH={code}",
                               worker["venv_python"], "-m", "bprl.train", "remote", "--config", str(remote_out / "training.json"),
                               "--settings", str(remote_out / "settings.json"), "--out", str(remote_out),
                               "--port", str(port), "--token", str(remote_out / "bridge.key")]
                        remote_pid = int(remote(worker, collector_launch(cmd, remote_out, port), timeout=15))
                        note("remote_started", host=worker["name"], pid=remote_pid)
                        check_remote_at = now + 30
                    except (RuntimeError, ValueError) as exc:
                        note("remote_start_retry", error=str(exc))
                        retry_at = now + 10
                elif now >= check_remote_at:
                    check_remote_at = now + 30
                    try:
                        proc_path = f"/proc/{remote_pid}/cmdline"
                        marker = shlex.quote(f"--out {remote_out} ")
                        cmd = f"if test -r {proc_path}; then tr '\\0' ' ' < {proc_path} | grep -F -- {marker} >/dev/null && printf active; fi"
                        state = remote(worker, cmd + " || true", timeout=8).strip()
                        if state != "active":
                            note("remote_worker_exited", pid=remote_pid)
                            remote_pid = None
                    except RuntimeError:
                        note("remote_health_unreachable", host=worker["name"])
            if timed_window:
                rows = [row for row in metrics(out / "metrics.jsonl") if row["event"] == "update"][base_count:]
                eligible = [row for row in rows if not worker or
                            any(v["fresh"] for v in row["source"].get("remote", {}).values())]
                if start is None and eligible:
                    start = eligible[0]
                    note("warmup_complete", version=start["version"])
                if start is None and now > startup_deadline:
                    raise RuntimeError("Timed run never reached the warm-up update")
                if start and args.fault_seconds and not injected and time.time() - start["time"] >= 150 and tunnel:
                    stop(tunnel)
                    held_until = time.monotonic() + args.fault_seconds
                    injected = True
                    note("test_tunnel_down", bridge=rows[-1].get("bridge"), duration=args.fault_seconds)
                if start and rows[-1]["time"] - start["time"] >= args.measure:
                    stop_at = rows[-1]
                    (out / "window.json").write_text(json.dumps({
                        "start_version": start["version"], "end_version": stop_at["version"],
                        "start_time": start["time"], "end_time": stop_at["time"],
                        "measure_seconds": args.measure,
                    }) + "\n")
                    stop(learner)
                    if learner.returncode:
                        raise RuntimeError("Final checkpoint failed")
                    return
                if now - began > args.measure + 1000:
                    raise RuntimeError("Timed run exceeded its startup and measurement budget")
            time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--hosts", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--remote-checkout", type=Path)
    parser.add_argument("--measure", type=int, default=0)
    parser.add_argument("--fault-seconds", type=int, default=0)
    parser.add_argument("--updates", type=int, default=0)
    parser.add_argument("--resolve-only", action="store_true")
    args = parser.parse_args()
    if min(args.measure, args.fault_seconds, args.updates) < 0:
        parser.error("Measurement and update counts must be nonnegative")
    if args.resolve_only:
        main, worker, config, settings, remote_settings, out = load_plan(args.config, args.hosts, args.out)
        resolved = {"learner": main["name"], "worker": worker["name"] if worker else None,
                    "config": asdict(config), "groups": settings["groups"], "out": str(out)}
        if settings.keys() & (ACTOR_SWITCHES | LEARNER_SWITCHES):
            resolved["performance"] = {
                "learner": {k: v for k,v in settings.items() if k in LEARNER_SWITCHES},
                "local_actor": {k: v for k,v in settings.items() if k in ACTOR_SWITCHES},
                "remote_actor": ({k: v for k,v in remote_settings.items() if k in ACTOR_SWITCHES}
                                 if remote_settings is not None else None),
            }
        print(json.dumps(resolved))
        return
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    run(args)


if __name__ == "__main__":
    main()
