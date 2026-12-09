"""One cron-safe training health check. Exit 1 for an unhealthy active run."""
import argparse
import json
from pathlib import Path
import time


def rows(path):
    if not path.exists():
        return []
    text = path.read_text()
    lines = text.splitlines()
    return [json.loads(line) for line in (lines if text.endswith("\n") else lines[:-1]) if line.strip()]


def process_alive(pid, start_ticks):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[-1].split()
    except (OSError, IndexError):
        return False
    return len(fields) > 19 and fields[0] != "Z" and fields[19] == start_ticks


def check(run, limit, now=None):
    now = time.time() if now is None else now
    supervisor = rows(run / "supervisor.jsonl")
    start = next((r for r in reversed(supervisor) if r["event"] == "learner_started"), None)
    if not start:
        return {"state": "missing", "alive": False, "error_lines": []}, 1
    current = [r for r in rows(run / "metrics.jsonl") if r.get("time", 0) >= start["time"] - 2]
    update = next((r for r in reversed(current) if r["event"] == "update"), None)
    errors = [r for r in current if r["event"] in ("engine_error", "load_error", "fatal")]
    diagnostics = []
    logs = sorted(run.glob("learner-*.out"), key=lambda p: p.stat().st_mtime, reverse=True)
    if logs:
        diagnostics = [line for line in logs[0].read_text().splitlines()
                       if any(word in line for word in ("Traceback", "Error:", "RuntimeError", "illegal", "nonfinite"))][-10:]
    alive = process_alive(start["pid"], start["start_ticks"])
    finalized = not alive and bool(current) and current[-1]["event"] == "final_saved" and not diagnostics
    elapsed = now - (update["time"] if update else start["time"])
    state = "finished" if finalized else "exited" if not alive else "stalled" if elapsed > limit else "running"
    return {"state": state, "alive": alive, "pid": start["pid"],
            "last_update_at": update["time"] if update else None, "seconds_without_update": elapsed,
            "version": update["version"] if update else None, "error_lines": [*errors[-10:], *diagnostics]}, int(state not in ("running", "finished"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--stall-seconds", type=float, default=600)
    args = parser.parse_args()
    if args.stall_seconds <= 0:
        parser.error("stall-seconds must be positive")
    result, status = check(args.run, args.stall_seconds)
    print(json.dumps(result))
    raise SystemExit(status)
