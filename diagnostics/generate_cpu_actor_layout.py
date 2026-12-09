"""Append a CPU placement from the cluster6 comparison to a new Step C pilot plan. Signed Codex/Infra."""
import argparse
import copy
import json
import os
from pathlib import Path
import tempfile


def generate(plan_path, count):
    if count not in (8, 12):
        raise ValueError("choose a supported cluster6 CPU rank count: 8 or 12")
    plan = json.loads(plan_path.read_text())
    layout = plan["layout"]
    if isinstance(layout, str):
        layout = json.loads((plan_path.parent / layout).read_text())
    result = copy.deepcopy(plan)
    result["layout"] = copy.deepcopy(layout)
    expected = [
        dict(gpu=i, numa=int(i != 1), actors=6, envs_per_actor=8, threads=1)
        for i in range(1,6)
    ]
    learner = layout.get("learner", {})
    groups = result["layout"].get("local_actor", {}).get("groups")
    if (learner.get("host") != "cluster6" or learner.get("gpu") != 0 or learner.get("numa") != 0
            or groups != expected or layout.get("remote_actor")):
        raise ValueError("input must be the original cluster6 GPU0 learner + five GPU 6x8 local groups")
    for start in range(24, 24 + 2 * count, 2):
        groups.append(dict(device="cpu", numa=0, cpus=[start,start+1], actors=1, envs_per_actor=4, threads=1))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu-actors", type=int, required=True, choices=(8, 12))
    args = parser.parse_args()
    result = generate(args.base, args.cpu_actors)
    # Publish complete contents once; concurrent writers and pre-existing plans cannot be overwritten.
    encoded = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=".cpu-layout-", dir=args.output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, args.output)
    finally:
        Path(tmp).unlink(missing_ok=True)
    print(f"{args.output}: 30 GPU ranks plus {args.cpu_actors} single-thread CPU ranks, "
          f"4 engines/CPU rank on pairs 24–{23+2*args.cpu_actors}")


if __name__ == "__main__":
    main()
