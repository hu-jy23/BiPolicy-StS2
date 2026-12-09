"""Print recent PPO and throughput metrics from a run's JSONL."""
import argparse
import json
from pathlib import Path


def render(rows):
    print("version role fresh KL entropy EV lag decisions/s Adam        Muon        Future      skipped")
    for row in rows:
        for role in ("c", "p"):
            data = row[role]
            rate = sum(x[role.upper()]["accepted_per_s"] for x in row["throughput"]["hosts"].values())
            fields = [data.get(k) for k in ("kl", "entropy", "ev", "lag_mean")]
            scores = " ".join("--" if v is None else f"{v:.4f}" for v in fields)
            rates = (data.get(key) for key in ("adam_lr", "muon_lr", "future_lr"))
            lrs = " ".join(f"{value:.5e}" if value is not None else f"{'--':<11}" for value in rates)
            print(f"{row['version']:>7} {role:>4} {data['fresh']:>6} {scores} {rate:>8.2f} {lrs} {data.get('skipped', '')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--last", type=int, default=10)
    args = parser.parse_args()
    if args.last <= 0:
        parser.error("--last must be positive")
    text = args.metrics.read_text()
    lines = text.splitlines()
    rows = [json.loads(line) for line in (lines if text.endswith("\n") else lines[:-1]) if line]
    render([row for row in rows if row["event"] == "update"][-args.last:])
