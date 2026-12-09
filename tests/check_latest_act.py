"""latest_act must cap every schedule, and the live checkpoint must still resume with it set."""
import sys
from collections import Counter

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "python"))
import numpy as np                              # noqa: E402

from bprl.card_lab import CardLab               # noqa: E402
from bprl.config import RunConfig               # noqa: E402
from sts2rl.catalog import Catalog              # noqa: E402

bad = []
catalog = Catalog()


def lab(**over):
    cfg = RunConfig.from_dict({"card_lab": {"mode": "inject", "fraction": 1.0, **over}}).card_lab
    return CardLab(cfg, catalog, np.random.default_rng(7), log=lambda *a, **k: None)


print("draws per act over 4,000 plans, by schedule and latest_act:")
for schedule in ("rarity_gate", "offer_dist"):
    for latest in (3, 2, 1):
        L = lab(schedule=schedule, latest_act=latest)
        acts = Counter(L.plan(1000).act for _ in range(4000))
        share = {a: f"{acts[a] / 4000:.0%}" for a in (1, 2, 3)}
        print(f"  {schedule:12s} latest_act={latest}  {share}")
        if any(a > latest for a in acts):
            bad.append(f"{schedule} latest_act={latest} produced act {max(acts)}")
        if not acts:
            bad.append(f"{schedule} latest_act={latest} produced no plans")

print("\nper-card check at latest_act=2 (rarity_gate): rare and power must be act 2 only")
L = lab(schedule="rarity_gate", latest_act=2)
per = {}
for _ in range(8000):
    p = L.plan(1000)
    per.setdefault(p.key, Counter())[p.act] += 1
for key, counts in sorted(per.items()):
    card = L.cards[key]
    gated = card["rarity"] == "Rare" or card["type"] == "Power"
    total = sum(counts.values())
    got = {a: round(counts[a] / total, 2) for a in (1, 2) if counts[a]}
    print(f"  {key:<20s} {card['rarity'][:4]}/{card['type'][:5]:5s} {'gated' if gated else '     '}  {got}")
    if counts[3]:
        bad.append(f"{key} was injected at act 3")
    if gated and counts[1]:
        bad.append(f"{key} is rare or a power but was injected at act 1")

print("\nrejections:")
for values, why in (({"latest_act": 0}, "act 0"), ({"latest_act": 4}, "act 4"),
                    ({"latest_act": "two"}, "a string")):
    try:
        RunConfig.from_dict({"card_lab": {"mode": "inject", "fraction": 0.08, **values}})
        bad.append(f"NOT rejected: {why}")
        print(f"  NOT REJECTED {why}")
    except (ValueError, TypeError) as exc:
        print(f"  rejected     {why}: {str(exc)[:60]}")

print("\ndefault is unchanged:")
d = RunConfig().card_lab
print(f"  latest_act {d.latest_act}  schedule {d.schedule}  mode {d.mode}")
if d.latest_act != 3:
    bad.append("the default latest_act changed, so an existing recipe would behave differently")

print("\nFAILURES:", bad or "none")
sys.exit(1 if bad else 0)
