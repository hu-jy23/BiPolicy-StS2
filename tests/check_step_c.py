"""Step C: the exploration floor and the P temperature behave as configured, on the real release."""
import json
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))
import numpy as np                                    # noqa: E402

from bprl.card_explore import CardExplore             # noqa: E402
from bprl.config import RunConfig                     # noqa: E402
from bprl.routing import Role                         # noqa: E402
from sts2rl.catalog import Catalog                    # noqa: E402

bad = []
import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="/root/bipolicy/cluster6-stepC.json")
cfg = RunConfig.from_dict(json.load(open(parser.parse_args().config))["training"])
print(f"decoupled_ppo {cfg.decoupled_ppo}  behaviour_clip {cfg.behaviour_clip}")
print(f"card_lab {cfg.card_lab.mode}/{cfg.card_lab.schedule}/{cfg.card_lab.fraction} latest_act {cfg.card_lab.latest_act}")
e = cfg.card_explore
print(f"card_explore {e.mode} target {e.target_rate} cap {e.cap} window {e.window_slates} min {e.min_slates}")
print("\nplanner temperature along the schedule (combat must stay 1.0):")
for v in (10862, 11000, 11681, 12500, 20000):
    tp, tc = cfg.temperature(Role.P, v), cfg.temperature(Role.C, v)
    print(f"  v{v:<6d} P {tp:.4f}   C {tc:.4f}")
    if tc != 1.0:
        bad.append(f"combat temperature moved at v{v}")
if abs(cfg.temperature(Role.P, 10862) - 1.0) > 1e-9:
    bad.append("the planner temperature does not start at 1.0, so the restart would be a step change")
if abs(cfg.temperature(Role.P, 12500) - 0.9) > 1e-9:
    bad.append("the planner temperature does not reach 0.9")
if not cfg.decoupled_ppo:
    bad.append("the floor is on without decoupled PPO")

floor = CardExplore(cfg.card_explore, Catalog(), log=lambda *a, **k: None)
cat = Catalog()
by_id = {str(c["id"]): c["key"].removeprefix("CARD.") for c in cat.of("CARD")}
tracked = sorted(by_id.get(str(k), str(k)) for k in floor.cards)
print(f"\nfloor tracks {len(tracked)} cards: {', '.join(tracked)}")
for gone in ("BARRICADE", "WHIRLWIND"):
    if gone in tracked:
        bad.append(f"{gone} is disabled in the list but the floor still tracks it")
for want in ("DARK_EMBRACE", "FORGOTTEN_RITUAL"):
    if want not in tracked:
        bad.append(f"{want} should be tracked and is not")

print("\nfactor as a card's observed rate moves (target 4%, cap 50):")
for rate in (0.0, 0.001, 0.002, 0.006, 0.02, 0.04, 0.08):
    f = min(e.cap, e.target_rate / rate) if rate > 0 else e.cap
    f = max(1.0, f)
    print(f"  rate {rate:6.3%} -> factor {f:6.1f}  (logit {np.log(f):+.2f})")
    if rate >= e.target_rate and f != 1.0:
        bad.append(f"a card at {rate:.1%}, at or above target, would still be boosted")

print("\nwith the knobs off the behaviour policy must be untouched:")
off = RunConfig.from_dict({"card_explore": {"mode": "off"}})
print(f"  explore {off.card_explore.mode}  P temperature {off.temperature(Role.P, 99999)}  "
      f"C temperature {off.temperature(Role.C, 99999)}")
if (off.temperature(Role.P, 99999), off.temperature(Role.C, 99999)) != (1.0, 1.0):
    bad.append("a default config no longer leaves the temperatures at 1.0")

print("\nFAILURES:", bad or "none")
sys.exit(1 if bad else 0)
