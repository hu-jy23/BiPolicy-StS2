"""Card lab and boss-practice recipe: config validation, and that an existing checkpoint still resumes.

Usage: python tools/bipolicy/tests/check_card_lab.py --checkpoint <a bundle or checkpoint .pt>
"""
import argparse
import sys

import numpy as np
import torch

from bprl.checkpoint import validate_pair
from bprl.config import RunConfig
from bprl.ironclad import load

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True, help="a saved pair checkpoint to resume-test against")
CK = parser.parse_args().checkpoint
BASE = {"intake_rows": 98304, "intake_bytes": 1610612736, "intake_queue_items": 64,
        "learner_compile": True, "learner_direct_flash": True, "learner_flash_encoder_compile": False,
        "combat": {"device": "cuda:0"}, "planner": {"device": "cuda:0"}}

ok, bad = [], []


def case(name, extra, expect_ok=True):
    try:
        cfg = RunConfig.from_dict({**BASE, **extra})
    except Exception as exc:
        (ok if not expect_ok else bad).append(f"{name}: config rejected ({exc})")
        return None
    if not expect_ok:
        bad.append(f"{name}: config accepted but should have been rejected")
        return None
    data = torch.load(CK, map_location="cpu", weights_only=False)
    try:
        validate_pair(data, cfg)
        ok.append(f"{name}: resumes")
    except Exception as exc:
        bad.append(f"{name}: resume rejected ({type(exc).__name__}: {exc})")
    return cfg


case("unchanged", {})
case("boss 30/30/40", {"boss_act_probs": [0.3, 0.3, 0.4]})
case("lab inject rarity_gate", {"boss_act_probs": [0.3, 0.3, 0.4],
                                "card_lab": {"mode": "inject", "schedule": "rarity_gate", "fraction": 0.08}})
case("lab forced", {"card_lab": {"mode": "forced", "fraction": 0.05}})
case("lab run_start upgraded", {"card_lab": {"mode": "inject", "schedule": "run_start", "fraction": 0.1,
                                             "upgraded_prob": 0.25, "until_version": 20000}})
# things that must be refused
case("bad mode", {"card_lab": {"mode": "sometimes", "fraction": 0.1}}, expect_ok=False)
case("bad schedule", {"card_lab": {"mode": "inject", "schedule": "whenever", "fraction": 0.1}}, expect_ok=False)
case("enabled with zero share", {"card_lab": {"mode": "inject", "fraction": 0.0}}, expect_ok=False)
case("share above one", {"card_lab": {"mode": "inject", "fraction": 1.5}}, expect_ok=False)
case("two boss weights", {"boss_act_probs": [0.5, 0.5]}, expect_ok=False)
case("negative boss weight", {"boss_act_probs": [0.5, 0.5, -0.1]}, expect_ok=False)
case("unknown lab field", {"card_lab": {"mode": "inject", "fraction": 0.1, "colour": "red"}}, expect_ok=False)

cfg = RunConfig.from_dict({**BASE, "boss_act_probs": [0.3, 0.3, 0.4]})
ad = load()
w = np.asarray(cfg.boss_act_probs or ad.boss_act_probs, dtype=float)
print("boss practice shares with override:", (w / w.sum()).round(3),
      "| AD default:", (np.asarray(ad.boss_act_probs) / sum(ad.boss_act_probs)).round(3))
d = RunConfig.from_dict(BASE)
w0 = np.asarray(d.boss_act_probs or ad.boss_act_probs, dtype=float)
print("empty override keeps AD's:", (w0 / w0.sum()).round(3))

for line in ok:
    print("  ok  ", line)
for line in bad:
    print("  BAD ", line)
print("FAILURES:", len(bad))
sys.exit(1 if bad else 0)
