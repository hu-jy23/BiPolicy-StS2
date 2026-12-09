"""Regression checks for inline eval card telemetry. Signed Codex/T010, 2026-12-08."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from tempfile import TemporaryDirectory

import numpy as np

GAME = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(GAME / "python"), str(GAME / "tools/bipolicy/eval")]
from card_metrics import EvalCardMetrics, card_study
from official_card_studies import official_card_studies
from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone


def frame(deck, offers=(), *, act=0, stuck=False):
    records = [[TokenKind.CARD, card, Zone.DECK, -1, 0] for card in deck]
    records.extend([TokenKind.CARD, card, Zone.OFFER, -1, 0] for card, _ in offers)
    tokens = np.array(records, dtype=np.int32).reshape(-1, 5)
    features = np.zeros((len(tokens), 30), dtype=np.float32)
    for i, (_, upgraded) in enumerate(offers, start=len(deck)):
        features[i, 3] = upgraded
    candidates = [[ActionKind.PICK_CARD_REWARD, len(deck)+i, -1, 0, 0] for i in range(len(offers))]
    candidates.append([ActionKind.CARD_REWARD_ALT, -1, -1, 0, 0])
    return SimpleNamespace(
        tok_ints=tokens, tok_feats=features, cand_ints=np.array(candidates, dtype=np.int32),
        in_combat=False, stuck=stuck, act=act, floor=act*17+3,
        decision=DecisionKind.CARD_REWARD if offers else DecisionKind.MAP,
    )


def outcome(seed, **extra):
    return dict(seed=seed, victory=True, error=None, stuck=False, contract_sha256="contract", **extra)


class MetricsTest(unittest.TestCase):
    def test_repeated_reward_screen_duplicates_and_upgrade(self):
        metrics = EvalCardMetrics()
        metrics.begin(0, "a")
        obs = frame([1], [(200, 0), (200, 1), (300, 0)])
        before = [v.copy() for v in (obs.tok_ints, obs.tok_feats, obs.cand_ints)]
        metrics.observe(0, obs)
        # Inspecting the same unchosen reward again never counts another offer.
        metrics.observe(0, obs)
        metrics.before_step(0, obs, 1)
        metrics.observe(0, frame([1, 200]))
        skip = frame([1, 200], [(200, 0), (400, 0)], act=1)
        metrics.observe(0, skip)
        metrics.before_step(0, skip, 2)
        metrics.observe(0, frame([1, 200]))
        row = outcome("a")
        metrics.finish(0, row)
        for actual, expected in zip((obs.tok_ints, obs.tok_feats, obs.cand_ints), before):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(row["card_stats"]["held"], [1, 200])
        self.assertEqual(len(row["card_stats"]["offers"]), 2)
        study = self.study([row])
        cards = {c["id"]: c for c in study["cards"]}
        self.assertEqual((cards["200"]["offered"], cards["200"]["picked"]), (2, 1))
        self.assertEqual(cards["200"]["acts"], [
            {"offered": 1, "picked": 1}, {"offered": 1, "picked": 0}, {"offered": 0, "picked": 0}])
        self.assertEqual((cards["300"]["held"], cards["400"]["picked"]), (0, 0))
        self.assertEqual(metrics.seeds, {})
        self.assertEqual(dict(metrics.recorder.held), {})

    def test_failed_step_and_slot_reuse(self):
        metrics = EvalCardMetrics()
        metrics.begin(0, "bad")
        obs = frame([1], [(200, 0)])
        metrics.observe(0, obs)
        metrics.before_step(0, obs, 0)
        row = outcome("bad")
        row["error"] = "engine died before acknowledging the choice"
        metrics.finish(0, row)
        self.assertEqual(row["card_stats"]["offers"], [])
        metrics.begin(0, "good")
        metrics.observe(0, frame([1]))
        ok = outcome("good")
        metrics.finish(0, ok)
        self.assertEqual(ok["card_stats"]["held"], [1])
        self.assertEqual(ok["card_stats"]["offers"], [])
        summary = self.study([row, ok])
        self.assertEqual(summary["valid_seeds"], 1)
        self.assertEqual([c["id"] for c in summary["cards"]], ["1"])

    def test_unknown_or_duplicate_resume_rows_are_rejected(self):
        row = outcome("a")
        row["card_stats"] = {"version": 1, "held": [], "offers": []}
        with self.assertRaises(ValueError):
            self.study([row, copy.deepcopy(row)])
        del row["card_stats"]
        with self.assertRaises(ValueError):
            self.study([row])

    def test_completed_seed_payload_survives_json_resume(self):
        metrics = EvalCardMetrics()
        metrics.begin(3, "a")
        metrics.observe(3, frame([1, 200]))
        row = outcome("a")
        metrics.finish(3, row)
        loaded = json.loads(json.dumps(row))
        study = self.study([loaded])
        self.assertEqual(study["valid_seeds"], 1)
        self.assertEqual(study["cards"][1]["wins"], 1)
        self.assertEqual(study["weights"], "ema")

    def test_official_reader_keeps_seed_coverage_and_checkpoint_identity(self):
        rows = [
            dict(outcome(str(i)), card_stats={"version": 1, "held": [1], "offers": []})
            for i in range(2000)
        ]
        contract = {
            "seeds": [r["seed"] for r in rows], "checkpoint_sha256": "weights", "panel": "BPMON1",
            "seeds_sha256": "seeds", "device": "cuda", "weights": "ema", "decision_mode": "greedy",
            "networks": None,
        }
        study = card_study(rows, contract, "v0000000001-e00000.pt", {"entities": []})
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            ledger = [dict(snapshot=study["snapshot"], sha256="weights", runs=2000, result_path=str(root))]
            (root/"contract.json").write_text(json.dumps(contract))
            target = root/"card-study.json"
            target.write_text(json.dumps(study))
            self.assertEqual(official_card_studies(ledger)[0]["valid_seeds"], 2000)
            study["sha256"] = "a different checkpoint"
            target.write_text(json.dumps(study))
            self.assertEqual(official_card_studies(ledger), [])

    @staticmethod
    def study(rows):
        contract = {
            "seeds": [r["seed"] for r in rows], "checkpoint_sha256": "weights", "panel": "BPMON1",
            "seeds_sha256": "seeds", "device": "cuda", "weights": "ema", "decision_mode": "greedy",
        }
        return card_study(rows, contract, "v0000000001-e00000.pt", {"entities": []})


if __name__ == "__main__":
    unittest.main()
