"""Card reward/deck telemetry for the existing evaluation. Signed Codex/T010, 2026-12-08."""
import json
from pathlib import Path
import sys
import time

# Share the established replay definitions instead of maintaining a second set of counters.
DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"
if str(DASHBOARD) not in sys.path:
    sys.path.insert(0, str(DASHBOARD))
from card_stats import CardRecorder, summarize_cards
from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone

SCHEMA_VERSION = 1


class EvalCardMetrics:
    def __init__(self):
        self.recorder = CardRecorder()
        self.seeds = {}
        self.seconds = {}

    def begin(self, slot, seed):
        self.seeds[slot] = seed
        self.seconds[slot] = 0.0

    def observe(self, slot, obs):
        started = time.perf_counter()
        deck = ()
        if not obs.in_combat:
            tokens = obs.tok_ints
            keep = (tokens[:, 0] == TokenKind.CARD) & (tokens[:, 2] == Zone.DECK)
            deck = tokens[keep, 1].tolist()
        accepted = not (obs.stuck or obs.decision == DecisionKind.STUCK)
        self.recorder.observe(self.seeds[slot], deck, slot=slot, accepted=accepted)
        self.seconds[slot] += time.perf_counter() - started

    def before_step(self, slot, obs, action):
        if obs.decision != DecisionKind.CARD_REWARD:
            return
        started = time.perf_counter()
        chosen = obs.cand_ints[action]
        if chosen[0] in (ActionKind.PICK_CARD_REWARD, ActionKind.CARD_REWARD_ALT):
            def card(row):
                token = int(row[1])
                if not 0 <= token < len(obs.tok_ints) or obs.tok_ints[token, 0] != TokenKind.CARD:
                    raise ValueError("Reward action does not reference a visible card")
                return int(obs.tok_ints[token, 1]), int(obs.tok_feats[token, 3])

            candidates = [card(row) for row in obs.cand_ints if row[0] == ActionKind.PICK_CARD_REWARD]
            picked = card(chosen) if chosen[0] == ActionKind.PICK_CARD_REWARD else None
            self.recorder.choose(slot, act=obs.act, floor=obs.floor, candidates=candidates, picked=picked)
        self.seconds[slot] += time.perf_counter() - started

    def finish(self, slot, outcome):
        started = time.perf_counter()
        records = self.recorder.rows([outcome])
        record = records[0] if records else {"held": [], "offers": []}
        outcome["card_stats"] = {
            "version": SCHEMA_VERSION, "held": record["held"], "offers": record["offers"],
        }
        outcome["card_stats_seconds"] = self.seconds.pop(slot) + time.perf_counter() - started
        seed = self.seeds.pop(slot)
        self.recorder.held.pop(seed, None)
        self.recorder.offers.pop(seed, None)
        self.recorder.pending.pop(slot, None)


def card_study(rows, contract, snapshot, catalog, labels=None, seed_start=0):
    """Aggregate only unique completed rows, including rows recovered by the normal eval resume."""
    if len(rows) != len(contract["seeds"]) or {r["seed"] for r in rows} != set(contract["seeds"]):
        raise ValueError("Card statistics require exact seed coverage")
    if len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("Duplicate card-statistics seed")
    names = {}
    for entry in catalog["entities"]:
        if entry["category"] == "CARD":
            key = entry["key"].removeprefix("CARD.")
            names[entry["id"]] = (labels or {}).get(key) or key.replace("_", " ").title()
    valid = []
    for row in rows:
        stats = row.get("card_stats", {})
        if stats.get("version") != SCHEMA_VERSION:
            raise ValueError("Missing or unsupported per-game card statistics")
        if not (row["error"] or row["stuck"]):
            valid.append({"seed": row["seed"], "won": row["victory"],
                          "held": stats["held"], "offers": stats["offers"]})
    return {
        "snapshot": snapshot, "sha256": contract["checkpoint_sha256"],
        "panel": contract["panel"], "seed_count": len(rows), "valid_seeds": len(valid),
        "seed_start": seed_start, "seed_stop": seed_start + len(rows),
        "seeds_sha256": contract["seeds_sha256"], "device": contract["device"],
        "weights": contract["weights"], "decision_mode": contract["decision_mode"],
        "source": "inline_evaluation", "card_stats_version": SCHEMA_VERSION,
        "networks": contract.get("networks"), "contract_sha256": rows[0]["contract_sha256"],
        "run_wins": sum(r["won"] for r in valid),
        "slates": sum(len(r["offers"]) for r in valid),
        "card_stats_seconds": sum(r.get("card_stats_seconds", 0) for r in rows),
        "cards": summarize_cards(valid, names),
    }


def save_study(out, rows, contract, checkpoint, catalog_path, seed_start=0):
    labels_path = Path("/root/bipolicy/dashboard/card-labels.json")
    labels = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.is_file() else {}
    study = card_study(rows, contract, Path(checkpoint).name,
                       json.loads(Path(catalog_path).read_text(encoding="utf-8")), labels, seed_start)
    target = Path(out) / "card-study.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(study, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(target)
    return study
