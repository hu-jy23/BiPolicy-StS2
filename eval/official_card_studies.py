"""Read inline EMA Greedy card telemetry from completed official evals. Signed Codex/T010, 2026-12-08."""
import json
from pathlib import Path
import sys


def official_card_studies(ledger):
    studies = []
    for result in ledger:
        root = Path(result["result_path"])
        candidates = (root / "card-study.json", root / "cards-inline-v1" / "card-study.json")
        study_path = next((p for p in candidates if p.is_file()), None)
        if study_path is None:
            continue
        try:
            study = json.loads(study_path.read_text(encoding="utf-8"))
            contract = json.loads((study_path.parent / "contract.json").read_text(encoding="utf-8"))
            if (study["snapshot"] != result["snapshot"] or study["sha256"] != result["sha256"]
                    or contract["checkpoint_sha256"] != result["sha256"]
                    or study["panel"] != "BPMON1" or contract["panel"] != "BPMON1"
                    or study["weights"] != "ema" or study["decision_mode"] != "greedy"
                    or study["source"] != "inline_evaluation" or study["card_stats_version"] != 1
                    or study["seed_count"] != result["runs"] or result["runs"] != 2000
                    or len(set(contract["seeds"])) != 2000
                    or (study["seed_start"], study["seed_stop"]) != (0, 2000)
                    or study["seeds_sha256"] != contract["seeds_sha256"]
                    or study["networks"] != contract["networks"]
                    or not 0 < study["valid_seeds"] <= study["seed_count"]):
                raise ValueError("Inline card study provenance/coverage mismatch")
            version, epoch = Path(study["snapshot"]).stem.split("-e")
            studies.append(dict(study, label=f"v{int(version[1:])} / e{int(epoch)}"))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Rejected inline card study {result['snapshot']}: {type(exc).__name__}", file=sys.stderr)
    return studies
