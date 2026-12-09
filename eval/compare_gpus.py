"""Check action and FP32 candidate-logit transcripts across GPU types."""
import argparse
import json
from pathlib import Path

from eval_run import exact_rows, read_rows, write_json


def compare(a, b, seeds):
    output = {"seeds": len(seeds), "same_actions": True, "bit_identical": True,
              "first_action_difference": None, "first_logit_difference": None, "role_first_difference": {}}
    for left, right in zip(exact_rows(a, seeds), exact_rows(b, seeds), strict=True):
        if left["error"] or right["error"]:
            raise ValueError(f"Engine evaluation failed on {left['seed']}")
        for key in ("bundle_version", "c_ema_sha256", "p_ema_sha256", "checkpoint_sha256"):
            if left[key] != right[key]:
                raise ValueError(f"Mismatched evaluation input {key}")
        for i, pair in enumerate(zip(left["logits_sha256"], right["logits_sha256"])):
            if pair[0] != pair[1]:
                detail = {"seed": left["seed"], "step_1_based": i + 1, "role": left["roles"][i]}
                if output["first_logit_difference"] is None:
                    output["first_logit_difference"] = detail
                output["role_first_difference"].setdefault(detail["role"], detail)
                output["bit_identical"] = False
            if left["actions"][i] != right["actions"][i]:
                if output["first_action_difference"] is None:
                    output["first_action_difference"] = {"seed": left["seed"], "step_1_based": i + 1,
                                                         "actions": [left["actions"][i], right["actions"][i]]}
                output["same_actions"] = output["bit_identical"] = False
                break
        if len(left["actions"]) != len(right["actions"]):
            output["same_actions"] = output["bit_identical"] = False
            if output["first_action_difference"] is None:
                output["first_action_difference"] = {"seed": left["seed"], "step_1_based": 1 + min(
                    len(left["actions"]), len(right["actions"])), "different_lengths": True}
        if any(left[k] != right[k] for k in ("victory", "floor", "act", "final_hp", "stuck")):
            output["bit_identical"] = False
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    seeds = json.loads(args.seeds.read_text())["seeds"]
    out = compare(read_rows(args.left / "runs.jsonl"), read_rows(args.right / "runs.jsonl"), seeds)
    write_json(args.out, out)
    print(json.dumps(out))
