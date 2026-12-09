"""Check the schedule utility, the new knobs and their validation."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))
from bprl.config import RunConfig          # noqa: E402
from bprl.routing import Role              # noqa: E402

bad = []
d = RunConfig()
print(f"defaults: decoupled_ppo={d.decoupled_ppo} behaviour_clip={d.behaviour_clip} "
      f"T(C)={d.temperature(Role.C, 5000)} T(P)={d.temperature(Role.P, 5000)} "
      f"entropy(C)={d.entropy_at(Role.C, 5000)} entropy(P)={d.entropy_at(Role.P, 5000)} "
      f"card_explore={d.card_explore.mode}")
for name, got, want in (("T(C)", d.temperature(Role.C, 5000), 1.0), ("T(P)", d.temperature(Role.P, 5000), 1.0),
                        ("entropy(C)", d.entropy_at(Role.C, 5000), 0.01),
                        ("entropy(P)", d.entropy_at(Role.P, 5000), 0.05)):
    if got != want:
        bad.append(f"default {name} is {got}, expected {want}")

c = RunConfig.from_dict({"combat_temperature_schedule": [[8000, 1.0], [12000, 0.85]],
                         "combat_entropy_schedule": [[8000, 0.01], [12000, 0.004]]})
print("\nversion   T(C)   entropy(C)")
for v, wantT, wantE in ((0, 1.0, 0.01), (8000, 1.0, 0.01), (10000, 0.925, 0.007), (12000, 0.85, 0.004), (99999, 0.85, 0.004)):
    T, E = c.temperature(Role.C, v), c.entropy_at(Role.C, v)
    print(f"{v:7d} {T:6.4f} {E:10.5f}")
    if abs(T - wantT) > 1e-9 or abs(E - wantE) > 1e-9:
        bad.append(f"v{v}: T {T} want {wantT}, entropy {E} want {wantE}")
if c.temperature(Role.P, 10000) != 1.0:
    bad.append("the planner temperature must not follow the combat schedule")
if c.entropy_at(Role.P, 10000) != 0.05:
    bad.append("the planner entropy must not follow the combat schedule")

# A resume must still accept the live checkpoint with every new field present.
import torch                                           # noqa: E402
from bprl.checkpoint import validate_pair              # noqa: E402
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, default=Path("/root/bipolicy/split-eval/ckpt.pt"),
                    help="pair checkpoint to verify resume compatibility")
CK = parser.parse_args().checkpoint
BASE = {"intake_rows": 98304, "intake_bytes": 1610612736, "intake_queue_items": 64,
        "learner_compile": True, "learner_direct_flash": True, "learner_flash_encoder_compile": False,
        "combat": {"device": "cuda:0"}, "planner": {"device": "cuda:0"}, "boss_act_probs": [0.3, 0.3, 0.4]}
print("\nresume against the live checkpoint:")
for extra, why in (({}, "knobs at their defaults"),
                   ({"combat_temperature": 0.85}, "combat temperature 0.85"),
                   ({"combat_entropy_schedule": [[8000, 0.01], [12000, 0.004]]}, "entropy schedule"),
                   ({"card_explore": {"mode": "on"}}, "exploration floor on"),
                   ({"card_lab": {"mode": "inject", "fraction": 0.08}}, "card lab inject")):
    try:
        validate_pair(torch.load(CK, map_location="cpu", weights_only=False),
                      RunConfig.from_dict({**BASE, **extra}))
        print(f"  resumes       {why}")
    except Exception as exc:
        bad.append(f"resume rejected with {why}: {exc}")
        print(f"  REJECTED      {why}: {exc}")

print("\nrejections:")
for values, why in (({"decoupled_ppo": False, "combat_temperature": 0.8}, "temperature without decoupling"),
                    ({"decoupled_ppo": False, "card_explore": {"mode": "on"}}, "explore without decoupling"),
                    ({"decoupled_ppo": False, "card_lab": {"mode": "forced", "fraction": 0.05}}, "forced lab without decoupling"),
                    ({"combat_temperature_schedule": [[100, 1.0], [50, 0.9]]}, "descending versions"),
                    ({"combat_temperature_schedule": [[100, 9.0]]}, "temperature out of range"),
                    ({"combat_temperature_schedule": [[100, 1.0, 2.0]]}, "malformed point"),
                    ({"behaviour_clip": 0.5}, "behaviour_clip below 1"),
                    ({"card_explore": {"mode": "on", "target_rate": 0.0}}, "zero target rate"),
                    ({"card_explore": {"mode": "on", "cap": 0.5}}, "cap below 1"),
                    ({"card_explore": {"mode": "on", "min_slates": 999999}}, "min_slates above window"),
                    ({"card_explore": {"mode": "maybe"}}, "bad explore mode"),
                    ({"card_explore": {"mode": "on", "colour": "red"}}, "unknown explore field")):
    try:
        RunConfig.from_dict(values)
        bad.append(f"NOT rejected: {why}")
        print(f"  NOT REJECTED  {why}")
    except (ValueError, TypeError) as exc:
        print(f"  rejected      {why}: {str(exc)[:72]}")

ok = RunConfig.from_dict({"decoupled_ppo": True, "combat_temperature": 0.85,
                          "card_explore": {"mode": "on", "target_rate": 0.04, "cap": 50.0}})
print(f"\naccepted together: T(C)={ok.temperature(Role.C, 0)} explore={ok.card_explore.mode} "
      f"target={ok.card_explore.target_rate}")
print("\nFAILURES:", bad if bad else "none")
sys.exit(1 if bad else 0)
