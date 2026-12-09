"""Act-3 boss reward shift, chain cut and act_fractions: totals conserved, cuts removed only there."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))
import numpy as np                                     # noqa: E402

from bprl.actor import terminal_reward                 # noqa: E402
from bprl.config import RunConfig                      # noqa: E402
from bprl.ironclad import load                         # noqa: E402
from bprl.returns import ReturnSettings, act3_chain    # noqa: E402
from bprl.routing import Mode                          # noqa: E402
from sts2rl.train import fight_cuts                    # noqa: E402

bad = []
cfg = load()
print(f"AD rewards: act3 boss1 {cfg.act3_boss_reward}, boss2 {cfg.act3_boss2_reward}, "
      f"victory {cfg.victory_reward}, act1 {cfg.act1_boss_reward}, act2 {cfg.act2_boss_reward}, "
      f"floor {cfg.floor_reward}")


def run_total(shift, won=True):
    """What one completed run pays: the act-3 boss-1 milestone plus the terminal reward."""
    t = SimpleNamespace(mode=Mode.RUN, rewards=[0.0], version=0, spec={}, obs=[], stage2=None)
    t.rewards[-1] += cfg.act3_boss_reward * (1.0 - shift)        # the milestone, as the actor pays it
    terminal_reward(cfg, t, SimpleNamespace(victory=won, stuck=False, hp=1, floor=51, act=2), shift)
    return t.rewards[-1]


print("\ntotal paid for a completed run, by shift:")
base = run_total(0.0)
for shift in (0.0, 0.25, 0.5, 1.0):
    got = run_total(shift)
    print(f"  shift {shift:4.2f}  total {got:.3f}")
    if abs(got - base) > 1e-9:
        bad.append(f"shift {shift} changed a winning run's total from {base} to {got}")

print("\na run that dies at the act-3 second boss keeps only the unshifted part:")
for shift in (0.0, 0.5, 1.0):
    lost = run_total(shift, won=False)
    want = cfg.act3_boss_reward * (1.0 - shift)
    print(f"  shift {shift:4.2f}  boss-1 milestone paid {lost:.3f}  (expected {want:.3f})")
    if abs(lost - want) > 1e-9:
        bad.append(f"a losing run at shift {shift} paid {lost}, expected {want}")

# A header where a run fights act-1 boss, then act-3 boss 1 and boss 2.
H = 26
h = np.zeros((14, H), np.int64)
h[:, 1] = 9                                     # not MAP unless set below
for i, (act, in_combat, won, left, kind) in enumerate([
        (0, 1, 0, 1, 9), (0, 1, 0, 1, 9), (0, 0, 1, 0, 1),      # act-1 boss, then its MAP
        (2, 0, 0, 2, 1), (2, 1, 0, 2, 9), (2, 1, 0, 2, 9),      # arrive act 3, boss 1
        (2, 0, 1, 1, 1), (2, 0, 1, 1, 9),                        # between the two bosses, incl. a MAP
        (2, 1, 1, 1, 9), (2, 1, 1, 1, 9), (2, 0, 2, 0, 1),      # boss 2 then its MAP
        (2, 0, 2, 0, 9), (2, 0, 2, 0, 9), (2, 0, 2, 0, 9)]):
    h[i, 6], h[i, 11], h[i, 24], h[i, 25], h[i, 1] = act, in_combat, won, left, kind
    h[i, 7] = i                                  # floor, distinct per step
cuts = fight_cuts(h, at_map=True)
chain = act3_chain(h)
print(f"\nfight_cuts at steps {list(np.flatnonzero(cuts))}")
print(f"act3_chain at steps {list(np.flatnonzero(chain))}")
kept = cuts & ~chain
print(f"with act3_chain_cut off, cuts become {list(np.flatnonzero(kept))}")
act1 = [i for i in np.flatnonzero(cuts) if h[i, 6] == 0]
if not act1:
    bad.append("the act-1 boss cut is missing from the fixture, so the test proves nothing")
if any(not kept[i] for i in act1):
    bad.append("turning off act3_chain_cut removed an act-1 cut, which it must not touch")
if not (cuts & chain).any():
    bad.append("the fixture has no cut inside the act-3 chain, so the change is untested")
if (kept & chain).any():
    bad.append(f"cuts remain inside the act-3 chain at {list(np.flatnonzero(kept & chain))}")
outside = [i for i in np.flatnonzero(cuts) if not chain[i]]
if any(not kept[i] for i in outside):
    bad.append("a cut outside the act-3 chain was removed")

print("\nthe shift schedule ramps, and both halves of a game use the same share:")
ramped = RunConfig.from_dict({"act3_boss1_shift_schedule": [[10862, 0.0], [13000, 1.0]]})
for v in (10862, 11400, 11931, 13000, 20000):
    print(f"  v{v:<6d} shift {ramped.boss1_shift_at(v):.4f}")
if abs(ramped.boss1_shift_at(10862)) > 1e-9:
    bad.append("the ramp does not start at 0, so the restart itself would move reward")
if abs(ramped.boss1_shift_at(13000) - 1.0) > 1e-9:
    bad.append("the ramp does not reach 1")
mid = ramped.boss1_shift_at(11931)
if not 0.4 < mid < 0.6:
    bad.append(f"the ramp is not linear through its midpoint: {mid}")
for v in (10862, 11931, 13000):
    sh = ramped.boss1_shift_at(v)
    if abs(run_total(sh) - base) > 1e-9:
        bad.append(f"a completed run at v{v} (shift {sh}) does not pay {base}")
print(f"  a completed run pays {base:.3f} at every point on the ramp")

print("\nconfig validation:")
for values, why in (({"act3_boss1_shift": -0.1}, "negative shift"),
                    ({"act3_boss1_shift": 1.5}, "shift above 1"),
                    ({"act_fractions": [0.2, 0.2]}, "two fractions"),
                    ({"act_fractions": [0.5, 0.4, 0.3]}, "fractions summing above 1"),
                    ({"act_fractions": [-0.1, 0.2, 0.2]}, "negative fraction"),
                    ({"act3_boss1_shift_schedule": [[100, 1.5]]}, "a share above 1 in the schedule"),
                    ({"act3_boss1_shift_schedule": [[200, 0.5], [100, 1.0]]}, "descending versions")):
    try:
        RunConfig.from_dict(values)
        bad.append(f"NOT rejected: {why}")
        print(f"  NOT REJECTED {why}")
    except (ValueError, TypeError) as exc:
        print(f"  rejected     {why}: {str(exc)[:66]}")
d = RunConfig()
print(f"\ndefaults unchanged: shift {d.act3_boss1_shift}  chain_cut {d.act3_chain_cut}  "
      f"act_fractions {d.act_fractions}  ReturnSettings.act3_chain_cut {ReturnSettings().act3_chain_cut}")
if (d.act3_boss1_shift, d.act3_chain_cut, d.act_fractions) != (0.0, True, []):
    bad.append("a default moved, so an existing recipe would change behaviour")

print("\nFAILURES:", bad or "none")
sys.exit(1 if bad else 0)
