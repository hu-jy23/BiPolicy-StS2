"""Propose a practice allocation from where runs actually die, with a floor under every stage.

Reads the newest BPMON1 evaluation, measures the share of losses at each stage, and maps that onto the
knobs the curriculum actually exposes. Prints the proposal next to what is running now.

The "now" column is DERIVED, never typed in: AD's reviewed Ironclad profile
(tools/remote/ironclad/train_config.json) supplies the base, and the live bipolicy config's own
overrides are applied exactly as bprl/actor.py applies them (an empty list keeps AD's value). An
earlier version hardcoded the baseline, which went stale the moment boss_act_probs was overridden.

Composition follows sts2rl/curriculum.py sample() literally: with probability boss_fraction the draw
is a boss; otherwise u ~ U[0, 1 - boss_fraction) walks act_fractions in order, so act fractions
summing past the non-boss mass silently starve the later acts, then mix_fraction, then whatever is
left goes to the progress-scaled remainder.

Deliberately NOT a live feedback loop. A stage that is starved degrades, which raises its share of
losses, which would win it the budget back: left running continuously that oscillates. Recomputing at
each restart, with a human reading the table, keeps the loop open.
"""
import argparse
import collections
import glob
import json

P = argparse.ArgumentParser(description=__doc__)
P.add_argument("--floor", type=float, default=0.10, help="smallest share any stage may hold")
P.add_argument("--blend", type=float, default=0.5, help="how far to move from current toward target")
P.add_argument("--act-total", type=float, default=None,
               help="total of act_fractions; default keeps the live total, so mix practice survives")
P.add_argument("--boss-fraction", type=float, default=None,
               help="pin boss_fraction instead of blending it; raising it is what squeezes mix practice")
P.add_argument("--ad", default="/root/bipolicy/eval-speed/repo/game-v0.114.0/tools/remote/ironclad/train_config.json")
P.add_argument("--live", default=None, help="bipolicy run config whose training block holds the overrides")
P.add_argument("--runs", default="/root/autodl-tmp/main-bpmon1/v*-e*/runs.jsonl")
A = P.parse_args()

ad = json.load(open(A.ad))
live = json.load(open(A.live))["training"] if A.live else {}
# bprl/actor.py: `config.<list> or (cfg.<per-act fields>)`, and config.boss_fraction / mix_fraction
# are bipolicy's own fields, which carry AD's values as their defaults.
cur = {
    "boss_fraction": float(live.get("boss_fraction", ad["boss_fraction"])),
    "mix_fraction": float(live.get("mix_fraction", ad["mix_fraction"])),
    "boss_act_probs": list(live.get("boss_act_probs") or ad["boss_act_probs"]),
    "act_fractions": list(live.get("act_fractions") or [ad[f"act{a}_fraction"] for a in (1, 2, 3)]),
    "elite_shares": list(live.get("act_elite_shares") or [ad[f"act{a}_elite_share"] for a in (1, 2, 3)]),
}
w = sum(cur["boss_act_probs"])
cur["boss_act_probs"] = [x / w for x in cur["boss_act_probs"]]

best = sorted(glob.glob(A.runs), key=lambda p: int(p.split("/")[-2][1:11]))[-1]
R = [json.loads(l) for l in open(best)]
tag = best.split("/")[-2][:11]
L = [r for r in R if not r["victory"]]
ROOM = {1: "hallway", 2: "elite", 3: "boss"}
loss = collections.Counter()
for r in L:
    act, room = r["act"], ROOM.get(r["room_type"], "other")
    if act == 2 and room == "boss":
        room = "boss1" if r["floor"] == 48 else "boss2"
    loss[(act, room)] += 1
n = len(L)
print(f"{tag}: {sum(r['victory'] for r in R)}/{len(R)} won, {n} losses")
print(f"baseline from {A.ad.split('/')[-1]}" + (f" + {A.live.split('/')[-1]} overrides" if A.live else ""))
print(f"  boss_fraction {cur['boss_fraction']} mix_fraction {cur['mix_fraction']} "
      f"boss_act_probs {[round(x, 4) for x in cur['boss_act_probs']]}")
print(f"  act_fractions {cur['act_fractions']} elite_shares {cur['elite_shares']}\n")


def share(*keys):
    return sum(loss[k] for k in keys) / n


boss_loss = share((0, "boss"), (1, "boss"), (2, "boss1"), (2, "boss2"))
print(f"losses at bosses {boss_loss:.1%}, elsewhere {1 - boss_loss:.1%}")


def allocate(weights, floor):
    """Normalised shares, no entry below `floor`, the rest proportional to weight."""
    k = len(weights)
    if floor * k >= 1:
        return [1 / k] * k
    total = sum(weights) or 1.0
    free = 1 - floor * k
    return [floor + free * x / total for x in weights]


def blend(now, want, t):
    return [(1 - t) * a + t * b for a, b in zip(now, want)]


# bosses across acts: the act-3 pair is one practice slot (chain), so its weight is boss1 + boss2
bw = [loss[(0, "boss")], loss[(1, "boss")], loss[(2, "boss1")] + loss[(2, "boss2")]]
boss_target = allocate(bw, A.floor)
boss_new = blend(cur["boss_act_probs"], boss_target, A.blend)

# non-boss across acts
aw = [loss[(a, "elite")] + loss[(a, "hallway")] for a in (0, 1, 2)]
act_target = allocate(aw, A.floor)
act_total = A.act_total if A.act_total else sum(cur["act_fractions"])
act_new = [round(act_total * x, 4)
           for x in blend([f / sum(cur["act_fractions"]) for f in cur["act_fractions"]], act_target, A.blend)]

# elite vs hallway inside each act
elite_target = [round(allocate([loss[(a, "elite")], loss[(a, "hallway")]], A.floor)[0], 3) for a in (0, 1, 2)]
elite_new = [round((1 - A.blend) * cur["elite_shares"][a] + A.blend * elite_target[a], 3) for a in (0, 1, 2)]

bf_target = max(A.floor, min(1 - A.floor, boss_loss))
bf_new = (A.boss_fraction if A.boss_fraction is not None
          else round((1 - A.blend) * cur["boss_fraction"] + A.blend * bf_target, 3))

print(f"\nfloor {A.floor:.0%} per stage, moving {A.blend:.0%} of the way from current to "
      f"loss-proportional; act_fractions total held at {act_total:.3f}\n")
fmt = lambda v: "[" + ", ".join(f"{x:.3f}" for x in v) + "]" if isinstance(v, list) else f"{v:.3f}"
print(f"{'knob':20s} {'now':>26s} {'loss-proportional':>26s} {'proposed':>26s}")
rows = [("boss_fraction", cur["boss_fraction"], bf_target, bf_new),
        ("boss_act_probs", cur["boss_act_probs"], boss_target, [round(x, 3) for x in boss_new]),
        ("act_fractions", cur["act_fractions"], [round(act_total * x, 4) for x in act_target], act_new),
        ("elite_shares", cur["elite_shares"], elite_target, elite_new)]
for name, a, b, c in rows:
    print(f"{name:20s} {fmt(a):>26s} {fmt(b):>26s} {fmt(c):>26s}")


def composition(bf, bap, af, es, mix):
    """Share of ALL practice each stage receives, with the sampler's own clipping."""
    out = {"act1 boss": bf * bap[0], "act2 boss": bf * bap[1], "act3 boss pair": bf * bap[2]}
    left = 1 - bf
    for a in (0, 1, 2):
        got = max(0.0, min(af[a], left))
        left -= got
        out[f"act{a+1} elite"] = got * es[a]
        out[f"act{a+1} hallway"] = got * (1 - es[a])
    got = max(0.0, min(mix, left))
    out["mix (random build)"] = got
    out["progress-scaled"] = left - got
    return out


before = composition(cur["boss_fraction"], cur["boss_act_probs"], cur["act_fractions"],
                     cur["elite_shares"], cur["mix_fraction"])
after = composition(bf_new, boss_new, act_new, elite_new, cur["mix_fraction"])
lossmap = {"act1 boss": share((0, "boss")), "act2 boss": share((1, "boss")),
           "act3 boss pair": share((2, "boss1"), (2, "boss2")),
           "act1 elite": share((0, "elite")), "act2 elite": share((1, "elite")), "act3 elite": share((2, "elite")),
           "act1 hallway": share((0, "hallway")), "act2 hallway": share((1, "hallway")),
           "act3 hallway": share((2, "hallway"))}
print("\nwhat that does to each stage's share of all practice:")
print(f"{'stage':20s} {'losses':>8s} {'practice now':>13s} {'proposed':>10s} {'now':>7s} {'after':>7s}")
for k in sorted(before, key=lambda k: -lossmap.get(k, 0)):
    lo = lossmap.get(k)
    r0 = lo / before[k] if lo and before[k] else None
    r1 = lo / after[k] if lo and after[k] else None
    print(f"{k:20s} {(('%.1f%%' % (100 * lo)) if lo is not None else '-'):>8s} {before[k]:13.1%} {after[k]:10.1%} "
          f"{(('%.2fx' % r0) if r0 else '-'):>7s} {(('%.2fx' % r1) if r1 else '-'):>7s}")
print(f"\nsums: now {sum(before.values()):.3f}  proposed {sum(after.values()):.3f}")
if after["mix (random build)"] < cur["mix_fraction"] - 1e-9:
    print(f"WARNING: act_fractions totalling {sum(act_new):.3f} squeeze mix practice from "
          f"{cur['mix_fraction']:.3f} to {after['mix (random build)']:.3f}; the sampler walks the acts first")
print("\nconfig block:")
print(json.dumps({"boss_act_probs": [round(x, 3) for x in boss_new],
                  "act_fractions": act_new, "act_elite_shares": elite_new}, indent=2))
