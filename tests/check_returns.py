"""Checks for bprl.returns: hand-built timelines with independently computed targets.

Run from game-v0.114.0/:  python tools/bipolicy/tests/check_returns.py
Exits nonzero on the first failure. CPU only, no engine, no GPU.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))

from sts2env.protocol import DecisionKind as K  # noqa: E402

from bprl.returns import ReturnSettings, Timeline, compute_targets, validate  # noqa: E402
from bprl.routing import Mode, Role, route_batch  # noqa: E402

LAM = 0.95
TOL = 1e-5     # AD accumulates in float32


def header(rows):
    """rows: (kind, in_combat, floor, fight_index, act) per step."""
    h = np.zeros((len(rows), 34), np.int64)
    for i, (kind, inc, floor, fight, act) in enumerate(rows):
        h[i, 1], h[i, 11], h[i, 7], h[i, 23], h[i, 6] = int(kind), inc, floor, fight, act
    return h


def timeline(mode, rows, values, rewards, *, boot=0.0, boot_owner=None, terminal=True, forced=None):
    h = header(rows)
    route = route_batch(np.full(len(rows), int(mode)), h[:, 1], h[:, 11]).astype(np.int8)
    return Timeline(int(mode), h, route, np.array(values, np.float32), np.array(rewards, np.float32),
                    np.zeros(len(rows), bool) if forced is None else np.array(forced, bool),
                    float(boot), boot_owner, terminal)


def ref_gae(values, rewards, boot, cuts, lam=LAM):
    """Plain GAE with gamma 1; a cut at step i stops step i's accumulator from reaching i-1."""
    v = np.append(np.asarray(values, np.float64), boot)
    adv = np.zeros(len(values)); acc = 0.0
    for i in range(len(values) - 1, -1, -1):
        acc = rewards[i] + v[i + 1] - v[i] + lam * acc
        adv[i] = acc
        if i in cuts:
            acc = 0.0
    return adv


def ref_macro(values, rewards, p_idx, boot, lam=LAM, cuts=()):
    """GAE along the P chain: every reward from one P step up to the next goes to the first."""
    adv = {}; acc = 0.0
    for j in range(len(p_idx) - 1, -1, -1):
        a = p_idx[j]
        b = p_idx[j + 1] if j + 1 < len(p_idx) else len(values)
        nxt = values[p_idx[j + 1]] if j + 1 < len(p_idx) else boot
        acc = sum(rewards[a:b]) + nxt - values[a] + lam * acc
        adv[a] = acc
        if a in cuts:
            acc = 0.0
    return adv


failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {detail}"))
    if not ok:
        failures.append(name)


def close(a, b):
    return np.allclose(np.asarray(a, np.float64), np.asarray(b, np.float64), atol=TOL, rtol=0)


def targets(t, **kw):
    out = compute_targets([t], ReturnSettings(**kw))
    return out.adv[0].astype(np.float64), out.ret[0].astype(np.float64), out.cuts[0]


def sensitivity(t, attr, index, step):
    """How much adv[step] moves when one recorded value (or the boot) moves by +1."""
    base = targets(t)[0][step]
    if attr == "boot":
        moved = replace(t, boot=t.boot + 1.0)
    else:
        v = t.values.copy(); v[index] += 1.0
        moved = replace(t, values=v)
    return targets(moved)[0][step] - base


# ---------------------------------------------------------------- A: fight, reward screens, MAP, next fight, death
rows_a = [(K.COMBAT, 1, 3, 0, 1), (K.COMBAT, 1, 3, 0, 1),                  # 0-1 C: the fight; step 1 is the killing blow
          (K.REWARDS, 0, 3, 0, 1), (K.CARD_REWARD, 0, 3, 0, 1),            # 2-3 P: reward screens
          (K.MAP, 0, 3, 0, 1),                                             # 4   P: first MAP after the fight
          (K.COMBAT, 1, 4, 0, 1), (K.COMBAT, 1, 4, 0, 1)]                  # 5-6 C: next fight, dies
va = [0.50, 0.60, 0.40, 0.45, 0.70, 0.65, 0.30]
ra = [0.00, 0.00, 0.00, 0.00, 0.02, 0.00, 0.00]
ta = timeline(Mode.RUN, rows_a, va, ra)
adv, ret, cut = targets(ta)
check("A routes: C C P P P C C", list(ta.route) == [0, 0, 1, 1, 1, 0, 0])
check("A cut sits on the first MAP after the fight", list(np.flatnonzero(cut)) == [4], np.flatnonzero(cut))
c_ref = ref_gae(va, ra, 0.0, cuts={4})
check("A C rows match hand GAE", close(adv[[0, 1, 5, 6]], c_ref[[0, 1, 5, 6]]), (adv, c_ref))
p_ref = ref_macro(va, ra, [2, 3, 4], 0.0)
check("A P rows match hand macro GAE", close([adv[i] for i in (2, 3, 4)], [p_ref[i] for i in (2, 3, 4)]), (adv, p_ref))
check("A value targets = adv + recorded value", close(ret, adv + np.array(va)))
check("A last C step bootstraps from V_P(MAP) with weight lam^2",
      abs(sensitivity(ta, "values", 4, 1) - LAM ** 2) < TOL, sensitivity(ta, "values", 4, 1))
check("A last C step does not see past the MAP (next fight's V_C)",
      abs(sensitivity(ta, "values", 5, 1)) < TOL, sensitivity(ta, "values", 5, 1))
check("A the MAP step's P advantage gets the next fight's rewards",
      abs(adv[4] - (ra[4] + ra[5] + ra[6] + 0.0 - va[4])) < TOL, adv[4])

# ---------------------------------------------------------------- B: two fights back to back (A3 boss pair), then win
rows_b = [(K.COMBAT, 1, 48, 0, 3), (K.COMBAT, 1, 48, 0, 3),               # 0-1 first boss; step 1 kills it
          (K.COMBAT, 1, 48, 1, 3), (K.COMBAT, 1, 48, 1, 3)]               # 2-3 second boss (fight index 1)
vb = [1.0, 1.4, 2.0, 3.5]
rb = [0.0, 1.5, 0.0, 4.0]
tb = timeline(Mode.RUN, rows_b, vb, rb)
adv, _, cut = targets(tb)
check("B cut sits on the second boss's first step", list(np.flatnonzero(cut)) == [2], np.flatnonzero(cut))
check("B matches hand GAE", close(adv, ref_gae(vb, rb, 0.0, cuts={2})))
check("B first boss's last step bootstraps from V_C of the next fight, weight 1",
      abs(sensitivity(tb, "values", 2, 1) - 1.0) < TOL, sensitivity(tb, "values", 2, 1))

# ---------------------------------------------------------------- C: event that starts a fight
rows_c = [(K.EVENT, 0, 7, 0, 1),                                           # 0 P: event option that leads to a fight
          (K.COMBAT, 1, 7, 0, 1), (K.COMBAT, 1, 7, 0, 1),                  # 1-2 C
          (K.REWARDS, 0, 7, 0, 1), (K.MAP, 0, 7, 0, 1)]                    # 3-4 P
vc = [0.3, 0.2, 0.35, 0.3, 0.5]
rc = [0.0, 0.0, 0.0, 0.0, 0.02]
tc = timeline(Mode.RUN, rows_c, vc, rc)
adv, _, cut = targets(tc)
check("C cut on the MAP after the event fight", list(np.flatnonzero(cut)) == [4], np.flatnonzero(cut))
p_ref = ref_macro(vc, rc, [0, 3, 4], 0.0)
check("C the event step's P advantage contains the whole fight's rewards", close([adv[i] for i in (0, 3, 4)], [p_ref[i] for i in (0, 3, 4)]))
check("C the event step's P advantage ignores V_C inside the fight",
      abs(sensitivity(tc, "values", 1, 0)) < TOL and abs(sensitivity(tc, "values", 2, 0)) < TOL)

# ---------------------------------------------------------------- D: non-final segment that ends before a MAP
rows_d = [(K.COMBAT, 1, 5, 0, 1), (K.COMBAT, 1, 5, 0, 1),
          (K.REWARDS, 0, 5, 0, 1), (K.CARD_REWARD, 0, 5, 0, 1)]            # next frame (not a step) is the MAP
vd = [0.5, 0.6, 0.4, 0.45]
rd = [0.0, 0.0, 0.0, 0.0]
td = timeline(Mode.RUN, rows_d, vd, rd, boot=0.9, boot_owner=Role.P, terminal=False)
adv, _, cut = targets(td)
check("D no cut inside a segment whose MAP is in the next segment", not cut.any(), np.flatnonzero(cut))
check("D C rows match hand GAE with boot", close(adv[:2], ref_gae(vd, rd, 0.9, cuts=set())[:2]))
check("D last C step bootstraps from the boot V_P(MAP) with weight lam^2",
      abs(sensitivity(td, "boot", None, 1) - LAM ** 2) < TOL, sensitivity(td, "boot", None, 1))
p_ref = ref_macro(vd, rd, [2, 3], 0.9)
check("D P rows bootstrap from the boot", close([adv[2], adv[3]], [p_ref[2], p_ref[3]]))

# ---------------------------------------------------------------- E: practice fight, in-combat card select, loss
rows_e = [(K.COMBAT, 1, 0, 0, 2), (K.CARD_SELECT, 1, 0, 0, 2), (K.COMBAT, 1, 0, 0, 2)]
ve = [0.1, -0.2, -0.5]
re_ = [0.0, 0.0, -1.3]
te = timeline(Mode.COMBAT, rows_e, ve, re_)
adv, _, cut = targets(te)
check("E practice is all C, including in-combat CARD_SELECT", list(te.route) == [0, 0, 0])
check("E practice has no cuts and plain GAE", not cut.any() and close(adv, ref_gae(ve, re_, 0.0, cuts=set())))

# ---------------------------------------------------------------- F: forced exploration on an event
rows_f = [(K.MAP, 0, 8, 0, 2), (K.EVENT, 0, 9, 0, 2), (K.EVENT, 0, 9, 0, 2), (K.MAP, 0, 9, 0, 2)]
vf = [1.0, 1.1, 0.9, 1.2]
rf = [0.02, 0.0, 0.0, 0.02]
tf = timeline(Mode.RUN, rows_f, vf, rf, boot=1.25, boot_owner=Role.P, terminal=False, forced=[0, 0, 1, 0])
adv, _, cut = targets(tf)
check("F forced P step is a cut", list(np.flatnonzero(cut)) == [2], np.flatnonzero(cut))
p_ref = ref_macro(vf, rf, [0, 1, 2, 3], 1.25, cuts={2})
check("F P chain stops at the forced step", close(adv, [p_ref[i] for i in range(4)]), (adv, p_ref))
check("F steps before the forced step do not see past it", abs(sensitivity(tf, "values", 3, 0)) < TOL)

# ---------------------------------------------------------------- G: fight-end centering per act
rows_g = [(K.COMBAT, 1, 2, 0, 1), (K.COMBAT, 1, 2, 0, 1), (K.REWARDS, 0, 2, 0, 1), (K.MAP, 0, 2, 0, 1)]
vg = [0.5, 0.6, 0.3, 0.7]
rg = [0.0, 0.0, 0.0, 0.02]
tg = timeline(Mode.RUN, rows_g, vg, rg)
raw = targets(tg)[0]
for n_fights, centered in ((40, True), (31, False)):
    out = compute_targets([tg] * n_fights)
    a = out.adv[0].astype(np.float64)
    if centered:
        m = raw[1]
        expect = raw.copy(); expect[1] -= m; expect[0] -= LAM * m
        ok = close(a, expect) and out.fight_end.get(1, [0])[0] == n_fights
    else:
        ok = close(a, raw)
    check(f"G {n_fights} fights in act 1: {'centered' if centered else 'left alone'}", ok, (a, raw, out.fight_end))
check("G centering leaves P rows alone", close(compute_targets([tg] * 40).adv[0][2:], raw[2:]))

# ---------------------------------------------------------------- H: inputs the learner must reject
def rejects(name, t):
    try:
        validate(t)
    except ValueError:
        check(f"H rejects {name}", True)
    else:
        check(f"H rejects {name}", False, "accepted")


bad_route = ta.route.copy(); bad_route[2] = Role.C
rejects("a route that disagrees with the header", replace(ta, route=bad_route))
rejects("a non-final segment whose boot owner is C", replace(td, boot_owner=Role.C))
rejects("a non-final segment without a boot owner", replace(td, boot_owner=None))
rejects("a terminal timeline with a nonzero boot", replace(ta, boot=0.3))
rejects("a practice fight that is not terminal", replace(te, terminal=False, boot=0.2, boot_owner=Role.P))
rejects("a terminal frame among the steps",
        timeline(Mode.RUN, rows_a[:2] + [(K.GAME_OVER, 0, 3, 0, 1)], va[:3], ra[:3]))
rejects("a nonfinite value", replace(ta, values=np.where(np.arange(7) == 3, np.nan, ta.values).astype(np.float32)))
rejects("mismatched lengths", replace(ta, rewards=ta.rewards[:-1]))

print(f"\n{len(failures)} failure(s)" if failures else "\nall checks passed")
sys.exit(1 if failures else 0)
