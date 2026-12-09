"""Card exploration floor and behaviour sampling temperature.

What is checked, in order of how badly it would hurt to get it wrong:

  1. The no-op property. With card_explore.mode = "off" and temperature 1.0 every row satisfies
     mu == logp bit-for-bit, and the sampled actions are the ones the pre-temperature implementation
     drew from the same RNG state. This is the acceptance test: it says the change is invisible until
     a knob is turned on.
  2. The composition property. With temperature T and a boost of log(f) on one candidate, the action
     is drawn from softmax(logits / T + boost), mu is that distribution's log-probability, and logp
     stays log softmax(logits)[a]. Checked against probabilities computed by hand in plain Python.
  3. factor arithmetic: the cap, the floor at 1, and the min_slates gate.
  4. The rolling rate estimator converges on a synthetic stream and follows a change in rate.
  5. Errors are swallowed and counted, and the floor turns itself off after MAX_FAILURES.

score_ready's neighbours (Ragged, collate_role, the networks) are stubbed: this test is about the
distribution arithmetic, not about the engine or the model. Everything else in score_ready, including
the Categorical objects and the sampling call, is the real code.

Usage: python tools/bipolicy/tests/check_card_explore.py
"""
import json
import math
from pathlib import Path
import sys
import tempfile
import types

import numpy as np
import torch

from sts2env.protocol import ActionKind, DecisionKind, TokenKind

from bprl import actor as actor_mod
from bprl.actor import score_ready
from bprl.card_explore import MAX_FAILURES, CardExplore, _Rate, behaviour_probs, was_boosted
from bprl.config import CardExploreConfig
from bprl.routing import Mode, Role, route

ok, bad = [], []


def check(name, condition, detail=""):
    (ok if condition else bad).append(f"{name}{'' if not detail else ': ' + detail}")


def close(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


# ------------------------------------------------------------------ fixtures

CARDS = {"ALPHA": 11, "BETA": 22, "GAMMA": 33}
CATALOG = types.SimpleNamespace(
    of=lambda kind: [{"key": f"CARD.{key}", "id": value, "rarity": "Common", "type": "Attack"}
                     for key, value in CARDS.items()] if kind == "CARD" else [])
TMP = Path(tempfile.mkdtemp(prefix="card-explore-"))


def cards_file(entries, name="cards.json"):
    path = TMP / name
    path.write_text(json.dumps({"cards": entries}), encoding="utf-8")
    return path


LIST_PATH = cards_file({key: {"enabled": True} for key in CARDS})


def make_explorer(path=LIST_PATH, **overrides):
    settings = CardExploreConfig(**{"mode": "on", "target_rate": 0.04, "cap": 50.0,
                                    "window_slates": 2000, "min_slates": 50, **overrides})
    messages = []
    explorer = CardExplore(settings, CATALOG, log=lambda message, **_: messages.append(message),
                           cards_file=path)
    explorer.messages = messages
    return explorer


def slate(card_ids, alt=True, decision=DecisionKind.CARD_REWARD, in_combat=0):
    """A card-reward observation: one PICK_CARD_REWARD row per card id, then the skip row."""
    rows = len(card_ids) + (1 if alt else 0)
    cand = np.zeros((rows, 4), dtype=np.int64)
    tok = np.zeros((max(rows, len(card_ids)), 5), dtype=np.int64)
    for index, card in enumerate(card_ids):
        cand[index, 0] = int(ActionKind.PICK_CARD_REWARD)
        cand[index, 1] = index
        tok[index, 0] = int(TokenKind.CARD)
        tok[index, 1] = card
    if alt:
        cand[-1, 0] = int(ActionKind.CARD_REWARD_ALT)
        cand[-1, 1] = -1
    header = np.zeros(24, dtype=np.int64)
    header[0], header[1] = 29, int(decision)
    return types.SimpleNamespace(header=header, decision=decision, in_combat=in_combat,
                                 num_actions=rows, cand_ints=cand, tok_ints=tok)


class FakeNet:
    """Returns a fixed logit block for the rows of one role."""

    def __init__(self, logits):
        self.logits = logits
        self.cfg = types.SimpleNamespace(macro_attend=False)

    def forward_infer(self, public, extras):
        return self.logits, torch.zeros(len(self.logits))


class _Passthrough:
    def to(self, device):
        return self


def stub_score_ready():
    """Replace score_ready's collation with stubs; the distribution arithmetic stays real."""
    actor_mod.Ragged = types.SimpleNamespace(from_obs=lambda obs, modes: None)
    actor_mod.collate_role = lambda r, role, attend=False: (_Passthrough(), _Passthrough())


def reference_score(models, obs, modes, device):
    """The collection path as it was before temperatures and boosts existed (actor.py @ 51b6ccb)."""
    roles = np.array([route(mode, int(o.header[1]), o.in_combat) for o, mode in zip(obs, modes, strict=True)])
    actions_out = np.empty(len(obs), dtype=np.int64)
    logp, values = np.empty(len(obs), np.float32), np.empty(len(obs), np.float32)
    for role in Role:
        idx = np.flatnonzero(roles == role)
        if not len(idx):
            continue
        net = models[role]
        logits, value = net.forward_infer(None, None)
        dist = torch.distributions.Categorical(logits=logits.float(), validate_args=False)
        chosen = dist.sample()
        packed = torch.stack((chosen.float(), dist.log_prob(chosen), value.float())).cpu().numpy()
        actions_out[idx], logp[idx], values[idx] = packed
    return actions_out, logp


# -------------------------------------------------------- 1. the no-op property

stub_score_ready()
P_LOGITS = torch.tensor([[0.3, -1.2, 2.0, 0.1],
                         [1.5, 0.4, -0.7, -float("inf")],
                         [-0.2, 0.9, 0.05, 0.6]])
C_LOGITS = torch.tensor([[0.0, 1.0, -1.0, 0.5],
                         [2.0, -2.0, 0.25, 0.75]])
MODELS = {Role.P: FakeNet(P_LOGITS), Role.C: FakeNet(C_LOGITS)}
# Three P rows (run, out of combat) and two C rows (run, in combat), interleaved.
OBS = [slate([11, 22, 33]), slate([11, 22, 33], decision=DecisionKind.COMBAT, in_combat=1),
       slate([22, 33, 11]), slate([33, 11, 22], decision=DecisionKind.COMBAT, in_combat=1),
       slate([11, 33, 22])]
MODES = [Mode.RUN] * len(OBS)
ORDER = [route(m, int(o.header[1]), o.in_combat) for o, m in zip(OBS, MODES, strict=True)]
check("routing fixture", ORDER == [Role.P, Role.C, Role.P, Role.C, Role.P], str(ORDER))

off = make_explorer(mode="off")
check("off floor builds no boosts", off.boosts(OBS, MODES) is None)

torch.manual_seed(20261206)
ref_actions, ref_logp = reference_score(MODELS, OBS, MODES, "cpu")
torch.manual_seed(20261206)
now = score_ready(MODELS, OBS, MODES, "cpu", distributions=True,
                  temperatures={Role.C: 1.0, Role.P: 1.0}, boosts=off.boosts(OBS, MODES))
check("no-op: same actions", np.array_equal(now.actions, ref_actions), f"{now.actions} vs {ref_actions}")
check("no-op: same logp", np.array_equal(now.logp, ref_logp))
check("no-op: mu == logp for every row", np.array_equal(now.mu, now.logp), f"{now.mu} vs {now.logp}")

torch.manual_seed(20261206)
plain = score_ready(MODELS, OBS, MODES, "cpu", distributions=True)
check("no-op: temperatures=None is the same path",
      np.array_equal(plain.actions, ref_actions) and np.array_equal(plain.mu, plain.logp))

# ---------------------------------------------------- 2. the composition property

T = 0.5
F = 4.0
LOGITS = [0.0, 1.0, -1.0, 0.5]
BOOST_ROW = np.array([0.0, 0.0, math.log(F), 0.0], dtype=np.float32)

# Hand-computed, in plain Python: the target policy, and the distribution actually sampled from.
target_w = [math.exp(x) for x in LOGITS]
target = [w / sum(target_w) for w in target_w]
behave_w = [math.exp(x / T + (math.log(F) if i == 2 else 0.0)) for i, x in enumerate(LOGITS)]
behave = [w / sum(behave_w) for w in behave_w]
check("hand-computed behaviour sums to one", close(sum(behave), 1.0))

one = [slate([11, 22, 33])]
models = {Role.P: FakeNet(torch.tensor([LOGITS])), Role.C: FakeNet(torch.zeros(0, 4))}
for a in range(4):
    scored = score_ready(models, one, [Mode.RUN], "cpu", actions=[a], distributions=True,
                         temperatures={Role.C: 1.0, Role.P: T}, boosts=[BOOST_ROW])
    check(f"composition: logp is the unboosted policy (a={a})",
          close(scored.logp[0], math.log(target[a]), 1e-5), f"{scored.logp[0]} vs {math.log(target[a])}")
    check(f"composition: mu is the shaped behaviour (a={a})",
          close(scored.mu[0], math.log(behave[a]), 1e-5), f"{scored.mu[0]} vs {math.log(behave[a])}")

# The same shaped distribution, reached through the numpy helper rather than through torch.
helper = behaviour_probs(np.array(LOGITS) - math.log(sum(target_w)), T, BOOST_ROW)
check("behaviour_probs agrees with the sampled distribution",
      all(close(helper[i], behave[i], 1e-9) for i in range(4)), str(helper))

# Sampling really follows the shaped distribution: count draws of the boosted row.
draws = np.zeros(4)
torch.manual_seed(7)
for _ in range(4000):
    s = score_ready(models, one, [Mode.RUN], "cpu",
                    temperatures={Role.C: 1.0, Role.P: T}, boosts=[BOOST_ROW])
    draws[int(s.actions[0])] += 1
share = draws / draws.sum()
check("sampling follows the shaped distribution",
      all(abs(share[i] - behave[i]) < 0.025 for i in range(4)), f"{share.round(3)} vs {[round(x, 3) for x in behave]}")

# Temperature alone, no boost: mu is the tempered policy and logp is untouched.
scored = score_ready(models, one, [Mode.RUN], "cpu", actions=[1], distributions=True,
                     temperatures={Role.C: 1.0, Role.P: T})
temper_w = [math.exp(x / T) for x in LOGITS]
check("temperature alone: mu", close(scored.mu[0], math.log(temper_w[1] / sum(temper_w)), 1e-5))
check("temperature alone: logp", close(scored.logp[0], math.log(target[1]), 1e-5))

# ------------------------------------------------------------- 3. factor arithmetic

explorer = make_explorer(target_rate=0.04, cap=50.0, min_slates=50)
check("untracked card never boosts", explorer.factor(999) == 1.0)
check("unseen card is gated", explorer.factor(11) == 1.0)


def odds(p):
    return p / (1.0 - p)


def planted(explorer, card, rate, slates, applied=1.0):
    """A hand-set estimator state: weight 1, picks `rate` and boost_log log(applied) give exactly
    that rolling rate measured while `applied` was the factor in force."""
    row = explorer.stats[card] = _Rate()
    row.weight, row.picks, row.slates = 1.0, rate, slates
    row.boost_log = math.log(applied)
    return row


planted(explorer, 11, 0.0, 49)
check("gate holds one slate short of min_slates", explorer.factor(11) == 1.0)
planted(explorer, 11, 0.0, 50)
check("never-picked card gets the cap", explorer.factor(11) == 50.0)
planted(explorer, 11, 0.004, 100)
check("an unboosted card a tenth under target is lifted in odds space",
      close(explorer.factor(11), odds(0.04) / odds(0.004)), str(explorer.factor(11)))
planted(explorer, 11, 0.0005, 100)
check("factor is capped", close(explorer.factor(11), 50.0), str(explorer.factor(11)))
planted(explorer, 11, 0.04, 100)
check("card at the target is not boosted", explorer.factor(11) == 1.0)
planted(explorer, 11, 0.5, 100)
check("card above the target is not damped", explorer.factor(11) == 1.0)
# The whole point of dividing the applied boost back out: a card whose measured rate only reaches the
# target because a factor of 10 is already in force is still ten times under the target in odds.
planted(explorer, 11, 0.04, 100, applied=10.0)
check("a rate the boost already produced does not look solved",
      close(explorer.factor(11), 10.0), str(explorer.factor(11)))
planted(explorer, 11, 0.04, 100, applied=10.0)
a = explorer.factor(11)
other = 0.3                                       # same natural odds, measured under a bigger boost
planted(explorer, 11, other, 100, applied=10.0 * odds(other) / odds(0.04))
b = explorer.factor(11)
check("the factor depends only on the natural odds", close(a, b, 1e-9), f"{a} vs {b}")

# Boost rows: only the tracked PICK_CARD_REWARD rows move, and only by log(factor).
planted(explorer, 11, 0.04, 100, applied=10.0)   # natural odds a tenth of target: factor exactly 10
planted(explorer, 22, 0.04, 100)                 # factor 1
explorer.stats.pop(33, None)           # gated, factor 1
board = slate([11, 22, 33])
boosts = explorer.boosts([board], [Mode.RUN])
row = boosts[0]
check("boost touches only the needy card",
      close(row[0], math.log(10.0), 1e-6) and row[1] == 0.0 and row[2] == 0.0 and row[3] == 0.0, str(row))
check("boost row covers exactly the candidates", len(row) == board.num_actions)
check("was_boosted reads the chosen row", was_boosted(row, 0) and not was_boosted(row, 3))
check("no boost where nothing is needed",
      explorer.boosts([slate([22])], [Mode.RUN]) is None)
check("combat rows are never boosted",
      explorer.boosts([slate([11], decision=DecisionKind.COMBAT, in_combat=1)], [Mode.RUN]) is None)
check("combat-mode games are never boosted", explorer.boosts([board], [Mode.COMBAT]) is None)

# Both copies of one card (plain and upgraded) get the same boost.
planted(explorer, 11, 0.04, 100, applied=10.0)
two = slate([11, 11, 22])
row2 = explorer.boosts([two], [Mode.RUN])[0]
check("every row of the same card is boosted",
      close(row2[0], math.log(10.0), 1e-6) and close(row2[1], math.log(10.0), 1e-6) and row2[2] == 0.0)

# ------------------------------------------------- 4. the rolling rate estimator

rng = np.random.default_rng(11)
stream = make_explorer(window_slates=2000, min_slates=50)
board = slate([11, 22, 33])
TRUE = 0.1
# The estimator is a random variable with an effective sample size of about window_slates, so a
# single reading has a standard error near sqrt(p(1-p)/2000) ~ 0.007. Five readings a full window
# apart are close to independent, and their mean is the convergence statement worth testing.
samples = []
for step in range(20000):
    taken = 0 if rng.random() < TRUE else 3        # row 0 is card 11, row 3 is the skip
    stream.observe(board, Mode.RUN, taken)
    if (step + 1) % 4000 == 0:
        samples.append(stream.stats[11].rate)
mean = sum(samples) / len(samples)
check("rolling rate converges on a stationary stream", abs(mean - TRUE) < 0.015,
      f"{mean:.4f} vs {TRUE} ({[round(x, 4) for x in samples]})")
check("every reading stays in the neighbourhood", all(abs(x - TRUE) < 0.04 for x in samples),
      str([round(x, 4) for x in samples]))
check("lifetime slate count is exact", stream.stats[11].slates == 20000)

check("cards offered but not taken are counted", stream.stats[22].slates == 20000 and stream.stats[22].rate == 0.0)

for _ in range(6000):                               # the rate jumps to 0.5
    taken = 0 if rng.random() < 0.5 else 3
    stream.observe(board, Mode.RUN, taken)
check("rolling rate follows a change", abs(stream.stats[11].rate - 0.5) < 0.05, f"{stream.stats[11].rate:.4f}")

# A forced pick is not the floor's draw, so the slate is dropped.
before = stream.stats[11].slates
stream.observe(board, Mode.RUN, 0, None, True)
check("forced slates are not counted",
      stream.stats[11].slates == before and stream.counts["forced_skipped"] == 1)

# Picked-while-boosted bookkeeping, for the card statistics.
fresh = make_explorer()
boost = np.array([math.log(10.0), 0.0, 0.0, 0.0], dtype=np.float32)
fresh.observe(board, Mode.RUN, 0, boost)
fresh.observe(board, Mode.RUN, 3, boost)
check("boosted slates and picks are recorded",
      fresh.stats[11].boosted_slates == 2 and fresh.stats[11].boosted_picks == 1
      and fresh.stats[22].boosted_slates == 0, str(fresh.status()["cards"]["ALPHA"]))
check("status reports rate and factor",
      set(fresh.status()["cards"]["ALPHA"]) >= {"slates", "rate", "factor"}, str(fresh.status()["cards"]["ALPHA"]))

# ------------------------------------------------------------ 5. error swallowing

broken = make_explorer()
broken.observe(board, Mode.RUN, 99)                  # candidate index out of range
check("a malformed observation is swallowed and counted",
      broken.errors == 1 and broken.mode == "on" and broken.last_error is not None, str(broken.last_error))
bad_obs = types.SimpleNamespace(header=np.zeros(24, np.int64), decision=DecisionKind.CARD_REWARD,
                                in_combat=0, num_actions=None, cand_ints=None, tok_ints=None)
check("a malformed boost request is swallowed", broken.boosts([bad_obs], [Mode.RUN]) is None and broken.errors == 2)
for _ in range(MAX_FAILURES):
    broken.observe(board, Mode.RUN, 99)
check("the floor disables itself after MAX_FAILURES",
      broken.mode == "off" and broken.disabled_reason is not None, str(broken.disabled_reason))
check("a disabled floor is inert", broken.boosts([board], [Mode.RUN]) is None)
check("disabling is reported once", len(broken.messages) == 1, str(broken.messages))

try:
    make_explorer(path=cards_file({"NOT_A_CARD": {"enabled": True}}, "bad.json"))
    check("an unknown card fails loudly at start-up", False, "no exception")
except ValueError as exc:
    check("an unknown card fails loudly at start-up", "NOT_A_CARD" in str(exc))
try:
    disabled = make_explorer(path=cards_file({"ALPHA": {"enabled": False}}, "none.json"))
    check("a list with nothing enabled turns the floor off", disabled.mode == "off")
except Exception as exc:
    check("a list with nothing enabled turns the floor off", False, f"{type(exc).__name__}: {exc}")

# ------------------------------------------- 4b. the closed loop lands on target_rate
# The floor is a feedback loop: the boost it applies changes the rate it then measures. Drive the
# real thing against a policy with a fixed natural pick probability and check where it settles.
# Dividing the boost back out is what makes this land on the target; comparing the target against
# the boosted rate directly would settle at sqrt(target * natural) instead (0.0095, not 0.06).
for natural, target, cap, want_capped in ((0.0015, 0.06, 100.0, False),
                                          (0.0050, 0.06, 100.0, False),
                                          (0.0400, 0.06, 100.0, False),
                                          (0.0001, 0.06, 50.0, True)):
    loop = make_explorer(window_slates=1000, min_slates=50, target_rate=target, cap=cap)
    loop_board = slate([11, 22])
    loop_rng = np.random.default_rng(7)
    realised, factors = [], []
    for step in range(60000):
        rows = loop.boosts([loop_board], [Mode.RUN])
        boost = None if rows is None else rows[0]
        f = 1.0 if boost is None else math.exp(float(boost[0]))
        o = odds(natural) * f
        p = o / (1.0 + o)
        taken = 0 if loop_rng.random() < p else 2        # row 0 is card 11, row 2 is the skip
        loop.observe(loop_board, Mode.RUN, taken, boost)
        if step > 30000:
            realised.append(p)
            factors.append(f)
    mean = sum(realised) / len(realised)
    top = max(factors)
    if want_capped:
        check(f"a card the policy refuses ({natural:.2%}) is held at the cap",
              abs(top - cap) < 1e-4 * cap and mean < 0.5 * target,   # float32 boost round-trip
              f"factor {top!r} vs cap {cap!r}, realised {mean:.4f}")
    else:
        check(f"the loop settles at the target from {natural:.2%} (factor ~{sum(factors)/len(factors):.0f})",
              abs(mean - target) < 0.1 * target, f"realised {mean:.4f} vs target {target}")
        check(f"and never needs more than the cap from {natural:.2%}", top <= cap, f"{top:.1f}")

for line in ok:
    print("  ok  ", line)
for line in bad:
    print("  BAD ", line)
print("FAILURES:", len(bad))
sys.exit(1 if bad else 0)
