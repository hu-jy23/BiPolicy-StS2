"""Exploration floor: stop a tracked card's draft rate from collapsing to zero.

The card lab (python/bprl/card_lab.py) breaks the "P never takes it, so C never practises it, so
taking it loses" loop by force. This module is the gentler half of the same idea: instead of taking
the decision away from P on a share of games, it keeps a *floor* under how often P's own sampling
tries the card, and lets the floor fade out by itself as soon as the card is being tried often
enough. Nothing is forced, so every boosted step stays a real on-policy-shaped sample with a known
behaviour probability, and the learner can correct for it exactly.

At a card-reward slate, for every tracked card among the candidates the pick logit of each of its
rows is raised by log(factor). A boost of log(f) in logit space multiplies that row's *odds* by f,
so the factor is chosen in odds space:

    factor = clip(odds(target_rate) / natural_odds, 1.0, cap)

where natural_odds is what P's own sampling would do unaided. A card already at the target rate gets
factor 1 and no boost at all; one at a tenth of the target gets its odds multiplied by about ten.

natural_odds is NOT the measured pick rate: the measured rate is already lifted by whatever boost
was in force while it was being measured. Dividing a boosted rate into the target gives a loop whose
stable point is the geometric mean sqrt(target * natural), which undershoots the target badly for
the coldest cards (0.15% with a 6% target settles at 0.95%, not 6%). So the measurement is divided
back out: each card keeps a second average, of the log factor actually applied over the same slates
with the same decay, and

    natural_odds = odds(measured_rate) / geometric_mean(applied factor)

Because both averages run over the same slates with the same decay, the lagged factor cancels
between them and the estimate is boost-invariant: the loop settles with the *realised* rate at
target_rate, with no oscillation (tools/bipolicy/tests/check_card_explore.py simulates this).

`cap` is what keeps the floor honest about cards the network genuinely refuses: a row it hates at
1e-6 cannot be dragged to the target, it is lifted by at most `cap` and stays rare, by design.

What the boost is and is not:
  * It changes the behaviour policy mu only. The step's `logp` stays log pi(a|s) of the unboosted
    network at temperature 1, so the target policy being optimised is untouched and the importance
    weight pi/mu removes the sampling bias (RunConfig.decoupled_ppo must be on; config.py enforces
    that). Evaluation never builds a CardExplore.
  * Only PICK_CARD_REWARD rows that point at a tracked card are raised. The skip row and the other
    candidates keep their logits; they lose probability only through the renormalisation, which is
    what makes the boosted pick carry a real opportunity cost.
  * A card offered twice in one slate (plain and upgraded copy) gets log(factor) on both rows, so
    its odds rise by the same multiple whichever copy is picked.

The rolling rate (see _Rate): a debiased exponential moving average over the slates that offered the
card, decayed once per slate. Two deliberate biases, both documented at _Rate and worth repeating:
  1. The average is weighted toward recent slates, so it lags a change in P's behaviour by about
     half the window. That is the point: a lifetime count would be swamped by millions of past
     slates and the floor would never let go.
  2. It measures the *boosted* pick rate, which is why `factor` divides the applied boost back out
     before comparing against the target (see above). `_Rate.rate` is therefore the realised rate,
     which the floor drives to target_rate, and `_Rate.natural_odds` is the estimate of what P would
     do unaided. The card tally's prob_sum is an independent read of the same unboosted quantity.

Failure handling follows the card lab exactly: every entry point catches Exception, counts it and
never raises into the collection loop; after MAX_FAILURES errors the floor turns itself off and says
so through the actor's log channel (tag "explore"). The only place that is allowed to raise is
start-up validation of the card list, which happens before any game is running.
"""
import json
import math
from pathlib import Path

import numpy as np

from sts2env.protocol import ActionKind, DecisionKind, TokenKind

from .card_lab import CARDS_FILE, catalog_card_ids
from .routing import Mode

# The modes ("off", "on") are validated by CardExploreConfig, which is frozen and already committed.
MAX_FAILURES = 20        # errors swallowed before the floor turns itself off


class _Rate:
    """Debiased EMA of "was this card picked" over the slates that offered it.

    weight and picks are decayed by `decay` once per observed slate and then incremented, so
    rate = picks / weight is the geometrically weighted mean of the pick indicator. Dividing by the
    decayed weight rather than by a constant is what removes the start-up bias: after the first
    slate the estimate is that slate's outcome, not outcome/window, so a card is never held at a
    fake rate of 0 by its own initialisation. `slates` is the plain lifetime count and is only used
    for the min_slates gate.

    With decay = 1 - 2/W the weights sum to W/2 and the effective sample size is about W, and the
    mean age of an observation is W/2 slates: the same two numbers as a flat window of W slates.
    The cost is O(1) memory and two multiply-adds per card per slate instead of a W-long deque.

    `applied` is the same average taken over log(factor) instead, so dividing the two removes the
    boost that was in force while the rate was measured. Same decay, same slates, so the lag cancels.
    """
    __slots__ = ("weight", "picks", "boost_log", "slates", "boosted_slates", "boosted_picks")

    def __init__(self):
        self.weight = 0.0
        self.picks = 0.0
        self.boost_log = 0.0
        self.slates = 0
        self.boosted_slates = 0
        self.boosted_picks = 0

    def update(self, decay, picked, boosted, log_factor=0.0):
        self.weight = self.weight * decay + 1.0
        self.picks = self.picks * decay + (1.0 if picked else 0.0)
        self.boost_log = self.boost_log * decay + float(log_factor)
        self.slates += 1
        self.boosted_slates += int(boosted)
        self.boosted_picks += int(boosted and picked)

    @property
    def rate(self):
        """The realised pick rate, boost included: what actually happened."""
        return self.picks / self.weight if self.weight > 0 else 0.0

    @property
    def applied(self):
        """Geometric mean of the factor in force over the window; odds scale multiplicatively."""
        return math.exp(self.boost_log / self.weight) if self.weight > 0 else 1.0

    @property
    def natural_odds(self):
        """Odds of a pick with the measured boost divided back out; 0 when nothing was ever picked."""
        r = self.rate
        if r <= 0.0:
            return 0.0
        r = min(r, 1.0 - 1e-9)
        return (r / (1.0 - r)) / self.applied


class CardExplore:
    def __init__(self, settings, catalog, log=print, cards_file=CARDS_FILE):
        self.cfg = settings
        self.log = log
        self.mode = settings.mode
        self.errors = 0
        self.last_error = None
        self.disabled_reason = None
        self.cards = {}                  # catalog card id -> card key
        self.stats = {}                  # catalog card id -> _Rate
        self.counts = {"slates": 0, "boosted_slates": 0, "boosted_rows": 0, "forced_skipped": 0}
        # One decay for every card; see _Rate for why it is 2/W and not 1/W.
        self.decay = max(0.0, 1.0 - 2.0 / settings.window_slates)
        if self.mode == "off":
            return
        self.cards = self._load(catalog, Path(settings.cards_file or cards_file))
        if not self.cards:
            self._disable("card list is empty")

    # ---------------------------------------------------------------- set-up

    def _load(self, catalog, path):
        """{card id -> key} from the card lab's hand-edited list. Raises: start-up is the loud place."""
        raw = json.loads(path.read_text(encoding="utf-8"))["cards"]
        ids = catalog_card_ids(catalog)
        out = {}
        for key, item in raw.items():
            if not item.get("enabled", True):
                continue
            if key not in ids:
                raise ValueError(f"Card explore: {key} is not a card in the catalog")
            out[int(ids[key]["id"])] = key
        return out

    def _disable(self, reason):
        if self.mode != "off":
            self.mode = "off"
            self.disabled_reason = reason
            self.log(f"Card explore disabled: {reason}", flush=True)

    def _fail(self, exc):
        self.errors += 1
        self.last_error = f"{type(exc).__name__}: {exc}"[:300]
        if self.errors >= MAX_FAILURES:
            self._disable(f"{self.errors} errors, last {self.last_error}")

    # ------------------------------------------------------------ the floor

    def factor(self, card_id):
        """The odds multiplier for one card, 1 while under min_slates.

        clip(odds(target) / natural_odds, 1, cap), where natural_odds has the boost already in force
        divided back out, so the realised rate settles at target_rate rather than at its geometric
        mean with the unaided rate. A card never picked in the window gets the cap.
        """
        row = self.stats.get(card_id)
        if row is None or row.slates < self.cfg.min_slates:
            return 1.0
        natural = row.natural_odds
        if natural <= 0.0:
            return float(self.cfg.cap)
        target = min(max(float(self.cfg.target_rate), 0.0), 1.0 - 1e-9)
        return float(min(max((target / (1.0 - target)) / natural, 1.0), self.cfg.cap))

    def boosts(self, obs, modes):
        """Additive logit boosts for a batch about to be scored: a list aligned with `obs` whose
        entries are None or a float32 row of length num_actions, or None when nothing is boosted.

        Returning None for an untouched batch matters: the actor then hands score_ready nothing at
        all and the sampling path is bit-for-bit the one that existed before this module.
        """
        if self.mode == "off":
            return None
        out = None
        try:
            for k, (o, mode) in enumerate(zip(obs, modes, strict=True)):
                rows = self._slate(o, mode)
                if not rows:
                    continue
                add = None
                for card, indices in rows.items():
                    f = self.factor(card)
                    if f <= 1.0:
                        continue
                    if add is None:
                        add = np.zeros(int(o.num_actions), dtype=np.float32)
                    add[indices] = math.log(f)
                    self.counts["boosted_rows"] += len(indices)
                if add is not None:
                    if out is None:
                        out = [None] * len(obs)
                    out[k] = add
                    self.counts["boosted_slates"] += 1
        except Exception as exc:    # never disturb collection
            self._fail(exc)
            return None
        return out

    def observe(self, o, mode, action, boost=None, forced=False):
        """Record the outcome of one reward slate, after any forcing has settled.

        forced: the step's action was overwritten by the card lab or by AD forced exploration. The
        pick was not drawn from the distribution this module shaped, so counting it would both
        pollute the rate estimate and let the floor claim a pick it did not make; the slate is
        dropped instead.
        """
        if self.mode == "off":
            return
        try:
            rows = self._slate(o, mode)
            if not rows:
                return
            if forced:
                self.counts["forced_skipped"] += 1
                return
            chosen = o.cand_ints[action]
            taken = _card_id(o, chosen) if chosen[0] == ActionKind.PICK_CARD_REWARD else None
            self.counts["slates"] += 1
            for card, indices in rows.items():
                row = self.stats.get(card)
                if row is None:
                    row = self.stats[card] = _Rate()
                # The boost rows carry log(factor) on every row of this card, so any one of them is
                # the log factor that was in force for it on this slate; 0 when it was not boosted.
                applied = 0.0 if boost is None else max(float(boost[i]) for i in indices)
                boosted = applied > 0.0
                row.update(self.decay, card == taken, boosted, applied)
        except Exception as exc:
            self._fail(exc)

    def _slate(self, o, mode):
        """{card id -> candidate rows} for the tracked cards of a P card-reward slate, else None.

        mode RUN + CARD_REWARD + out of combat is exactly the routing rule for Role.P, so the caller
        does not have to route twice.
        """
        if Mode(mode) is not Mode.RUN or o.in_combat or o.decision != DecisionKind.CARD_REWARD:
            return None
        rows = o.cand_ints[:o.num_actions]
        found = {}
        for index, row in enumerate(rows):
            if row[0] != ActionKind.PICK_CARD_REWARD:
                continue
            card = _card_id(o, row)
            if card is not None and card in self.cards:
                found.setdefault(card, []).append(index)
        return found

    def status(self):
        cards = {}
        for card, key in sorted(self.cards.items(), key=lambda item: item[1]):
            row = self.stats.get(card)
            cards[key] = {"slates": 0 if row is None else row.slates,
                          "rate": None if row is None else round(row.rate, 5),
                          "natural_rate": None if row is None else round(
                              row.natural_odds / (1.0 + row.natural_odds), 5),
                          "applied": None if row is None else round(row.applied, 3),
                          "factor": round(self.factor(card), 2),
                          "boosted": 0 if row is None else row.boosted_slates,
                          "boosted_picks": 0 if row is None else row.boosted_picks}
        return {"mode": self.mode, "target_rate": self.cfg.target_rate, "cap": self.cfg.cap,
                "window_slates": self.cfg.window_slates, "min_slates": self.cfg.min_slates,
                "decay": round(self.decay, 6), "tracked": len(self.cards),
                "errors": self.errors, "last_error": self.last_error,
                "disabled_reason": self.disabled_reason, **self.counts, "cards": cards}


def _card_id(o, row):
    """The catalog card id a candidate row points at, or None (same rule as card_tally._card)."""
    index = int(row[1])
    if 0 <= index < len(o.tok_ints) and o.tok_ints[index, 0] == TokenKind.CARD:
        return int(o.tok_ints[index, 1])
    return None


def was_boosted(boost, action):
    """Did the chosen candidate row carry an exploration boost? For the card statistics."""
    return bool(boost is not None and 0 <= action < len(boost) and boost[action] > 0.0)


def behaviour_probs(logp, temperature=1.0, boost=None):
    """The distribution the action was actually drawn from: softmax(log pi / T + boost).

    `logp` is one row of score_ready's `distributions`, i.e. the network's own log-probabilities over
    the valid candidates. Dividing normalised log-probabilities by T and renormalising is the same
    distribution as softmax(logits / T), because the two differ by the constant logZ / T.

    The collection loop does not call this (it reads mu straight off the distribution it sampled
    from); it exists so mu can be re-derived from a stored row offline, and so the composition test
    can check score_ready against an independent numpy path.
    """
    z = np.asarray(logp, dtype=np.float64)
    if temperature != 1.0:
        z = z / float(temperature)
    if boost is not None:
        z = z + np.asarray(boost, dtype=np.float64)
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()
