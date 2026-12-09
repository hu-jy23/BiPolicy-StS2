"""Per-card statistics of the training policy's own full-run games.

Same definitions as the dashboard's BPMON1 card study (tools/bipolicy/dashboard/card_stats.py):
a reward slate counts each base card once (plain and upgraded versions together); "held" means the
card was in the deck at any out-of-combat observation; stuck and step-capped games are excluded.
Training games sample from the policy, so a card that greedy evaluation never takes can still be
picked here at a low rate.

Additional per-card counts: games where the card was picked from a reward at least once ("picked"),
games where it was offered but never picked ("passed"), each with wins and final-floor sums, and
permanent upgrades (deck diff: a plain copy replaced by an upgraded copy, from any source).

Recording never raises: errors are counted and reported in the flushed line. Each actor appends one
JSON line to cards-<rank>.jsonl every `every` seconds; no learner, GPU or queue involvement.

Added 2026-12-06, to measure the suspected "P never takes it, so C never practises it, so taking it
loses" loop directly. Every new quantity is a sum or a count, so actor lines stay one flat row per
card and the aggregator only ever adds. Lines written by an older actor simply stop after
"picked_act3"; the field order travels with the line in the "fields" key, so a reader must look the
names up instead of indexing blindly, and treat an absent name as "no data" rather than zero.

  prob_sum   float. Sum, over `prob_n` reward slates, of the probability the policy put on picking
             this card at that slate. "The probability of picking this card" is the sum of the
             softmax probabilities of every PICK_CARD_REWARD candidate row that points at this card
             id, so the plain and the upgraded copy of one card count once, exactly like `offered`.
             Mean offer-time probability = prob_sum / prob_n. This is the leading indicator: it
             moves smoothly while the pick rate is still pinned at 0.
  prob_n     int. Reward slates offering this card for which a distribution was available. It equals
             `offered` when probabilities are on for the whole window, and 0 when they are off
             (CardTally.want_probs / BPRL_CARD_TALLY_PROBS=0), so never divide prob_sum by `offered`.
  adv_pick_sum, adv_pick_sq, adv_pick_n
             float, float, int. Monte-Carlo advantage of the slates where this card was taken.
             The run reward is undiscounted (gamma = 1), so the return from step k of a finished game
             is simply sum(rewards[k:]); the advantage is A = sum(rewards[k:]) - V, with V the P value
             head's estimate for that very row. Units are run-reward units, the same scale as
             cfg.victory_reward and cfg.floor_reward. Mean = adv_pick_sum / adv_pick_n;
             sample variance = (adv_pick_sq - adv_pick_n * mean**2) / (adv_pick_n - 1);
             standard error = sqrt(variance / adv_pick_n). A positive mean means that taking the card
             beat what the critic expected of that position; near 0 is what a well-fit critic produces.
  adv_pass_sum, adv_pass_sq, adv_pass_n
             The same three numbers over the slates where the card was offered and something else was
             taken. Careful: this is the advantage of the action that was taken instead, so it is a
             baseline for the same positions, not a counterfactual estimate of taking the card.
             picked minus passed is the honest comparison, and it is still descriptive, not causal.
  hand_steps int. C decision steps of a full-run game at which at least one copy of this card was in
             the player's hand. Counted once per step, however many copies are held.
  hand_plays int. Of those steps, the ones whose chosen action played this card.
             Play rate when in hand = hand_plays / hand_steps; it is between 0 and 1 and answers
             "can C use this card at all", independently of how often P drafts it.
  held_end   int. Games that drafted this card from a reward AND still had it in the deck at the last
             out-of-combat observation. Restricted to drafted copies on purpose: a deck also fills up
             from the starting deck, shops, events and curses, and counting those would make the rate
             exceed 1. held_end / picked_games is the share of runs that took the card and kept it
             (transform and removal cut it; a lost run keeps whatever it held when it died).

The same new fields exist in the card-lab counters (lab_cards), under the identical names.
"""
from collections import defaultdict
import json
import os
import time

import numpy as np

from sts2env.protocol import ActionKind, TokenKind, Zone

FIELDS = ("offered", "picked", "held", "held_wins", "held_floor",
          "picked_games", "picked_wins", "picked_floor", "passed_games", "passed_wins", "passed_floor",
          "upgraded", "offered_act1", "offered_act2", "offered_act3", "picked_act1", "picked_act2", "picked_act3",
          # Added 2026-12-06; old actor lines end at "picked_act3". Each pair/triple below carries its own
          # denominator, so a reader never divides by `offered` or `games`:
          #   mean offer probability   = prob_sum / prob_n            (0..1)
          #   mean MC advantage picked = adv_pick_sum / adv_pick_n    (run-reward units)
          #   its standard error       = sqrt(((adv_pick_sq - n*mean**2) / (n-1)) / n)
          #   mean MC advantage passed = adv_pass_sum / adv_pass_n    (the alternative taken instead)
          #   play rate when in hand   = hand_plays / hand_steps      (0..1)
          #   kept-to-the-end rate     = held_end / picked_games      (0..1)
          "prob_sum", "prob_n",
          "adv_pick_sum", "adv_pick_sq", "adv_pick_n",
          "adv_pass_sum", "adv_pass_sq", "adv_pass_n",
          "hand_steps", "hand_plays", "held_end")
IX = {name: k for k, name in enumerate(FIELDS)}
P_SUM, P_N = IX["prob_sum"], IX["prob_n"]
AP_SUM, AP_SQ, AP_N = IX["adv_pick_sum"], IX["adv_pick_sq"], IX["adv_pick_n"]
AQ_SUM, AQ_SQ, AQ_N = IX["adv_pass_sum"], IX["adv_pass_sq"], IX["adv_pass_n"]
HAND, PLAYS, HELD_END = IX["hand_steps"], IX["hand_plays"], IX["held_end"]

PROBS_ENV = "BPRL_CARD_TALLY_PROBS"      # set to 0 to stop asking score_ready for P distributions


class GameCards:
    __slots__ = ("held", "offered", "picked", "upgraded", "slates", "hand", "plays", "last_deck")

    def __init__(self):
        self.held, self.offered, self.picked = set(), set(), set()
        self.upgraded = defaultdict(int)
        # (act index 0-2, candidate ids, picked id or None, step index or None, V or None, {id: probability} or None)
        self.slates = []
        self.hand = defaultdict(int)      # card id -> C steps of this game with a copy in hand
        self.plays = defaultdict(int)     # card id -> C steps of this game that played it
        self.last_deck = set()            # card ids of the most recent out-of-combat deck observation


class CardTally:
    def __init__(self, path, rank, every=900.0, want_probs=None):
        self.path, self.rank, self.every = path, rank, every
        self.errors, self.last_error = 0, None
        # Offer-time probabilities need score_ready(distributions=True) for P rows; the actor reads this
        # flag when it builds the call, so the extra logits copy is explicit and switchable.
        self.want_probs = (os.environ.get(PROBS_ENV, "1") != "0") if want_probs is None else bool(want_probs)
        self.next_flush = time.monotonic() + every
        self._reset()

    def _reset(self):
        self.cards = defaultdict(lambda: [0] * len(FIELDS))
        self.games = self.wins = self.floor_sum = 0
        # Card-lab games are kept apart so the main numbers stay a clean read of natural behaviour.
        self.lab_cards = defaultdict(lambda: [0] * len(FIELDS))
        self.lab_games = self.lab_wins = self.lab_floor_sum = 0
        self.lab_by_card = defaultdict(lambda: [0, 0, 0])   # key -> games, wins, floor_sum
        self.v_lo = self.v_hi = None
        self.since = time.time()

    def _fail(self, exc):
        self.errors += 1
        self.last_error = f"{type(exc).__name__}: {exc}"[:300]

    @staticmethod
    def _game(t):
        g = getattr(t, "card_tally", None)
        if g is None:
            g = t.card_tally = GameCards()
        return g

    @staticmethod
    def _card(o, row):
        index = int(row[1])
        if 0 <= index < len(o.tok_ints) and o.tok_ints[index, 0] == TokenKind.CARD:
            return int(o.tok_ints[index, 1])
        return None

    def reward(self, t, o, action, logits=None, step=None, value=None):
        """A CARD_REWARD step of a run game: record the slate and the chosen card (None = not a card).

        logits: the P row's log-probabilities over its candidates (score_ready's `distributions`), or None.
        step:   this step's index in t.rewards, so the return can be summed at game end (t.rewards is
                mutated in place by later reward events, so it must not be read here).
        value:  the P value head's estimate for this row, the baseline of the Monte-Carlo advantage.
        """
        try:
            rows = o.cand_ints[:o.num_actions]
            ids = {}
            for index, r in enumerate(rows):
                if r[0] != ActionKind.PICK_CARD_REWARD:
                    continue
                card = self._card(o, r)
                if card is not None:
                    ids.setdefault(card, []).append(index)
            if not ids:
                return
            chosen = rows[action]
            picked = self._card(o, chosen) if chosen[0] == ActionKind.PICK_CARD_REWARD else None
            probs = None
            if logits is not None:
                # One exp over the candidate row (a handful of entries); plain and upgraded copies of the
                # same card add up, so the probability matches the "one base card per slate" convention.
                p = np.exp(np.asarray(logits, dtype=np.float64)[:o.num_actions])
                probs = {card: float(p[rows_of].sum()) for card, rows_of in ids.items()}
            g = self._game(t)
            g.slates.append((min(max(int(o.act), 0), 2), set(ids), picked,
                             None if step is None else int(step),
                             None if value is None else float(value), probs))
            g.offered.update(ids)
            if picked is not None:
                g.picked.add(picked)
        except Exception as exc:  # never disturb collection
            self._fail(exc)

    def hand_step(self, t, o, action):
        """A C decision step of a run game: cards in hand, and whether the chosen action played one.

        Cost: one boolean mask over the token block and one np.unique over the few hand rows, both on
        arrays that are already in memory, plus a dict bump per card in hand (at most ~10). No loop over
        the catalogue and no allocation that grows with it: order of a microsecond against the ~1.3 ms
        the engine spends on the decision itself.
        """
        try:
            toks = o.tok_ints
            in_hand = (toks[:, 0] == TokenKind.CARD) & (toks[:, 2] == Zone.HAND)
            if not in_hand.any():
                return
            g = self._game(t)
            for card in np.unique(toks[in_hand, 1]).tolist():
                g.hand[int(card)] += 1
            row = o.cand_ints[action]
            if row[0] == ActionKind.PLAY_CARD:
                played = self._card(o, row)
                if played is not None:
                    g.plays[played] += 1
        except Exception as exc:
            self._fail(exc)

    def deck(self, t, cards, previous):
        """An out-of-combat deck observation: cards and previous are Counter((id, upgraded) -> n)."""
        try:
            g = self._game(t)
            ids = {card for card, _ in cards}
            g.held.update(ids)
            g.last_deck = ids
            if previous is not None:
                lost, added = previous - cards, cards - previous
                for (card, up), n in lost.items():
                    if not up:
                        k = min(n, added.get((card, True), 0))
                        if k:
                            g.upgraded[card] += k
        except Exception as exc:
            self._fail(exc)

    def finish(self, t, final, version, lab=None):
        """A run game ended; stuck or step-capped games are dropped like in the BPMON1 card study.

        Must be called after the terminal reward has been added to t.rewards: the Monte-Carlo return of
        every recorded card-reward step is read here, from the finished reward list.

        lab: the card-lab plan for this game, or None. Lab games feed a separate set of counters.
        """
        try:
            g = getattr(t, "card_tally", None)
            t.card_tally = None
            if final.stuck:
                return
            won, floor = int(bool(final.victory)), int(final.floor)
            if lab is None:
                self.games += 1
                self.wins += won
                self.floor_sum += floor
            else:
                self.lab_games += 1
                self.lab_wins += won
                self.lab_floor_sum += floor
                row = self.lab_by_card[f"{lab.key}|{lab.mode}|{lab.act}"]
                row[0] += 1; row[1] += won; row[2] += floor
            self.v_lo = version if self.v_lo is None else min(self.v_lo, version)
            self.v_hi = version if self.v_hi is None else max(self.v_hi, version)
            if g is None:
                return
            cards = self.cards if lab is None else self.lab_cards
            # Undiscounted return from step k = tail[k]; one pass over the finished reward list.
            tail = None
            if any(s[3] is not None and s[4] is not None for s in g.slates):
                rewards = np.asarray(getattr(t, "rewards", ()) or (), dtype=np.float64)
                if len(rewards):
                    tail = np.cumsum(rewards[::-1])[::-1]
            for act, ids, picked, step, value, probs in g.slates:
                for card in ids:
                    row = cards[card]
                    row[0] += 1
                    row[12 + act] += 1
                    if probs is not None:
                        row[P_SUM] += probs.get(card, 0.0)
                        row[P_N] += 1
                if picked is not None:
                    row = cards[picked]
                    row[1] += 1
                    row[15 + act] += 1
                if tail is None or step is None or value is None or not 0 <= step < len(tail):
                    continue
                adv = float(tail[step]) - value
                for card in ids:
                    row = cards[card]
                    if card == picked:
                        row[AP_SUM] += adv; row[AP_SQ] += adv * adv; row[AP_N] += 1
                    else:
                        row[AQ_SUM] += adv; row[AQ_SQ] += adv * adv; row[AQ_N] += 1
            for card in g.held:
                row = cards[card]
                row[2] += 1; row[3] += won; row[4] += floor
            for card in g.picked:
                row = cards[card]
                row[5] += 1; row[6] += won; row[7] += floor
            for card in g.offered - g.picked:
                row = cards[card]
                row[8] += 1; row[9] += won; row[10] += floor
            for card, k in g.upgraded.items():
                cards[card][11] += k
            for card, k in g.hand.items():
                cards[card][HAND] += k
            for card, k in g.plays.items():
                cards[card][PLAYS] += k
            # Only cards this game actually drafted: a deck also fills up from the starting deck, shops,
            # events and curses, so counting every surviving card would push held_end above picked_games.
            for card in g.last_deck & g.picked:
                cards[card][HELD_END] += 1
        except Exception as exc:
            self._fail(exc)

    def maybe_flush(self, force=False):
        if not force and time.monotonic() < self.next_flush:
            return
        self.next_flush = time.monotonic() + self.every
        try:
            line = {"time": time.time(), "since": self.since, "rank": self.rank, "v_lo": self.v_lo, "v_hi": self.v_hi,
                    "games": self.games, "wins": self.wins, "floor_sum": self.floor_sum,
                    "errors": self.errors, "last_error": self.last_error, "fields": FIELDS,
                    "cards": {str(c): _row(v) for c, v in self.cards.items()},
                    "lab_games": self.lab_games, "lab_wins": self.lab_wins, "lab_floor_sum": self.lab_floor_sum,
                    "lab_by_card": dict(self.lab_by_card),
                    "lab_cards": {str(c): _row(v) for c, v in self.lab_cards.items()}}
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(line, separators=(",", ":")) + "\n")
            self._reset()
        except Exception as exc:
            self._fail(exc)


def _row(values):
    """Counts stay integers; the three float sums are rounded so the line stays compact."""
    return [v if isinstance(v, int) else round(v, 5) for v in values]
