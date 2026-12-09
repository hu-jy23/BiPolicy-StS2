"""Self-test for bprl/card_tally.py with synthetic observations. No servers, no engine, no GPU.

Run: python3 -B t_card_tally.py [path/to/game-v0.114.0/python]
It builds fake Obs-shaped namespaces (the same numpy layouts protocol.parse produces), drives one full
game through CardTally, and checks every counter the actor relies on, including the new 2026-12-06
fields, the error-swallowing path and a game without a single card reward.
"""
from collections import Counter
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

DEFAULT_PYTHON_DIR = (Path(__file__).resolve().parents[1]
                      / "Sts2-Bipolicy-Alphadefect_base/game-v0.114.0/python")
sys.path.insert(0, str(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PYTHON_DIR))

from bprl.card_tally import FIELDS, IX, CardTally          # noqa: E402
from sts2env.protocol import ActionKind, TokenKind, Zone   # noqa: E402

GLOBAL, CARD = int(TokenKind.GLOBAL), int(TokenKind.CARD)
PICK, PLAY, LEAVE, END = (int(ActionKind.PICK_CARD_REWARD), int(ActionKind.PLAY_CARD),
                          int(ActionKind.LEAVE), int(ActionKind.END_TURN))


def obs(tokens, candidates, act=1):
    """tokens: (kind, vocab id, zone); candidates: (action kind, token index)."""
    tok = np.zeros((len(tokens), 5), np.int32)
    for row, (kind, ident, zone) in enumerate(tokens):
        tok[row] = (kind, ident, zone, 0, 0)
    cand = np.zeros((max(len(candidates), 1), 5), np.int32)
    for row, (kind, token) in enumerate(candidates):
        cand[row] = (kind, token, 0, 0, 0)
    return SimpleNamespace(tok_ints=tok, cand_ints=cand, num_actions=len(candidates), act=act)


def game(rewards=()):
    return SimpleNamespace(card_tally=None, rewards=list(rewards))


def over(victory=True, floor=17, stuck=False):
    return SimpleNamespace(victory=victory, floor=floor, stuck=stuck)


def logits(probabilities):
    return np.log(np.asarray(probabilities, dtype=np.float64))


def row(tally, card, lab=False):
    return (tally.lab_cards if lab else tally.cards)[card]


def get(tally, card, name, lab=False):
    return row(tally, card, lab)[IX[name]]


def close(a, b, tol=1e-9):
    assert math.isclose(a, b, rel_tol=1e-9, abs_tol=tol), f"{a} != {b}"


def tally_for(directory, name="cards-0.jsonl", **kwargs):
    return CardTally(Path(directory) / name, 0, every=10_000.0, **kwargs)


def test_full_game(directory):
    """One run game: a reward slate, two combat steps, two deck observations, a win."""
    tally = tally_for(directory)
    t = game()
    # 101 is offered as a plain and an upgraded copy (one base card), 102 as a plain copy.
    # Token 4 is card 103 but no candidate points at it, so it is not "offered".
    slate = obs([(GLOBAL, 0, 0), (CARD, 101, Zone.OFFER), (CARD, 101, Zone.OFFER),
                 (CARD, 102, Zone.OFFER), (CARD, 103, Zone.OFFER)],
                [(PICK, 1), (PICK, 2), (PICK, 3), (LEAVE, 0)], act=1)
    t.rewards = [0.0, 0.0, 0.0, 0.0]            # the offer is step 3 of the game so far
    tally.reward(t, slate, 1, logits([.1, .2, .05, .65]), step=3, value=0.5)

    play = obs([(GLOBAL, 0, 0), (CARD, 101, Zone.HAND), (CARD, 102, Zone.HAND)],
               [(PLAY, 1), (PLAY, 2), (END, 0)])
    tally.hand_step(t, play, 0)                  # plays card 101
    held = obs([(GLOBAL, 0, 0), (CARD, 101, Zone.HAND), (CARD, 101, Zone.HAND),
                (CARD, 103, Zone.HAND), (CARD, 104, Zone.DRAW)],
               [(PLAY, 1), (END, 0)])
    tally.hand_step(t, held, 1)                  # ends the turn: no play recorded

    first = Counter({(101, False): 1, (102, False): 1})
    tally.deck(t, first, None)
    second = Counter({(101, True): 1, (104, False): 1})
    tally.deck(t, second, first)                 # 101 upgraded; 102 removed; 104 added

    t.rewards = [0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 4.0]      # mutated in place during the game
    tally.finish(t, over(), version=1234)

    assert tally.errors == 0, tally.last_error
    assert (tally.games, tally.wins, tally.floor_sum) == (1, 1, 17)
    # offers: both copies of 101 count once, 102 once, 103 never
    assert get(tally, 101, "offered") == 1 and get(tally, 102, "offered") == 1
    assert 103 not in tally.cards or get(tally, 103, "offered") == 0
    assert get(tally, 101, "picked") == 1 and get(tally, 102, "picked") == 0
    assert get(tally, 101, "offered_act2") == 1 and get(tally, 101, "picked_act2") == 1
    assert get(tally, 101, "offered_act1") == 0 and get(tally, 101, "offered_act3") == 0
    # offer-time probability: 0.1 + 0.2 for the two copies of 101, 0.05 for 102
    close(get(tally, 101, "prob_sum"), 0.30)
    close(get(tally, 102, "prob_sum"), 0.05)
    assert get(tally, 101, "prob_n") == 1 and get(tally, 102, "prob_n") == 1
    # MC advantage: return from step 3 is 1+2+0+4 = 7, minus V = 0.5
    close(get(tally, 101, "adv_pick_sum"), 6.5)
    close(get(tally, 101, "adv_pick_sq"), 6.5 ** 2)
    assert get(tally, 101, "adv_pick_n") == 1
    assert get(tally, 101, "adv_pass_n") == 0
    close(get(tally, 102, "adv_pass_sum"), 6.5)
    assert get(tally, 102, "adv_pass_n") == 1 and get(tally, 102, "adv_pick_n") == 0
    # hand / play: 101 in hand at both steps and played once; 102 and 103 once each, never played
    assert get(tally, 101, "hand_steps") == 2 and get(tally, 101, "hand_plays") == 1
    assert get(tally, 102, "hand_steps") == 1 and get(tally, 102, "hand_plays") == 0
    assert get(tally, 103, "hand_steps") == 1 and get(tally, 103, "hand_plays") == 0
    assert get(tally, 104, "hand_steps") == 0          # it was in the draw pile, not the hand
    # deck: held is any observation; held_end only the last one, and only cards this game drafted
    for card in (101, 102, 104):
        assert get(tally, card, "held") == 1 and get(tally, card, "held_wins") == 1
        assert get(tally, card, "held_floor") == 17
    assert get(tally, 101, "held_end") == 1           # picked from a reward and still in the deck
    assert get(tally, 104, "held_end") == 0           # in the final deck but never drafted (start/shop/event)
    assert get(tally, 102, "held_end") == 0           # drafted by nobody and gone from the final deck
    assert get(tally, 101, "upgraded") == 1
    assert get(tally, 101, "picked_games") == 1 and get(tally, 101, "passed_games") == 0
    assert get(tally, 102, "passed_games") == 1 and get(tally, 102, "picked_games") == 0
    assert t.card_tally is None, "the per-game scratch space must be released"
    print("ok full game")


def test_skip_and_no_probabilities(directory):
    """A slate the policy skipped, with distributions switched off, in act 3."""
    tally = tally_for(directory, "cards-1.jsonl", want_probs=False)
    assert tally.want_probs is False
    t = game()
    slate = obs([(GLOBAL, 0, 0), (CARD, 201, Zone.OFFER), (CARD, 202, Zone.OFFER)],
                [(PICK, 1), (PICK, 2), (LEAVE, 0)], act=2)
    t.rewards = [0.0, 0.0]
    tally.reward(t, slate, 2, None, step=1, value=-3.0)   # LEAVE: nothing picked
    t.rewards = [0.0, 0.0, 5.0]
    tally.finish(t, over(victory=False, floor=9), version=7)
    assert tally.errors == 0, tally.last_error
    for card in (201, 202):
        assert get(tally, card, "offered") == 1 and get(tally, card, "picked") == 0
        assert get(tally, card, "offered_act3") == 1
        assert get(tally, card, "prob_n") == 0 and get(tally, card, "prob_sum") == 0
        assert get(tally, card, "adv_pick_n") == 0
        assert get(tally, card, "adv_pass_n") == 1          # the skip is the action taken instead
        close(get(tally, card, "adv_pass_sum"), 5.0 + 3.0)
        assert get(tally, card, "passed_games") == 1 and get(tally, card, "passed_wins") == 0
    print("ok skipped slate")


def test_no_card_rewards(directory):
    """A game that never saw a card reward still counts, and nothing divides by zero."""
    tally = tally_for(directory, "cards-2.jsonl")
    t = game()
    step = obs([(GLOBAL, 0, 0), (CARD, 301, Zone.HAND)], [(PLAY, 1), (END, 0)])
    tally.hand_step(t, step, 0)
    tally.deck(t, Counter({(301, False): 1}), None)
    t.rewards = [0.0, 1.0]
    tally.finish(t, over(victory=False, floor=4), version=3)
    assert tally.errors == 0, tally.last_error
    assert tally.games == 1 and tally.wins == 0 and tally.floor_sum == 4
    assert get(tally, 301, "offered") == 0 and get(tally, 301, "picked") == 0
    assert get(tally, 301, "hand_steps") == 1 and get(tally, 301, "hand_plays") == 1
    # held counts any deck observation; held_end stays 0 because no reward drafted this card.
    assert get(tally, 301, "held") == 1 and get(tally, 301, "held_end") == 0
    assert get(tally, 301, "adv_pick_n") == 0 and get(tally, 301, "prob_n") == 0

    # And a game that is thrown away: stuck games leave no trace at all.
    stuck = game([0.0, 1.0])
    tally.hand_step(stuck, step, 0)
    tally.finish(stuck, over(stuck=True), version=3)
    assert tally.games == 1 and get(tally, 301, "hand_steps") == 1
    print("ok game without card rewards")


def test_errors_never_raise(directory):
    """Every entry point swallows its own exceptions and reports them in the flushed line."""
    tally = tally_for(directory, "cards-3.jsonl")
    t = game([0.0])
    tally.reward(t, None, 0, None, step=0, value=0.0)            # AttributeError inside
    tally.hand_step(t, SimpleNamespace(tok_ints=None), 0)        # TypeError inside
    tally.deck(t, None, None)                                    # TypeError inside
    tally.finish(SimpleNamespace(card_tally=object(), rewards=[]), None, 1)   # AttributeError inside
    assert tally.errors == 4, tally.errors
    assert tally.last_error and ":" in tally.last_error
    assert tally.games == 0
    print("ok errors swallowed:", tally.last_error)


def test_lab_split_and_flush(directory):
    """Lab games feed lab_cards only, and the flushed line keeps the documented shape."""
    path = Path(directory) / "cards-4.jsonl"
    tally = CardTally(path, 4, every=10_000.0)
    plan = SimpleNamespace(key="HEAVY_BLADE", mode="forced", act=0)
    t = game()
    slate = obs([(GLOBAL, 0, 0), (CARD, 401, Zone.OFFER)], [(PICK, 1), (LEAVE, 0)], act=0)
    t.rewards = [0.0]
    tally.reward(t, slate, 0, logits([.03, .97]), step=0, value=1.0)
    t.rewards = [2.0]
    tally.finish(t, over(victory=False, floor=11), version=99, lab=plan)
    assert not tally.cards and tally.games == 0
    assert tally.lab_games == 1 and get(tally, 401, "offered", lab=True) == 1
    close(get(tally, 401, "prob_sum", lab=True), 0.03)
    close(get(tally, 401, "adv_pick_sum", lab=True), 1.0)
    assert tally.lab_by_card["HEAVY_BLADE|forced|0"] == [1, 0, 11]

    tally.maybe_flush(force=True)
    line = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    assert tuple(line["fields"]) == tuple(FIELDS)
    assert line["games"] == 0 and line["lab_games"] == 1 and line["errors"] == 0
    assert len(line["lab_cards"]["401"]) == len(FIELDS)
    assert line["cards"] == {}
    # floats are rounded, counts stay integers
    values = line["lab_cards"]["401"]
    assert isinstance(values[IX["offered"]], int) and values[IX["prob_sum"]] == 0.03
    assert tally.games == 0 and not tally.lab_cards, "flush resets the window"
    print("ok lab split and flush")


def test_old_reader_compatibility():
    """The first 18 names and their order are frozen: the deployed aggregator indexes by name."""
    legacy = ("offered", "picked", "held", "held_wins", "held_floor",
              "picked_games", "picked_wins", "picked_floor", "passed_games", "passed_wins", "passed_floor",
              "upgraded", "offered_act1", "offered_act2", "offered_act3", "picked_act1", "picked_act2", "picked_act3")
    assert FIELDS[:len(legacy)] == legacy
    assert len(set(FIELDS)) == len(FIELDS)
    print("ok legacy field order")


def main():
    with tempfile.TemporaryDirectory() as directory:
        test_full_game(directory)
        test_skip_and_no_probabilities(directory)
        test_no_card_rewards(directory)
        test_errors_never_raise(directory)
        test_lab_split_and_flush(directory)
        test_old_reader_compatibility()
    print("all card_tally tests passed")


if __name__ == "__main__":
    main()
