"""Deck packs and the per-role gradient-norm cap.

  1. pack_share 0 leaves the lab bit-for-bit what it was: same RNG draws, same single-card plans.
  2. A pack hands over exactly pack_size distinct cards, drawn uniformly, never a held-out one.
  3. Act 1 injections carry every card in extra_cards; acts 2-3 add every card to the snapshot deck.
  4. Verification needs all of them: a partial arrival counts as a failure, like a missing single.
  5. A bad pack fails loudly at start-up, before any game is running.
  6. The gradient-norm cap resolves per role and per version, and 0 keeps AD's own value.
"""
import collections
import json
from pathlib import Path
import sys
import tempfile
import types

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))

from sts2env.protocol import TokenKind, Zone

from bprl.card_lab import CardLab, with_card
from bprl.config import CardLabConfig, RunConfig
from bprl.routing import Role

ok, bad = [], []


def check(name, condition, detail=""):
    (ok if condition else bad).append(f"{name}{': ' + detail if detail else ''}")


CARDS = {"ENGINE_A": 11, "ENGINE_B": 22, "ENGINE_C": 33, "PAYOFF": 44, "HELD": 55, "SINGLE": 66}
CATALOG = types.SimpleNamespace(
    of=lambda kind: [{"key": f"CARD.{k}", "id": v, "rarity": "Common", "type": "Skill"}
                     for k, v in CARDS.items()] if kind == "CARD" else [])
TMP = Path(tempfile.mkdtemp(prefix="deck-pack-"))


def write(name, cards, packs=None):
    path = TMP / name
    body = {"cards": cards}
    if packs is not None:
        body["packs"] = packs
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


SINGLE = {"SINGLE": {"enabled": True, "rarity": "Common", "type": "Skill",
                     "act_weights": [1.0, 0.0, 0.0]}}
PACKS = {"exhaust": {"enabled": True,
                     "cards": ["ENGINE_A", "ENGINE_B", "ENGINE_C", "PAYOFF"],
                     "holdout": ["HELD"]}}
ACTS = {"exhaust": {"enabled": True, "acts": [1, 2],
                    "cards": ["ENGINE_A", "ENGINE_B", "ENGINE_C", "PAYOFF"],
                    "holdout": ["HELD"]}}
LIST = write("cards.json", SINGLE, PACKS)


def lab(seed=0, **overrides):
    settings = CardLabConfig(**{"mode": "inject", "schedule": "rarity_gate", "latest_act": 2,
                                "fraction": 1.0, **overrides})
    return CardLab(settings, CATALOG, np.random.default_rng(seed),
                   log=lambda *a, **k: None, cards_file=LIST)


# ---------------------------------------------------------------- 1. off is unchanged
plain = lab(seed=7, pack_share=0.0)
plans = [plain.plan(100) for _ in range(50)]
check("pack_share 0 plans only single cards",
      all(p is not None and p.pack is None and len(p.entries) == 1 for p in plans))
check("pack_share 0 draws the same cards as before",
      all(p.key == "SINGLE" for p in plans))

# ---------------------------------------------------------------- 2. the draw
pack = lab(seed=3, pack_share=1.0, pack_size=3)
drawn = collections.Counter()
sizes = set()
for _ in range(600):
    p = pack.plan(100)
    check_once = [k for k, _i, _u in p.entries]
    sizes.add(len(check_once))
    drawn.update(check_once)
    if len(set(check_once)) != len(check_once):
        bad.append(f"a pack repeated a card: {check_once}")
check("every pack has exactly pack_size cards", sizes == {3}, str(sizes))
check("the held-out card is never handed over", "HELD" not in drawn, str(dict(drawn)))
check("every drawable card does get drawn", set(drawn) == {"ENGINE_A", "ENGINE_B", "ENGINE_C", "PAYOFF"},
      str(set(drawn)))
counts = sorted(drawn.values())
check("the draw is uniform across the pack", counts[-1] - counts[0] < 0.12 * counts[-1],
      f"{dict(drawn)} spread {counts[-1]-counts[0]}")
check("packs are counted separately", pack.counts["pack_planned"] == 600 and pack.counts["planned"] == 600,
      str(pack.counts))

# a pack naming its own acts overrides the rarity gate, and only names acts it is allowed
acts_list = write("acts.json", SINGLE, ACTS)
spread = collections.Counter()
chooser = CardLab(CardLabConfig(mode="inject", schedule="rarity_gate", latest_act=2, fraction=1.0,
                                pack_share=1.0, pack_size=3),
                  CATALOG, np.random.default_rng(11), log=lambda *a, **k: None, cards_file=acts_list)
for _ in range(400):
    spread[chooser.plan(100).act] += 1
check("a pack's own acts are used", set(spread) == {1, 2}, str(dict(spread)))
check("and are drawn evenly", abs(spread[1] - spread[2]) < 60, str(dict(spread)))
# latest_act clips the pack's acts rather than refusing: an operator lowering latest_act must not
# have to edit every pack, and check_latest_act sweeps that setting with no packs in mind.
clipped = CardLab(CardLabConfig(mode="inject", latest_act=1, fraction=1.0, pack_share=1.0, pack_size=3),
                  CATALOG, np.random.default_rng(0), log=lambda *a, **k: None, cards_file=acts_list)
check("latest_act clips the pack's acts rather than refusing",
      clipped.mode == "inject" and clipped.packs["exhaust"]["acts"] == [1],
      f"mode={clipped.mode} acts={clipped.packs.get('exhaust', {}).get('acts')}")
check("and every plan then lands in act 1",
      {clipped.plan(100).act for _ in range(50)} == {1})
only3 = write("only3.json", SINGLE, {"p": {"enabled": True, "acts": [3],
                                           "cards": ["ENGINE_A", "ENGINE_B", "ENGINE_C", "PAYOFF"],
                                           "holdout": []}})
try:
    CardLab(CardLabConfig(mode="inject", latest_act=2, fraction=1.0, pack_share=1.0, pack_size=3),
            CATALOG, np.random.default_rng(0), log=lambda *a, **k: None, cards_file=only3)
    check("a pack that can never be injected is refused", False, "no exception")
except ValueError as exc:
    check("a pack that can never be injected is refused", "never be injected" in str(exc), str(exc))

# ---------------------------------------------------------------- 3. the injection carries all of them
one = lab(seed=5, pack_share=1.0, pack_size=3, schedule="run_start")
plan = one.plan(100)
req, spec = {}, {}
check("act 1 injection is accepted", one.decorate(plan, req, spec))
check("act 1 passes every card to the engine",
      [e["id"] for e in req.get("extra_cards", [])] == [f"CARD.{k}" for k, _i, _u in plan.entries],
      str(req.get("extra_cards")))
check("the pack is named in the spec",
      spec.get("lab_pack") == "exhaust" and len(spec.get("lab_cards", [])) == 3, str(spec))

two = lab(seed=5, pack_share=1.0, pack_size=3)
two.remember_act_start({"act_start": {"Act": 1, "Player": json.dumps({"deck": [{"id": "CARD.STRIKE"}]})}})
plan2 = two.plan(100)
plan2.act = 2
req2, spec2 = {}, {}
check("act 2 injection is accepted", two.decorate(plan2, req2, spec2))
deck = json.loads(req2["act_start"]["Player"])["deck"] if "act_start" in req2 else []
check("act 2 adds every pack card to the saved deck",
      len(deck) == 4 and {c["id"] for c in deck[1:]} == {f"CARD.{k}" for k, _i, _u in plan2.entries},
      str([c["id"] for c in deck]))

# ---------------------------------------------------------------- 4. verification needs all of them
def observation(ids):
    tok = np.zeros((max(1, len(ids)), 5), dtype=np.int64)
    for i, cid in enumerate(ids):
        tok[i, 0], tok[i, 1], tok[i, 2] = int(TokenKind.CARD), cid, int(Zone.DECK)
    return types.SimpleNamespace(tok_ints=tok)


full = lab(seed=5, pack_share=1.0, pack_size=3)
p_full = full.plan(100)
full.check_deck(p_full, observation([cid for _k, cid, _u in p_full.entries]))
check("a complete pack verifies", p_full.verified is True)

part = lab(seed=5, pack_share=1.0, pack_size=3)
p_part = part.plan(100)
part.check_deck(p_part, observation([cid for _k, cid, _u in p_part.entries][:-1]))
check("a partial pack is a failure", p_part.verified is False and part.counts["failed"] == 1,
      f"verified={p_part.verified} counts={part.counts}")

# ---------------------------------------------------------------- 5. bad lists fail at start-up
for packs, message in (
        ({"p": {"enabled": True, "cards": ["NOT_A_CARD"], "holdout": []}}, "not a card"),
        ({"p": {"enabled": True, "cards": ["ENGINE_A", "ENGINE_B"], "holdout": []}}, "pack_size"),
        ({"p": {"enabled": True, "cards": ["ENGINE_A"], "holdout": ["ALSO_NOT_A_CARD"]}}, "not a card")):
    path = write(f"bad-{message[:4]}.json", SINGLE, packs)
    try:
        CardLab(CardLabConfig(mode="inject", fraction=1.0, pack_share=1.0, pack_size=3),
                CATALOG, np.random.default_rng(0), log=lambda *a, **k: None, cards_file=path)
        check(f"a bad pack ({message}) is refused", False, "no exception")
    except ValueError as exc:
        check(f"a bad pack ({message}) is refused", message in str(exc), str(exc))

# pack_share set with no packs at all turns the lab off rather than silently doing singles
empty = CardLab(CardLabConfig(mode="inject", fraction=1.0, pack_share=0.5),
                CATALOG, np.random.default_rng(0), log=lambda *a, **k: None,
                cards_file=write("nopacks.json", SINGLE))
check("pack_share with no packs disables the lab", empty.mode == "off", str(empty.disabled_reason))

# ---------------------------------------------------------------- 6. the gradient-norm cap
base = RunConfig.from_dict({})
check("no override keeps AD's cap",
      base.grad_norm_at(Role.P, 1000, 1.0) == 1.0 and base.grad_norm_at(Role.C, 1000, 1.0) == 1.0)

tuned = RunConfig.from_dict({"planner_grad_norm_schedule": [[1000, 1.0], [2000, 2.0]]})
vals = [round(tuned.grad_norm_at(Role.P, v, 1.0), 4) for v in (500, 1000, 1500, 2000, 9999)]
check("the planner cap ramps and then holds", vals == [1.0, 1.0, 1.5, 2.0, 2.0], str(vals))
check("the combat cap is untouched by the planner schedule",
      all(tuned.grad_norm_at(Role.C, v, 1.0) == 1.0 for v in (500, 1500, 9999)))
flat = RunConfig.from_dict({"planner_grad_norm": 2.5})
check("a flat override applies at every version",
      all(flat.grad_norm_at(Role.P, v, 1.0) == 2.5 for v in (0, 5000)))
for payload, why in (({"planner_grad_norm": 0.01}, "too small"), ({"planner_grad_norm": 50.0}, "too big")):
    try:
        RunConfig.from_dict(payload)
        check(f"a cap {why} is refused", False, "no exception")
    except ValueError:
        check(f"a cap {why} is refused", True)

for line in ok:
    print("  ok  ", line)
for line in bad:
    print("  BAD ", line)
print("FAILURES:", len(bad))
sys.exit(1 if bad else 0)
