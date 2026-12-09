"""Card lab: put rarely picked cards in front of the policy on purpose.

The 68 h run showed a self-reinforcing loop: C never plays a mechanic card, so games that take it do
badly, so P learns not to take it, so C never practises it. The lab breaks the loop on a small share of
full-run games, without hand-written archetypes and without changing the rules of the game.

Modes (RunConfig.card_lab.mode):
  "off"     nothing happens. The default; the actor behaves exactly as before.
  "inject"  the game starts with one copy of the card already in the deck, so C plays it and V learns
            what a deck holding it is worth. P never makes a take-or-skip decision about it, so there
            is no opportunity cost and no credit assignment to repair.
  "forced"  nothing is injected; the first time the card appears in a reward slate the pick is forced.
            This keeps the real opportunity cost (taking it means skipping the alternatives). The forced
            step is marked, which cuts GAE there, and the learner leaves it out of P's policy loss, so
            the pick rate we measure stays an honest read of what P would do on its own.

Schedules (RunConfig.card_lab.schedule) decide where "inject" puts the card:
  "run_start"    always the opening of act 1. Needs the engine's extra_cards reset field.
  "offer_dist"   the opening of the act drawn from the card's own reward-offer distribution
                 (act_weights in the card list), i.e. where the game itself tends to offer it.
  "rarity_gate"  act 1 only for non-rare non-power cards; rare and power cards go to act 2 or later,
                 drawn from act_weights restricted to those acts. This is the compromise for the
                 "wound" problem: a build-around core with no support in act 1 is close to a dead draw,
                 but it still needs drafting left to build around it.

RunConfig.card_lab.latest_act caps the other end of every schedule (1, 2 or 3; default 3). Setting it
to 2 means no injection ever lands at the opening of act 3, where only about a dozen card rewards
remain: such a game asks whether the card is good on its own, not whether the policy can build around
it, which is the thing the lab exists to find out.

Acts 2 and 3 are entered from an act-start snapshot of the actor's own earlier games, with the card
appended to the saved deck; the rest of the run is freshly seeded. Nothing before the injection point
belongs to the policy, so no earlier decision is credited or blamed for the free card.

Everything is verified at run time: an injected game whose first deck observation does not contain the
card counts as a failure, and after `max_failures` the lab turns itself off and says so in the log. The
lab never raises into the collection loop.
"""
from collections import deque
import json
from pathlib import Path

from sts2env.protocol import ActionKind, TokenKind, Zone

MODES = ("off", "inject", "forced")
SCHEDULES = ("run_start", "offer_dist", "rarity_gate")
CARDS_FILE = Path(__file__).resolve().parents[2] / "tools/bipolicy/configs/card_lab_cards.json"


class Plan:
    """What the lab decided for one full-run game.

    `entries` is the list of (key, card_id, upgraded) handed to the game: one for a single card, or
    `pack_size` of them for a deck pack. `key` names the whole decision for the statistics, so a
    pack is tallied under its pack name and a single card under the card's own name.
    """
    __slots__ = ("key", "card_id", "mode", "act", "upgraded", "done", "verified", "entries", "pack")

    def __init__(self, key, card_id, mode, act, upgraded, entries=None, pack=None):
        self.key, self.card_id, self.mode, self.act, self.upgraded = key, card_id, mode, act, upgraded
        self.done = False        # forced: the pick has been made
        self.verified = None     # inject: every card was seen in the deck
        self.pack = pack         # pack name, or None for a single card
        self.entries = list(entries) if entries is not None else [(key, card_id, upgraded)]


class CardLab:
    def __init__(self, settings, catalog, rng, log=print, cards_file=CARDS_FILE):
        self.cfg = settings
        self.rng = rng
        self.log = log
        self.mode = settings.mode
        self.failures = 0
        self.disabled_reason = None
        self.act_pools = {1: deque(maxlen=settings.act_pool), 2: deque(maxlen=settings.act_pool)}
        self.counts = {"planned": 0, "injected": 0, "forced": 0, "verified": 0, "failed": 0,
                       "no_snapshot": 0, "pack_planned": 0, "pack_cards": 0}
        self.cards = {}
        self.packs = {}
        if self.mode == "off":
            return
        path = Path(settings.cards_file or cards_file)
        self.cards = self._load(catalog, path)
        self.packs = self._load_packs(catalog, path)
        if not self.cards and not self.packs:
            self._disable("card list is empty")
        if self.cfg.pack_share > 0 and not self.packs:
            self._disable("pack_share is set but the card list defines no packs")

    # ---------------------------------------------------------------- set-up

    def _load(self, catalog, path):
        raw = json.loads(path.read_text(encoding="utf-8"))["cards"]
        ids = catalog_card_ids(catalog)
        out = {}
        for key, item in raw.items():
            if not item.get("enabled", True):
                continue
            if key not in ids:
                raise ValueError(f"Card lab: {key} is not a card in the catalog")
            info = ids[key]
            for field in ("rarity", "type"):
                if item.get(field) != info[field]:
                    raise ValueError(f"Card lab: {key} {field} is {item.get(field)!r}, catalog says {info[field]!r}")
            weights = [float(x) for x in item["act_weights"]]
            if len(weights) != 3 or min(weights) < 0 or sum(weights) <= 0:
                raise ValueError(f"Card lab: {key} has invalid act_weights")
            out[key] = {"id": info["id"], "rarity": info["rarity"], "type": info["type"],
                        "weights": [w / sum(weights) for w in weights]}
        return out

    def _load_packs(self, catalog, path):
        """{pack name -> draw list, holdout, gate} from the card list's `packs` section.

        A pack names a mechanic, not a human deck archetype. `holdout` members are validated against
        the catalog and then deliberately never injected: they are the control. If the policy's
        natural pick rate rises for the cards it was handed AND for the held-out ones, it generalised
        the mechanic; if only the handed ones move, it memorised what we gave it. Raises on a bad
        list, because start-up is the loud place.
        """
        raw = json.loads(path.read_text(encoding="utf-8")).get("packs") or {}
        ids = catalog_card_ids(catalog)
        out = {}
        for name, item in raw.items():
            if not item.get("enabled", True):
                continue
            members = list(item.get("cards") or ())
            holdout = list(item.get("holdout") or ())
            for key in members + holdout:
                if key not in ids:
                    raise ValueError(f"Card lab pack {name}: {key} is not a card in the catalog")
            draw = [k for k in members if k not in holdout]
            if len(draw) < self.cfg.pack_size:
                raise ValueError(f"Card lab pack {name}: only {len(draw)} cards to draw from, "
                                 f"pack_size is {self.cfg.pack_size}")
            # `acts` overrides the rarity gate for a pack. The gate exists to stop a single rare
            # from being a free act-1 power spike, but a pack is handed over to be built around, and
            # act 1 is where there are still card rewards left to build with. An empty list keeps
            # the gate: act 2 if any drawable card is a rare or a power.
            acts = [int(a) for a in (item.get("acts") or ())]
            if any(a not in (1, 2, 3) for a in acts):
                raise ValueError(f"Card lab pack {name}: acts must be drawn from 1, 2, 3")
            # latest_act is the operator's cap and wins, the same way it zeroes a single card's
            # weights for the acts it forbids. Clip rather than refuse: a pack offering acts 1 and 2
            # under latest_act 1 is not a contradiction, it just means act 1.
            kept = [a for a in acts if a <= self.cfg.latest_act]
            if acts and not kept:
                raise ValueError(f"Card lab pack {name}: every act in {acts} is past latest_act "
                                 f"{self.cfg.latest_act}, so the pack can never be injected")
            acts = kept
            out[name] = {"draw": [(k, ids[k]["id"]) for k in draw],
                         "gate2": any(ids[k]["rarity"] == "Rare" or ids[k]["type"] == "Power"
                                      for k in draw),
                         "acts": acts, "holdout": holdout}
        return out

    def _disable(self, reason):
        if self.mode != "off":
            self.mode = "off"
            self.disabled_reason = reason
            self.log(f"Card lab disabled: {reason}", flush=True)

    # ------------------------------------------------------------ per game

    def plan(self, version):
        """Decide what to do with the next full-run game, or None to leave it alone."""
        try:
            if self.mode == "off" or self.rng.random() >= self.cfg.fraction:
                return None
            if self.cfg.until_version and version >= self.cfg.until_version:
                return None
            if self.packs and self.mode == "inject" and self.rng.random() < self.cfg.pack_share:
                return self._plan_pack()
            if not self.cards:
                return None
            key = list(self.cards)[int(self.rng.integers(len(self.cards)))]
            card = self.cards[key]
            upgraded = self.rng.random() < self.cfg.upgraded_prob
            self.counts["planned"] += 1
            if self.mode == "forced":
                return Plan(key, card["id"], "forced", 0, upgraded)
            return Plan(key, card["id"], "inject", self._act_for(card), upgraded)
        except Exception as exc:
            self._disable(f"{type(exc).__name__}: {exc}")
            return None

    def _plan_pack(self):
        """Draw pack_size cards uniformly from one pack, without replacement.

        Uniform on purpose. Weighting the draw toward the cards we believe carry the archetype would
        put our own guess into the experiment, which is the thing a pack exists to avoid: the policy
        should meet many different partial engines and work out for itself which parts pay. With 3
        drawn from 10 there are 120 distinct openings, so it cannot learn one recipe.
        """
        name = list(self.packs)[int(self.rng.integers(len(self.packs)))]
        pack = self.packs[name]
        order = self.rng.permutation(len(pack["draw"]))[:self.cfg.pack_size]
        entries = [(pack["draw"][i][0], pack["draw"][i][1],
                    bool(self.rng.random() < self.cfg.upgraded_prob)) for i in order]
        # One act for the whole pack: the pack's own `acts` if it names any, otherwise the same
        # rarity gate a single card of that kind would get.
        act = 1
        if pack["acts"]:
            act = int(pack["acts"][int(self.rng.integers(len(pack["acts"])))])
        elif self.cfg.schedule != "run_start":
            act = max(1, min(self.cfg.latest_act, 2 if pack["gate2"] else 1))
        self.counts["planned"] += 1
        self.counts["pack_planned"] += 1
        return Plan(name, entries[0][1], "inject", act, entries[0][2], entries, pack=name)

    def _act_for(self, card):
        if self.cfg.schedule == "run_start":
            return 1
        weights = list(card["weights"])
        if self.cfg.schedule == "rarity_gate" and (card["rarity"] == "Rare" or card["type"] == "Power"):
            weights[0] = 0.0                      # earliest the opening of act 2
        # latest_act caps the other end. A card handed over at the opening of act 3 has barely a
        # dozen card rewards left to build around it, so that game measures "is this card good right
        # now" when the question is whether the policy can build with it.
        for index in range(self.cfg.latest_act, 3):
            weights[index] = 0.0
        if sum(weights) <= 0:                     # both gates met: fall back to the latest act allowed
            return self.cfg.latest_act
        total = sum(weights)
        draw, upto = self.rng.random() * total, 0.0
        for index, w in enumerate(weights):
            upto += w
            if draw < upto:
                return index + 1
        return self.cfg.latest_act

    def decorate(self, plan, req, spec):
        """Add the injection to a run reset request. Returns False if the game cannot carry it."""
        if plan is None or plan.mode != "inject":
            return True
        entries = [{"id": f"CARD.{key}", "upgrades": 1 if up else 0}
                   for key, _card_id, up in plan.entries]
        try:
            if plan.act == 1:
                req["extra_cards"] = entries
            else:
                pool = self.act_pools[plan.act - 1]
                if not pool:
                    self.counts["no_snapshot"] += 1
                    return False
                snapshot = pool[int(self.rng.integers(len(pool)))]
                for entry in entries:       # each call adds one card to the saved deck
                    snapshot = with_card(snapshot, entry)
                req["act_start"] = snapshot
                spec["start_act"] = plan.act
            spec["lab_card"], spec["lab_mode"], spec["lab_act"] = plan.key, "inject", plan.act
            if plan.pack:
                spec["lab_pack"] = plan.pack
                spec["lab_cards"] = [key for key, _i, _u in plan.entries]
                self.counts["pack_cards"] += len(plan.entries)
            self.counts["injected"] += 1
            return True
        except Exception as exc:
            self._disable(f"{type(exc).__name__}: {exc}")
            return False

    def remember_act_start(self, extra):
        """Keep the actor's own act-start snapshots for acts 2 and 3."""
        try:
            snapshot = extra.get("act_start")
            if snapshot and snapshot.get("Act") in self.act_pools:
                self.act_pools[snapshot["Act"]].append(snapshot)
        except Exception as exc:
            self._disable(f"{type(exc).__name__}: {exc}")

    def check_deck(self, plan, obs):
        """First out-of-combat deck observation of an injected game: did the card arrive?"""
        if plan is None or plan.mode != "inject" or plan.verified is not None:
            return
        try:
            deck = (obs.tok_ints[:, 0] == TokenKind.CARD) & (obs.tok_ints[:, 2] == Zone.DECK)
            if not deck.any():
                return
            # A pack counts as verified only when every card it handed over is in the deck; a
            # partial arrival is the same silent failure a missing single card would be.
            ids = obs.tok_ints[deck, 1]
            plan.verified = all(bool((ids == card_id).any()) for _k, card_id, _u in plan.entries)
            if plan.verified:
                self.counts["verified"] += 1
                self.failures = 0
            else:
                self.counts["failed"] += 1
                self.failures += 1
                if self.failures >= self.cfg.max_failures:
                    self._disable(f"{self.failures} injected games in a row did not contain the card "
                                  f"(engine without extra_cards support?)")
        except Exception as exc:
            self._disable(f"{type(exc).__name__}: {exc}")

    def force(self, plan, obs, action):
        """A CARD_REWARD step of a forced game: the candidate index to take instead, or None."""
        if plan is None or plan.mode != "forced" or plan.done:
            return None
        try:
            rows = obs.cand_ints[:obs.num_actions]
            for index, row in enumerate(rows):
                if row[0] != ActionKind.PICK_CARD_REWARD:
                    continue
                token = int(row[1])
                if 0 <= token < len(obs.tok_ints) and int(obs.tok_ints[token, 1]) == plan.card_id:
                    plan.done = True
                    self.counts["forced"] += 1
                    return None if index == action else index
            return None
        except Exception as exc:
            self._disable(f"{type(exc).__name__}: {exc}")
            return None

    def status(self):
        return {"mode": self.mode, "schedule": self.cfg.schedule, "fraction": self.cfg.fraction,
                "cards": len(self.cards), "pool2": len(self.act_pools[1]), "pool3": len(self.act_pools[2]),
                "pack_share": self.cfg.pack_share, "pack_size": self.cfg.pack_size,
                "packs": {n: {"draw": [k for k, _i in p["draw"]], "holdout": p["holdout"],
                              "acts": p["acts"] or ("rarity gate" if p["gate2"] else [1])}
                          for n, p in self.packs.items()},
                "disabled_reason": self.disabled_reason, **self.counts}


def catalog_card_ids(catalog):
    """{key without CARD. -> {id, rarity, type}} from the engine catalog (sts2rl.catalog.Catalog)."""
    return {item["key"].removeprefix("CARD."):
            {"id": int(item["id"]), "rarity": item.get("rarity"), "type": item.get("type")}
            for item in catalog.of("CARD")}


def with_card(snapshot, entry):
    """A copy of an act-start snapshot with one more card in the saved deck."""
    player = json.loads(snapshot["Player"])
    deck = player["deck"]
    if not isinstance(deck, list):
        raise ValueError("act_start player snapshot has no deck list")
    card = {"id": entry["id"], "floor_added_to_deck": 1}
    if entry.get("upgrades"):
        card["current_upgrade_level"] = int(entry["upgrades"])
    player["deck"] = [*deck, card]
    return {**snapshot, "Player": json.dumps(player, ensure_ascii=False)}
