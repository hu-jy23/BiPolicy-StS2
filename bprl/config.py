"""Strict configuration for the active Ironclad two-policy path."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
import json
import math
from pathlib import Path

from sts2rl.model import ModelConfig

from . import schedule
from .routing import Role


@dataclass(frozen=True)
class CardLabConfig:
    """Deliberate exposure to rarely picked cards; see python/bprl/card_lab.py. Off by default."""
    mode: str = "off"                 # "off" | "inject" | "forced"
    schedule: str = "rarity_gate"     # "run_start" | "offer_dist" | "rarity_gate" (inject only)
    latest_act: int = 3               # never inject later than this act's opening
    fraction: float = 0.0             # share of full-run games that take part
    upgraded_prob: float = 0.0        # how often the injected copy is the upgraded version
    act_pool: int = 200               # act-start snapshots kept per act for acts 2 and 3
    max_failures: int = 20            # consecutive unverified injections before the lab turns itself off
    until_version: int = 0            # stop taking part from this bundle version on (0 = never stop)
    cards_file: str = ""              # override for tools/bipolicy/configs/card_lab_cards.json
    # Deck packs. A single injected card cannot teach a combination: handed one payoff card with no
    # engine around it, the policy sees it fail and learns the opposite of the lesson. A pack hands
    # over `pack_size` cards drawn uniformly from one mechanic's list, so the policy meets many
    # different partial engines. `pack_share` is the share of lab games that get a pack instead of a
    # single card; 0 keeps the old behaviour exactly.
    pack_share: float = 0.0
    pack_size: int = 3

    def __post_init__(self):
        from .card_lab import MODES, SCHEDULES
        if self.mode not in MODES:
            raise ValueError(f"card_lab.mode must be one of {MODES}")
        if self.schedule not in SCHEDULES:
            raise ValueError(f"card_lab.schedule must be one of {SCHEDULES}")
        if not 0 <= self.fraction <= 1 or not 0 <= self.upgraded_prob <= 1:
            raise ValueError("card_lab fraction and upgraded_prob are shares in [0, 1]")
        if self.act_pool < 1 or self.max_failures < 1 or self.until_version < 0:
            raise ValueError("Invalid card_lab act_pool, max_failures or until_version")
        if self.latest_act not in (1, 2, 3):
            raise ValueError("card_lab.latest_act must be 1, 2 or 3")
        if self.schedule == "run_start" and self.latest_act < 1:
            raise ValueError("run_start always injects at act 1")
        if self.mode != "off" and self.fraction == 0:
            raise ValueError("card_lab is enabled but fraction is 0; set a share or turn the mode off")
        if not 0 <= self.pack_share <= 1:
            raise ValueError("card_lab.pack_share is a share in [0, 1]")
        if not 1 <= self.pack_size <= 10:
            raise ValueError("card_lab.pack_size must lie in [1, 10]")
        if self.pack_share > 0 and self.mode == "forced":
            raise ValueError("card_lab packs are inject-only; forced mode replaces one pick")


@dataclass(frozen=True)
class CardExploreConfig:
    """Bandit-style floor on how often P tries a card, applied to the behaviour policy only.

    A card the policy almost never drafts gets almost no gradient, so it cannot discover whether the
    card is good. At a reward slate the pick logit of every tracked card is raised by log(factor),
    which multiplies its odds, with

        factor = clip(odds(target_rate) / natural_odds, 1, cap)

    where natural_odds is the card's own pick odds over a rolling window of recent slates with the
    boost that was in force divided back out (card_explore.py documents why: comparing the target
    against the already-boosted rate settles at the geometric mean of the two instead of at the
    target). A card that reaches the target stops being helped and a card that falls back is helped
    again. Counts are windowed on purpose: a lifetime count would be swamped by the millions of past
    slates and the floor would never fire again. `cap` bounds the whole thing, so a card the network
    genuinely refuses is lifted by at most that multiple and stays rare.

    The boost changes the behaviour policy, not the target policy, so it is only sound with
    decoupled_ppo on (the importance weight removes the bias). Evaluation never uses it.
    """
    mode: str = "off"                 # "off" | "on"
    target_rate: float = 0.04         # pick rate the floor aims for, per offer
    cap: float = 50.0                 # largest odds multiplier, so logits rise by at most log(cap)
    window_slates: int = 20000        # per actor, per card: slates kept in the rolling estimate
    min_slates: int = 50              # do not act on a rate estimated from fewer slates than this
    cards_file: str = ""              # defaults to the card lab's list

    def __post_init__(self):
        if self.mode not in ("off", "on"):
            raise ValueError("card_explore.mode must be off or on")
        if not 0 < self.target_rate <= 1:
            raise ValueError("card_explore.target_rate must lie in (0, 1]")
        if not 1 <= self.cap <= 1e4 or not math.isfinite(self.cap):
            raise ValueError("card_explore.cap must lie in [1, 10000]")
        if self.window_slates < 100 or self.min_slates < 1 or self.min_slates > self.window_slates:
            raise ValueError("card_explore window_slates/min_slates are out of range")


# Runtime tuning can change across a checkpoint resume without changing the
# model, targets, or the validity of existing saved trajectories.
TUNING_DEFAULTS = {"intake_rows": 0, "intake_bytes": 0, "intake_queue_items": 64,
                   "learner_compile": False, "learner_direct_flash": False, "learner_flash_encoder_compile": False,
                   "boss_act_probs": [], "act_fractions": [], "act_elite_shares": [],
                   "act3_boss1_shift": 0.0,
                   "act3_boss1_shift_schedule": [], "act3_chain_cut": True,
                   "combat_grad_norm": 0.0, "planner_grad_norm": 0.0,
                   "combat_grad_norm_schedule": [], "planner_grad_norm_schedule": [],
                   "card_lab": asdict(CardLabConfig()),
                   "decoupled_ppo": True, "behaviour_clip": 1.0,
                   "combat_temperature": 1.0, "planner_temperature": 1.0,
                   "combat_temperature_schedule": [], "planner_temperature_schedule": [],
                   "combat_entropy_schedule": [], "planner_entropy_schedule": [],
                   "card_explore": asdict(CardExploreConfig())}


def _strict_override(defaults, values: dict):
    if type(values) is not dict:
        raise TypeError(f"{type(defaults).__name__} settings must be an object")
    unknown = values.keys() - {f.name for f in fields(defaults)}
    if unknown:
        raise ValueError(f"Unknown {type(defaults).__name__} fields: {sorted(unknown)}")
    for name, value in values.items():
        original = getattr(defaults, name)
        if type(original) is float:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite numeric")
        elif type(value) is not type(original):
            raise ValueError(f"{name} must be {type(original).__name__}")
    return replace(defaults, **values)


@dataclass(frozen=True)
class NetworkConfig:
    seed: int = 0
    device: str = "cuda"
    adam_lr: float = 3.75e-5
    muon_lr: float = 7.5e-5
    entropy_coef: float = 0.01
    target_kl: float = 0.03
    minibatch: int = 4096
    grad_accum: int = 4
    epochs: int = 2
    ema_decay: float = 0.999
    macro_attend: bool = False

    def __post_init__(self):
        from torch import device
        if device(self.device).type not in ("cpu", "cuda"):
            raise ValueError("Training device must be CPU or CUDA")
        if any(type(x) is not int or x < 1 for x in (self.minibatch, self.grad_accum, self.epochs)):
            raise ValueError("Minibatch, accumulation and epochs must be positive integers")
        if not all(math.isfinite(x) and x > 0 for x in (self.adam_lr, self.muon_lr, self.target_kl)):
            raise ValueError("Learning rates and KL target must be positive finite numbers")
        if not math.isfinite(self.entropy_coef) or self.entropy_coef < 0 or not 0 <= self.ema_decay < 1:
            raise ValueError("Invalid entropy coefficient or EMA decay")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("Invalid network seed")


def planner_defaults() -> NetworkConfig:
    return NetworkConfig(seed=1, adam_lr=1.875e-5, muon_lr=3.75e-5, entropy_coef=0.05,
                         target_kl=0.02, minibatch=2048, grad_accum=1)


@dataclass(frozen=True)
class ResetConfig:
    auto_relics: bool = False
    route_summary: bool = True
    privileged: bool = True
    future_content: bool = True
    oracle: bool = False
    snapshots: bool = True


@dataclass(frozen=True)
class RunConfig:
    combat: NetworkConfig = field(default_factory=NetworkConfig)
    planner: NetworkConfig = field(default_factory=planner_defaults)
    obs_format: int = 29
    character: str = "IRONCLAD"
    ascension: int = 10
    reset: ResetConfig = field(default_factory=ResetConfig)
    learner_fast: bool = True
    learner_bf16: bool = True
    learner_compile: bool = False
    learner_direct_flash: bool = False
    learner_flash_encoder_compile: bool = False
    intake_rows: int = 0
    intake_bytes: int = 0
    intake_queue_items: int = 64
    batch_steps: int = 131072
    gamma: float = 1.0
    lam: float = 0.95
    macro_lam: float = 0.95
    clip: float = 0.2
    run_fraction: float = 0.5
    boss_fraction: float = 0.55
    mix_fraction: float = 0.12
    # Share of boss practice spent on act 1 / 2 / 3. Empty keeps AD's own
    # (0.18 / 0.31 / 0.51); the act-1 boss is now the deadliest of the three.
    boss_act_probs: list = field(default_factory=list)
    # Share of all practice fights replayed from real act-1 / act-2 / act-3 snapshots, overriding AD's
    # act{1,2,3}_fraction. Empty keeps AD's 0.08 / 0.15 / 0.10. Act-1 elites are where the run still
    # bleeds: 37 act-1 elite losses re-rolled to a 76% win rate with only 1 of 37 unwinnable, which is
    # a fight-execution gap, not a deck gap, and act-1 elite practice is about 2% of all training.
    act_fractions: list = field(default_factory=list)
    # Share of each act's snapshot practice that replays an elite rather than a hallway fight,
    # overriding AD's 0.50 / 0.729 / 0.40. Elites are about 90% of the losses outside bosses while
    # hallway fights kill roughly 2% of runs, so AD's split spends most of act 1 and act 3 on the
    # fights that are already safe.
    act_elite_shares: list = field(default_factory=list)
    # Per-role override of AD's max_grad_norm (1.0); 0 keeps AD's value, which is what the live
    # run uses. Measured on the saved optimizer state, this is a weak knob and an earlier comment
    # here overstated it: Muon orthogonalizes its gradient, so the cap does not change its step at
    # all, and doubling every gradient moves P's Adam step by only about 17%. P's approximate KL is
    # 0.0030 against a target_kl of 0.03, so it is the learning rate, not the clip, that holds the
    # step down. Schedules are [[version, cap], ...], linear between points.
    combat_grad_norm: float = 0.0
    planner_grad_norm: float = 0.0
    combat_grad_norm_schedule: list = field(default_factory=list)
    planner_grad_norm_schedule: list = field(default_factory=list)
    # Share of AD's act-3 first-boss reward moved to the end of the run, 0 keeps AD's split.
    # Beating boss 1 is paid +1.5 the moment it ends, which rewards surviving a fight whose real
    # purpose is to arrive at boss 2 able to win; 5.3x as many runs die at boss 2 as at boss 1, and
    # two thirds of those lost 40+ HP in boss 1. Moving the payment to the win leaves the total for a
    # completed run unchanged, so value targets keep their scale and a warm resume sees no jump.
    act3_boss1_shift: float = 0.0
    # [[version, share], ...]; empty holds act3_boss1_shift flat. Ramping matters here more than for the
    # other knobs: the shift moves reward between two states, so every act-3 value estimate is wrong by
    # the moved amount the instant it changes. Spread over a few thousand versions the value head
    # tracks it, and the KL stays readable because no single update sees a jump.
    act3_boss1_shift_schedule: list = field(default_factory=list)
    # Cut C's advantage between the two act-3 bosses (AD's combat_fight_boot). Off means the pair is
    # one credit-assignment span, so damage taken in boss 1 reaches the decisions that caused it.
    act3_chain_cut: bool = True
    card_lab: CardLabConfig = field(default_factory=CardLabConfig)
    # Separate the behaviour policy that collected a step from the target policy being optimised.
    # Identical to plain PPO whenever the two agree, which is every step with the knobs below off.
    decoupled_ppo: bool = True
    behaviour_clip: float = 1.0       # upper truncation of pi_old/mu, IMPALA's rho-bar
    # Behaviour-policy sampling temperature per role; 1.0 is the network's own distribution.
    combat_temperature: float = 1.0
    planner_temperature: float = 1.0
    combat_temperature_schedule: list = field(default_factory=list)
    planner_temperature_schedule: list = field(default_factory=list)
    # Entropy bonus per role over time. Kept here rather than on NetworkConfig because that dataclass
    # is compared whole against a saved checkpoint, and a new field there would refuse every resume.
    combat_entropy_schedule: list = field(default_factory=list)
    planner_entropy_schedule: list = field(default_factory=list)
    card_explore: CardExploreConfig = field(default_factory=CardExploreConfig)

    def __post_init__(self):
        if self.combat.macro_attend != self.planner.macro_attend:
            raise ValueError("macro_attend must match between both roles")
        if self.combat.seed == self.planner.seed:
            raise ValueError("The two networks need distinct initialization seeds")
        if (self.obs_format, self.character, self.ascension) != (29, "IRONCLAD", 10):
            raise ValueError("The active run is format 29, Ironclad A10")
        if min(self.intake_rows, self.intake_bytes) < 0 or bool(self.intake_rows) != bool(self.intake_bytes):
            raise ValueError("Intake rows and bytes must both be positive, or both zero")
        if self.intake_queue_items < 1 or (not self.intake_rows and self.intake_queue_items != 64):
            raise ValueError("A custom transport queue size requires enabled intake limits")
        if self.learner_direct_flash and not (self.learner_bf16 and self.learner_fast):
            raise ValueError("DirectFlashVarlen requires packed batches and bf16 autocast")
        if self.learner_flash_encoder_compile and (not self.learner_direct_flash or self.learner_compile):
            raise ValueError("Encoder-only compile requires DirectFlashVarlen and excludes full-forward compile")
        if self.batch_steps < 1 or any(not 0 <= x <= 1 for x in
                                      (self.gamma, self.lam, self.macro_lam, self.run_fraction,
                                       self.boss_fraction, self.mix_fraction)):
            raise ValueError("Invalid collection or return settings")
        if not math.isfinite(self.clip) or self.clip <= 0:
            raise ValueError("Invalid PPO clip")
        points = {role: schedule.check(getattr(self, f"{role}_temperature_schedule"),
                                       f"{role}_temperature_schedule", low=0.05, high=4.0)
                  for role in ("combat", "planner")}
        object.__setattr__(self, "_temperature_points", points)
        object.__setattr__(self, "_entropy_points",
                           {role: schedule.check(getattr(self, f"{role}_entropy_schedule"),
                                                 f"{role}_entropy_schedule", low=0.0, high=1.0)
                            for role in ("combat", "planner")})
        object.__setattr__(self, "_grad_norm_points",
                           {role: schedule.check(getattr(self, f"{role}_grad_norm_schedule"),
                                                 f"{role}_grad_norm_schedule", low=0.1, high=20.0)
                            for role in ("combat", "planner")})
        if any(getattr(self, f"{r}_grad_norm") and not 0.1 <= getattr(self, f"{r}_grad_norm") <= 20.0
               for r in ("combat", "planner")):
            raise ValueError("A gradient-norm cap override must be 0 (keep AD's) or lie in [0.1, 20]")
        if not all(0.05 <= getattr(self, f"{r}_temperature") <= 4.0 for r in ("combat", "planner")):
            raise ValueError("Sampling temperatures must lie in [0.05, 4.0]")
        if not 1.0 <= self.behaviour_clip <= 100.0:
            raise ValueError("behaviour_clip must lie in [1, 100]; below 1 would scale every gradient")
        deviates = (self.card_explore.mode != "off" or self.card_lab.mode == "forced"
                    or any(getattr(self, f"{r}_temperature") != 1.0 for r in ("combat", "planner"))
                    or any(points[r] for r in ("combat", "planner")))
        if deviates and not self.decoupled_ppo:
            raise ValueError("A behaviour-policy knob is on, so decoupled_ppo must be on: without the "
                             "importance weight the clip only bites on negative advantages and the "
                             "boosted action is pushed up whether or not it is any good")
        if not 0.0 <= self.act3_boss1_shift <= 1.0 or not math.isfinite(self.act3_boss1_shift):
            raise ValueError("act3_boss1_shift is a share of the act-3 boss-1 reward, in [0, 1]")
        object.__setattr__(self, "_shift_points",
                           schedule.check(self.act3_boss1_shift_schedule, "act3_boss1_shift_schedule",
                                          low=0.0, high=1.0))
        if self.act_elite_shares and (len(self.act_elite_shares) != 3
                                      or any(type(x) not in (int, float) or not 0.0 <= x <= 1.0
                                             for x in self.act_elite_shares)):
            raise ValueError("act_elite_shares must be empty or three shares in [0, 1]")
        if self.act_fractions and (len(self.act_fractions) != 3
                                   or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
                                          for x in self.act_fractions)
                                   or sum(self.act_fractions) >= 1.0):
            raise ValueError("act_fractions must be empty or three non-negative shares summing below 1")
        if self.boss_act_probs and (len(self.boss_act_probs) != 3
                                    or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
                                           for x in self.boss_act_probs)
                                    or sum(self.boss_act_probs) <= 0):
            raise ValueError("boss_act_probs must be empty or three non-negative finite numbers")

    @classmethod
    def from_dict(cls, values: dict) -> RunConfig:
        if type(values) is not dict:
            raise TypeError("Run config must be an object")
        defaults = cls()
        updated = values.copy()
        for name in ("combat", "planner", "reset", "card_lab", "card_explore"):
            if name in updated:
                updated[name] = _strict_override(getattr(defaults, name), updated[name])
        return _strict_override(defaults, updated)

    @classmethod
    def load(cls, path: str | Path) -> RunConfig:
        def unique(items):
            values = dict(items)
            if len(values) != len(items):
                raise ValueError("Duplicate run config keys")
            return values
        return cls.from_dict(json.loads(Path(path).read_text(), object_pairs_hook=unique))

    def temperature(self, role: Role, version: int) -> float:
        """Behaviour-policy sampling temperature for this role at this bundle version."""
        name = "combat" if Role(role) is Role.C else "planner"
        return schedule.at(self._temperature_points[name], version, getattr(self, f"{name}_temperature"))

    def grad_norm_at(self, role: Role, version: int, default: float) -> float:
        """The gradient-norm cap for this role at this bundle version; `default` is AD's own."""
        name = "combat" if Role(role) is Role.C else "planner"
        return schedule.at(self._grad_norm_points[name], version,
                           getattr(self, f"{name}_grad_norm") or default)

    def boss1_shift_at(self, version: int) -> float:
        """Share of the act-3 first-boss reward deferred to the win, at this bundle version."""
        return schedule.at(self._shift_points, version, self.act3_boss1_shift)

    def entropy_at(self, role: Role, version: int) -> float:
        """The entropy bonus coefficient for this role at this bundle version."""
        name = "combat" if Role(role) is Role.C else "planner"
        return schedule.at(self._entropy_points[name], version, self.network(role).entropy_coef)

    def network(self, role: Role) -> NetworkConfig:
        return self.combat if Role(role) is Role.C else self.planner

    def model_config(self, role: Role) -> ModelConfig:
        return ironclad_model(self.network(role).macro_attend, oracle=self.reset.oracle)


def ironclad_model(macro_attend: bool = False, *, oracle: bool = False) -> ModelConfig:
    """Active fields from tools/remote/ironclad/train_config.json at e1a0f3c."""
    return ModelConfig(
        vocab_size=4096, d=256, layers=6, heads=4, ff_mult=4, n_kinds=16,
        n_zones=19, n_actions=32, n_decisions=16, n_modes=4, content_enchant=True,
        content_upgrade=True, obs_v16=True, obs_v17=True, obs_v18=True, obs_v19=True,
        obs_v26=True, obs_v27=True, obs_v29=True, future_content=True,
        value_hl=True, hl_detach=False, combat_aux=True, macro_attend=macro_attend,
        future_head=True, recycle=True, oracle=oracle,
    )
