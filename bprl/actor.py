"""Asynchronous Ironclad collection with one atomically switched C/P pair."""
from collections import Counter
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import queue
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch

from sts2env import EngineError, VecEnv
from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone
from sts2rl.actor import (
    Trajectory, boss_score, cand_name, choice_key, combat_aux_labels, explore_choice, explore_logmu,
    explore_spec, future_labels, milestone_scale, relic_offer, settle_discards,
)
from sts2rl.catalog import Catalog
from sts2rl.curriculum import CombatCurriculum, CurriculumConfig, SnapshotPools
from sts2rl.features import Ragged, deck_view
from sts2rl.model import use_tf32
from sts2rl.solver_pool import SolverPool

from .batches import collate_role
from .card_explore import CardExplore
from .card_lab import CardLab
from .card_tally import CardTally
from .checkpoint import PairReader, actor_model
from .training_io import transfer_actor_batch
from .config import ResetConfig
from .ironclad import load
from .metrics import append
from .rollout import Rollout
from .routing import Mode, Role, route
from .trajectory import Segment, Step


@dataclass
class Scored:
    actions: np.ndarray
    logp: np.ndarray
    values: np.ndarray
    distributions: list[np.ndarray]
    routes: np.ndarray
    mu: np.ndarray          # log of the distribution the action was drawn from; == logp with no knob on


def shaped_logits(logits, idx, temperature, boosts):
    """Behaviour logits = logits / T + boost, or None when neither knob touches this batch.

    The boost rows are shorter than the padded logit width (one entry per valid candidate), so they
    are scattered into a zero block: adding 0 keeps the -inf of the padding columns, and dividing
    -inf by a positive temperature leaves it -inf, so an invalid candidate stays impossible.
    """
    rows = None if boosts is None else [boosts[k] for k in idx]
    boosted = rows is not None and any(row is not None for row in rows)
    if temperature == 1.0 and not boosted:
        return None
    out = logits if temperature == 1.0 else logits / temperature
    if boosted:
        add = np.zeros(tuple(logits.shape), dtype=np.float32)
        for row, boost in enumerate(rows):
            if boost is not None:
                add[row, :len(boost)] = boost
        out = out + torch.as_tensor(add, device=logits.device)
    return out


@torch.inference_mode()
def score_ready(models, obs, modes, device, actions=None, *, distributions=False, pack_inputs=False,
                defer_outputs=False, sampling_device=None, transfer_stats=None, temperatures=None, boosts=None):
    """Score only each role's rows and scatter outputs to the incoming order.

    temperatures: {Role: T} for the behaviour policy, or None for 1.0 everywhere. The action is
        drawn from softmax(logits / T + boost) and `mu` is that distribution's log-probability, while
        `logp` stays log softmax(logits)[a], the target policy at temperature 1.
    boosts: per-observation additive logit rows from CardExplore.boosts, or None.

    With T == 1.0 and no boost the behaviour distribution object *is* the target one, so the sampling
    draw, `logp` and `mu` are bit-for-bit what this function produced before either knob existed.
    """
    roles = np.array([route(mode, int(o.header[1]), o.in_combat) for o, mode in zip(obs, modes, strict=True)])
    actions_out = np.empty(len(obs), dtype=np.int64)
    logp, values = np.empty(len(obs), np.float32), np.empty(len(obs), np.float32)
    mu = np.empty(len(obs), np.float32)
    probabilities = [None] * len(obs)

    def assign(idx, summary, distribution):
        actions_out[idx], logp[idx], mu[idx], values[idx] = summary
        if distribution is not None:
            for row, k in enumerate(idx):
                probabilities[k] = distribution[row, :obs[k].num_actions]

    deferred = []
    for role in Role:
        idx = np.flatnonzero(roles == role)
        if not len(idx):
            continue
        net = models[role]
        r = Ragged.from_obs([obs[k] for k in idx], np.asarray(modes)[idx])
        public, extras = collate_role(r, role, attend=net.cfg.macro_attend)
        if getattr(net, "actor_indices", False):
            from .actor_attention import with_actor_indices
            public = with_actor_indices(public)
        inputs = (transfer_actor_batch(public, extras, device) if pack_inputs
                  else (public.to(device), extras.to(device)))
        logits, value = net.forward_infer(*inputs)
        if sampling_device is not None and torch.device(sampling_device) != logits.device:
            # Keep action sampling on the original rank's generator. Only logits
            # and values cross back; observations go straight to the compute GPU.
            start = time.monotonic()
            logits = logits.to(sampling_device, non_blocking=True)
            value = value.to(sampling_device, non_blocking=True)
            if transfer_stats is not None:
                transfer_stats["return_bytes"] += logits.nbytes + value.nbytes
                transfer_stats["return_submit_seconds"] += time.monotonic() - start
        dist = torch.distributions.Categorical(logits=logits.float(), validate_args=False)
        shaped = shaped_logits(dist.logits, idx, 1.0 if temperatures is None else float(temperatures[role]), boosts)
        behaviour = dist if shaped is None else torch.distributions.Categorical(logits=shaped, validate_args=False)
        chosen = behaviour.sample() if actions is None else torch.as_tensor(np.asarray(actions)[idx], device=logits.device)
        row_logp = dist.log_prob(chosen)
        row_mu = row_logp if behaviour is dist else behaviour.log_prob(chosen)
        scores = torch.stack((chosen.float(), row_logp, row_mu, value.float()))
        policy = dist.logits if distributions and role is Role.P else None
        if defer_outputs:
            deferred.append((idx, scores, policy))
        else:
            assign(idx, scores.cpu().numpy(), None if policy is None else policy.cpu().numpy())
    if deferred:
        # Leave C in flight while the host prepares P. Collect both roles and
        # the optional P exploration distribution in a single blocking D2H copy.
        parts = [tensor.reshape(-1) for _, s, p in deferred for tensor in (s, p) if tensor is not None]
        block = (parts[0] if len(parts) == 1 else torch.cat(parts)).cpu().numpy()
        start = 0
        for idx, scores, policy in deferred:
            stop = start + scores.numel()
            summary = block[start:stop].reshape(scores.shape)
            start = stop
            distribution = None
            if policy is not None:
                stop = start + policy.numel()
                distribution = block[start:stop].reshape(policy.shape)
                start = stop
            assign(idx, summary, distribution)
    return Scored(actions_out, logp, values, probabilities, roles, mu)


class Game(Trajectory):
    def __init__(self, mode, version, spec):
        super().__init__(mode, version, spec)
        self.unsent = []
        self.combat_metadata = {}
        self.public_deck = None
        self.run_metrics = Counter()
        self.offers = set()


def remember_combat(game, obs):
    """Engine restore does not send metadata again. A new Game owns a new cache."""
    key = (obs.act, obs.floor, int(obs.header[23]))
    if obs.extra and "combat" in obs.extra:
        game.combat_metadata[key] = obs.extra["combat"]
    return game.combat_metadata.get(key) if obs.in_combat else None


def make_rollout(game, after, pair, rank, cfg, *, boot=0.0, terminal=False, audit=False):
    start = game.seg0
    steps = tuple(replace(step, reward=float(reward))
                  for step, reward in zip(game.unsent, game.rewards[start:], strict=True))
    segment = Segment(game.gid, steps, boot, None if terminal else Role.P,
                      None if terminal else pair.version, terminal)
    obs = [step.obs for step in steps]
    values = [step.value for step in steps]
    rewards = [step.reward for step in steps]
    # sts2rl/actor.py:1448–1465 @ e1a0f3c
    aux = np.column_stack(combat_aux_labels(obs, after))
    future_mask, future = future_labels(obs, values, rewards, boot, after, cfg.fh_h)
    game.seg0 = len(game.obs)
    game.unsent.clear()
    return Rollout(
        frames=Ragged.from_obs(obs, np.full(len(obs), game.mode)), mode=game.mode,
        actions=np.array([s.action for s in steps], np.int64),
        routes=np.array([s.route for s in steps], np.int8),
        values=np.asarray(values, np.float32), rewards=np.asarray(rewards, np.float32),
        policy_logp=np.asarray(game.logp[start:], np.float32),
        behavior_logp=np.array([s.behavior_logp for s in steps], np.float32),
        forced=np.array([s.forced for s in steps], bool),
        versions=np.array([s.bundle_version for s in steps], np.int64),
        revisions=np.array([(s.c_revision, s.p_revision) for s in steps], np.int64),
        boot=segment.boot_value, boot_version=segment.boot_version, aux=aux,
        future_mask=future_mask, future=future, rank=rank, collector_epoch=pair.epoch,
        game_id=game.gid, start=start, terminal=terminal,
        win=bool(after.victory and not after.stuck) if terminal else False,
        stuck=bool(after.stuck) if terminal else False, slot=game.spec.get("slot"),
        boot_frame=Ragged.from_obs([after], np.array([game.mode])) if audit and not terminal else None,
        run_metrics={**game.run_metrics, "choices": dict(game.choices),
                     "deck_size": sum(game.public_deck.values()) if game.public_deck is not None else None,
                     "potions_wasted": game.pot_wasted, "win": int(bool(after.victory and not after.stuck))}
        if terminal and game.mode == Mode.RUN else None,
    )


def terminal_reward(cfg, t, final, boss1_shift=0.0):
    # sts2rl/actor.py:1482–1541 @ e1a0f3c, active Ironclad reward branches.
    # boss1_shift: the share of the act-3 first-boss reward that was withheld when that boss died and
    # is paid here instead, so the total for a completed run is unchanged (see RunConfig).
    win = bool(final.victory) and not final.stuck
    if t.mode == Mode.RUN:
        if win:
            t.rewards[-1] += cfg.victory_reward + cfg.act3_boss2_reward
            if boss1_shift:
                t.rewards[-1] += milestone_scale(cfg, t.version) * cfg.act3_boss_reward * boss1_shift
    elif t.spec.get("next_encounter"):
        if t.stage2 is None and int(getattr(final, "header", [0] * 24)[23]) >= 1:
            t.stage2 = len(t.obs)
        if win:
            t.rewards[-1] += cfg.win_reward + cfg.boss_win_bonus
        else:
            done = float(t.stage2 is not None)
            part = (boss_score(t, False, 1.0, first=t.stage2)
                    if t.stage2 is not None and t.stage2 < len(t.obs)
                    else 0.0 if t.stage2 is not None else boss_score(t, False, 1.0))
            t.rewards[-1] += cfg.lose_reward + cfg.boss_dmg_coef * (done + part) / 2
    else:
        if win and t.spec.get("slot") == "boss":
            t.rewards[-1] += cfg.boss_win_bonus
        is_boss = (t.spec.get("slot") == "boss" or t.spec.get("room") == "Boss"
                   or str(t.spec.get("encounter", "")).lower() == "boss")
        if is_boss and not win:
            t.rewards[-1] += cfg.boss_dmg_coef * boss_score(t, False, 1.0)
        t.rewards[-1] += (cfg.win_reward if win else cfg.lose_reward) + cfg.hp_coef * (final.hp - t.hp_start) / t.max_hp
    return win


def shapes_behaviour(config):
    """Does this config shape the draw itself, as opposed to overriding the action after it?

    The card lab is excluded on purpose: it replaces the action once the draw has happened and writes
    its own exact mu, so it composes with AD's forced exploration the way it always did. A temperature
    or an exploration boost instead changes the distribution that is drawn from, which is what
    explore_logmu cannot see.
    """
    return (config.card_explore.mode != "off"
            or any(getattr(config, f"{role}_temperature") != 1.0 for role in ("combat", "planner"))
            or any(getattr(config, f"{role}_temperature_schedule") for role in ("combat", "planner")))


def put(out, stop, message):
    while not stop.is_set():
        try:
            out.put(message, timeout=.25)
            return
        except queue.Full:
            pass


def run_actor(rank, config, settings, weights, out, stop):
    try:
        collect(rank, config, settings, weights, out, stop)
    except Exception:
        put(out, stop, ("fatal", rank, traceback.format_exc()))
    finally:
        out.cancel_join_thread()


def actor_reader(config, device, settings):
    def factory(config, role):
        if settings.get("actor_indices"):
            from .actor_attention import IndexedActorNet
            net = IndexedActorNet(config.model_config(role), role, seed=config.network(role).seed)
            net.fast = True
        else:
            net = actor_model(config, role)
        if settings.get("actor_reuse") and net.cfg.recycle:
            from .eval_acceleration import enable
            enable(net.eval(), reuse=True)
        return net

    graph_shapes = settings.get("actor_graph_shapes", 0)
    if settings.get("actor_compile"):
        from .actor_compile import CompiledActorReader
        return CompiledActorReader(config, device, factory, graph_shapes=graph_shapes, run_dir=settings["run_dir"],
                                   pack_inputs=settings.get("actor_pack", False))
    if graph_shapes:
        from .actor_graphs import BufferedGraphReader
        return BufferedGraphReader(config, device, factory, graph_shapes=graph_shapes)
    return PairReader(config, device, factory)


def collect(rank, config, settings, weights, out, stop):
    cfg = load()
    if config.reset != ResetConfig():
        raise ValueError("Only the approved format-29 reset flags are supported")
    if settings.get("cpus"):
        os.sched_setaffinity(0, settings["cpus"])
        # Verify on the actual host: Linux may silently intersect the requested mask with its cpuset.
        if settings["device"] == "cpu" and os.sched_getaffinity(0) != set(settings["cpus"]):
            raise ValueError(f"Host restricted CPU actor {rank}'s configured affinity")
    torch.set_num_threads(settings["threads"])
    use_tf32()
    root = Path(settings["run_dir"])
    root.mkdir(parents=True, exist_ok=True)
    device = torch.device(settings["device"])
    pair = actor_reader(config, device, settings)
    loan = None
    if gate := settings.get("_borrow_gate"):
        from .gpu_lease import ActorLoan
        loan = ActorLoan(gate, rank, actor_reader(config, torch.device(gate.device), settings), device)
    seen_errors = 0
    first_bundle_start = time.monotonic()
    while not stop.is_set() and not pair.refresh(weights):
        if pair.load_errors > seen_errors:
            seen_errors = pair.load_errors
            put(out, stop, ("load_error", rank, pair.last_error))
        time.sleep(.2)
    if stop.is_set():
        return

    if settings.get("actor_compile"):
        pair.prewarm(stop)
    if settings.get("audit_placement"):
        append(root / "placement.jsonl", {"group": "actor", "rank": rank, "pid": os.getpid(),
               "threads": torch.get_num_threads(),
               "devices": [str(n.hl_beta.device) for n in pair.models.values()]})
    first_bundle_seconds = time.monotonic() - first_bundle_start

    # sts2rl/actor.py:604–617 @ e1a0f3c
    seed = (cfg.seed * 1000 + rank + pair.epoch * 1_000_000) % (2**32)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    catalog = Catalog()
    vocab = catalog.vocab
    cur = CombatCurriculum(catalog, CurriculumConfig.for_character(cfg.character), seed=seed)
    w = np.asarray(config.boss_act_probs or cfg.boss_act_probs, dtype=float)
    cur.boss_act_probs = tuple(w / w.sum())
    cur.loss_power = cfg.boss_loss_power
    cur.pq_weight, cur.pq_power, cur.pq_drop, cur.pq_mix = cfg.boss_pq_weight, cfg.boss_pq_power, cfg.boss_pq_drop, cfg.boss_pq_mix
    pools = SnapshotPools(cfg.snapshot_pool)
    # Keep AD curriculum RNG draws for the disabled solver branch.
    solver = SolverPool(replace(cfg, run_dir=str(root)), rank)
    explore = {k: float(v) for k, v in cfg.explore_probs.items() if float(v) > 0}
    if explore and shapes_behaviour(config):
        # explore_logmu composes the swap over the policy's own probabilities. Under a sampling
        # temperature or an exploration boost the draw it composes over is a different distribution,
        # so its mu would be wrong in a way nothing downstream can detect. Refuse at start-up.
        raise ValueError("AD forced exploration (explore_probs) cannot be combined with a behaviour "
                         "sampling temperature or the card-explore floor")
    scoring_options = dict(pack_inputs=settings.get("actor_pack", False),
                           defer_outputs=settings.get("actor_defer_outputs", False))
    n = settings["envs_per_actor"]
    n_run = round(n * config.run_fraction)
    games, ready = {}, {}
    audit = settings.get("audit", False)
    counts = [0, 0]
    queue_seconds = reload_seconds = 0.
    reloads = 0
    tally = CardTally(root / f"cards-{rank}.jsonl", rank, float(os.environ.get("BPRL_CARD_TALLY_SECONDS", 900)))
    lab = CardLab(config.card_lab, catalog, rng,
                  log=lambda message, **_: put(out, stop, ("lab", rank, message)))
    if lab.mode != "off" and rank == 0:
        put(out, stop, ("lab", rank, f"Card lab active: {lab.status()}"))
    explorer = CardExplore(config.card_explore, catalog,
                           log=lambda message, **_: put(out, stop, ("explore", rank, message)))
    if explorer.mode != "off" and rank == 0:
        put(out, stop, ("explore", rank, f"Card explore floor active: {explorer.status()}"))

    def emit(message):
        nonlocal queue_seconds
        start = time.monotonic()
        put(out, stop, message)
        elapsed = time.monotonic() - start
        queue_seconds += elapsed
        if settings.get("feed_trace") and elapsed >= .005:
            with (root / f"wait-{rank}.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"end": time.time(), "seconds": elapsed}) + "\n")

    record_every = 5 if settings.get("count_raw") else None
    next_count = time.monotonic()
    explore_every = float(os.environ.get("BPRL_CARD_EXPLORE_SECONDS", 900))
    explore_at = time.monotonic() + explore_every

    def record_count():
        row = {"time": time.time(), "rank": rank, "C": counts[0], "P": counts[1],
               "first_bundle_seconds": first_bundle_seconds, "queue_seconds": queue_seconds,
               "reload_seconds": reload_seconds, "reloads": reloads}
        if settings.get("actor_graph_shapes") or settings.get("actor_compile"):
            row.update(pair.graph_metrics())
        with (root / f"raw-{rank}.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        if settings.get("live_metrics"):
            try:
                out.put_nowait(("actor_stats", rank, row))
            except queue.Full:
                pass
    flags = {**vars(config.reset), "obs_format": config.obs_format, **cfg.cut_flags()}

    def start(i):
        # sts2rl/actor.py:688–718,730–743 @ e1a0f3c
        plan = None
        if i < n_run:
            mode = Mode.RUN
            spec = {"character": config.character, "ascension": config.ascension,
                    "seed": f"R{rank}_{int(rng.integers(1 << 40))}"}
            req = {"op": "reset", "mode": "run", **spec, **flags}
            plan = lab.plan(pair.version)
            if plan is not None and not lab.decorate(plan, req, spec):
                plan = None
        else:
            mode = Mode.COMBAT
            spec = cur.sample(pair.progress, config.boss_fraction, pools, cfg.boss_real_share,
                              tuple(config.act_fractions) or (cfg.act1_fraction, cfg.act2_fraction, cfg.act3_fraction),
                              cfg.probe_share,
                              tuple(config.act_elite_shares) or (cfg.act1_elite_share, cfg.act2_elite_share, cfg.act3_elite_share),
                              solver, cfg.solver_share, config.mix_fraction, cfg.mix_elite_share,
                              cfg.second_boss_share, cfg.boss_chain_share)
            spec.pop("_view", None)
            spec.pop("_pv", None)
            req = {"op": "reset", "mode": "combat", "spec": spec, **flags}
        t = games[i] = Game(mode, pair.version, spec)
        t.lab = plan
        t.req = req
        env.send(i, req)

    def tape(t, reason, detail=""):
        # sts2rl/actor.py:747–757 @ e1a0f3c
        record = {"rank": rank, "game_id": t.gid, "version": t.version, "reason": reason,
                  "detail": detail[:500], "act": int(t.act), "floor": int(t.floor),
                  "recent": [o.decision.name for o in t.obs[-30:]], "req": t.req, "actions": t.actions}
        try:
            with (root / f"stuck-{rank}.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"Actor {rank} failed to write a replay tape: {exc}", flush=True)

    def finish(i, t, final):
        if t.unsent:
# The game's own version, not the live one: the milestone was withheld at t.version, so the
            # deferred half must be paid at the same share or a game spanning a schedule change would
            # not conserve its total.
            win = terminal_reward(cfg, t, final, config.boss1_shift_at(t.version))
            emit(("rollout", rank,
                             make_rollout(t, final, pair, rank, cfg, terminal=True, audit=audit)))
            # sts2rl/actor.py:772–782 @ e1a0f3c
            if t.mode == Mode.COMBAT and not final.stuck:
                if t.spec.get("next_encounter"):
                    cur.record(("chain", t.spec["encounter"], t.spec["next_encounter"]), win)
                elif t.spec.get("second"):
                    cur.record(("b2", t.spec["encounter"]), win)
        if t.mode == Mode.RUN:   # after terminal_reward: the tally sums the finished t.rewards
            tally.finish(t, final, pair.version, getattr(t, "lab", None))
        start(i)

    def receive(i, o):
        t = games[i]
        # sts2rl/actor.py:785–797 @ e1a0f3c
        if isinstance(o, EngineError):
            tape(t, "engine_error", str(o))
            emit(("engine_error", rank, str(o).splitlines()[0][:500]))
            start(i)
            return
        if int(o.header[0]) != config.obs_format:
            raise ValueError(f"Expected format {config.obs_format}, received {o.header[0]}")
        route(t.mode, int(o.header[1]), o.in_combat)
        combat = remember_combat(t, o)
        if t.mode == Mode.RUN:
            # sts2rl/actor.py:798–815,828–853,884–923 @ e1a0f3c
            if not o.in_combat:
                deck = (o.tok_ints[:, 0] == TokenKind.CARD) & (o.tok_ints[:, 2] == Zone.DECK)
                if deck.any():
                    ids = o.tok_ints[deck, 1].tolist()
                    upgraded = (o.tok_feats[deck, 3] > 0).tolist()
                    cards = Counter(zip(ids, upgraded))
                    if t.public_deck is not None:
                        lost, added = t.public_deck - cards, cards - t.public_deck
                        upgraded_n = sum(min(n, added.get((card, True), 0)) for (card, up), n in lost.items() if not up)
                        t.run_metrics["upgrades"] += upgraded_n
                        t.run_metrics["removed"] += sum(lost.values()) - upgraded_n
                    tally.deck(t, cards, t.public_deck)
                    t.public_deck = cards
                lab.check_deck(getattr(t, "lab", None), o)
            extra = o.extra or {}
            if "act_start" in extra:
                lab.remember_act_start(extra)
            if "combat" in extra:
                t.room, t.fight0 = combat["room"], len(t.obs)
                t.cb_key = f"{combat['act']}:{combat['room']}:{combat['encounter']}"
            if "snapshot" in extra:
                t.snap, t.view, t.snap_n = extra["snapshot"], deck_view(o), len(t.obs)
                if rng.random() < cfg.probe_prob:
                    pools.add_probe(o.act, t.snap, t.view)
            elif "combat" in extra and t.snap and len(t.obs) == t.snap_n + 1:
                prefix = f"{combat['act']}:"
                second = combat["room"] == "Boss" and any(b[0].startswith(prefix) for b in t.bosses)
                nxt = vocab[int(o.header[17])] if combat["room"] == "Boss" and not second and 0 < int(o.header[17]) < len(vocab) else None
                prev = next((b[0].split(":", 1)[1] for b in t.bosses if b[0].startswith(prefix)), None) if second else None
                entry = pools.add(combat, t.snap, t.view, second=second, next_encounter=nxt, prev_encounter=prev)
                t.pq_entry = entry if cfg.boss_pq_weight and nxt else None

        if t.hp_start is None:
            t.hp_start, t.max_hp, t.floor = o.hp, max(1, o.max_hp), o.floor
        elif t.mode == Mode.RUN:
            if t.room is not None and (not o.in_combat or o.done):
                if t.room == "Boss" and not o.stuck:
                    act, _, enc = t.cb_key.split(":", 2)
                    t.bosses.append([f"{act}:{enc}", not o.done or o.victory])
                    if act == "2" and not o.done and sum(b[0].startswith("2:") for b in t.bosses) == 1:
                        # Pay only the share that was not deferred to the end of the run; the rest is
                        # added to the victory reward in terminal_reward, so a completed run is worth
                        # exactly what it was worth before.
                        kept = 1.0 - config.boss1_shift_at(t.version)
                        t.rewards[-1] += milestone_scale(cfg, t.version) * cfg.act3_boss_reward * kept
                t.room = None
            if o.floor > t.floor:
                t.rewards[-1] += milestone_scale(cfg, t.version) * cfg.floor_reward * (o.floor - t.floor)
                t.floor = o.floor
            for act in range(t.act + 1, o.act + 1):
                reward = {1: cfg.act1_boss_reward, 2: cfg.act2_boss_reward}.get(act, 0.0)
                t.rewards[-1] += milestone_scale(cfg, t.version) * reward
        t.act = o.act
        if t.mode == Mode.RUN:
            settle_discards(cfg, t, o, o.done or o.stuck or o.num_actions == 0 or o.decision == DecisionKind.MAP)

        # sts2rl/actor.py:923–939 @ e1a0f3c
        if o.done or o.stuck or o.num_actions == 0:
            if o.stuck:
                tape(t, "engine_stuck")
            finish(i, t, o)
        elif (len(t.obs) >= (cfg.max_steps_run if t.mode == Mode.RUN else cfg.max_steps_combat)
              or t.mode == Mode.RUN and t.room is not None and len(t.obs) - t.fight0 >= cfg.max_steps_fight):
            tape(t, "step_cap")
            finish(i, t, SimpleNamespace(victory=False, stuck=True, hp=o.hp, floor=o.floor, act=o.act))
        else:
            ready[i] = o

    if record_every:
        record_count()
    with (root / f"engine-{rank}.log").open("ab") as engine_log:
        env = VecEnv(n, dll=Path(settings["dll"]), log=engine_log, engine=cfg.engine)
        try:
            for i in range(n):
                start(i)
            reload_at = time.monotonic() + 1
            # sts2rl/actor.py:970–986 @ e1a0f3c
            while not stop.is_set():
                for i, o in env.recv_ready(timeout=.5):
                    receive(i, o)
                deadline = time.monotonic() + cfg.infer_wait_ms / 1000
                while ready and env.pending and time.monotonic() < deadline:
                    for i, o in env.recv_ready(timeout=max(0.0, deadline - time.monotonic())):
                        receive(i, o)
                if time.monotonic() >= reload_at:
                    load_start = time.monotonic()
                    if pair.refresh(weights):
                        reload_seconds += time.monotonic() - load_start
                        reloads += 1
                    reload_at = time.monotonic() + 1
                    if pair.load_errors > seen_errors:
                        seen_errors = pair.load_errors
                        emit(("load_error", rank, pair.last_error))
                tally.maybe_flush()
                # The floor is a feedback loop: without its factors in the log nobody can tell a card
                # that stopped needing help from a card the boost never reached.
                if explorer.mode != "off" and rank == 0 and time.monotonic() >= explore_at:
                    explore_at = time.monotonic() + explore_every
                    emit(("explore", rank, f"Card explore floor: {explorer.status()}"))
                if record_every and time.monotonic() >= next_count:
                    record_count()
                    next_count = time.monotonic() + record_every
                if not ready:
                    continue
                ids = list(ready)
                obs = [ready[i] for i in ids]
                modes = [games[i].mode for i in ids]
                ready.clear()
                # Both knobs shape the behaviour policy before the draw: the boost is built from the
                # candidate rows alone, the temperature from the collecting bundle version.
                boosts = explorer.boosts(obs, modes)
                scoring_options.update(distributions=bool(explore) or lab.mode == "forced" or tally.want_probs,
                                       temperatures={role: config.temperature(role, pair.version) for role in Role},
                                       boosts=boosts)
                scores = loan.try_score(score_ready, pair, weights, obs, modes, scoring_options) if loan else None
                if scores is None:
                    scores = score_ready(pair.models, obs, modes, device, **scoring_options)
                for k, i in enumerate(ids):
                    o, t = obs[k], games[i]
                    role = Role(scores.routes[k])
                    action, logp, value = int(scores.actions[k]), float(scores.logp[k]), float(scores.values[k])
                    # logp is the target policy at temperature 1; mu is the shaped distribution the
                    # action was drawn from. They are the same float whenever no knob is on.
                    mu, forced = float(scores.mu[k]), False
                    # sts2rl/actor.py:1016–1030 @ e1a0f3c
                    if role is Role.P and explore and (cfg.explore_until is None or pair.version < cfg.explore_until):
                        rule = explore_spec(o, vocab, explore, cfg.explore_temper)
                        if rule is not None:
                            lp = scores.distributions[k]
                            pi = np.exp(lp.astype(np.float64))
                            choice = explore_choice(o, action, vocab, explore, rng, rule, pi)
                            if choice is not None:
                                action, forced = int(choice[1]), True
                                logp = float(lp[action])
                            # The swap composes over the draw, so this mu is only right while the
                            # draw is the policy itself; shapes_behaviour() refuses the mix above.
                            mu = min(0.0, explore_logmu(pi, action, rule))
                    # sts2rl/actor.py:1191–1201,1233–1234 @ e1a0f3c
                    if (t.mode == Mode.RUN and role is Role.P and o.decision == DecisionKind.CARD_REWARD
                            and getattr(t, "lab", None) is not None):
                        swap = lab.force(t.lab, o, action)
                        if swap is not None:
                            # A forced pick replaces the draw outright, so whatever the exploration
                            # floor did to this slate no longer describes it: mu is overwritten here
                            # and the slate is kept out of the floor's rate below.
                            # The lab takes this card with probability 1 given the game's plan, so the
                            # behaviour log-probability is log(1) = 0 and the learner's pi_old/mu weight
                            # comes out as pi_old(a), a deliberately tiny gradient. Writing mu = logp
                            # here instead would claim the policy chose it and hand a forced pick the
                            # full weight of an on-policy one, which is the bias decoupling removes.
                            lp = scores.distributions[k]
                            action, forced = int(swap), True
                            logp, mu = float(lp[action]), 0.0
                    if t.mode == Mode.RUN and o.decision == DecisionKind.MAP and len(t.unsent) >= cfg.run_segment_steps:
                        if role is not Role.P:
                            raise ValueError("Run MAP bootstrap must be owned by P")
                        emit(("rollout", rank, make_rollout(t, o, pair, rank, cfg, boot=value, audit=audit)))
                    if t.stage2 is None and t.spec.get("next_encounter") and int(o.header[23]) >= 1:
                        t.stage2 = len(t.obs)
                    if t.pq_entry is not None:
                        t.pq_entry["v"], t.pq_entry = value, None
                    t.obs.append(o)
                    t.actions.append(action)
                    t.logp.append(logp)
                    t.rewards.append(0.0)
                    t.unsent.append(Step(o, action, 0.0, role, value, role, mu, pair.version, *pair.revisions, forced))
                    if t.mode == Mode.RUN:
                        kind = o.cand_ints[action, 0]
                        t.run_metrics["potions_used"] += int(kind == ActionKind.USE_POTION)
                        t.run_metrics["potions_discarded"] += int(kind == ActionKind.DISCARD_POTION)
                        if role is Role.C:
                            tally.hand_step(t, o, action)
                        if role is Role.P:
                            t.choices[choice_key(o, action, vocab)] += 1
                            if o.decision == DecisionKind.CARD_REWARD:
                                tally.reward(t, o, action, scores.distributions[k], len(t.rewards) - 1, value)
                                # After both forcing blocks: `action` is the one that was played.
                                explorer.observe(o, t.mode, action, boosts[k] if boosts else None, forced)
                            offer = relic_offer(o, action, vocab)
                            if offer:
                                for name in offer[0]:
                                    key = (int(o.floor), name)
                                    if key not in t.offers:
                                        t.offers.add(key)
                                        t.run_metrics["relic_offers"] += 1
                                t.run_metrics["relic_picks"] += int(offer[2] is not None)
                            elif o.decision == DecisionKind.SHOP and cand_name(o, action, vocab).startswith("RELIC."):
                                t.run_metrics["relic_picks"] += 1
                    if t.mode == Mode.RUN and o.cand_ints[action, 0] == ActionKind.DISCARD_POTION:
                        t.pot_pending.append(len(t.obs) - 1)
                    env.send_step(i, action)
                    counts[int(role)] += 1
        finally:
            tally.maybe_flush(force=True)
            env.close()
            if record_every:
                record_count()
