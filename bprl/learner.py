"""One learner, two independent PPO updates, one shared return timeline."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import islice
import math
import random

import numpy as np
import torch
import torch.nn.functional as F

from sts2rl.features import Ragged
from sts2rl.train import guarded_step, hl_target

from . import checkpoint, metrics, returns
from .batches import collate_role
from .ironclad import load
from .model import RoutePolicyValueNet
from .optim import build_optimizers
from .routing import Mode, Role
from .training_io import ordered_prepare, select_frames, stage_learner_batch

MAX_DUMPS = 5
MAX_CONSECUTIVE_SKIPS = 3


def hl_constants(net, sigma):
    edges = net.hl_edges.detach().cpu()
    return float(edges[0]), float(edges[-1]), sigma * float(edges[1] - edges[0]) * 2 ** 0.5


def behaviour_weight(batch, config):
    """Truncated importance weight pi_old/mu of the distribution that actually drew the action.

    `mu` is the behaviour log-probability (temperature, the exploration floor, a forced pick) and
    `logp` is the collecting network's own log-probability, so this weight carries the whole
    off-policy correction and nothing of the trust region. It is data, never part of the objective,
    so it carries no gradient.

    `mu` can legitimately be -inf for an action the behaviour distribution had crushed to zero
    probability, and two -inf terms subtract to nan. Clamp the exponent at the truncation level
    before exponentiating, so an infinite difference lands exactly on behaviour_clip, and zero any
    row whose weight still comes out nonfinite: a nonfinite weight would poison the whole minibatch,
    cost an optimizer step and count towards MAX_CONSECUTIVE_SKIPS.
    """
    with torch.no_grad():
        delta = batch["logp"] - batch["mu"]
        w = torch.exp(delta.clamp(max=math.log(config.behaviour_clip))).clamp(max=config.behaviour_clip)
        return torch.where(torch.isfinite(w), w, torch.zeros_like(w))


def objective(net, public, logits, value, ex, batch, config, options, future_sd, hl_bounds=None, *, version=0, entropy_coef=None):
    # sts2rl/train.py:1251–1296,1387–1389 @ e1a0f3c, active Ironclad loss.
    logits, value = logits.float(), value.float()
    action = batch["action"]
    ret = batch["ret"]
    dist = torch.distributions.Categorical(logits=logits, validate_args=False)
    lp = dist.log_prob(action)
    adv = batch["adv"]
    # Always available as a diagnostic; only the decoupled objective below actually applies it.
    w = behaviour_weight(batch, config)
    if config.decoupled_ppo:
        # The single ratio exp(lp - mu) conflated two different things. rho is the trust region:
        # how far the target policy has moved from the network that collected the step, and the only
        # thing the PPO clip should bite on. w is the off-policy correction for the behaviour
        # distribution, truncated above at behaviour_clip the way IMPALA truncates rho-bar, so one
        # action the collecting network found unlikely cannot dominate a minibatch.
        rho = torch.exp(lp - batch["logp"])
        surrogate = -(w * torch.minimum(rho * adv, rho.clamp(1 - config.clip, 1 + config.clip) * adv))
        # With a correct w every row is usable, including the card lab's forced picks, so the old
        # exclusion below is both unnecessary and wrong: the weight, not an exclusion, is what makes
        # an off-policy pick an unbiased sample, and dropping the row threw away real evidence about
        # the card while leaving the gradient one-sided for every other boosted action.
        policy = surrogate.mean()
    else:
        ratio = torch.exp(lp - batch["mu"])
        surrogate = -torch.minimum(ratio * adv, ratio.clamp(1 - config.clip, 1 + config.clip) * adv)
        if config.card_lab.mode == "forced":
            # A pick the card lab forced is off-policy by construction and its importance ratio sits far
            # below the clip floor, where negative advantages are clipped away and positive ones are not.
            # Keeping it out of the policy term leaves the measured pick rate an honest read of P, while
            # the step still trains the value heads and still cuts the advantage chain (returns.py).
            keep_rows = (~batch["forced"]).float()
            policy = (surrogate * keep_rows).sum() / keep_rows.sum().clamp(min=1)
        else:
            policy = surrogate.mean()
    # This mixed-value MSE is telemetry and contributes no gradient to PPO.
    value_mse = F.mse_loss(value.detach() if hl_bounds is not None else value, ret)
    value_scalar = F.mse_loss(ex["v_scalar"].float(), ret)
    if hl_bounds is None:
        target = hl_target(ret, net.hl_edges, options.hl_sigma)
    else:
        # Same HL-Gauss operations as AD, with immutable scalar bounds on the host.
        low, high, scale = hl_bounds
        cdf = torch.special.erf((net.hl_edges[None, :] - ret.clamp(low, high)[:, None]) / scale)
        bins = cdf[:, 1:] - cdf[:, :-1]
        target = bins / bins.sum(-1, keepdim=True).clamp(min=1e-12)
    hl = -(target * F.log_softmax(ex["hl_logits"].float(), -1)).sum(-1).mean()
    entropy_rows = dist.entropy()
    entropy = entropy_rows.mean()
    # The coefficient may follow a schedule over bundle versions; with no schedule configured
    # entropy_at returns NetworkConfig.entropy_coef unchanged.
    if entropy_coef is None:
        entropy_coef = config.entropy_at(net.role, version)
    loss = policy + options.vf_coef * (value_scalar + options.hl_coef * hl) - entropy_coef * entropy
    terms = {"policy": policy, "value": value_mse, "value_scalar": value_scalar, "hl": hl, "entropy": entropy}
    if net.role is Role.C:
        am, win, hp = batch["aux"].T
        count = am.sum().clamp(min=1)
        aux = ex["aux"].float()
        aw = (F.binary_cross_entropy_with_logits(aux[:, 0], win, reduction="none") * am).sum() / count
        ah = (((aux[:, 1] - hp) ** 2) * am).sum() / count
        loss = loss + options.aux_coef * (aw + options.aux_hp_w * ah)
        device = action.device
        cand_step, cand_slot = public["cand_step"], public["cand_slot"]
        mapping = torch.full(logits.shape, -1, dtype=torch.long, device=device)
        mapping[cand_step, cand_slot] = torch.arange(len(cand_step), device=device)
        rows = mapping.gather(1, action[:, None]).squeeze(1)
        mask = batch["future_mask"] * (rows >= 0).float()
        count = mask.sum().clamp(min=1)
        pred = ex["fh"].float()[rows.clamp(min=0)]
        labels = batch["future"]
        with torch.no_grad():
            mean = (labels * mask[:, None]).sum(0) / count
            sd = (((labels - mean) ** 2 * mask[:, None]).sum(0) / count).sqrt().clamp(min=1e-3)
            weight = .01 * (mask.sum() > 16).float()
            future_sd.mul_(1.0 - weight).add_(weight * sd)
        fh = ((((pred - labels) / future_sd) ** 2).mean(1) * mask).sum() / count
        loss = loss + options.fh_coef * fh
        terms.update(aux_win=aw, aux_hp=ah, future=fh)

    with torch.no_grad():
        delta = lp - batch["logp"]
        keep = (~batch["forced"]).float()
        terms["entropy_rows"] = entropy_rows.detach()
        terms["kl"] = ((delta.exp() - 1 - delta) * keep).sum() / keep.sum().clamp(min=1)
        terms["behaviour_weight_mean"] = w.mean()
        terms["behaviour_weight_min"] = w.amin()
        # Share of rows the behaviour policy actually moved away from the collecting network.
        terms["behaviour_rows"] = (batch["logp"] != batch["mu"]).float().mean()
    return loss, terms


@dataclass
class NetworkState:
    model: RoutePolicyValueNet
    optim: object
    ema: dict
    revision: int = 0
    optimizer_steps: int = 0


def compiled_minibatch(net):
    forward = net.compile_for_learner()

    def run(public, extra):
        # The format fixes the features per action. Its width can coincide with
        # the current batch's maximum core-token count, which changes each batch.
        torch._dynamo.mark_static(public["cand_feats"], 1)
        return forward(public, extra)

    return run


class Learner:
    def __init__(self, config, *, prepare_workers=0, shared_indices=False, compile_loss=False, feature_cache=False, cache_on_device=False,
                 transfer_overlap=False, compact_refs=False, learner_recycle_reuse=False):
        if compact_refs and not (config.learner_fast and config.learner_direct_flash):
            raise ValueError("Compact candidate references require packed DirectFlash training")
        self.compact_refs = compact_refs
        self.feature_cache = feature_cache
        if cache_on_device and not feature_cache:
            raise ValueError("Device feature storage requires feature_cache")
        self.cache_on_device = cache_on_device
        if prepare_workers not in (0, 1, 2):
            raise ValueError("prepare_workers must be 0, 1 or 2")
        if transfer_overlap and (prepare_workers != 1 or any(
                torch.device(config.network(r).device).type != "cuda" for r in Role)):
            raise ValueError("Overlapped transfer requires one CPU preparation worker and CUDA")
        self.transfer_overlap = transfer_overlap
        self.prepare_workers = prepare_workers
        self.select = select_frames if shared_indices else Ragged.select
        self.loss = torch.compile(objective, dynamic=True, fullgraph=True) if compile_loss else objective
        self.hl_bounds = {}
        self.config = config
        self.ad = load()
        # Nonfinite handling after AD DR 173: keep up to MAX_DUMPS offending
        # minibatches for offline diagnosis, and stop on persistent skips.
        self.dump_dir = None
        self.dumps = 0
        self.consecutive_skips = {role: 0 for role in Role}
        self.version = self.total_steps = self.collector_epoch = 0
        self.progress = self.ad.progress_init
        self.networks = {}
        self.forwards = {}
        random.seed(self.ad.seed)
        np.random.seed(self.ad.seed)
        torch.manual_seed(self.ad.seed)
        for role in Role:
            settings = config.network(role)
            network_class = RoutePolicyValueNet
            if learner_recycle_reuse and role is Role.C:
                from .learner_recycle import RecycleBaseLearnerNet
                network_class = RecycleBaseLearnerNet
            net = network_class.from_config(config, role).to(settings.device)
            self.hl_bounds[role] = hl_constants(net, self.ad.hl_sigma) if compile_loss else None
            net.fast = config.learner_fast
            device = torch.device(settings.device)
            if config.learner_direct_flash:
                if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:
                    raise ValueError("DirectFlashVarlen requires a CUDA GPU with SM 8.0 or newer")
                from .flash_varlen import encoder_forward, packed_attention
                net.direct_flash = packed_attention
                net.flash_encoder = encoder_forward(net, config.learner_flash_encoder_compile)
            # sts2rl/train.py:645–647 @ e1a0f3c. Compile the minibatch forward
            # only. Keep the real module for the optimizer, EMA and artifacts.
            self.forwards[role] = (compiled_minibatch(net)
                                   if config.learner_compile and device.type == "cuda" else net.forward_all)
            optim = build_optimizers(net, settings)
            optim.adam.muon = optim.muon  # Adapter for AD's guarded_step.
            ema = {key: item.detach().float().clone() for key, item in net.state_dict().items() if item.is_floating_point()}
            self.networks[role] = NetworkState(net, optim, ema)
        self.future_sd = torch.ones(5, device=config.combat.device)

    def training_state(self):
        return {
            "total_steps": self.total_steps,
            "future_sd": self.future_sd,
            "rng": checkpoint.rng_state(),
            "networks": {role.name: {
                "adam": n.optim.adam.state_dict(), "muon": n.optim.muon.state_dict(),
                "future": n.optim.future_adam.state_dict() if n.optim.future_adam is not None else None,
                "optimizer_steps": n.optimizer_steps,
            } for role, n in self.networks.items()},
        }

    def restore(self, path):
        data = checkpoint.check_checkpoint(path, self.config)
        extra = data["learner"]
        for role, n in self.networks.items():
            saved = data["roles"][role.name]
            opt = extra["networks"][role.name]
            n.model.load_state_dict(saved["state"], strict=True)
            n.optim.adam.load_state_dict(opt["adam"])
            restored = n.optim.muon.load_state_dict(opt["muon"])
            if restored != len(n.optim.muon.buf):
                raise ValueError(f"Incomplete Muon state for {role.name}")
            n.optim.muon.lr = opt["muon"]["lr"]
            if n.optim.future_adam is not None:
                n.optim.future_adam.load_state_dict(opt["future"])
            n.ema = {key: value.to(n.model.hl_beta.device) for key, value in saved["ema"].items()}
            n.revision = saved["revision"]
            n.optimizer_steps = opt["optimizer_steps"]
        self.version, self.progress = data["bundle_version"], data["progress"]
        self.collector_epoch = data["collector_epoch"] + 1
        self.total_steps = extra["total_steps"]
        self.future_sd.copy_(extra["future_sd"])
        checkpoint.restore_rng(extra["rng"])

    def publish(self, path):
        checkpoint.save(path, checkpoint.actor_bundle(self))

    def check_finite(self):
        """Raise if any parameter is nonfinite (AD DR 173). One device sync per network."""
        for role, net in self.networks.items():
            params = list(net.model.parameters())
            if not bool(torch.stack([torch.isfinite(p).all() for p in params]).all()):
                bad = [name for name, p in net.model.named_parameters() if not bool(torch.isfinite(p).all())]
                raise FloatingPointError(f"Nonfinite {role.name} parameters after version {self.version}: {bad[:5]}")

    def _dump_nonfinite(self, role, epoch, group, frames, batch, net, norms):
        """Save the skipped minibatch with the weights it was computed from (AD's nan_batches/)."""
        if self.dump_dir is None or self.dumps >= MAX_DUMPS:
            return
        ix = np.concatenate(group)
        data = {"version": self.version, "role": role.name, "epoch": epoch,
                "minibatches": [np.asarray(i) for i in group], "frames": frames.select(ix),
                "rows": {key: np.asarray(val)[ix] for key, val in batch.items()},
                "future_sd": None if norms is None else norms.detach().cpu(),
                # Parameters are unchanged by the skipped step, so these are the weights that produced it.
                "state": {k: v.detach().cpu() for k, v in net.model.state_dict().items()}}
        self.dump_dir.mkdir(parents=True, exist_ok=True)
        try:
            checkpoint.save(self.dump_dir / f"v{self.version:010d}-{role.name}-e{epoch}-{self.dumps}.pt", data)
            self.dumps += 1
        except OSError as exc:
            print(f"Nonfinite batch dump failed: {exc}", flush=True)

    def fresh(self, segment):
        return segment.fresh(self.version, self.ad.max_policy_lag, self.ad.long_keep_steps)

    def update(self, segments):
        if not segments or any(s.collector_epoch != self.collector_epoch for s in segments):
            raise ValueError("An update requires segments from the current collection epoch")
        targets = returns.compute_targets(
            [s.timeline() for s in segments],
            returns.ReturnSettings(self.config.gamma, self.config.lam, self.config.macro_lam,
                                   act3_chain_cut=self.config.act3_chain_cut),
        )
        fresh = [self.fresh(s) for s in segments]
        info = {"source": {}, "fight_end": targets.fight_end, **metrics.segment_summary(segments)}
        for s, keep in zip(segments, fresh, strict=True):
            source = "remote" if s.rank >= 100 else "local"
            for role in Role:
                rows = s.routes == role
                entry = info["source"].setdefault(source, {}).setdefault(role.name, {"received": 0, "fresh": 0, "long_kept": 0})
                entry["received"] += int(rows.sum())
                entry["fresh"] += int((rows & keep).sum())
                entry["long_kept"] += int((rows & keep & (self.version - s.versions > self.ad.max_policy_lag)).sum())
        with ThreadPoolExecutor(self.prepare_workers) if self.prepare_workers else nullcontext() as pool:
            for role in Role:
                stats = self._update_role(role, segments, targets, fresh, pool)
                stats["long_kept"] = sum(rows[role.name]["long_kept"] for rows in info["source"].values())
                info[role.name.lower()] = stats
        # AD DR 173: never publish or keep training nonfinite weights.
        self.check_finite()
        # sts2rl/train.py:1535–1546 @ e1a0f3c
        practice = [s.win for s in segments if s.terminal and s.mode == Mode.COMBAT and s.slot is None]
        if practice:
            win_rate = np.mean(practice)
            if win_rate > self.ad.progress_up_winrate:
                self.progress = min(1.0, self.progress + self.ad.progress_step)
            elif win_rate < self.ad.progress_down_winrate:
                self.progress = max(0.0, self.progress - self.ad.progress_step)
        self.version += 1
        self.total_steps += sum(info[r]["used"] for r in ("c", "p"))
        return info

    def _update_role(self, role, segments, targets, fresh, pool=None):
        net = self.networks[role]
        forward = self.forwards[role]
        cfg = self.config.network(role)
        device = torch.device(cfg.device)
        idx = [np.flatnonzero((s.routes == role) & m) for s, m in zip(segments, fresh, strict=True)]
        masks = [s.routes == role for s in segments]
        received = sum(int(m.sum()) for m in masks)
        count = sum(len(a) for a in idx)
        lag = np.concatenate([self.version - s.versions[m] for s, m in zip(segments, masks, strict=True)])
        own_lag = np.concatenate([net.revision - s.revisions[m, int(role)] for s, m in zip(segments, masks, strict=True)])
        optim = net.optim
        stats = {
            "received": received, "fresh": count, "used": count, "stale": received - count,
            "lag_histogram": {int(v): int(n) for v, n in zip(*np.unique(lag, return_counts=True))},
            "lag_mean": float(lag.mean()) if received else None,
            "revision_lag_mean": float(own_lag.mean()) if received else None,
            "adam_lr": optim.adam.param_groups[0]["lr"], "muon_lr": optim.muon.lr,
            "future_lr": optim.future_adam.param_groups[0]["lr"] if optim.future_adam is not None else None,
            "optimizer_steps": 0, "early_stop": None, "nonfinite_skips": 0, "revision": net.revision,
            "kl": None, "entropy": None, "ev": None, "grad_norm": None, "entropy_coef": None,
            "behaviour_weight_mean": None, "behaviour_weight_min": None, "behaviour_rows": None,
        }
        if not count:
            return metrics.skip(stats, "no_fresh_rows")

        parts = [(s, ix, adv, ret) for s, ix, adv, ret in zip(segments, idx, targets.adv, targets.ret, strict=True) if len(ix)]
        frames = Ragged.concat([self.select(s.frames, ix) for s, ix, _, _ in parts])
        fields = {"action": "actions", "mu": "behavior_logp", "logp": "policy_logp", "forced": "forced",
                  "aux": "aux", "future_mask": "future_mask", "future": "future"}
        batch = {key: np.concatenate([getattr(s, field)[ix] for s, ix, _, _ in parts]) for key, field in fields.items()}
        values = np.concatenate([s.values[ix] for s, ix, _, _ in parts])
        ret = batch["ret"] = np.concatenate([ret[ix] for _, ix, _, ret in parts])
        adv = np.concatenate([adv[ix] for _, ix, adv, _ in parts])
        # sts2rl/train.py:1150–1156 @ e1a0f3c
        batch["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
        if ret.var() > 0:
            stats["ev"] = float(1 - (ret - values).var() / ret.var())
        net.model.train()
        stats["value_groups"] = metrics.value_groups(frames, role, values, ret)
        choices = metrics.Choices(frames, device)
        stats["optimizer_steps_per_epoch"], stats["rows_per_step"] = [], []
        good_stats, grad_stats = [], []
        stats["early_stop"] = False
        # Evaluate the schedule once per role update. A scalar tensor keeps changing
        # values out of the compiled loss's Python guards.
        entropy_coef = self.config.entropy_at(role, self.version)
        entropy_arg = torch.tensor(entropy_coef, dtype=torch.float32, device=device)
        copy_stream = torch.cuda.Stream(device=device) if self.transfer_overlap else None

        cache = None
        if self.feature_cache and cfg.epochs > 1:
            from .feature_cache import RoleFeatureCache
            cache = RoleFeatureCache(frames, role, attend=cfg.macro_attend,
                                     dense_device=device if self.cache_on_device else None)

        def prepare(ix):
            if cache is None:
                public, extra = collate_role(self.select(frames, ix), role, attend=cfg.macro_attend,
                                             packed=self.config.learner_fast, compact_refs=self.compact_refs)
            else:
                public, extra = cache.batch(ix, packed=self.config.learner_fast, compact_refs=self.compact_refs)
            if copy_stream is not None:
                rows = {key: val[ix] for key, val in batch.items()}
                return stage_learner_batch(public, extra, rows, device, copy_stream)
            return public, extra

        # Resolved once per update, like the entropy coefficient: a Python float that changes per
        # version must not reach a compiled callable, and guarded_step is not compiled anyway.
        grad_cap = self.config.grad_norm_at(role, self.version, self.ad.max_grad_norm)

        for epoch in range(cfg.epochs):
            kl_epoch, epoch_rows = [], []
            order = np.random.permutation(count)
            indices = [order[k:k + cfg.minibatch] for k in range(0, count, cfg.minibatch)]
            minibatches = iter(indices)
            prepared = ordered_prepare(indices, prepare, pool, self.prepare_workers)
            # sts2rl/train.py:1359–1376,1420–1421 @ e1a0f3c
            while group := list(islice(minibatches, cfg.grad_accum)):
                optim.adam.zero_grad(set_to_none=True)
                for p in optim.muon.params:
                    p.grad = None
                if optim.future_adam is not None:
                    optim.future_adam.zero_grad(set_to_none=True)
                norms = self.future_sd.clone() if role is Role.C else None
                group_metrics = []
                for ix in group:
                    if copy_stream is not None:
                        public, extra, row = next(prepared).consume(device)
                    else:
                        public, extra = next(prepared)
                        public, extra = public.to(device), extra.to(device)
                        row = {key: torch.as_tensor(val[ix], device=device) for key, val in batch.items()}
                    with torch.autocast(device.type, dtype=torch.bfloat16,
                                        enabled=self.config.learner_bf16 and device.type == "cuda"):
                        logits, value, ex = forward(public, extra)
                    loss, terms = self.loss(net.model, public, logits, value, ex, row, self.config, self.ad,
                                            self.future_sd, self.hl_bounds[role], entropy_coef=entropy_arg)
                    if epoch == 0:
                        choices.record(ix, logits, terms["entropy_rows"])
                    (loss / len(group)).backward()
                    group_metrics.append(torch.stack((
                        terms["kl"], terms["entropy"], terms["behaviour_weight_mean"],
                        terms["behaviour_weight_min"], terms["behaviour_rows"])).detach())
                bad = guarded_step(net.model, optim.adam, grad_cap, optim.own_clip)
                if bool(bad):
                    stats["nonfinite_skips"] += 1
                    if norms is not None:
                        self.future_sd.copy_(norms)
                    self._dump_nonfinite(role, epoch, group, frames, batch, net, norms)
                    self.consecutive_skips[role] += 1
                    if self.consecutive_skips[role] >= MAX_CONSECUTIVE_SKIPS:
                        raise FloatingPointError(
                            f"{self.consecutive_skips[role]} consecutive nonfinite {role.name} optimizer steps (version {self.version})")
                    continue
                self.consecutive_skips[role] = 0
                if optim.future_adam is not None:
                    optim.future_adam.step()
                stats["optimizer_steps"] += 1
                epoch_rows.append(sum(len(ix) for ix in group))
                grad_stats.append(float(guarded_step.last_gn))
                good_stats.extend(group_metrics)
                kl_epoch.extend(value[0] for value in group_metrics)
            stats["rows_per_step"].append(epoch_rows)
            stats["optimizer_steps_per_epoch"].append(len(epoch_rows))
            if kl_epoch and float(torch.stack(kl_epoch).mean()) > 1.5 * cfg.target_kl:
                stats["early_stop"] = True
                break
        stats["epochs_run"] = len(stats["optimizer_steps_per_epoch"])
        stats["choices"] = choices.summarize()
        if good_stats:
            summary = torch.stack(good_stats)
            means = summary.mean(dim=0).tolist()
            # Minibatches are weighted equally, as kl and entropy already were.
            stats["kl"], stats["entropy"], stats["behaviour_weight_mean"] = means[:3]
            stats["behaviour_rows"] = means[4]
            stats["behaviour_weight_min"] = float(summary[:, 3].amin())
            stats["entropy_coef"] = entropy_coef
            stats["grad_norm"] = float(np.mean(grad_stats))
            # Share of optimizer steps whose gradient norm exceeded the cap and was scaled down.
            # This is NOT the PPO ratio clip: read it with `kl` beside it, or a policy that is being
            # held back by the clip looks like one saturating its trust region.
            stats["clip_fraction"] = float(np.mean(np.asarray(grad_stats) > grad_cap))
            stats["grad_cap"] = float(grad_cap)
        if stats["optimizer_steps"]:
            # sts2rl/train.py:1555–1558 @ e1a0f3c
            with torch.no_grad():
                for key, item in net.model.state_dict().items():
                    if key in net.ema:
                        net.ema[key].lerp_(item.float(), 1.0 - cfg.ema_decay)
            net.revision += 1
            net.optimizer_steps += stats["optimizer_steps"]
            stats["revision"] = stats["ema_revision"] = net.revision
        else:
            return metrics.skip(stats, "nonfinite_updates", retain_errors=True)
        return stats
