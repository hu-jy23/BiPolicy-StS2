"""Route-specific policies on the AD public encoder and recycle implementation."""
from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from sts2rl import features
from sts2rl.model import FUT_CODES, ORC_SLOTS, ORC_SUBS, ModelConfig, PolicyValueNet

from .batches import CriticExtras, PublicBatch
from .config import RunConfig
from .routing import Role


class RoutePolicyValueNet(PolicyValueNet):
    direct_flash = None
    _prepared_recycle_content = None

    def __init__(self, cfg: ModelConfig, role: Role, *, seed: int):
        # Initialize on CPU and restore the caller's RNG and AD collation default.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            attend = features.ATTEND
            try:
                super().__init__(replace(cfg))
            finally:
                features.ATTEND = attend
        self.role = Role(role)
        full = {name: parameter.numel() for name, parameter in self.named_parameters()}
        del self.phi_mlp
        if self.role is Role.C:
            self._drop("cand_mlp_m", "value_mlp_m", "value_hl_m",
                       "fut_emb", "fut_slot", "fut_in", "fut_out",
                       "orc_emb", "orc_slot", "orc_sub", "orc_in", "orc_out")
            self.cfg = replace(self.cfg, future_content=False, oracle=False)
        else:
            self._drop("cand_mlp", "value_mlp", "value_hl", "value_aux", "fh_pred", "fh_res",
                       "rcy_a", "rcy_b", "rcy_c", "rcy_p")
            self.cfg = replace(self.cfg, combat_aux=False, future_head=False, recycle=False)
            self.move_in = nn.Identity()
            self.move_out = nn.Identity()
        self._dropped = {name: count for name, count in full.items()
                         if name not in dict(self.named_parameters())}

    @classmethod
    def from_config(cls, config: RunConfig, role: Role) -> RoutePolicyValueNet:
        settings = config.network(role)
        return cls(config.model_config(role), role, seed=settings.seed).to(settings.device)

    def _drop(self, *names: str):
        for name in names:
            if hasattr(self, name):
                delattr(self, name)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if strict is not True:
            raise ValueError("Route model checkpoints require strict loading")
        result = super().load_state_dict(state_dict, strict=True, assign=assign)
        self.__dict__.pop("_hl_zero", None)
        return result

    def parameter_manifest(self) -> dict:
        from .optim import parameter_groups
        membership = parameter_groups(self)
        kept = {name: {"count": p.numel(), "optimizer_group": membership[name]}
                for name, p in self.named_parameters()}
        return {"role": self.role.name, "kept": kept,
                "dropped": {name: {"count": n, "optimizer_group": None}
                            for name, n in self._dropped.items()},
                "kept_count": sum(p["count"] for p in kept.values()),
                "dropped_count": sum(self._dropped.values())}

    def _forward_parts(self, public: PublicBatch, extras: CriticExtras, *, training_outputs: bool):
        if not isinstance(public, PublicBatch) or public.role is not self.role:
            raise ValueError("Forward requires the public batch for this role")
        if not isinstance(extras, CriticExtras):
            raise TypeError("Forward requires a separate CriticExtras object")
        if public["attend"] != self.cfg.macro_attend:
            raise ValueError("Batch/model macro_attend mismatch")
        if "ref_order" in public and not (self.fast and self.direct_flash is not None and public["tok_ints"].is_cuda):
            raise ValueError("Compact candidate references require the CUDA DirectFlash learner")
        rec = self._recycle(public) if self.cfg.recycle else None
        embedding, context, global_view = self._encode(public, rec)
        logits, fh = self._cand_logits(public, embedding, context, global_view,
                                       None if rec is None else rec["cand"])
        x = self._value_in(extras, embedding, global_view)
        value_head = self.value_mlp if self.role is Role.C else self.value_mlp_m
        value = value_head(x).squeeze(-1)
        extra = {}
        if self.cfg.value_hl and (training_outputs or not getattr(self, "_hl_zero", False)):
            head = self.value_hl if self.role is Role.C else self.value_hl_m
            z = head(x.detach() if self.cfg.hl_detach else x)
            v_hl = z.float().softmax(-1) @ self.hl_centers
            extra["v_scalar"], extra["hl_logits"] = value, z
            value = value + self.hl_beta.to(value.dtype) * (v_hl.to(value.dtype) - value)
        if training_outputs:
            if self.cfg.combat_aux:
                extra["aux"] = self.value_aux(x)
            if fh is not None:
                extra["fh"] = fh
            extra["g"] = global_view
            if rec is not None:
                extra["rcy_l1"] = rec["l1"]
        return logits, value, extra

    def forward(self, public: PublicBatch, extras: CriticExtras):
        return self.forward_infer(public, extras)

    def forward_all(self, public: PublicBatch, extras: CriticExtras):
        return self._forward_parts(public, extras, training_outputs=True)

    def compile_for_learner(self):
        forward = torch.compile(self.forward_all, dynamic=True)
        if not self.cfg.recycle:
            return forward

        def minibatch(public, extras):
            # The detached recycle pass uses AD's content cache. Refresh its
            # pointer/version key outside Dynamo so an optimizer step does not
            # invalidate the graph. Match AD's no-grad autocast cache guard.
            with torch.autocast("cuda", enabled=torch.is_autocast_enabled("cuda"), cache_enabled=False), torch.no_grad():
                self._prepared_recycle_content = PolicyValueNet._content(self)
            # The table has exactly vocab_size rows. In PyTorch 2.9, leaving
            # its length symbolic can tie it to the 4096-row PPO minibatch
            # during tracing, then reject the shorter final minibatch.
            torch._dynamo.mark_static(self._prepared_recycle_content, 0)
            try:
                return forward(public, extras)
            finally:
                self._prepared_recycle_content = None

        return minibatch

    def _content(self):
        if self._prepared_recycle_content is not None and not torch.is_grad_enabled():
            return self._prepared_recycle_content
        return super()._content()

    def _attend_packed(self, b, e, pools):
        if self.direct_flash is not None:
            return self.direct_flash(self, b, e, pools)
        return super()._attend_packed(b, e, pools)

    def forward_infer(self, public: PublicBatch, extras: CriticExtras):
        return self._forward_parts(public, extras, training_outputs=False)[:2]

    def forward_phi(self, *args, **kwargs):
        raise NotImplementedError("Route networks do not have a deck score head")

    def deck_score(self, *args, **kwargs):
        raise NotImplementedError("Route networks do not have a deck score head")

    # Candidate scoring follows sts2rl/model.py:_cand_logits at e1a0f3c.
    def _cand_logits(self, b: PublicBatch, e: torch.Tensor, ctx: torch.Tensor, g: torch.Tensor, cand_add: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Score legal candidates with the single head for this route."""
        B, _ = b["core_idx"].shape
        vs = self.cfg.vocab_size

        ci = b["cand_ints"]
        if "ref_order" in b:
            from .compact_refs import candidate_refs
            ha, hb = candidate_refs(b, e, ctx, self.none_ref)
        else:
            ref_table = torch.cat([ctx.to(e.dtype), e], 0)
            def gather_ref(idx):
                return torch.where((idx >= 0)[:, None], self._take(ref_table, idx.clamp(min=0)), self.none_ref)
            ha, hb = gather_ref(b["cand_a"]), gather_ref(b["cand_b"])
        act = self.act_emb(ci[:, 0].clamp(0, self.cfg.n_actions - 1)) + self.cand_id_emb(ci[:, 3].clamp(0, vs - 1)) + self.cand_feat(b["cand_feats"][:, :4]) + self._cand_tail(b["cand_feats"][:, 4:8], ci[:, 0])
        if self.cfg.obs_v19 and b["cand_feats"].shape[1] >= 12:
            act = act + self.cand_v19(b["cand_feats"][:, 8:12])
        if self.cfg.obs_v26 and b["cand_feats"].shape[1] >= 14:
            act = act + self.cand_v26(b["cand_feats"][:, 12:14])
        if cand_add is not None:
            act = act + cand_add.to(act.dtype)
        act = act + self._cand_v29(b, act)
        zc = torch.cat([ha, hb, act, self._take(g, b["cand_step"])], -1)
        head = self.cand_mlp if self.role is Role.C else self.cand_mlp_m
        score = head(zc).squeeze(-1)
        fh = None
        if self.cfg.future_head:
            fh = self.fh_pred(zc.detach() if self.cfg.fh_detach else zc)
            res = self.fh_res(fh.detach()).squeeze(-1)
            score = score + res.to(score.dtype)
        logits = score.new_full((B, b["width"]), float("-inf")).index_put((b["cand_step"], b["cand_slot"]), score)
        return logits, fh

    def _value_in(self, extra: CriticExtras, e, g):
        """AD _value_in (e1a0f3c) with no path back to the candidate scorer."""
        batch, d = g.shape
        vocab = self.cfg.vocab_size
        top = e.new_zeros(batch, d).index_add_(
            0, extra.draw_step, self._take(e, extra.draw_tok) * extra.draw_w[:, None])
        priv = self.priv_proj(top / extra.draw_wsum[:, None])
        pe = self.id_emb(extra.priv_enc.clamp(0, vocab - 1)).reshape(-1, 2 * d)
        priv = priv.index_add(0, extra.priv_enc_step, self.priv_enc(pe).to(priv.dtype))
        roll = self.id_emb(extra.roll_id.clamp(0, vocab - 1))
        priv = priv.index_add(0, extra.roll_step, self.priv_roll(roll).to(priv.dtype))
        if self.cfg.future_content and extra.fut_id.numel():
            h = F.gelu(self.fut_in(torch.cat([
                self.fut_emb(extra.fut_id.clamp(0, vocab - 1)),
                self.fut_slot(extra.fut_code.clamp(0, FUT_CODES - 1)),
            ], -1)))
            pooled = h.new_zeros(batch, d).index_add_(0, extra.fut_step, h * extra.fut_w[:, None].to(h.dtype))
            priv = priv + self.fut_out(pooled).to(priv.dtype)
        if self.cfg.oracle and extra.orc_id.numel():
            h = F.gelu(self.orc_in(torch.cat([
                self.orc_emb(extra.orc_id.clamp(0, vocab - 1)),
                self.orc_slot(extra.orc_slot.clamp(0, ORC_SLOTS - 1)),
                self.orc_sub(extra.orc_sub.clamp(0, ORC_SUBS - 1)),
            ], -1)))
            pooled = h.new_zeros(batch, d).index_add_(0, extra.orc_step, h * extra.orc_w[:, None].to(h.dtype))
            priv = priv + self.orc_out(pooled).to(priv.dtype)
        return torch.cat([g, priv], -1)
