"""Assemble policy inputs and critic-only inputs at the protocol boundary."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields, replace
from types import MappingProxyType

import numpy as np
import torch

from sts2env.protocol import TokenKind, Zone
from sts2rl.features import Ragged, collate_ragged, fut_code

from .routing import Role, action_rows, route_batch


_PUBLIC_FIELDS = frozenset("""
    tok_ints tok_feats pw_src pw_dst mv_src mv_dst pool_tok pool_dst pool_cnt
    core_idx core_mask cand_ints cand_feats cand_step cand_slot cand_a cand_b
    has_cand decision mode macro glob_tok glob_boss width groups glob_hist
    glob_last glob_stage glob_draw glob_shop glob_v18 glob_v19 gain_tok gain_id
    enc_src enc_dst attend pk_offsets pk_len pk_core_tok pk_dest_core pk_dest_pool
    pk_seg pk_T pk_max ref_context_rows ref_embedding_rows ref_order
    actor_core_tokens actor_hidden_rows actor_group_ends
""".split())
_HIDDEN_KINDS = (TokenKind.FUTURE_CONTENT, TokenKind.ORACLE)


def _move(value, device):
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value).to(device, non_blocking=True)
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    return value


@dataclass(frozen=True)
class PublicBatch(Mapping):
    """The AD encoder and recycle can index only these public fields."""
    role: Role
    data: Mapping

    def __post_init__(self):
        if unknown := self.data.keys() - _PUBLIC_FIELDS:
            raise ValueError(f"Unsupported policy inputs: {sorted(unknown)}")
        if self.role is Role.P and len(self.data["mv_src"]):
            raise ValueError("Planner batch contains monster move sources")
        object.__setattr__(self, "data", MappingProxyType(dict(self.data)))

    def __getitem__(self, key):
        return self.data[key]

    def __iter__(self) -> Iterator:
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def to(self, device) -> PublicBatch:
        out = {key: _move(value, device) for key, value in self.items()}
        out["groups"] = [(_move(idx, device), width) for idx, width in self["groups"]]
        return PublicBatch(self.role, out)


@dataclass(frozen=True)
class CriticExtras:
    """Private weights, IDs and step indices. draw_tok indexes public embeddings."""
    draw_tok: np.ndarray
    draw_step: np.ndarray
    draw_w: np.ndarray
    draw_wsum: np.ndarray
    priv_enc: np.ndarray
    priv_enc_step: np.ndarray
    roll_id: np.ndarray
    roll_step: np.ndarray
    fut_id: np.ndarray
    fut_step: np.ndarray
    fut_code: np.ndarray
    fut_w: np.ndarray
    orc_id: np.ndarray
    orc_step: np.ndarray
    orc_slot: np.ndarray
    orc_sub: np.ndarray
    orc_w: np.ndarray

    def to(self, device) -> CriticExtras:
        return CriticExtras(**{f.name: _move(getattr(self, f.name), device) for f in fields(self)})


def _remap(refs, steps, offsets, mapping, label):
    new = refs.copy()
    valid = refs >= 0
    if np.any(refs[valid] >= np.diff(offsets)[steps[valid]]):
        raise ValueError(f"{label} reference exceeds its frame")
    new[valid] = mapping[offsets[steps[valid]] + refs[valid]]
    if np.any(new[valid] < 0):
        raise ValueError(f"{label} references a hidden token")
    return new


def collate_role(r: Ragged, role: Role, *, attend: bool, packed: bool = False, compact_refs: bool = False):
    """Collate one nonempty homogeneous route. Run action_rows before partitioning."""
    role = Role(role)
    if compact_refs and not packed:
        raise ValueError("Compact candidate references require a packed batch")
    if not len(r) or not action_rows(r.header[:, 1], np.diff(r.cand_off)).all():
        raise ValueError("Policy batches require at least one action on every frame")
    if np.any(r.header[:, 4]) or np.any(r.header[:, 15]):
        raise ValueError("Terminal frame in policy batch")
    if not np.all(route_batch(r.modes(), r.header[:, 1], r.header[:, 11]) == role):
        raise ValueError("Batch contains observations for another role")
    kinds, ids, zones, owners, _ = r.tok_ints.T
    private = np.isin(kinds, _HIDDEN_KINDS)
    keep = ~private
    step = np.repeat(np.arange(len(r)), np.diff(r.tok_off))
    cand_step = np.repeat(np.arange(len(r)), np.diff(r.cand_off))
    counts = np.bincount(step[keep], minlength=len(r))
    offsets = np.r_[0, np.cumsum(counts)]
    mapping = np.full(len(kinds), -1, dtype=np.int64)
    mapping[keep] = np.arange(keep.sum()) - offsets[step[keep]]

    ti = r.tok_ints[keep].copy()
    ti[:, 3] = _remap(owners[keep], step[keep], r.tok_off, mapping, "Public owner")
    ci = r.cand_ints.copy()
    for column in (1, 2):
        ci[:, column] = _remap(ci[:, column], cand_step, r.tok_off, mapping, "Candidate")
    header = r.header.copy()
    header[:, 2] = counts
    public_ragged = replace(r, header=header, tok_ints=ti, tok_feats=r.tok_feats[keep],
                            tok_off=offsets, tok_priv=np.zeros((len(ti), 2), dtype=np.float32),
                            cand_ints=ci)
    public_cpu = collate_ragged(public_ragged, attend=attend)
    policy = {key: value for key, value in vars(public_cpu).items() if key in _PUBLIC_FIELDS}
    if packed:
        from sts2rl.model import packed_meta
        policy.update(packed_meta(public_cpu.core_idx, public_cpu.core_mask))
        if compact_refs:
            from .compact_refs import reference_indices
            policy.update(reference_indices(policy, len(public_cpu.tok_ints)))

    # Derived from sts2rl/features.py:318–353 (e1a0f3c). Filter private records
    # before encoder collation; compute private reductions on the original rows.
    # macro_attend appends public Boss rows after each frame's retained tokens.
    added = ((header[:, 16:18] > 0) & (header[:, 11:12] == 0)).sum(1) if attend and role is Role.P else 0
    public_offsets = np.r_[0, np.cumsum(counts + added)]
    draw = (kinds == TokenKind.CARD) & (zones == Zone.DRAW)
    draw_steps = step[draw]
    weights = np.exp(-4.0 * r.tok_priv[draw, 0]).astype(np.float32)
    ws = np.maximum(np.bincount(draw_steps, weights=weights, minlength=len(r)), 1e-6).astype(np.float32)
    glob = kinds == TokenKind.GLOBAL
    roll = (kinds == TokenKind.MOVE) & (r.tok_priv[:, 1] > 0) & (r.tok_priv[:, 0] > 0.5)
    fut = kinds == TokenKind.FUTURE_CONTENT
    orc = kinds == TokenKind.ORACLE
    of = r.tok_feats[orc]
    private_weights = lambda steps: (1.0 / np.maximum(np.bincount(steps, minlength=len(r))[steps], 1)).astype(np.float32)
    critic = CriticExtras(
        public_offsets[draw_steps] + mapping[draw], draw_steps, weights, ws,
        np.rint(r.tok_priv[glob, :2]).astype(np.int64), step[glob],
        ids[roll].astype(np.int64), step[roll],
        ids[fut].astype(np.int64), step[fut], fut_code(r.tok_feats[fut]), private_weights(step[fut]),
        ids[orc].astype(np.int64), step[orc],
        (np.clip(np.rint(of[:, 0]), 0, 11) * 4 + np.clip(np.rint(of[:, 1]), 0, 3)).astype(np.int64),
        np.clip(np.rint(of[:, 2]), 0, 31).astype(np.int64),
        private_weights(step[orc]),
    )
    return PublicBatch(role, policy), critic
