"""Build disjoint optimizers from AD's active Ironclad parameter rules."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch

from sts2rl.muon import Muon, select

from .config import NetworkConfig

# Source: sts2rl/train.py:682–737 and muon.py:26–46, e1a0f3c.
_AD_GROUPS = {
    "macro": ("cand_mlp_m", "value_mlp_m"),
    "boss": ("boss_emb",),
    "move": ("move_in", "move_out"),
    "v9": ("feat_x", "cand_feat_x", "content_proj"),
    "v10": ("feat_c",),
    "pool_n": ("pool_n",),
    "v11": ("priv_enc", "priv_roll", "feat_v11"),
    "v13": ("feat_v13", "bind_pw_in", "bind_pw_out", "bind_pool_in", "bind_pool_out"),
    "boss2": ("boss2_emb",),
    "v14": ("feat_v14", "hist_lin", "hist_n_emb", "hist_e_emb"),
    "v15": ("feat_v15", "stage_lin", "cand_feat_v15", "enc_next", "enc_bag", "enc_seen"),
    "v16": ("draw_lin", "feat_v16", "cand_feat_v16", "gain_gate"),
    "v17": ("shop_lin", "pw_order", "ret_gate"),
    "v18": ("v18_lin", "map_v18", "bridge_gate"),
    "v19": ("cand_v19", "v19_lin", "feat_v19", "shop_gate"),
    "future_content": ("fut_emb", "fut_slot", "fut_in", "fut_out"),
    "hl": ("value_hl", "value_hl_m"),
    "aux": ("value_aux",),
    "attend": ("kind_x",),
    "oracle": ("orc_emb", "orc_slot", "orc_sub", "orc_in", "orc_out"),
    "v26": ("cand_v26",),
    "v27": ("feat_v27",),
    "recycle": ("rcy_a", "rcy_b", "rcy_c", "rcy_p"),
    "v29": ("feat_v29", "cand_v29"),
}
_MODULE_GROUP = {name: group for group, names in _AD_GROUPS.items() for name in names}


def parameter_groups(model) -> dict[str, str]:
    muon = {name for name, _, _ in select(model)}
    groups = {}
    for name, _ in model.named_parameters():
        if name in muon:
            groups[name] = "muon"
        elif name.startswith(("fh_pred.", "fh_res.")):
            groups[name] = "future_adam"
        else:
            groups[name] = "adam." + _MODULE_GROUP.get(name.split(".")[0], "main")
    return groups


@dataclass(frozen=True)
class Optimizers:
    adam: torch.optim.Adam
    muon: Muon
    future_adam: torch.optim.Adam | None
    own_clip: tuple[tuple[torch.nn.Parameter, ...], ...]


def build_optimizers(model, config: NetworkConfig) -> Optimizers:
    membership = parameter_groups(model)
    params = dict(model.named_parameters())
    adam = defaultdict(list)
    future = []
    for name, group in membership.items():
        if group == "future_adam":
            future.append(params[name])
        elif group != "muon":
            adam[group].append(params[name])
    fused = next(model.parameters()).is_cuda
    clips = tuple(tuple(m.parameters()) for name in ("value_hl", "value_hl_m", "value_aux")
                  if (m := getattr(model, name, None)) is not None)
    if future:
        clips += (tuple(future),)
    return Optimizers(
        torch.optim.Adam([{"params": adam[key], "name": key}
                          for key in ("adam.main", *("adam." + k for k in _AD_GROUPS)) if adam[key]],
                         lr=config.adam_lr, eps=1e-5, fused=fused),
        Muon(select(model), lr=config.muon_lr, momentum=0.95, nesterov=True, ns_steps=5),
        torch.optim.Adam(future, lr=1e-4, eps=1e-8, fused=fused) if future else None,
        clips,
    )
