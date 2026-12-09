"""Keep actor attention padded and precompute its valid row positions on CPU."""

import numpy as np
import torch

from sts2rl.features import N_POOLS
from .batches import PublicBatch
from .model import RoutePolicyValueNet


def with_actor_indices(batch):
    """Flatten the core mask in the same row order as AD's padded Transformer."""
    tokens, rows, limits = [], [], []
    length = 0
    for idx, width in batch["groups"]:
        row, column = np.nonzero(batch["core_mask"][idx, :width])
        tokens.append(batch["core_idx"][idx[row], column])
        rows.append(row * (width + N_POOLS) + column)
        length += len(row)
        limits.append(length)
    return PublicBatch(
        batch.role,
        dict(batch.items())
        | {
            "actor_core_tokens": np.concatenate(tokens),
            "actor_hidden_rows": np.concatenate(rows),
            "actor_group_ends": tuple(limits),
        },
    )


class IndexedActorNet(RoutePolicyValueNet):
    """Use AD's trained FP32 padded encoder with preindexed writeback."""

    actor_indices = True

    def _take(self, tensor, idx):
        # Keep the actor's original gather implementation elsewhere in the model.
        return tensor[idx]

    def _attend_packed(self, b, e, pools):
        # _encode and the reused second pass both dispatch here through the
        # fast hook. They still run the same padded Transformer used by actors.
        batch, d = len(b["decision"]), e.shape[1]
        no_pad = torch.zeros(batch, N_POOLS, dtype=torch.bool, device=e.device)
        g, values = e.new_zeros(batch, d), []
        start = 0
        for (idx, width), end in zip(b["groups"], b["actor_group_ends"], strict=True):
            ci, cm = b["core_idx"][idx, :width], b["core_mask"][idx, :width]
            x = torch.cat((e[ci], pools[idx]), dim=1)
            pad = torch.cat((~cm, no_pad[idx]), dim=1)
            h = self.norm(self.encoder(x, src_key_padding_mask=pad))
            valid = (~pad).to(h.dtype)[..., None]
            values.append(
                h.flatten(0, 1).index_select(0, b["actor_hidden_rows"][start:end])
            )
            g = g.index_put(
                (idx,), ((h * valid).sum(1) / valid.sum(1).clamp(min=1)).to(g.dtype)
            )
            start = end
        values = torch.cat(values)
        ctx = values.new_zeros(e.shape[0], d).index_put(
            (b["actor_core_tokens"],), values
        )
        g = (
            g
            + self.dec_emb(b["decision"].clamp(0, self.cfg.n_decisions - 1))
            + self.mode_emb(b["mode"].clamp(0, self.cfg.n_modes - 1))
        )
        return e, ctx, g
