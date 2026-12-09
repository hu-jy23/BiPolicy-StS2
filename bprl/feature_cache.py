"""Experimental per-update CPU feature cache, built by the canonical per-role collator."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import numpy as np

from sts2env.protocol import TokenKind
from sts2rl.features import Batch, Ragged, _groups
from sts2rl.model import packed_meta
from .batches import CriticExtras, PublicBatch, collate_role
from .routing import Role

# Each sparse group is sorted by frame by the canonical collator. The first
# column is a token index used to recover its frame. Destinations can be unsorted.
TOKEN_GROUPS = {
    "powers": (("pw_src", "pw_dst"), ()),
    "moves": (("mv_src", "mv_dst"), ()),
    "pool": (("pool_tok",), ("pool_dst",)),
    "global": (
        ("glob_tok",),
        (
            "glob_boss",
            "glob_hist",
            "glob_last",
            "glob_stage",
            "glob_draw",
            "glob_shop",
            "glob_v18",
            "glob_v19",
        ),
    ),
    "gain": (("gain_tok",), ("gain_id",)),
    "encounter": (("enc_src", "enc_dst"), ()),
}
PRIVATE_GROUPS = {
    "draw_step": ("draw_tok", "draw_w"),
    "priv_enc_step": ("priv_enc",),
    "roll_step": ("roll_id",),
    "fut_step": ("fut_id", "fut_code", "fut_w"),
    "orc_step": ("orc_id", "orc_slot", "orc_sub", "orc_w"),
}
FRAME_PUBLIC = ("decision", "mode", "macro", "has_cand", "pool_cnt")
CANONICAL_PUBLIC_ORDER = tuple(Batch.__dataclass_fields__)


def offsets(lengths):
    return np.r_[np.int64(0), np.cumsum(lengths, dtype=np.int64)]


@dataclass
class Span:
    lengths: np.ndarray
    offsets: np.ndarray
    rows: np.ndarray
    frames: np.ndarray

    @classmethod
    def select(cls, table, ix):
        lengths = table[ix + 1] - table[ix]
        out = offsets(lengths)
        frames = np.repeat(np.arange(len(ix)), lengths)
        rows = np.arange(out[-1]) + (table[ix] - out[:-1])[frames]
        return cls(lengths, out, rows, frames)


def local_columns(frames, role, attend):
    public, critic = collate_role(frames, role, attend=attend)
    n = len(frames)
    tok = frames.tok_ints[:, 0]
    keep = (tok != TokenKind.FUTURE_CONTENT) & (tok != TokenKind.ORACLE)
    tok_off = offsets(keep)[frames.tok_off]
    lengths = np.diff(tok_off)
    if attend and role is Role.P:
        lengths = lengths + (
            (frames.header[:, 16:18] > 0) & (frames.header[:, 11:12] == 0)
        ).sum(1)
        tok_off = offsets(lengths)
    cand_off = frames.cand_off
    sizes = {"token": lengths, "candidate": np.diff(cand_off)}
    columns = {
        k: public[k]
        for k in (*FRAME_PUBLIC, "tok_ints", "tok_feats", "cand_ints", "cand_feats")
    }
    # Store references relative to each frame. -1 is missing. A negative value
    # <= -2 distinguishes a raw embedding from a contextual token of the same ID.
    S = len(public["tok_ints"])
    if tok_off[-1] != S:
        raise ValueError("Public token offsets do not cover the collated tokens")
    start = tok_off[public["cand_step"]]
    for k in ("cand_a", "cand_b"):
        r = public[k]
        columns[k] = np.where(
            r < 0, -1, np.where(r >= S, -2 - (r - S - start), r - start)
        )
    core_frame = np.nonzero(public["core_mask"])[0]
    sizes["core"] = public["core_mask"].sum(1)
    columns["core_tokens"] = (
        public["core_idx"][public["core_mask"]] - tok_off[core_frame]
    )
    for group, (refs, values) in TOKEN_GROUPS.items():
        group_off = np.searchsorted(public[refs[0]], tok_off)
        sizes[group] = np.diff(group_off)
        starts = np.repeat(tok_off[:-1], sizes[group])
        for k in refs:
            columns[k] = public[k] - starts
        for k in values:
            columns[k] = (
                public[k] % public["pool_cnt"].shape[1]
                if k == "pool_dst"
                else public[k]
            )
    columns["draw_wsum"] = critic.draw_wsum
    for step, keys in PRIVATE_GROUPS.items():
        ix = getattr(critic, step)
        sizes[step] = np.bincount(ix, minlength=n)
        for k in keys:
            a = getattr(critic, k)
            columns[k] = a - tok_off[ix] if k == "draw_tok" else a
    return sizes, columns


def frame_slice(frames, start, end):
    """Contiguous input shard. All source feature arrays stay in their original storage."""
    token = frames.tok_off[start : end + 1]
    cand = frames.cand_off[start : end + 1]
    t = slice(token[0], token[-1])
    c = slice(cand[0], cand[-1])
    return Ragged(
        frames.header[start:end],
        frames.tok_ints[t],
        frames.tok_feats[t],
        frames.tok_priv[t],
        token - token[0],
        frames.cand_ints[c],
        frames.cand_feats[c],
        cand - cand[0],
        None if frames.mode is None else frames.mode[start:end],
    )


class RoleFeatureCache:
    """One role, one update. All row-wise transformations precede PPO shuffle."""

    def __init__(
        self,
        frames,
        role,
        *,
        attend=False,
        shard_rows=1024,
        build_workers=0,
        dense_device=None,
    ):
        self.role = Role(role)
        self.attend = attend
        if len(frames) < 1 or shard_rows < 1:
            raise ValueError("Require nonempty role frames and positive shard_rows")
        if build_workers not in (0, 2, 4, 8):
            raise ValueError("build_workers must be 0, 2, 4 or 8")

        def normalize(start):
            shard = frame_slice(frames, start, min(start + shard_rows, len(frames)))
            return local_columns(shard, self.role, attend)

        starts = range(0, len(frames), shard_rows)
        sizes, columns = defaultdict(list), defaultdict(list)
        with (
            ThreadPoolExecutor(build_workers)
            if build_workers
            else nullcontext() as pool
        ):
            parts = pool.map(normalize, starts) if pool else map(normalize, starts)
            for lengths, part in parts:
                for k, a in lengths.items():
                    sizes[k].append(a)
                for k, a in part.items():
                    columns[k].append(a)
        self.off = {k: offsets(np.concatenate(a)) for k, a in sizes.items()}
        self.column = {k: np.concatenate(columns.pop(k)) for k in list(columns)}
        self.dense = None
        if dense_device is not None:
            from .cache_storage import DenseFeatureStorage

            self.dense = DenseFeatureStorage(self.column, dense_device)

    @property
    def nbytes(self):
        return sum(
            a.nbytes for group in (self.off, self.column) for a in group.values()
        ) + (self.dense.nbytes if self.dense is not None else 0)

    def batch(self, ix, *, packed=True, compact_refs=False):
        if len(ix) < 1 or (compact_refs and not packed):
            raise ValueError(
                "Require a nonempty minibatch and packed data for compact refs"
            )
        col = self.column
        span = {k: Span.select(off, ix) for k, off in self.off.items()}
        t, c, core = span["token"], span["candidate"], span["core"]
        out = {k: col[k][ix] for k in FRAME_PUBLIC}
        out.update(
            attend=self.attend,
            width=int(c.lengths.max()),
            cand_step=c.frames,
        )
        if self.dense is None:
            out.update(
                tok_ints=col["tok_ints"][t.rows],
                tok_feats=col["tok_feats"][t.rows],
                cand_ints=col["cand_ints"][c.rows],
                cand_feats=col["cand_feats"][c.rows],
            )
        else:
            out.update(self.dense.gather(t.rows, c.rows))
        out["cand_slot"] = np.arange(len(c.rows)) - c.offsets[c.frames]
        starts = t.offsets[c.frames]
        for k in ("cand_a", "cand_b"):
            r = col[k][c.rows]
            out[k] = np.where(
                r == -1,
                -1,
                np.where(r < -1, t.offsets[-1] + starts - 2 - r, starts + r),
            )
        width = max(1, int(core.lengths.max()))
        slots = np.arange(len(core.rows)) - core.offsets[core.frames]
        core_idx = np.zeros((len(ix), width), dtype=np.int64)
        core_idx[core.frames, slots] = (
            col["core_tokens"][core.rows] + t.offsets[core.frames]
        )
        core_mask = np.arange(width)[None, :] < core.lengths[:, None]
        out.update(
            core_idx=core_idx, core_mask=core_mask, groups=_groups(core.lengths, width)
        )
        for key, (refs, values) in TOKEN_GROUPS.items():
            s = span[key]
            starts = t.offsets[s.frames]
            for k in refs:
                out[k] = col[k][s.rows] + starts
            for k in values:
                a = col[k][s.rows]
                out[k] = (
                    a + s.frames * out["pool_cnt"].shape[1] if k == "pool_dst" else a
                )
        if packed:
            out.update(packed_meta(core_idx, core_mask))
            if compact_refs:
                from .compact_refs import reference_indices

                out.update(reference_indices(out, len(t.rows)))
        priv = {"draw_wsum": col["draw_wsum"][ix]}
        for step, keys in PRIVATE_GROUPS.items():
            s = span[step]
            priv[step] = s.frames
            for k in keys:
                a = col[k][s.rows]
                priv[k] = a + t.offsets[s.frames] if k == "draw_tok" else a
        # Preserve the canonical collator's iteration order as well as its values.
        # The transfer packer groups columns in this order, so changing it changes
        # CUDA tensor storage offsets and can change compiled arithmetic. Codex/Infra.
        ordered = {key: out[key] for key in CANONICAL_PUBLIC_ORDER if key in out}
        ordered.update((key, value) for key, value in out.items() if key not in ordered)
        return PublicBatch(self.role, ordered), CriticExtras(**priv)
