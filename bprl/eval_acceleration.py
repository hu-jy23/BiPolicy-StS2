"""Opt-in inference acceleration for frozen evaluation policies.

The recycle cache lives for one policy call. Encoder graphs are per model,
bounded by shape count, and discarded together with the frozen EMA model.
"""
from types import MethodType

import torch
from torch.nn import functional as F
from sts2rl.features import N_POOLS
from sts2rl.model import PolicyValueNet


def recycle_encode(model, batch, rec=None):
    if rec is None:
        result = PolicyValueNet._encode(model, batch)
        model._eval_base = (batch, result[0])
        return result
    cached = model._eval_base
    model._eval_base = None
    if cached is None or cached[0] is not batch:
        raise RuntimeError("Recycle embedding belongs to a different evaluation batch")
    return encode_recycled_base(model, batch, cached[1], rec)


def encode_recycled_base(model, batch, base, rec):
    """Apply AD's second-pass additions to token embeddings from the same frame."""
    e = base.index_add(0, rec['tok'], rec['tok_add'].to(base.dtype))
    B, K = batch['core_idx'].shape
    d = e.shape[1]
    pt = model._take(e, batch['pool_tok'])
    pt = pt + model.bind_pool_out(F.gelu(model.bind_pool_in(pt))).to(e.dtype)
    sums = e.new_zeros(B * N_POOLS, d).index_add_(0, batch['pool_dst'], pt).view(B, N_POOLS, d)
    pools = (sums / batch['pool_cnt'][..., None].clamp(min=1) + model.pool_emb
             + (torch.log1p(batch['pool_cnt'])[..., None] * model.pool_n).to(sums.dtype))
    pools = pools + rec['pool'][:, None, :].to(pools.dtype)
    if model.fast and e.is_cuda:
        return model._attend_packed(batch, e, pools)
    no_pad = torch.zeros(B, N_POOLS, dtype=torch.bool, device=e.device)
    g = e.new_zeros(B, d)
    positions, values = [], []
    for idx, width in batch['groups']:
        ci, cm = batch['core_idx'][idx, :width], batch['core_mask'][idx, :width]
        x = torch.cat([e[ci], pools[idx]], 1)
        pad = torch.cat([~cm, no_pad[idx]], 1)
        h = model.norm(model.encoder(x, src_key_padding_mask=pad))
        valid = (~pad).to(h.dtype)[..., None]
        positions.append(ci[cm])
        values.append(h[:, :width][cm])
        g = g.index_put((idx,), ((h * valid).sum(1) / valid.sum(1).clamp(min=1)).to(g.dtype))
    values = torch.cat(values)
    context = values.new_zeros(e.shape[0], d).index_put((torch.cat(positions),), values)
    g = (g + model.dec_emb(batch['decision'].clamp(0, model.cfg.n_decisions - 1))
         + model.mode_emb(batch['mode'].clamp(0, model.cfg.n_modes - 1)))
    return e, context, g


class EncoderGraphs:
    """Capture common fixed encoder shapes, falling back for the long tail."""

    def __init__(self, encoder, limit):
        self.original = encoder.forward
        self.limit = limit
        self.graphs = {}
        self.seen = {}
        self.hits = self.fallbacks = 0

    def __call__(self, x, *, src_key_padding_mask):
        # A rank may run on cuda:1..5 even when its default device is cuda:0.
        with torch.cuda.device(x.device):
            return self._call_on_device(x, src_key_padding_mask)

    def _call_on_device(self, x, mask):
        key = (tuple(x.shape), tuple(x.stride()), x.dtype, mask.dtype, x.device)
        if key not in self.graphs:
            hits = self.seen.get(key, 0) + 1
            if len(self.seen) < 256 or key in self.seen:
                self.seen[key] = hits
            if hits < 4 or len(self.graphs) >= self.limit or x.shape[0] * x.shape[1] > 8192:
                self.fallbacks += 1
                return self.original(x, src_key_padding_mask=mask)
            static_x, static_mask = x.clone(), mask.clone()
            stream = torch.cuda.Stream(device=x.device)
            stream.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.original(static_x, src_key_padding_mask=static_mask)
            torch.cuda.current_stream(x.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = self.original(static_x, src_key_padding_mask=static_mask)
            self.graphs[key] = graph, static_x, static_mask, output
        graph, static_x, static_mask, output = self.graphs[key]
        static_x.copy_(x)
        static_mask.copy_(mask)
        graph.replay()
        self.hits += 1
        return output


def enable(model, *, reuse=False, graph_shapes=0):
    if model.training:
        raise ValueError("Evaluation acceleration requires frozen eval-mode weights")
    model._eval_base = None
    if reuse and model.cfg.recycle:
        model._encode = MethodType(recycle_encode, model)
    if graph_shapes:
        if next(model.parameters()).device.type != 'cuda':
            raise ValueError("Encoder graphs require CUDA")
        model.encoder.forward = EncoderGraphs(model.encoder, graph_shapes)
