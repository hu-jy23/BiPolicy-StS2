"""Direct CUDA FlashAttention for the learner's packed public encoder."""
import torch
from torch.nn import functional as F


# Adapted from slay_spire_policy_rl:scripts/fast_infra/infra_fast_v2.py @ cabf67a.
# The operator boundary hides the native, variable-length kernel from Dynamo.
@torch.library.custom_op("bprl::flash_varlen_forward", mutates_args=())
def flash_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, offsets: torch.Tensor,
                  max_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out, logsumexp, rng, unused, *_ = torch.ops.aten._flash_attention_forward(
        q, k, v, offsets, offsets, max_len, max_len, 0., False, return_debug_mask=False, scale=None)
    return out, logsumexp, rng, unused


@flash_forward.register_fake
def _fake_forward(q, k, v, offsets, max_len):
    total, heads, _ = q.shape
    return (torch.empty_like(q), torch.empty((heads, total), device=q.device, dtype=torch.float32),
            torch.empty((2,), device="cpu", dtype=torch.int64),
            torch.empty((0,), device=q.device, dtype=torch.uint8))


@torch.library.custom_op("bprl::flash_varlen_backward", mutates_args=())
def flash_backward(grad: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   out: torch.Tensor, logsumexp: torch.Tensor, offsets: torch.Tensor, max_len: int,
                   rng: torch.Tensor, unused: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.aten._flash_attention_backward(
        grad.contiguous(), q, k, v, out, logsumexp, offsets, offsets, max_len, max_len,
        0., False, rng, unused, scale=None)


@flash_backward.register_fake
def _fake_backward(grad, q, k, v, out, logsumexp, offsets, max_len, rng, unused):
    return torch.empty_like(q).contiguous(), torch.empty_like(k).contiguous(), torch.empty_like(v).contiguous()


def _save(ctx, inputs, output):
    q, k, v, offsets, ctx.max_len = inputs
    out, logsumexp, rng, unused = output
    ctx.mark_non_differentiable(logsumexp, rng, unused)
    ctx.save_for_backward(q, k, v, out, logsumexp, offsets, rng, unused)


def _backward(ctx, grad, _logsumexp, _rng, _unused):
    q, k, v, out, logsumexp, offsets, rng, unused = ctx.saved_tensors
    return (*flash_backward(grad, q, k, v, out, logsumexp, offsets, ctx.max_len, rng, unused), None, None)


flash_forward.register_autograd(_backward, setup_context=_save)


def encoder_forward(net, compile_encoder):
    # The teammate's encoder-only compilation keeps sparse collation and
    # feature preparation outside Dynamo. DirectFlash can also run eagerly or
    # be embedded in a separately compiled whole-model forward.
    def layers(x, offsets, max_len):
        total, d = x.shape
        heads = net.cfg.heads
        for layer in net.encoder.layers:
            qkv = F.linear(layer.norm1(x), layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
            q, k, v = qkv.view(total, 3, heads, d // heads).unbind(1)
            o = flash_forward(q, k, v, offsets, max_len)[0].reshape(total, d)
            x = x + layer.self_attn.out_proj(o)
            x = x + layer.linear2(F.relu(layer.linear1(layer.norm2(x))))
        return net.norm(x)

    return torch.compile(layers, dynamic=True) if compile_encoder else layers


def packed_attention(net, b, e, pools):
    # sts2rl/model.py:_attend_packed @ e1a0f3c. Use the same layout,
    # positions, pooling and reductions, changing only the attention call.
    if "pk_offsets" not in b:
        raise ValueError("DirectFlashVarlen requires CPU-precomputed packed metadata")
    offsets = b["pk_offsets"].to(torch.int32)
    total, maximum = b["pk_T"], b["pk_max"]
    max_len = ((maximum + 127) // 128) * 128
    d = e.shape[1]
    core_tok, dest_core, dest_pool = (b[key] for key in ("pk_core_tok", "pk_dest_core", "pk_dest_pool"))
    x = (e.new_zeros(total, d).index_copy(0, dest_core, torch.index_select(e, 0, core_tok))
         .index_copy(0, dest_pool, pools.reshape(-1, d).to(e.dtype)))
    x = net.flash_encoder(x, offsets, max_len)
    g = x.new_zeros(b["core_idx"].shape[0], d).index_add_(0, b["pk_seg"], x) / b["pk_len"][:, None].to(x.dtype)
    if "ref_order" in b:
        # The compact scorer reads contextual references directly from packed x.
        ctx = x
    else:
        ctx = x.new_zeros(e.shape[0], d).index_copy(0, core_tok, torch.index_select(x, 0, dest_core))
    g = g + net.dec_emb(b["decision"].clamp(0, net.cfg.n_decisions - 1)) + net.mode_emb(b["mode"].clamp(0, net.cfg.n_modes - 1))
    return e, ctx, g
