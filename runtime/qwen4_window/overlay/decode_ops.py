# SPDX-License-Identifier: Apache-2.0
"""Device operations for short-context Qwen4 decode. CPU references use plain torch."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def route(x, router, projection=None):
    logits = F.linear(x.float(), router) if projection is None else projection(x, router)
    weights, ids = logits.softmax(-1).topk(8, -1)
    return weights / weights.sum(-1, keepdim=True), ids.int()


def _prefill_routes(flat, experts):
    """Stable token-major Top8 permutation without a [256, pairs] comparison."""
    # A composite expert*pairs+slot key can alias across experts in FP32
    # above 8192 tokens. Sort only the expert and scatter unique slot IDs.
    if len(flat) > 2**24:
        raise ValueError("route slots must be exactly representable in FP32")
    sorted_ids, order = flat.float().sort(stable=True)
    slots = torch.arange(len(flat), device=flat.device, dtype=torch.float32)
    inverse = torch.empty_like(slots).scatter_(0, order, slots).int()

    # Count full tiles with last ID <= expert, then search only the next
    # tile. Always append a sentinel, even when all real tiles are full.
    width = 128
    tiles = F.pad(sorted_ids, (0, width - len(flat) % width), value=256).view(-1, width)
    blocks = (experts[:, None] >= tiles[:, -1]).int().sum(1, dtype=torch.int32)
    tails = tiles.index_select(0, blocks)
    ends = blocks*width + (experts[:, None] >= tails).int().sum(1, dtype=torch.int32)
    return ends.long(), order.int() // 8, inverse


def grouped_routes(scores, ids, experts, planner=None):
    """Give duplicate expert IDs distinct, token-major slots in the GMM output."""
    if ids.ndim != 2 or ids.size(1) != 8 or scores.shape != ids.shape or experts.shape != (256,):
        raise ValueError("expected Top8 tokens and 256 experts")
    if planner is not None:
        return planner(ids)
    flat = ids.flatten()
    if len(ids) >= 4096:
        return _prefill_routes(flat, experts)
    ends = (experts[:, None] >= flat).int().sum(-1, dtype=torch.int32)
    if len(ids) == 1:
        return ends.long(), None, ends.index_select(0, flat) - 1
    slots = torch.arange(flat.numel(), device=ids.device, dtype=torch.int32)
    key = flat * flat.numel() + slots
    order = key.float().argsort().int()
    return ends.long(), order // 8, order.float().argsort().int()


def rotate_half(x, cos, sin):
    """Only rotate the QSA prefix; RotaryMul falls back to ACLop on 9.2.1."""
    width = cos.size(-1)
    if not width or width % 2 or width > x.size(-1) or sin.shape != cos.shape:
        raise ValueError("invalid rotary width")
    # Match the 310P RotaryMul round after each product, not just the sum.
    prefix = x[..., :width]
    a, b = prefix.chunk(2, dim=-1)
    y = prefix * cos.to(x.dtype) + torch.cat((-b, a), -1) * sin.to(x.dtype)
    return torch.cat((y.to(x.dtype), x[..., width:]), -1)


def attend(query, keys, values, future):
    """[Hkv,G,D] times [Hkv,D,S]. Do not replicate KV for grouped heads."""
    d = query.shape[-1]
    n = query.size(0)
    grouped = query.reshape(n, keys.size(0), -1, d).transpose(0, 1).flatten(1, 2)
    scores = torch.bmm(grouped, keys.transpose(1, 2)) * (d ** -0.5)
    scores = scores.view(len(keys), n, -1, keys.size(1))
    scores = scores.masked_fill(future.reshape(1, n, 1, -1), torch.finfo(query.dtype).min)
    weights = scores.flatten(1, 2).softmax(-1, dtype=torch.float32).to(query.dtype)
    context = torch.bmm(weights, values).reshape(len(keys), n, -1)
    return context.transpose(0, 1).reshape(n, -1)


def gdn_prepare(y, heads, native):
    # At 16 and 24 rows, torch_npu's sum uses a different FP32 reduction.
    if native is not None and len(y)*heads not in (16, 24):
        return native.prepare(y, heads)
    width = heads * 128
    q, k, v = (t.reshape(len(y), -1, 128).contiguous() for t in y.split((width, width, width * 2), -1))

    def normalized(t):
        t = t.float()
        return (t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)).half()

    return normalized(q), normalized(k), v


def gdn_finish(core, z, norm, heads, native):
    # The separate operations win at the largest TP1 verification bucket.
    if native is not None and len(z)*heads < 512:
        return native.finish(core, z, norm, heads)
    core = core.reshape(-1, 128).float()
    y = core * torch.rsqrt(core.square().mean(-1, keepdim=True) + 1e-6)
    return (norm * y.half() * z.reshape(-1, 128).float().sigmoid()).half().reshape_as(z)


def mix_streams(x, down, up, inject, vector, *, gate_slices=None, prefill_hc=None, raw=None):
    if vector is None:
        logits = F.linear(F.silu(down / 4), up)
        mixed = (prefill_hc.mix(x, logits) if prefill_hc is not None else
                 (logits.sigmoid() * x).unflatten(-1, (4, -1)).mean(-2))
        del logits
        if inject is None:
            return mixed, None
        # The narrow HC projection can round differently with a packed M.
        if raw is None:
            raw = (F.linear(x, inject) if gate_slices is None else
                   torch.cat([F.linear(x[s], inject) for s in gate_slices]))
        return mixed, 2 * (raw / 4).sigmoid()
    if inject is not None:
        low, gate = vector.low(down, F.linear(x, inject))
    else:
        low, gate = F.silu(down / 4), None
    return vector.mix(x, F.linear(low, up)), gate


def qsa_gate(qg, ctx, vector):
    rows = ctx.numel() // 256
    if vector is not None and (16 <= rows <= 64 or rows == 192):
        return vector.gate(qg, ctx)
    gate = qg.view(len(qg), -1, 512)[..., 256:].reshape_as(ctx)
    return ctx * gate.sigmoid()


def inject_streams(x, gate, update, native, next_gain):
    """The following HC can consume a fused norm only if no PLE intervenes."""
    if native is not None and next_gain is not None:
        return native(x, next_gain, update, gate)
    return x + (gate.unsqueeze(-1) * update.unsqueeze(1)).flatten(1), None


def norm_streams(x, gamma, streams, eps):
    v = x.unflatten(-1, (streams, -1)).float()
    inv = (v.square().mean(-1, keepdim=True) + eps).rsqrt()
    gain = 1 + gamma.float().view(streams, -1)
    return (v * inv * gain).to(x.dtype).flatten(-2)


def ple_inputs(x, rows, w, cfg):
    """PLE lookup stays on the host. This part is captured with fixed inputs."""
    def norm(y, key):
        return norm_streams(y, w[f"norm_{key}.weight"], cfg.hc_count, cfg.rms_norm_eps)

    k = norm(F.linear(rows, w["key_proj.weight"]), "key").unflatten(-1, (cfg.hc_count, -1))
    q = norm(x, "query").unflatten(-1, (cfg.hc_count, -1))
    dot = (k * q).sum(-1, keepdim=True) / cfg.hidden_size ** 0.5
    scale = (dot.abs().clamp_min(1e-6).sqrt() * dot.sign()).sigmoid()
    value = F.linear(rows, w["value_proj.weight"])
    gated = (scale * value.unsqueeze(-2)).flatten(-2)
    return gated, norm(gated, "conv")


def ple_window(tail, current, dilation):
    """Newest K-1 rows in this residue class, plus the current token."""
    if dilation < 1 or len(tail) % dilation or len(current) != 1:
        raise ValueError("invalid PLE history")
    return torch.cat((tail[::dilation], current)), torch.cat((tail[1:], current))


def swiglu(x, vector=None):
    if vector is not None and len(x) > 1:
        return vector.swiglu(x)
    gate, up = x.chunk(2, -1)
    return (F.silu(gate) * up).contiguous()


def combine(routed, order, scores, shared, gate, merge=None):
    if merge is not None:
        return merge(routed, order, scores, shared, gate)
    rows = routed.float()
    if order is not None:
        rows = rows.index_select(0, order)
    mixed = (rows.reshape(len(scores), 8, -1) * scores.unsqueeze(-1)).sum(1)
    return mixed + shared.float() * gate.float()


def activation_scale(x):
    return x.float().abs().amax(-1) / 127.


def _routed_down(hidden, bank, ends, project, fused, vector=None):
    if fused is None:
        return project(swiglu(hidden, vector), bank, ends)
    rows, scale = fused(hidden)
    return project(rows, bank, ends, scale=scale)


def w8_local(x, w, scores, ids, experts, shared_ends, project, *, merge=None, vector=None, planner=None,
             fuse_shared=False, reuse_scale=False, fused=None, scale_fn=None):
    """Compute one local shard. Sum routed and shared before one TP collective."""
    ends, tokens, order = grouped_routes(scores, ids, experts, planner)
    w13, s13, w2, s2 = w.routed
    # Route a scalar per token instead of reducing the same hidden vector eight
    # times. After SwiGLU the inputs are expert-specific again.
    scale = (scale_fn or activation_scale)(x) if reuse_scale and tokens is not None else None
    rows = x.repeat(8, 1) if tokens is None else x.index_select(0, tokens)
    if fuse_shared:
        if (w13.size(0) != 257 or w2.size(0) != 257 or len(x) > 24
                or len(ends) != 257 or len(rows) != 9*len(x)):
            raise ValueError("shared W8 decode needs 257 groups and at most 24 tokens")
    elif w13.size(0) == 257 and len(ends) == 256:
        # Slicing a 257-group NZ bank leaves the full physical descriptor.
        # Keep the last group empty in prefill and larger decode buckets.
        ends = torch.cat((ends, ends[-1:]))
    hidden = (project(rows, (w13, s13), ends) if scale is None else
              project(rows, (w13, s13), ends, scale=scale.index_select(0, tokens)))
    result = _routed_down(hidden, (w2, s2), ends, project, fused, vector)
    gate = F.linear(x, w.shared_gate).sigmoid()
    if fuse_shared:
        routed, shared = result.split((8*len(x), len(x)))
    else:
        routed = result
        common = (project(x, w.shared[0], shared_ends) if scale is None else
                  project(x, w.shared[0], shared_ends, scale=scale))
        shared = project(swiglu(common, vector), w.shared[1], shared_ends)
    return combine(routed, order, scores, shared, gate, merge)


def _w4_routed(x, w, ids):
    ops = torch.ops.qwen36_int4
    idx = ids.flatten().int()
    hidden = ops.matmul(*ops.pack(x.contiguous()), *w.routed[0], idx)
    return ops.matmul(*ops.swiglu_pack(hidden), *w.routed[1], idx)


def _w4_grouped(x, w, scores, ids, experts):
    """INT64 cumulative ends select grouped mode in the existing INT4 ABI."""
    ops = torch.ops.qwen36_int4
    ends, tokens, inverse = grouped_routes(scores, ids, experts)
    source = ops.pack(x.contiguous())

    def project(rows, bounds):
        packed = [t.index_select(0, rows) for t in source]
        gate_up = ops.matmul(*packed, *w.routed[0], bounds)
        # SwiGLU's ABI still limits a launch to 128 rows.
        waves = [ops.swiglu_pack(t) for t in gate_up.split(128)]
        hidden = [torch.cat(parts) for parts in zip(*waves, strict=True)]
        return ops.matmul(*hidden, *w.routed[1], bounds)

    if len(tokens) <= 5120:
        return project(tokens, ends).index_select(0, inverse)
    # Split *sorted* routes, not tokens. Each chunk may start or end inside
    # one expert. Rebase all 256 ends, including empty experts on both sides.
    parts = []
    bounds = ends.int()
    for offset in range(0, len(tokens), 5120):
        rows = tokens[offset:offset+5120]
        local = (bounds - offset).clamp(0, len(rows)).long()
        parts.append(project(rows, local))
    return torch.cat(parts).index_select(0, inverse)


def w4_expanded(x, w, scores, ids, experts, expand, project, merge, *, fused=None, scale_fn=None):
    """Expand the signed codes only; GMM uses its own activation rounding."""
    ends, tokens, inverse = grouped_routes(scores, ids, experts)
    scale = (scale_fn or activation_scale)(x).index_select(0, tokens)
    hidden = project(x.index_select(0, tokens), expand(w.routed[0][0]), ends, scale=scale)
    result = _routed_down(hidden, expand(w.routed[1][0]), ends, project, fused)
    # All pairs share a single GMM order. Gather in the merge kernel instead
    # of materializing a second [tokens*8,2048] FP16 buffer on every layer.
    return _w4_finish(x, w, scores, result, merge=merge, order=inverse)


def w4_prefill(x, w, scores, ids, experts, *, merge=None):
    """Amortize partially filled 16-row INT4 tiles while bounding the sort workspace."""
    outputs = []
    for h, s, idx in zip(x.split(4096), scores.split(4096), ids.split(4096), strict=True):
        if len(h) <= 512:
            outputs.append(w4_local(h, w, s, idx, experts=experts, merge=merge))
            continue
        routed = _w4_grouped(h, w, s, idx, experts)
        for rows, weights, result in zip(h.split(512), s.split(512), routed.split(4096), strict=True):
            outputs.append(_w4_finish(rows, w, weights, result, merge=merge))
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def pack_shared(weights, npu):
    """Prepare the Eco FP16 shared expert once, outside graph capture."""
    gate, up, down = weights
    if (gate.shape != (512, 2048) or up.shape != gate.shape or down.shape != (2048, 512)
            or any(part.dtype != torch.float16 for part in weights)):
        raise ValueError("expected Qwen4 shared FP16 gate, up and down matrices")
    return (npu.npu_format_cast(torch.cat((gate, up)), 29),
            npu.npu_format_cast(down.contiguous(), 29))


def w4_local(x, w, scores, ids, *, experts=None, merge=None, packed=None, vector=None):
    """Keep the 128-pair SwiGLU limit off the shared projections and merge."""
    if packed is not None and not 1 <= len(x) <= 32:
        raise ValueError("packed shared experts are for decode only")
    # 512 x Top8 stays within the grouped limit of 5120 pairs.
    if len(x) > 512:
        return torch.cat([w4_local(h, w, s, idx, experts=experts) for h, s, idx in
                          zip(x.split(512), scores.split(512), ids.split(512), strict=True)])
    if len(x) <= 16:
        routed = _w4_routed(x, w, ids)
    elif experts is not None and len(x) >= 128:
        routed = _w4_grouped(x, w, scores, ids, experts)
    else:
        routed = torch.cat([_w4_routed(h, w, idx)
                            for h, idx in zip(x.split(16), ids.split(16), strict=True)])
    return _w4_finish(x, w, scores, routed, packed, vector, merge)


def _w4_finish(x, w, scores, routed, packed=None, vector=None, merge=None, *, order=None):
    if packed is None:
        gate, up, down = w.shared
        shared = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
    else:
        gate_up, down = packed
        shared = F.linear(swiglu(F.linear(x, gate_up), vector), down)
    factor = F.linear(x, w.shared_gate).sigmoid()
    return combine(routed, order, scores, shared, factor, merge).half()
