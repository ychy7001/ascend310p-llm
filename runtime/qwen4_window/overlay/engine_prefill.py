# SPDX-License-Identifier: Apache-2.0
"""Variable-length Qwen4 prefill over the same resident banks as decode."""
from __future__ import annotations

from types import SimpleNamespace

import torch
from split_w4 import conv_tiles, ple_tiles, prepare_vectors, finish_vectors, tiles
import torch.nn.functional as F

from . import decode_ops as ops
from .decode_graph import LayerOps
from .decode_pages import PrefillMasks
from .decode_ple import prompt_rows


PACK_LIMIT = 4096


def packed_router(lengths):
    """Keep the FP32 linear reduction used by each solo W8 prompt on 310P3."""
    # At 97 rows the pinned stack switches reduction order. Merge adjacent
    # prompts only while a short projection stays short and a long one long.
    sizes = []
    for n in lengths:
        if n <= 0:
            raise ValueError("empty prompt")
        if sizes and (sizes[-1] + n <= 96 or (sizes[-1] > 96 and n > 96)):
            sizes[-1] += n
        else:
            sizes.append(n)
    if len(sizes) < 2:
        return None

    def project(hidden, router):
        return torch.cat([F.linear(rows, router) for rows in hidden.float().split(sizes)])

    return project


def gdn_blocks(length, *, whole=False):
    """The chunk operator gets complete 64-row tiles. Never pad recurrent state."""
    if length < 1:
        raise ValueError("empty GDN prompt")
    boundary = length // 64 * 64
    # Native WY still uses 64-row tiles internally, with FP32 state between tiles.
    span = min(boundary, 8192) if whole and boundary > 16384 else (boundary if whole and boundary else 256)
    for start in range(0, boundary, span):
        yield start, min(start + span, boundary)
    for start in range(boundary, length):
        yield start, start + 1


def rotary_table(cfg, capacity, device):
    width = int(cfg.head_dim * cfg.partial_rotary_factor)
    inv = 1 / cfg.rope_parameters["rope_theta"] ** (torch.arange(0, width, 2).float() / width)
    theta = (torch.arange(capacity)[:, None] * inv).repeat(1, 2)[None, None]
    return theta.cos().half().to(device), theta.sin().half().to(device)


class Prefill(LayerOps):
    reuse_scale = True
    reuse_input_scale = False
    prefill_inputs = None
    joined_input_calls = 0
    half_attention_sum = False
    half_calls = 0
    prefill_hc = None
    prefill_gdn = None
    prefill_swiglu = None
    prefill_scale = None
    group_w4_prefill = False
    prefill_merge = None
    w4_expand = None

    def __init__(self, weights, rotary, stage, reduce, *, keep_hidden=False, page_factory=None, gather=None,
                 causal=None, prefill_hc=None, whole_wy=False, group_w4_prefill=False, prefill_merge=None,
                 w4_expand=None, prefill_gdn=None, align_hc_inject=False, prefill_swiglu=None,
                 reuse_input_scale=False, prefill_scale=None, half_attention_sum=False, join_hc_inject=False,
                 join_prefill_inputs=False):
        import torch_npu

        self.npu = torch_npu
        self.weights, self.cfg, self.tp = weights, weights.cfg, weights.tp
        self.rotary, self.stage, self.reduce = rotary, stage, reduce
        self.keep_hidden = keep_hidden
        self.causal = causal
        self.prefill_hc = prefill_hc
        self.prefill_gdn = prefill_gdn
        self.prefill_swiglu = prefill_swiglu
        self.reuse_input_scale = reuse_input_scale
        self.half_attention_sum = half_attention_sum
        self.prefill_scale = prefill_scale
        self.whole_wy = whole_wy
        self.group_w4_prefill = group_w4_prefill
        self.prefill_merge = prefill_merge
        self.w4_expand = w4_expand
        self.page_factory, self.gather = page_factory, gather
        self.device = weights.embedding.device
        self.experts = torch.arange(256, device=self.device, dtype=torch.int32)
        self.slot = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.one = torch.ones_like(self.slot)
        self.routers = [layer.router.float().to(self.device) for layer in weights.layers]
        if join_prefill_inputs:
            from .decode_dense import join_int8

            if self.tp != 2 or not reuse_input_scale:
                raise ValueError("joined prefill inputs require W8 TP2 and input scale reuse")
            self.prefill_inputs = {}
            for i, layer in enumerate(weights.layers):
                w = layer.attention
                if layer.kind == "linear_attention":
                    parts = [w[0]["in_proj_" + k] for k in ("z", "b", "a")]
                    widths = (2048, 16, 16)
                else:
                    parts = [w[k + "_proj.weight"] for k in ("k", "v", "indexer.index_qk")]
                    widths = (256, 256, 640)
                self.prefill_inputs[i] = join_int8(parts, widths, torch_npu), widths
        if align_hc_inject:
            self.inject_banks = {}
            for layer in weights.layers:
                for branch in layer.hc:
                    weight = branch["block_inject_weight.weight"]
                    if weight.shape != (4, 8192) or weight.dtype != torch.float16:
                        raise ValueError("expected FP16 HC injection [4,8192]")
                    bank = F.pad(weight, (0, 0, 0, 12)).T[None].contiguous()
                    if join_hc_inject:
                        down = torch_npu.npu_format_cast(branch["input_mix_weight_down.weight"], 2)
                        if down.shape != (1, 8192, 256) or down.dtype != weight.dtype:
                            raise ValueError("expected FP16 HC down [1,8192,256]")
                        bank = torch.cat((down, bank), dim=-1)
                    self.inject_banks[weight] = torch_npu.npu_format_cast(bank, 29)
            self.inject_calls = 0

    def _conv(self, rows, kernel):
        return conv_tiles(self._conv_launch, rows, kernel)

    def _conv_launch(self, rows, kernel):
        size = rows.size(-1)
        state = rows.new_zeros(1, kernel.size(0), size)
        lengths = torch.tensor([0, len(rows)], device=self.device, dtype=torch.int32)
        y = torch.ops._C_ascend.npu_causal_conv1d_310(
            rows.contiguous(), kernel, rows.new_zeros(size), state, lengths, self.slot,
            self.slot.bool(), None, 1, -1, 0)
        return y, state

    def _ple(self, x, i, w, cache):
        stage = self.stage
        ids = prompt_rows(cache.ids, stage.metadata, stage.eos)
        rows = stage.table.lookup_rows(ids, prefetch=stage.prefetch)
        gated, normalized = ple_tiles(ops, x, rows.flatten(1).half().to(self.device), w, self.cfg)
        dilation = self.cfg.ngram_size
        if self.causal is not None:
            conv, _ = self.causal(normalized, w["conv1d.weight"], dilation=dilation)
        else:
            streams = [self._conv(normalized[j::dilation], w["conv1d.weight"])[0]
                       for j in range(min(len(x), dilation))]
            padded = [F.pad(s, (0, 0, 0, len(streams[0]) - len(s))) for s in streams]
            conv = torch.stack(padded, 1).flatten(0, 1)[:len(x)]
            del streams, padded
        cache.ple[i] = normalized[-9:].clone()
        del normalized
        return x + (gated + conv)

    def row_scale(self, x):
        if self.prefill_scale is not None and 4096 <= len(x) <= 16384 and x.size(1) in (256, 2048, 4096):
            return self.prefill_scale(x)
        if self.prefill_scale is not None and len(x) > 16384 and x.size(1) in (256, 2048, 4096):
            return torch.cat([self.prefill_scale(x[s]) for s in tiles(len(x))])
        return ops.activation_scale(x)

    def _input_projections(self, x, banks, i):
        scale = self.row_scale(x)
        if self.prefill_inputs is not None:
            # Leave the large QKV or Q projection contiguous and unsplit.
            joint, widths = self.prefill_inputs[i]
            first = self._w8(x, next(iter(banks)), self.group, scale=scale)
            rest = self._w8(x, joint, self.group, scale=scale)
            self.joined_input_calls += 1
            return first, *(t.contiguous() for t in rest.split(widths, -1))
        return tuple(self._w8(x, bank, self.group, scale=scale) for bank in banks)

    def _attention_sum(self, partial, segments):
        # Only two already-rounded attention projections. MoE accumulates in FP32.
        if (self.half_attention_sum and self.tp == 2 and len(segments) == 1
                and len(partial) >= 4096 and partial.dtype == torch.float16):
            total = partial.contiguous()
            self.reduce(total)
            self.half_calls += 1
            return total
        return self._sum(partial)

    def _gdn(self, x, i, w, segments):
        proj, kernel, log_rate, bias, norm = w
        banks = (proj["in_proj_" + k] for k in ("qkv", "z", "b", "a"))
        if self.reuse_input_scale and self.tp == 2 and len(x) >= 4096 and len(segments) == 1:
            raw, z, b, a = self._input_projections(x, banks, i)
        else:
            raw, z, b, a = (self._dense(x, bank) for bank in banks)
        g = -log_rate.float().exp() * F.softplus(a.float() + bias)
        beta = b.sigmoid()
        chunks = [self._gdn_sequence(raw[s], g[s], beta[s], i, kernel, cache) for s, cache in segments]
        core = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
        if self.prefill_gdn is not None and 128 <= len(x) <= 81920:
            hidden = finish_vectors(self.prefill_gdn, core, z, norm, 16 // self.tp)
        else:
            core = core.float()
            y = core * torch.rsqrt(core.square().mean(-1, keepdim=True) + 1e-6)
            hidden = (norm * y.half() * z.reshape(-1, 128).float().sigmoid()).half().reshape_as(z)
        return self._attention_sum(self._dense(hidden, proj["out_proj"]), segments)

    def _gdn_sequence(self, raw, g, beta, i, kernel, cache):
        from vllm_ascend._310p.ops.fla.chunk_gated_delta_rule import chunk_gated_delta_rule_310

        y, conv = (self._conv(raw, kernel) if self.causal is None else
                   self.causal(raw.contiguous(), kernel, dilation=1))
        if self.prefill_gdn is not None and 128 <= len(raw) <= 81920:
            q, k, v = prepare_vectors(self.prefill_gdn, y, 16 // self.tp)
        else:
            width = 2048 // self.tp
            q, k, v = (t.reshape(len(raw), -1, 128).contiguous() for t in y.split((width, width, 2 * width), -1))

            def normalized(t):
                t = t.float()
                return (t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)).half()

            q, k = normalized(q), normalized(k)
        state = torch.zeros((1, v.size(1), 128, 128), device=self.device, dtype=torch.float32)
        outputs = []
        for start, end in gdn_blocks(len(raw), whole=self.whole_wy):
            if end == start + 1:
                state = state.half()
                core = torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
                    query=q[start:end], key=k[start:end], value=v[start:end], g=g[start:end],
                    beta=beta[start:end], state=state, actual_seq_lengths=self.one,
                    ssm_state_indices=self.slot, num_accepted_tokens=None, gk=None, scale_value=128 ** -0.5)
            else:
                core, state = chunk_gated_delta_rule_310(
                    *(t[None, start:end].contiguous() for t in (q, k, v, g, beta)),
                    initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=False)
            outputs.append(core.reshape(-1, 128))
        cache.gdn[i] = conv, state
        return outputs[0] if self.whole_wy and len(outputs) == 1 else torch.cat(outputs)

    def _qsa(self, x, i, w, segments, masks):
        if self.reuse_input_scale and self.page_factory is not None and len(x) >= 4096 and len(segments) == 1:
            banks = (w[key + "_proj.weight"] for key in ("q", "k", "v", "indexer.index_qk"))
            qg, k, v, index = self._input_projections(x, banks, i)
            rows = [self._qsa_sequence(x, qg, k, v, i, w, segments[0][1], masks, index=index)]
        else:
            qg, k, v = (self._dense(x, w[key + "_proj.weight"]) for key in ("q", "k", "v"))
            rows = [self._qsa_sequence(x[s], qg[s], k[s], v[s], i, w, cache, masks) for s, cache in segments]
        hidden = rows[0] if len(rows) == 1 else torch.cat(rows)
        return self._attention_sum(self._dense(hidden, w["o_proj.weight"]), segments)

    def _qsa_sequence(self, x, qg, k, v, i, w, cache, masks, *, index=None):
        n, d = len(x), self.cfg.head_dim
        cos, sin = (t[:, :, :n].reshape(n, 1, -1) for t in self.rotary)

        def prepare(t, key):
            gain = (1 + w[key + "_norm.weight"].float()).half()
            normalized = self.npu.npu_rms_norm(t.contiguous(), gain, epsilon=self.cfg.rms_norm_eps)[0]
            return ops.rotate_half(normalized, cos, sin)

        q, gate = qg.reshape(n, -1, 2 * d).chunk(2, -1)
        q, k = prepare(q, "q"), prepare(k.reshape(n, -1, d), "k")
        keys, values = k.transpose(0, 1), v.reshape_as(k).transpose(0, 1)
        cache.kv[i] = keys[None], values[None]
        if self.page_factory is not None:
            if index is None:
                index = self._dense(x, w["indexer.index_qk_proj.weight"])
            cache.indexer[i] = index[:, -128:].contiguous()
            if n > self.cfg.indexer_budget:
                # Use a layer-local FP16 workspace, even for INT8 decode.
                ctx = self.page_factory(i).prefill(q, torch.stack((k, v.reshape_as(k)), 1), index,
                                                   rank=self.weights.rank, gather=self.gather, shared_kv=True,
                                                   masks=masks)
                return ctx * gate.reshape(n, -1).sigmoid()
        context = []
        for start in range(0, n, 256):
            end = min(n, start + 256)
            future = masks.causal(start, end)
            context.append(ops.attend(q[start:end], keys[:, :end], values[:, :end], future))
        return torch.cat(context) * gate.reshape(n, -1).sigmoid()

    def __call__(self, tokens):
        caches, logits = self.packed([tokens])
        return caches[0], logits[0]

    def packed(self, prompts):
        """Batch token-wise work only. Recurrence, RoPE and PLE restart at each slice."""
        if not 1 <= len(prompts) <= 8 or (self.page_factory is not None and len(prompts) != 1):
            raise ValueError("need 1..8 dense prompts or one paged prompt")
        segments = []
        end = 0
        for tokens in prompts:
            if (not 1 <= len(tokens) < self.rotary[0].size(-2)
                    or (len(tokens) > self.cfg.indexer_budget and self.page_factory is None)
                    or (len(prompts) > 1 and end + len(tokens) > PACK_LIMIT)):
                raise ValueError("prefill outside QSA or pack capacity")
            cache = SimpleNamespace(ids=torch.tensor(tokens, dtype=torch.long), kv={}, gdn={}, ple={}, indexer={})
            segments.append((slice(end, end + len(tokens)), cache))
            end += len(tokens)
        ids = torch.cat([c.ids for _, c in segments])
        x = self.weights.embedding.index_select(0, ids.to(self.device)).repeat(1, self.cfg.hc_count)
        masks = PrefillMasks(max(map(len, prompts)), self.device)
        self.group = torch.full((1,), len(x), dtype=torch.long, device=self.device)
        shared = self.group.repeat(2)
        gate_slices = tuple(s for s, _ in segments) if self.tp == 2 and len(segments) > 1 else None
        projection = packed_router(map(len, prompts)) if gate_slices else None
        hc = self.prefill_hc if len(x) >= 8 else None
        fused = self.prefill_swiglu if len(x) >= 4096 else None
        normalized = None
        for i, layer in enumerate(self.weights.layers):
            if layer.ple is not None:
                parts = [self._ple(x[s], i, layer.ple, c) for s, c in segments]
                x = parts[0] if len(parts) == 1 else torch.cat(parts)
                del parts
            hidden, gate = self._mix(x, layer.hc[0], normalized, gate_slices=gate_slices, prefill_hc=hc)
            del normalized
            if layer.kind == "linear_attention":
                y = self._gdn(hidden, i, layer.attention, segments)
            else:
                y = self._qsa(hidden, i, layer.attention, segments, masks)
            gain = layer.hc[1]["hc_norm.weight"] if hc is not None else None
            x, normalized = ops.inject_streams(x, gate, y, hc, gain)
            del hidden, gate, y
            hidden, gate = self._mix(x, layer.hc[1], normalized, gate_slices=gate_slices, prefill_hc=hc)
            del normalized
            scores, ids = ops.route(hidden, self.routers[i], projection)
            if self.tp == 1 and self.w4_expand is not None and 4096 <= len(hidden) <= 81920:
                from split_w4 import split_w4
                y = split_w4(ops.w4_expanded, hidden, layer, scores, ids, self.experts,
                                    self.w4_expand, self._w8, self.prefill_merge, fused=fused, scale_fn=self.row_scale)
            elif self.tp == 1:
                project = ops.w4_prefill if self.group_w4_prefill else ops.w4_local
                y = project(hidden, layer, scores, ids, experts=self.experts, merge=self.prefill_merge)
            else:
                y = self._sum(ops.w8_local(hidden, layer, scores, ids, self.experts, shared, self._w8,
                                           merge=self.prefill_merge, fused=fused, scale_fn=self.row_scale,
                                           reuse_scale=self.reuse_scale and len(hidden) >= 512))
            # PLE changes the residual; the final mixer only needs the prompt tails.
            gain = None
            if hc is not None and i + 1 < len(self.weights.layers):
                nxt = self.weights.layers[i+1]
                if nxt.ple is None:
                    gain = nxt.hc[0]["hc_norm.weight"]
            x, normalized = ops.inject_streams(x, gate, y, hc, gain)
            del hidden, gate, y
        if self.keep_hidden:
            for s, cache in segments:
                cache.hidden = x[s]
        self.group.fill_(len(prompts))
        tails = x[-1:] if len(prompts) == 1 else torch.cat([x[s][-1:] for s, _ in segments])
        mixed, _ = self._mix(tails, self.weights.mixer)
        first = torch.cat([self._dense(mixed, part) for part in self.weights.head], -1)
        return [cache for _, cache in segments], first
