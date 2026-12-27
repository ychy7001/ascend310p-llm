# SPDX-License-Identifier: Apache-2.0
"""Single-request Qwen4-35B-A3B decode for the 310P native operator ABI.

The caller supplies resident weights, prefill state, CPU PLE rows and an optional
in-place TP sum. No vLLM global registration or model loader side effects.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import decode_ops as ops
from .decode_dense import DynamicProjection, greedy_top2


class LayerOps:
    """Primitives shared between variable-length prefill and fixed decode."""

    hc_norm = None
    vector = None
    row_scale = None
    inject_banks = None
    joined_inject_calls = 0

    def _dense(self, x, bank):
        if isinstance(bank, DynamicProjection):
            return bank(x)
        if isinstance(bank, torch.Tensor):
            if bank.ndim == 2:
                return F.linear(x, bank)
            return self.npu.npu_grouped_matmul(x=[x], weight=[bank], group_list=self.group,
                                                split_item=2, group_list_type=0, group_type=0)[0]
        return self._w8(x, bank, self.group)

    def _w8(self, x, bank, ends, *, scale=None):
        weight, scales = bank
        if scale is None:
            scale = self.row_scale(x) if self.row_scale is not None else ops.activation_scale(x)
        return self.npu.npu_quant_grouped_matmul_dequant(
            x=x, quantized_weight=weight, weight_scale=scales, group_list=ends,
            x_scale=scale, quant_mode="pertoken")

    def _sum(self, partial):
        if self.tp == 1:
            return partial.half()
        total = partial.float().contiguous()
        self.reduce(total)
        return total.half()

    def _mix(self, x, w, y=None, *, gate_slices=None, prefill_hc=None):
        if y is None:
            gamma = w["hc_norm.weight"]
            norm = self.hc_norm if prefill_hc is None else prefill_hc
            y = (norm(x, gamma)[1] if norm is not None
                 else ops.norm_streams(x, gamma, 4, self.cfg.rms_norm_eps))
        inject = w.get("block_inject_weight.weight")
        raw = None
        bank = (self.inject_banks[inject] if self.inject_banks is not None and inject is not None
                and self.vector is None and gate_slices is None and len(y) >= 4096 else None)
        if bank is not None and bank.size(-1) == 272:
            projected = self._dense(y, bank)
            down = projected[:, :256].contiguous()
            raw = projected[:, 256:260].contiguous()
            self.joined_inject_calls += 1
        else:
            down = self._dense(y, w["input_mix_weight_down.weight"])
            if bank is not None:
                raw = self._dense(y, bank)[:, :4].contiguous()
        if bank is not None:
            self.inject_calls += 1
        return ops.mix_streams(y, down, w["input_mix_weight_up.weight"], inject, self.vector,
                               gate_slices=gate_slices, prefill_hc=prefill_hc, raw=raw)


class DecodeStep(LayerOps):
    """One graph bucket per worker. Only use after a complete prefill."""

    def __init__(self, cfg, layers, embedding, mixer, head, cache, rotary, *, tp, reduce=None,
                 dynamic=False, compact=False, width=1, pages=None, shard=None, shared=None, merge=None,
                 hc_norm=None, gdn_vector=None, vector=None, joint=None, gdn_gate=None, planner=None,
                 router_projection=None, row_scale=None, packed_shared=None, fuse_shared=False, causal=None):
        import torch_npu

        self.npu = torch_npu
        self.compact = compact
        self.merge = merge
        self.planner = planner
        self.row_scale = row_scale
        self.causal = causal
        if packed_shared is not None and (tp != 1 or len(packed_shared) != len(layers)):
            raise ValueError("expected one shared FP16 expert per Eco layer")
        self.packed_shared = packed_shared
        self.hc_norm = hc_norm
        self.gdn_vector = gdn_vector
        self.gdn_gate = gdn_gate
        self.vector = vector
        self.joint = joint
        if (hc_norm is not None or vector is not None) and cfg.rms_norm_eps != 1e-6:
            raise ValueError("native HC and QSA require epsilon 1e-6")
        if width not in (1, 2, 3, 4):
            raise ValueError("only K0..K3 supported")
        self.width = width
        self.cfg, self.layers, self.embedding = cfg, layers, embedding
        self.shard = shard
        if shard is not None:
            if (tp != 2 or not compact or len(head) != 4
                    or any(t.size(-1) * 2 != shard.size for t in head)):
                raise ValueError("need four equal projection tiles for greedy TP2")
            head = head[2 * shard.rank:2 * shard.rank + 2]
        self.mixer, self.head, self.tp, self.reduce = mixer, head, tp, reduce
        self.original_head = head
        self.capacity = rotary[0].size(-2)
        self.pages = pages
        if pages is not None:
            if set(pages) != set(cache.kv) or any(p.capacity != self.capacity for p in pages.values()):
                raise ValueError("missing or inconsistent QSA index state")
        if (len(layers) != 40 or cfg.hidden_size != 2048 or cfg.hc_count != 4 or tp not in (1, 2)
                or len(cache.gdn) != 30 or len(cache.kv) != 10 or len(cache.ple) != 1
                or (pages is None and self.capacity > cfg.indexer_budget) or self.capacity <= len(cache.ids)
                or (tp == 2) != (reduce is not None)):
            raise ValueError("unsupported Qwen4 short decode configuration")
        self.device = embedding.device
        self.cos, self.sin = (u[..., :width, :].reshape(width, 1, 1, -1).clone() for u in rotary[:2])
        self.slot = torch.zeros((1, 1), dtype=torch.int32, device=self.device)
        self.token = torch.zeros(width, dtype=torch.long, device=self.device)
        self.positions = torch.arange(self.capacity, device=self.device, dtype=torch.int32)
        self.experts = torch.arange(256, device=self.device, dtype=torch.int32)
        self.group = torch.full((1,), width, dtype=torch.long, device=self.device)
        self.shared_group = torch.full((2,), width, dtype=torch.long, device=self.device)
        self._prepare_experts(width, fuse_shared)
        self.lengths = self.group.int()
        self.start = torch.zeros_like(self.lengths)
        self.offsets = torch.arange(width, device=self.device, dtype=torch.int32)
        self.accepted = torch.ones_like(self.lengths)
        self.initialized = self.lengths.bool()
        self.qsl = torch.tensor([0, width], device=self.device, dtype=torch.int32)
        self.bias = embedding.new_zeros(layers[0].attention[1].size(1))
        self.router_projection = router_projection
        if router_projection is None:
            self.routers = [w.router.float().to(self.device) for w in layers]
        elif shared is not None and shared.router_projection is router_projection:
            self.routers = shared.routers
        else:
            self.routers = [router_projection.pack(w.router).to(self.device) for w in layers]
        self.gdn = {i: (conv.new_zeros(1, max(4, 2 + width), conv.size(-1)),
                        state.new_zeros(width, *state.shape[1:], dtype=torch.float16))
                    for i, (conv, state) in cache.gdn.items()}
        self.rates = joint.rates if joint is not None else None
        if gdn_gate is not None and self.rates is None:
            self.rates = {i: -layers[i].attention[2].float().exp() for i in self.gdn}
        self.kv = {}
        self.gains = {}
        for i, (k, v) in cache.kv.items():
            if k.shape != v.shape or k.shape[:2] != (1, 2 // tp) or k.size(-1) != cfg.head_dim:
                raise ValueError("unsupported KV layout")
            if pages is None:
                self.kv[i] = k.new_zeros(self.capacity, 2, k.size(1), k.size(-1))
            elif "indexer.index_qk_proj.weight" not in layers[i].attention:
                raise ValueError("paged QSA requires the checkpoint indexer")
            self.gains[i] = tuple((layers[i].attention[key + "_norm.weight"].float() + 1).half()
                                  for key in ("q", "k"))
        self.ple_layer, = cache.ple
        ple = layers[self.ple_layer].ple
        kernel = ple["conv1d.weight"].shape[0]
        self.ple_row = embedding.new_zeros(width, ple["key_proj.weight"].size(-1))
        self.tail = embedding.new_zeros((kernel - 1) * cfg.ngram_size, cfg.hidden_size * cfg.hc_count)
        self.tails = embedding.new_zeros(width, *self.tail.shape)
        self.conv_state = embedding.new_zeros(1, kernel, self.tail.size(1))
        self.conv_qsl = torch.tensor([0, kernel], device=self.device, dtype=torch.int32)
        self.conv_bias = embedding.new_zeros(self.tail.size(1))
        self.fresh = self.start.bool()
        self.graph = None
        self.eager_decode = False
        self.length = None
        self.pending = False
        self.dynamic = {}
        if shared is not None:
            if not dynamic or shared.layers is not layers or shared.shard is not shard:
                raise ValueError("incompatible bucket weight owner")
            self.dynamic, self.head = shared.dynamic, shared.head
        elif dynamic:
            for i in self.gdn:
                projections = layers[i].attention[0]
                pairs = [projections["in_proj_" + k] for k in ("qkv", "z")]
                if all(isinstance(p, torch.Tensor) for p in pairs):
                    self.dynamic[i] = DynamicProjection.pack(torch.cat(pairs), self.npu)
            # QSA Q/K/V and TP2 GDN are already W8 in these two weight layouts.
            self.head = [DynamicProjection.pack(self.npu.npu_format_cast(bank, 2)[0].T, self.npu)
                         for bank in head]

    def seed(self, cache):
        length = len(cache.ids)
        if not 1 <= length <= self.capacity - self.width:
            raise ValueError("prefix does not fit decode bucket")
        self.length = None
        if self.pages is not None:
            for i, page in self.pages.items():
                kv = torch.stack([u[0].transpose(0, 1) for u in cache.kv[i]], 1)
                if len(kv) != length:
                    raise ValueError("inconsistent paged QSA prefix")
                page.seed(cache.indexer[i], kv)
        for i, (conv, state) in self.gdn.items():
            a, b = cache.gdn[i]
            conv.zero_()
            conv[:, :a.size(1)].copy_(a)
            state.zero_()
            state[:1].copy_(b.half())
        for i, bank in self.kv.items():
            rows = torch.stack([u[0].transpose(0, 1) for u in cache.kv[i]], 1)
            if rows.shape != bank[:length].shape:
                raise ValueError("inconsistent prefill length")
            bank.zero_()
            bank[:length].copy_(rows.contiguous())
        tail = cache.ple[self.ple_layer][-len(self.tail):]
        self.tail.zero_()
        self.tail[-len(tail):].copy_(tail)
        self.tails[0].copy_(self.tail)
        self.accepted.fill_(1)
        self.length = length
        self.pending = False

    def _ple(self, x, w):
        gated, normalized = ops.ple_inputs(x, self.ple_row, w, self.cfg)
        tail = self.tail if self.width == 1 else self.tails.index_select(0, self.accepted - 1)[0]
        if self.causal is not None:
            y, states = self.causal(normalized, w["conv1d.weight"], dilation=self.cfg.ngram_size,
                                    history=tail.unsqueeze(0))
            if self.width == 1:
                self.tail.copy_(states[0])
            else:
                self.tails.copy_(states)
            return x + (gated + y)
        conv = []
        for j in range(self.width):
            rows, tail = ops.ple_window(tail, normalized[j:j+1], self.cfg.ngram_size)
            if self.width > 1:
                self.tails[j].copy_(tail)
            y = torch.ops._C_ascend.npu_causal_conv1d_310(
                rows, w["conv1d.weight"], self.conv_bias, self.conv_state, self.conv_qsl,
                self.start, self.fresh, None, 1, -1, 0)
            conv.append(y[-1:])
        if self.width == 1:
            self.tail.copy_(tail)
        return x + (gated + torch.cat(conv))

    def _gdn(self, x, i, w):
        proj, kernel, log_rate, bias, norm = w
        conv, state = self.gdn[i]
        if self.joint is not None and self.tp == 2:
            raw, z, b, a = self.joint.gdn(i, x, self._dense, strided=self.gdn_gate is not None)
        else:
            if i in self.dynamic:
                raw, z = self.dynamic[i](x).split((8192 // self.tp, 4096 // self.tp), -1)
            else:
                raw, z = (self._dense(x, proj["in_proj_" + key]) for key in ("qkv", "z"))
            b, a = (self._dense(x, proj["in_proj_" + key]) for key in ("b", "a"))
        resume = self.accepted if self.width > 1 else None
        y = torch.ops._C_ascend.npu_causal_conv1d_310(
            raw.contiguous(), kernel, self.bias, conv, self.qsl, self.start,
            self.initialized if resume is None else None, resume, 1, -1, int(self.width > 1))
        heads = 16 // self.tp
        q, k, v = ops.gdn_prepare(y, heads, self.gdn_vector)
        rate = self.rates[i] if self.rates is not None else -log_rate.float().exp()
        if self.gdn_gate is None:
            g = rate * F.softplus(a.float() + bias)
            beta = b.sigmoid()
        else:
            beta, g = self.gdn_gate(b, a, bias, rate)
        core = torch.ops._C_ascend.npu_recurrent_gated_delta_rule_310(
            query=q, key=k, value=v, g=g, beta=beta, state=state,
            actual_seq_lengths=self.lengths, ssm_state_indices=self.offsets,
            num_accepted_tokens=resume, gk=None, scale_value=128 ** -0.5)
        hidden = ops.gdn_finish(core, z, norm, heads, self.gdn_vector)
        return self._sum(self._dense(hidden, proj["out_proj"]))

    def _qsa(self, x, i, w, future, slots):
        d = self.cfg.head_dim
        if self.joint is not None:
            qg, k, v = self.joint.qsa(i, x, self._dense)
        else:
            qg, k, v = (self._dense(x, w[name + "_proj.weight"]) for name in ("q", "k", "v"))
        n = len(x)

        def prepare(t, gain):
            value = self.npu.npu_rms_norm(t.contiguous(), gain, epsilon=self.cfg.rms_norm_eps)[0]
            return ops.rotate_half(value, self.cos, self.sin)

        if self.vector is not None:
            q, k = self.vector.rotate(qg, k, self.gains[i], self.cos, self.sin)
        else:
            q = prepare(qg.reshape(n, -1, 1, 2 * d)[..., :d], self.gains[i][0])
            k = prepare(k.reshape(n, -1, 1, d), self.gains[i][1])
        row = torch.cat((k.flatten(1), v), dim=1)
        if self.pages is None:
            bank = self.kv[i]
            self.npu.npu_scatter_nd_update_(bank.view(-1, row.size(-1)), slots, row)
            ctx = self._attend(q, bank, future)
        else:
            index = self._dense(x, w["indexer.index_qk_proj.weight"])
            ctx = self.pages[i].update(q, row.view(n, 2, -1, d), index, slots)
        hidden = ops.qsa_gate(qg, ctx, self.vector)
        return self._sum(self._dense(hidden, w["o_proj.weight"]))

    def _prepare_experts(self, n, fuse_shared):
        self.target_planner = self.planner
        # Bound both the scale and SwiGLU kernels to 256 rows.
        self.fuse_shared = fuse_shared and n <= 24
        if self.tp == 2 and self.layers[0].routed[0].size(0) == 257:
            self.target_planner = self.planner.with_shared(n, self.device, active=self.fuse_shared)
        elif fuse_shared:
            raise ValueError("joint W8 experts require 257 groups")

    def _attend(self, query, bank, future):
        return ops.attend(query, *bank.permute(1, 2, 0, 3).unbind(0), future)

    def _locations(self):
        slots = self.slot + self.offsets[:, None]
        return slots, self.positions > slots

    def forward(self):
        x = self.embedding.index_select(0, self.token).repeat(1, 4)
        slots, future = self._locations()
        normalized = None
        for i, w in enumerate(self.layers):
            if w.ple is not None:
                x = self._ple(x, w.ple)
            hidden, gate = self._mix(x, w.hc[0], normalized)
            y = (self._gdn(hidden, i, w.attention) if i in self.gdn
                 else self._qsa(hidden, i, w.attention, future, slots))
            x, normalized = ops.inject_streams(x, gate, y, self.hc_norm, w.hc[1]["hc_norm.weight"])
            hidden, gate = self._mix(x, w.hc[1], normalized)
            scores, ids = ops.route(hidden, self.routers[i], self.router_projection)
            if self.tp == 1:
                bank = None if self.packed_shared is None else self.packed_shared[i]
                y = ops.w4_local(hidden, w, scores, ids, merge=self.merge, packed=bank, vector=self.vector)
            else:
                y = self._sum(ops.w8_local(hidden, w, scores, ids, self.experts, self.shared_group,
                                           self._w8, merge=self.merge, vector=self.vector, planner=self.target_planner,
                                           fuse_shared=self.fuse_shared))
            if i + 1 == len(self.layers):
                next_gain = self.mixer["hc_norm.weight"]
            else:
                nxt = self.layers[i + 1]
                next_gain = nxt.hc[0]["hc_norm.weight"] if nxt.ple is None else None
            x, normalized = ops.inject_streams(x, gate, y, self.hc_norm, next_gain)
        self.hidden = x
        mixed, _ = self._mix(x, self.mixer, normalized)
        logits = torch.cat([self._dense(mixed, part) for part in self.head], dim=-1)
        if self.shard is not None:
            return self.shard.greedy(logits)
        if self.compact:
            return logits, greedy_top2(logits)
        return logits

    def capture(self):
        if self.graph is not None or self.length is not None:
            raise RuntimeError("capture must precede request state initialization")
        current = torch.npu.current_stream(self.device)
        stream = torch.npu.Stream(device=self.device)
        stream.wait_stream(current)
        with torch.npu.stream(stream):
            for _ in range(2):
                self.forward()
        current.wait_stream(stream)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            self.output = self.forward()
        self.graph = graph

    def replay(self, token, position, rotary, ple_row):
        end = position + self.width
        if (self.graph is None and not self.eager_decode) or self.length != position or self.pending or end > self.capacity:
            raise ValueError("decode state was not seeded or position is out of order")
        if token.shape != (self.width,) or ple_row.shape != self.ple_row.shape:
            raise ValueError("wrong token or PLE batch for graph bucket")
        self.slot.fill_(position)
        self.token.copy_(token)
        self.cos.copy_(rotary[0][..., position:end, :].reshape_as(self.cos))
        self.sin.copy_(rotary[1][..., position:end, :].reshape_as(self.sin))
        self.ple_row.copy_(ple_row)
        self._execute()
        if self.width == 1:
            self.length = end
        else:
            self.pending = True
        return self.output

    def _execute(self):
        if self.eager_decode:
            self.output = self.forward()
        else:
            self.graph.replay()

    def commit(self, count):
        """Retain the anchor and only the accepted draft prefix, never a rejected slot."""
        if not self.pending or type(count) is not int or not 1 <= count <= self.width:
            raise ValueError("invalid speculative commit")
        self.accepted.fill_(count)
        self.length += count
        self.pending = False
