# SPDX-License-Identifier: Apache-2.0
"""Qwen4 one-layer proposer. The draft is approximate; target verification is mandatory."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from . import decode_ops as ops
from .decode_dense import DynamicProjection, candidate_ids, symmetric_rows


def accept_prefix(proposals, verified):
    """Number of input positions retained, including the anchor."""
    if not proposals or len(verified) != len(proposals) + 1:
        raise ValueError("need one target prediction per verification input")
    for j, token in enumerate(proposals):
        if token != verified[j]:
            return j + 1
    return len(verified)


def _weights(root, device, npu):
    from safetensors import safe_open

    root = Path(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    with ExitStack() as stack:
        handles = {}
        for name, path in index.items():
            if name.startswith("mtp.") and path not in handles:
                if Path(path).name != path:
                    raise ValueError("unexpected shard path")
                handles[path] = stack.enter_context(safe_open(root / path, framework="pt"))

        def expert(suffix, n, k):
            name = "mtp.layers.0.mlp.experts." + suffix
            source = handles[index[name]].get_slice(name)
            if source.get_shape() != [256, n, k]:
                raise ValueError("unexpected draft expert layout")
            bank = torch.empty((256, n, k), device=device, dtype=torch.int8)
            scale = torch.empty((256, n), device=device, dtype=torch.float32)
            for j in range(0, 256, 4):
                codes, scales = symmetric_rows(source[j:j+4].reshape(-1, k))
                bank[j:j+4].copy_(codes.view(4, n, k))
                scale[j:j+4].copy_(scales.view(4, n))
            return npu.npu_format_cast(bank, 29), scale

        routed = (expert("gate_up_proj", 1024, 2048), expert("down_proj", 2048, 512))
        rest = {k[4:]: handles[path].get_tensor(k).half().to(device) for k, path in index.items()
                if k.startswith("mtp.") and ".experts." not in k and ".indexer." not in k}
    return routed, rest


class Draft:
    """Single-request unrolled K proposals. Keep the target's four-stream state."""

    def __init__(self, target, source):
        self._load(target, source)
        self.kv = target.embedding.new_zeros(target.capacity, 2, 2, self.cfg.head_dim)
        self.hidden = target.embedding.new_zeros(1, 8192)
        self.token = torch.zeros(1, device=self.device, dtype=torch.long)
        self.cos = target.cos.new_zeros((self.depth, 1, 1, target.cos.size(-1)))
        self.sin = torch.zeros_like(self.cos)

    def _load(self, target, source, shared=None):
        # The proposal layer owns dense KV. Only the target's paged QSA
        # decides acceptance; approximate draft states never seed its pages.
        if target.width < 2:
            raise ValueError("draft needs a verification bucket")
        self.target = target
        self.depth = target.width - 1
        self.device = target.device
        self.npu = target.npu
        self.cfg = target.cfg
        self.positions = target.positions
        self.slot = torch.zeros_like(target.slot)
        self.graph = None
        if shared is not None:
            self.routed, self.w, self.layer = shared.routed, shared.w, shared.layer
            self.gate, self.vocab, self.shortlist = shared.gate, shared.vocab, shared.shortlist
            self.gains = shared.gains
            return
        self.routed, self.w = _weights(source, self.device, self.npu)
        self.layer = {k[9:]: v for k, v in self.w.items() if k.startswith("layers.0.")}
        self.gains = tuple((1 + self.layer[f"self_attn.{name}_norm.weight"].float()).half()
                           for name in ("q", "k"))
        self.gate = self.layer["mlp.gate.weight"].float()
        self.vocab = torch.cat([self.npu.npu_format_cast(t, 2)[0].T.contiguous()
                                for t in target.original_head])
        self.shortlist = DynamicProjection.pack(self.vocab, self.npu)

    def _combine(self, hidden, tokens):
        def project(x, name):
            gain = self.w["pre_fc_norm_" + name + ".weight"]
            normed = ops.norm_streams(x, gain, 1, self.cfg.rms_norm_eps)
            return F.linear(normed.reshape(-1, 2048), self.w["fc_" + name + ".weight"])
        emb = project(self.target.embedding.index_select(0, tokens), "embedding")
        return (project(hidden, "hidden").view(-1, 4, 2048) + emb[:, None]).flatten(1)

    def _mix(self, x, prefix, y=None, vector=None):
        w = self.w
        if y is None:
            y = ops.norm_streams(x, w[prefix + "hc_norm.weight"], 4, self.cfg.rms_norm_eps)
        down = F.linear(y, w[prefix + "input_mix_weight_down.weight"])
        return ops.mix_streams(y, down, w[prefix + "input_mix_weight_up.weight"],
                               w.get(prefix + "block_inject_weight.weight"), vector)

    def _rotate(self, x, name, cos, sin):
        gain = (1 + self.layer["self_attn." + name + "_norm.weight"].float()).half()
        y = self.npu.npu_rms_norm(x.contiguous(), gain, epsilon=self.cfg.rms_norm_eps)[0]
        return ops.rotate_half(y, cos, sin)

    def _kv(self, x, cos, sin, qg=None):
        k, v = (F.linear(x, self.layer["self_attn." + field + "_proj.weight"]) for field in ("k", "v"))
        if qg is not None:
            q, k = self.target.vector.rotate(qg, k, self.gains, cos, sin)
        else:
            k = self._rotate(k.view(len(x), 2, 1, 256), "k", cos, sin)
        row = torch.stack((k.view(len(x), 2, 256), v.view(len(x), 2, 256)), 1)
        return row if qg is None else (q, row)

    def seed(self, hidden, ids, rotary):
        # Pair target state t with token t+1. The final state waits for the anchor.
        if len(hidden) != len(ids) or len(ids) > self.target.capacity:
            raise ValueError("inconsistent prefill hidden states")
        self.kv.zero_()
        self.refresh(0, hidden[:-1], ids[1:], rotary)
        self.hidden.copy_(hidden[-1:])

    def refresh(self, pos, hidden, tokens, rotary):
        if len(tokens) == 0:
            return
        n = len(tokens)
        x = self._combine(hidden, tokens.to(self.device))
        y, _ = self._mix(x, "layers.0.attn_hyper_connection.")
        cos, sin = (t[..., pos:pos+n, :].reshape(n, 1, 1, -1) for t in rotary[:2])
        self.kv[pos:pos+n].copy_(self._kv(y, cos, sin))

    def _moe(self, x):
        scores, ids = ops.route(x, self.gate)
        ends, tokens, order = ops.grouped_routes(scores, ids, self.target.experts, self.target.planner)
        rows = x.repeat(8, 1) if tokens is None else x.index_select(0, tokens)
        up = self.target._w8(rows, self.routed[0], ends)
        y = self.target._w8(ops.swiglu(up, self.target.vector), self.routed[1], ends)
        gate, up, down = (self.layer["mlp.shared_expert." + key + "_proj.weight"]
                          for key in ("gate", "up", "down"))
        shared = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
        coef = F.linear(x, self.layer["mlp.shared_expert_gate.weight"]).sigmoid()
        return ops.combine(y, order, scores, shared, coef, self.target.merge).half()

    def _initial(self):
        return self.hidden

    def _attend(self, query, row, pos):
        self.npu.npu_scatter_nd_update_(self.kv.flatten(1), pos, row.flatten(1))
        k, v = self.kv.permute(1, 2, 0, 3).unbind(0)
        return ops.attend(query, k, v, self.positions > pos)

    def forward(self):
        tokens, state = [], self._initial()
        token = self.token
        attn, mlp = "layers.0.attn_hyper_connection.", "layers.0.mlp_hyper_connection."
        mixer = "hyper_connection_mixer."
        hc = self.target.hc_norm
        vector = self.target.vector
        for j in range(self.depth):
            pos = self.slot + j
            cos, sin = (t[j].view(len(token), 1, 1, -1) for t in (self.cos, self.sin))
            x = self._combine(state, token)
            norm = hc(x, self.w[attn + "hc_norm.weight"])[1] if hc is not None else None
            y, gate = self._mix(x, attn, norm, vector)
            if vector is None:
                row = self._kv(y, cos, sin)
            qg = F.linear(y, self.layer["self_attn.q_proj.weight"])
            if vector is None:
                query = self._rotate(qg.view(len(token), 16, 1, 512)[..., :256], "q", cos, sin)
            else:
                query, row = self._kv(y, cos, sin, qg)
            ctx = self._attend(query, row, pos)
            out = F.linear(ops.qsa_gate(qg, ctx, vector), self.layer["self_attn.o_proj.weight"])
            x, norm = ops.inject_streams(x, gate, out, hc, self.w[mlp + "hc_norm.weight"])
            z, gate = self._mix(x, mlp, norm, vector)
            state, norm = ops.inject_streams(x, gate, self._moe(z), hc, self.w[mixer + "hc_norm.weight"])
            mixed, _ = self._mix(state, mixer, norm, vector)
            token, score = candidate_ids(mixed, self.shortlist(mixed), self.vocab)
            if self.target.shard is not None:
                # An invalid proposal cannot be used as an embedding row. Its
                # replacement is only a guess and still needs target verification.
                winner = self.target.shard.merge(token, score)[:, 0]
                token = torch.where(winner.isfinite(), winner, 0.).long()
            tokens.append(token)
        return torch.stack(tokens, 1).reshape(-1)

    def capture(self):
        stream = torch.npu.Stream(device=self.device)
        current = torch.npu.current_stream(self.device)
        stream.wait_stream(current)
        with torch.npu.stream(stream):
            for _ in range(2):
                self.forward()
        current.wait_stream(stream)
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, stream=stream):
            self.result = self.forward()

    def propose(self, anchor, position, rotary):
        if self.graph is None or position < 0 or position + self.depth > len(self.kv):
            raise ValueError("invalid draft position")
        self.slot.fill_(position)
        self.token.copy_(anchor)
        for dst, src in zip((self.cos, self.sin), rotary[:2], strict=True):
            dst.copy_(src[..., position:position+self.depth, :].reshape_as(dst))
        self.graph.replay()
        return self.result.cpu()

    def commit(self, inputs, count, rotary):
        # The anchor's KV is already correct. Replace approximate states for
        # every additional accepted position, including the final bonus token.
        if not self.target.pending or not 1 <= count <= self.target.width:
            raise ValueError("invalid target commit")
        self.refresh(self.target.length, self.target.hidden[:count-1], inputs[1:count], rotary)
        self.hidden.copy_(self.target.hidden[count-1:count])
        self.target.commit(count)


class WaveDraft(Draft):
    """Batched proposal graph with target-side corrections in the verify graph."""

    def __init__(self, target, source, rotary, shared=None):
        self._load(target, source, shared)
        self.rotary = rotary
        b = target.batch_size
        self.kv = target.embedding.new_zeros(b, target.capacity, 2, 2, self.cfg.head_dim)
        self.states = target.embedding.new_zeros(b * target.width, 8192)
        self.token = torch.zeros(b, device=self.device, dtype=torch.long)
        self.cos = target.cos.new_zeros(self.depth, b, target.cos.size(-1))
        self.sin = torch.zeros_like(self.cos)

    def _initial(self):
        t = self.target
        return self.states.index_select(0, t.resume_base + t.accepted - 1)

    def _write(self, pos, rows):
        physical = (self.target.kv_base + pos).reshape(-1, 1)
        self.npu.npu_scatter_nd_update_(self.kv.view(-1, rows[0].numel()), physical, rows.flatten(1))

    def _attend(self, query, row, pos):
        self._write(pos, row)
        return self.target._attend(query, self.kv, (self.positions > pos).unsqueeze(1))

    def _rows(self, hidden, ids, positions):
        x = self._combine(hidden, ids)
        y, _ = self._mix(x, "layers.0.attn_hyper_connection.")
        cos, sin = (t.view(self.target.capacity, -1).index_select(0, positions).view(len(ids), 1, 1, -1)
                    for t in self.rotary[:2])
        return self._kv(y, cos, sin)

    def correct(self):
        # Pair target h[t] with input[t+1]. Rebuild the anchor too, since
        # vLLM may schedule no drafts for a slot. Uncommitted rows stay masked.
        t = self.target
        hidden = t.hidden.view(t.batch_size, t.width, -1)
        prior = torch.cat((self._initial()[:, None], hidden[:, :-1]), 1).flatten(0, 1)
        pos = t.slot - 1 + t.within
        self._write(pos, self._rows(prior, t.token, pos.flatten()))
        self.states.copy_(t.hidden)

    def snapshot(self, slot, selected, length):
        return self.kv[slot, :length-1].clone(), self.states[selected].clone()

    def restore(self, slot, selected, cache):
        self.kv[slot].zero_()
        n = len(cache.ids) - 1
        if hasattr(cache, "draft"):
            rows, hidden = cache.draft
            if len(rows) != n:
                raise ValueError("invalid draft prefix")
        else:
            if len(cache.hidden) != n + 1:
                raise ValueError("missing target states")
            hidden = cache.hidden[-1]
            if n:
                rows = self._rows(cache.hidden[:-1], cache.ids[1:].to(self.device), self.positions[:n])
        if n:
            self.kv[slot, :n].copy_(rows)
        self.states[selected].copy_(hidden)

    def propose(self, anchors, rotary):
        t = self.target
        if (self.graph is None or anchors.shape != (t.batch_size,)
                or any(n < 1 or n + self.depth > t.capacity for n in t.length)):
            raise ValueError("uninitialized draft or exhausted context")
        self.slot.copy_(torch.tensor(t.length, dtype=torch.int32)[:, None] - 1)
        self.token.copy_(anchors)
        pos = (self.slot + t.within[:self.depth]).T.flatten()
        for dst, src in zip((self.cos, self.sin), rotary[:2], strict=True):
            dst.copy_(src.view(t.capacity, -1).index_select(0, pos).view_as(dst))
        self.graph.replay()
        return self.result.view(t.batch_size, self.depth)
