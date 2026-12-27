# SPDX-License-Identifier: Apache-2.0
"""Uniform 310P graph buckets and request ownership for a v2 input batch."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from . import decode_ops as ops
from .decode_graph import DecodeStep
from .decode_ple import host_rows


def batch_tokens(batch, owners, lengths, width):
    """Return tokens in graph-slot order. None means use the regular path before replay."""
    # v2 writes last_sampled_tokens into the device buffer, not input_ids_cpu.
    # The host-only offline adapter supplies input_ids_cpu instead.
    source = getattr(batch, "input_ids", None)
    if source is None:
        source = batch.input_ids_cpu
        if source is None or source.device.type != "cpu":
            return None
    if (batch.has_prefill or batch.num_reqs != len(owners) or batch.num_tokens != len(owners) * width
            or source.ndim != 1 or source.numel() < batch.num_tokens
            or source.dtype not in (torch.int32, torch.int64)
            or len(batch.req_ids) != len(owners) or len(lengths) != len(owners)
            or len(batch.query_start_loc_np) < len(owners) + 1
            or len(batch.num_computed_tokens_np) < len(owners)
            or getattr(batch, "num_draft_tokens", len(owners) * (width - 1)) != len(owners) * (width - 1)
            or len(set(batch.req_ids)) != len(owners) or set(batch.req_ids) != set(owners)):
        return None
    starts = batch.query_start_loc_np
    drafts = getattr(batch, "num_draft_tokens_per_req", None)
    if drafts is not None and (len(drafts) < len(owners) or any(n != width - 1 for n in drafts[:len(owners)])):
        return None
    indices = {key: i for i, key in enumerate(batch.req_ids)}
    order = []
    for key, pos in zip(owners, lengths, strict=True):
        i = indices[key]
        if (starts[i] != i * width or starts[i + 1] != (i + 1) * width
                or int(batch.num_computed_tokens_np[i]) != pos):
            return None
        order.append(i)
    # Host PLE lookup needs one compact copy, never one transfer per layer.
    tokens = source[:batch.num_tokens].cpu().view(len(owners), width)
    return tokens[order].long()


class DecodeBucket(DecodeStep):
    """One uniform wave. Scheduler owns membership; the graph owns physical slots."""

    draft = None

    def __init__(self, *args, batch_size, **kwargs):
        super().__init__(*args, **kwargs)
        b = self.batch_size = batch_size
        n = b * self.width
        if self.pages is not None or b not in (1, 2, 4, 8):
            raise ValueError("unsupported dense graph size")
        self.group.fill_(n)
        self.shared_group.fill_(n)
        if b > 1:
            self._prepare_experts(n, self.fuse_shared)
        self.token = self.token.repeat(b)
        self.ple_row = self.ple_row.repeat(b, 1)
        self.cos = self.cos.repeat(b, 1, 1, 1)
        self.sin = self.sin.repeat(b, 1, 1, 1)
        self.slot = self.slot.repeat(b, 1)
        self.start = torch.arange(b, dtype=torch.int32, device=self.device)
        self.accepted = self.accepted.repeat(b)
        self.initialized = self.initialized.repeat(b)
        self.lengths = self.lengths.repeat(b)
        self.offsets = torch.arange(n, dtype=torch.int32, device=self.device)
        self.qsl = torch.arange(b + 1, dtype=torch.int32, device=self.device) * self.width
        self.within = self.offsets[:self.width]
        self.kv_base = (self.start * self.capacity).view(b, 1)
        self.resume_base = self.start * self.width
        self.conv_state = self.conv_state.repeat(b, 1, 1)
        self.conv_qsl = torch.arange(b + 1, dtype=torch.int32, device=self.device) * self.conv_state.size(1)
        self.fresh = self.fresh.repeat(b)
        self.gdn = {i: (conv.repeat(b, 1, 1), state.repeat(b, 1, 1, 1))
                    for i, (conv, state) in self.gdn.items()}
        self.kv = {i: bank.unsqueeze(0).repeat(b, 1, 1, 1, 1) for i, bank in self.kv.items()}
        self.tails = self.tails.repeat(b, 1, 1)
        self.owners = ()
        self.slot_cpu = torch.empty(b, 1, dtype=torch.int32, pin_memory=True)
        self.ple_cpu = torch.empty_like(self.ple_row, device="cpu", pin_memory=True)
        self.token_cpu = torch.empty_like(self.token, device="cpu", pin_memory=True)
        self.staged = torch.npu.Event()
        self._staging = False

    def _locations(self):
        logical = self.slot + self.within
        physical = (logical + self.kv_base).reshape(-1, 1)
        return physical, self.positions > logical.unsqueeze(-1)

    def forward(self):
        result = super().forward()
        if self.draft is not None:
            self.draft.correct()
        return result

    def propose(self, anchors, rotary):
        if self.pending or not self.owners or self.draft is None:
            raise ValueError("cannot propose without a committed bucket")
        return self.draft.propose(anchors, rotary)

    def _attend(self, query, bank, future):
        b, s, _, h, d = bank.shape
        width = len(query) // b
        q = query.reshape(b, width, h, -1, d).transpose(1, 2).flatten(2, 3)
        outputs = []
        # Avoid transposing the full capacity of each KV slot on every step.
        for head in range(h):
            k, v = bank[:, :, :, head, :].unbind(2)
            x = torch.bmm(q[:, head], k.transpose(1, 2)) * (d ** -0.5)
            x = x.view(b, width, -1, s).masked_fill(future.unsqueeze(2), torch.finfo(x.dtype).min)
            # The 128 x 1024 SoftmaxV2 warm-up on CANN 9.2.1 creates an
            # auxiliary stream seen twice at device teardown. Split slots,
            # never keys, to keep the smaller single-stream kernel.
            rows = x.flatten(1, 2)
            slots = max(1, 64 // rows.size(1))
            if b <= slots:
                p = rows.softmax(-1, dtype=torch.float32).to(q.dtype)
            else:
                p = torch.cat([part.softmax(-1, dtype=torch.float32).to(q.dtype)
                               for part in rows.split(slots)])
            outputs.append(torch.bmm(p, v).view(b, width, -1))
        return torch.cat(outputs, -1).view(b * width, -1)

    def _ple(self, x, w):
        b, n, dilation = self.batch_size, self.width, self.cfg.ngram_size
        gated, values = ops.ple_inputs(x, self.ple_row, w, self.cfg)
        tail = self.tails.index_select(0, self.resume_base + self.accepted - 1)
        if self.causal is not None:
            y, states = self.causal(values, w["conv1d.weight"], dilation=dilation, history=tail)
            self.tails.copy_(states)
            return x + (gated + y)
        result, states = [], []
        for row in values.view(b, n, -1).unbind(1):
            rows = torch.cat((tail[:, ::dilation], row[:, None]), 1)
            tail = torch.cat((tail[:, 1:], row[:, None]), 1)
            states.append(tail)
            y = torch.ops._C_ascend.npu_causal_conv1d_310(
                rows.flatten(0, 1), w["conv1d.weight"], self.conv_bias, self.conv_state, self.conv_qsl,
                self.start, self.fresh, None, 1, -1, 0)
            result.append(y.view(b, rows.size(1), -1)[:, -1])
        self.tails.copy_(torch.stack(states, 1).flatten(0, 1))
        return x + (gated + torch.stack(result, 1).reshape_as(x))

    def seed(self, requests):
        if len(requests) != self.batch_size:
            raise ValueError("one prefix per slot required")
        self.owners = ()
        self.length = None
        contexts, lengths, counts = [], [], []
        for slot, cache in enumerate(requests.values()):
            length = len(cache.ids)
            if not 1 <= length <= self.capacity - self.width:
                raise ValueError("prefix outside bucket")
            count = getattr(cache, "accepted", 1)
            if not 1 <= count <= self.width:
                raise ValueError("invalid saved speculative offset")
            counts.append(count)
            selected = slot * self.width + count - 1
            for i, (conv, state) in self.gdn.items():
                a, s = cache.gdn[i]
                conv[slot].zero_()
                conv[slot, :a.size(1)].copy_(a[0])
                state[selected].copy_(s[0].half())
            for i, bank in self.kv.items():
                rows = torch.stack([u[0].transpose(0, 1) for u in cache.kv[i]], 1)
                if rows.shape != bank[slot, :length].shape:
                    raise ValueError("invalid KV prefix")
                bank[slot].zero_()
                bank[slot, :length].copy_(rows.contiguous())
            history = cache.ple[self.ple_layer][-len(self.tail):]
            if len(history) != min(length, len(self.tail)):
                raise ValueError("inconsistent PLE history")
            tail = self.tails[selected]
            tail.zero_()
            tail[-len(history):].copy_(history)
            contexts.append(cache.ids[-self.cfg.ngram_size+1:].tolist())
            lengths.append(length)
            if self.draft is not None:
                self.draft.restore(slot, selected, cache)
        self.contexts = contexts
        self.length = lengths
        self.committed = counts
        self.accepted.copy_(torch.tensor(counts, dtype=torch.int32))
        self.owners = tuple(requests)
        self.pending = False

    def snapshot(self, slot, tokens):
        """Save the accepted recurrent row and the convolution's matching offset."""
        if (self.pending or not 0 <= slot < len(self.owners)
                or self.length[slot] != len(tokens)):
            raise ValueError("cannot move an incomplete or uncommitted slot")
        n = len(tokens)
        count = self.committed[slot] if self.width > 1 else 1
        selected = slot * self.width + count - 1
        gdn = {i: (conv[slot:slot+1].clone(), state[selected:selected+1].clone())
               for i, (conv, state) in self.gdn.items()}
        kv = {i: tuple(t.transpose(0, 1)[None].clone() for t in bank[slot, :n].unbind(1))
              for i, bank in self.kv.items()}
        ple = {self.ple_layer: self.tails[selected, -n:].clone()}
        prefix = SimpleNamespace(ids=torch.tensor(tokens, dtype=torch.long), gdn=gdn, kv=kv, ple=ple,
                                 accepted=count)
        if self.draft is not None:
            prefix.draft = self.draft.snapshot(slot, selected, n)
        return prefix

    def replay(self, tokens, rotary, ple_rows):
        b, n = self.batch_size, self.width
        if (not self.owners or self.pending or (self.graph is None and not self.eager_decode) or tokens.shape != (b, n)
                or any(pos + n > self.capacity for pos in self.length)
                or ple_rows.shape != self.ple_row.shape):
            raise ValueError("unseeded, exhausted or mismatched graph")
        if self._staging:
            self.staged.synchronize()
        self.slot_cpu[:, 0] = torch.tensor(self.length, dtype=torch.int32)
        self.token_cpu.copy_(tokens.flatten())
        self.ple_cpu.copy_(ple_rows)
        for target, source in ((self.slot, self.slot_cpu), (self.token, self.token_cpu),
                               (self.ple_row, self.ple_cpu)):
            target.copy_(source, non_blocking=True)
        self.staged.record()
        self._staging = True
        idx = (self.slot + self.within).flatten()
        for target, source in zip((self.cos, self.sin), rotary[:2], strict=True):
            target.copy_(source.view(self.capacity, -1).index_select(0, idx).view_as(target))
        self._execute()
        self.pending = True
        self.inputs = tokens.tolist()
        return self.output

    def commit(self, accepted):
        if (not self.pending or len(accepted) != self.batch_size
                or any(type(c) is not int or not 1 <= c <= self.width for c in accepted)):
            raise ValueError("invalid accepted widths")
        for i, n in enumerate(accepted):
            self.contexts[i] = (self.contexts[i] + self.inputs[i][:n])[-self.cfg.ngram_size+1:]
            self.length[i] += n
        if self.width > 1:
            self.accepted.copy_(torch.tensor(accepted, dtype=torch.int32))
        self.committed = list(accepted)
        self.pending = False

    def execute_batch(self, batch, rotary, metadata, lookup):
        if (self.shard is not None or not self.owners or self.pending
                or any(p + self.width > self.capacity for p in self.length)):
            return None
        tokens = batch_tokens(batch, self.owners, self.length, self.width)
        if tokens is None:
            return None
        ids = [host_rows(history, row, metadata, self.cfg.eos_token_id)
               for history, row in zip(self.contexts, tokens.tolist(), strict=True)]
        rows = lookup(torch.tensor(ids, dtype=torch.long)).reshape(len(self.token), -1)
        output = self.replay(tokens, rotary, rows)
        logits = output[0] if self.compact else output
        chunks = dict(zip(self.owners, logits.split(self.width), strict=True))
        return torch.cat([chunks[key] for key in batch.req_ids])

    def finish_batch(self, req_ids, counts):
        if len(req_ids) != len(self.owners) or set(req_ids) != set(self.owners):
            raise ValueError("batch membership changed before commit")
        counts_by_id = dict(zip(req_ids, counts, strict=True))
        self.commit([counts_by_id[key] for key in self.owners])
