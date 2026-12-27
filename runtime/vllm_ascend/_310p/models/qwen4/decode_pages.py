# SPDX-License-Identifier: Apache-2.0
"""Qwen4 paged QSA for logical groups of four and an uncompressed causal tail."""
from __future__ import annotations

import torch

from .decode_ops import attend, norm_streams, rotate_half


class PrefillMasks:
    """Position-only tensors shared by QSA layers within one complete prefill."""

    def __init__(self, length, device):
        self.positions = torch.arange(length, dtype=torch.int32, device=device)
        self.future = {}
        self.completed = {}
        self.index = {}

    def causal(self, lo, hi):
        key = (lo, hi)
        if key not in self.future:
            p = self.positions
            self.future[key] = p[None, :hi] > p[lo:hi, None]
        return self.future[key]

    def sparse(self, lo, hi):
        key = (lo, hi)
        if key not in self.completed:
            p = self.positions
            self.completed[key] = p[None, :hi] < ((p[lo:hi, None] + 1) // 4 * 4)
        return self.causal(lo, hi), self.completed[key]

    def selection(self, lo, hi, width):
        key = (lo, hi, width)
        if key not in self.index:
            groups = (self.positions[lo:hi] + 1) // 4
            ranks = torch.arange(width, dtype=torch.int32, device=self.positions.device)
            self.index[key] = groups, ranks, ranks[None] >= groups[:, None]
        return self.index[key]


def select_groups(q, compressed, positions, budget, *, ratio=4, bounds=None):
    """Return logical group IDs; no physical page addresses cross TP ranks."""
    if ratio < 2 or budget < ratio or budget % ratio or len(compressed) < budget // ratio:
        raise ValueError("invalid QSA compression budget")
    if q.ndim != 3 or positions.shape != (len(q),) or q.size(-1) != compressed.size(-1):
        raise ValueError("invalid indexer projections")
    if bounds is None:
        groups = (positions.int() + 1) // ratio
    scores = (q.float().flatten(0, 1) @ compressed.float().T).view(len(q), q.size(1), -1)
    scores = scores.relu().sum(1)
    if bounds is None:
        ranks = torch.arange(len(compressed), dtype=torch.int32, device=q.device)
        blocked = ranks[None] >= groups[:, None]
    else:
        groups, ranks, blocked = bounds
    scores.masked_fill_(blocked, -float("inf"))
    count = budget // ratio
    picks = scores.argsort(dim=-1, descending=True, stable=True)[:, :count].int()
    # Short positions preserve natural order independent of scores.
    return torch.where(groups[:, None] > count, picks.sort(dim=1).values, ranks[None, :count])


def expand_groups(picks, positions, ratio=4):
    visible = positions.int() + 1
    groups = visible // ratio
    offsets = torch.arange(ratio, dtype=torch.int32, device=picks.device)
    full = (picks[:, :, None] * ratio + offsets).flatten(1)
    tail = groups[:, None] * ratio + offsets[:-1]
    rows = torch.cat((full, tail), 1)
    valid = torch.cat((full < groups[:, None] * ratio, tail < visible[:, None]), 1)
    return rows.masked_fill(~valid, 0), valid


def select_rows(q, compressed, positions, budget, *, ratio=4):
    """Fixed width [query, budget+ratio-1]. Return logical row IDs and a valid mask."""
    return expand_groups(select_groups(q, compressed, positions, budget, ratio=ratio), positions, ratio)


def group_mask(picks, positions, columns, *, bounds=None):
    """True excludes a key. Completed groups need selection; a causal tail never does."""
    width = (len(columns) + 3) // 4
    blocked = torch.ones((len(picks), width), device=picks.device, dtype=torch.float16)
    blocked.scatter_(1, picks.long(), 0.)
    excluded = blocked[:, :, None].expand(-1, -1, 4).reshape(len(picks), -1)[:, :len(columns)]
    if bounds is None:
        visible = positions[:, None] + 1
        bounds = columns >= visible, columns < visible // 4 * 4
    future, completed = bounds
    return future | (completed & (excluded != 0))


def gather_pages(pages, table, rows, valid, scales=None):
    """Use the active block table. Never read padding as a physical page ID."""
    if pages.ndim != 5 or pages.size(2) != 2 or rows.shape != valid.shape or table.ndim != 1:
        raise ValueError("expected [blocks, page, K/V, heads, dim] for one request")
    block = pages.size(1)
    if (pages.dtype == torch.int8) != (scales is not None):
        raise ValueError("INT8 KV requires per-row, per-head scales")
    logical = rows.masked_fill(~valid, 0).flatten()
    physical = table.index_select(0, (logical // block).long())
    index = (physical * block + logical % block).long()
    data = pages.flatten(0, 1).index_select(0, index)
    if scales is not None:
        data = (data.float() * scales.flatten(0, 1).index_select(0, index)).half()
    data = data.view(*rows.shape, *pages.shape[2:])
    return data.masked_fill(~valid[..., None, None, None], 0)


def pack_kv(kv):
    scale = (kv.float().abs().amax(-1, keepdim=True) / 127).clamp_min(1e-8)
    return (kv.float() / scale).round().clamp(-127, 127).to(torch.int8), scale


def paged_attention(query, cache, table, positions, index_queries, compressed, budget, scales=None,
                    gather=None):
    if gather is not None:
        groups = select_groups(index_queries, compressed, positions, budget)
        kv, valid = gather(cache, scales, table, groups, positions)
        return attend_gathered(query, kv, valid)
    rows, valid = select_rows(index_queries, compressed, positions, budget)
    return attend_rows(query, cache, table, rows, valid, scales)


def attend_rows(query, cache, table, rows, valid, scales):
    kv = gather_pages(cache, table, rows, valid, scales)
    return attend_gathered(query, kv, valid)


def attend_gathered(query, kv, valid):
    n, _, _, heads, d = kv.shape
    q = query.reshape(n, heads, -1, d)
    heads_out = []
    for h in range(heads):
        k, v = kv[:, :, :, h, :].unbind(2)
        scores = torch.bmm(q[:, h], k.transpose(1, 2)) * d ** -0.5
        weights = scores.masked_fill(~valid[:, None], -float("inf")).softmax(-1, dtype=torch.float32)
        heads_out.append(torch.bmm(weights.to(query.dtype), v))
    return torch.cat(heads_out, 1).reshape(n, -1)


def compress_keys(raw, norm, cos, sin, eps, ratio=4):
    if len(raw) % ratio:
        raise ValueError("compress only complete groups")
    means = raw.view(-1, ratio, raw.size(-1)).float().mean(1).to(raw.dtype)
    values = norm_streams(means, norm, 1, eps)
    return rotate_half(values, cos[::ratio], sin[::ratio])


class PagedIndex:
    """Bounded worker-owned QSA storage. Page IDs are validated outside capture."""

    def __init__(self, capacity, block, kv_heads, dim, budget, key_norm, query_norm, rotary, eps,
                 *, int8=False, gather=None):
        if (block < 4 or capacity < 8 or budget < 4 or kv_heads not in (1, 2)
                or capacity % block or block % 4 or capacity < budget or budget % 4 or dim != 256):
            raise ValueError("invalid QSA page layout")
        self.capacity = capacity
        self.gather = gather
        self.block, self.budget, self.eps = block, budget, eps
        self.cos, self.sin = (t.view(capacity, -1) for t in rotary[:2])
        self.key_norm, self.query_norm = key_norm, query_norm
        if key_norm.numel() != 128 or query_norm.numel() != 128:
            raise ValueError("unsupported QSA index head")
        self.raw = key_norm.new_zeros(capacity, 128)
        self.keys = key_norm.new_zeros(capacity // 4, 128)
        self.pages = key_norm.new_zeros(capacity // block, block, 2, kv_heads, dim,
                                       dtype=torch.int8 if int8 else key_norm.dtype)
        self.scales = key_norm.new_ones((*self.pages.shape[:-1], 1), dtype=torch.float32) if int8 else None
        self.table = torch.arange(len(self.pages), device=key_norm.device, dtype=torch.int32)
        self.offsets = torch.arange(8, device=key_norm.device, dtype=torch.int32)

    def assign(self, table):
        if (table.device.type != "cpu" or table.dtype not in (torch.int32, torch.int64)
                or table.shape != self.table.shape or sorted(table.tolist()) != list(range(len(table)))):
            raise ValueError("expected a private permutation of the allocated pages")
        self.table.copy_(table.int())

    @staticmethod
    def _write(dst, indices, rows):
        if dst.device.type == "npu":
            import torch_npu
            dst, rows = dst.flatten(1), rows.flatten(1).contiguous()
            if dst.dtype == torch.int8:
                # ScatterNdUpdate on 9.2.1 supports FP16 but not INT8. Move
                # adjacent byte pairs without conversion or floating-point math.
                dst, rows = dst.view(torch.float16), rows.view(torch.float16)
            torch_npu.npu_scatter_nd_update_(dst, indices.int().reshape(-1, 1), rows)
        else:
            dst.index_copy_(0, indices.long(), rows)

    def _store_kv(self, slots, kv):
        physical = self.table.index_select(0, (slots // self.block).long()) * self.block + slots % self.block
        if self.scales is not None:
            kv, scale = pack_kv(kv)
            self._write(self.scales.flatten(0, 1), physical, scale)
        self._write(self.pages.flatten(0, 1), physical, kv)

    def seed(self, raw, kv):
        if (raw.shape != (len(kv), 128) or len(kv) > self.capacity
                or kv.shape[1:] != self.pages.shape[2:]):
            raise ValueError("inconsistent QSA prefix")
        self.raw.zero_()
        self.raw[:len(raw)].copy_(raw.contiguous())
        self.pages.zero_()
        self.keys.copy_(compress_keys(self.raw, self.key_norm, self.cos, self.sin, self.eps))
        self._store_kv(torch.arange(len(raw), device=raw.device, dtype=torch.int32), kv)

    def _queries(self, q, slots):
        q = norm_streams(q.reshape(-1, 128), self.query_norm, 1, self.eps).view(len(q), 4, 128)
        return rotate_half(q, self.cos.index_select(0, slots)[:, None], self.sin.index_select(0, slots)[:, None])

    def prefill(self, query, kv, projection, *, rank=0, gather=None, shared_kv=False, masks=None):
        """One complete prompt. Optional TP2 gather(local_ids) returns both ranks in order."""
        n = len(query)
        if (rank not in (0, 1) or (rank and gather is None) or not 0 < n <= self.capacity
                or projection.shape != (n, 640) or len(kv) != n or self.scales is not None):
            raise ValueError("expected a complete FP16 QSA prefix")
        if masks is not None and (len(masks.positions) < n or masks.positions.device != query.device):
            raise ValueError("incompatible QSA prefill masks")
        q, raw = projection.split((512, 128), -1)
        self.seed(raw, kv)
        positions = (masks.positions[:n] if masks is not None else
                     torch.arange(n, device=query.device, dtype=torch.int32))
        output = []
        dense = min(n, self.budget)
        k, v = kv.permute(1, 2, 0, 3).unbind(0)
        for offset in range(0, dense, 128):
            stop = min(offset + 128, dense)
            mask = (masks.causal(offset, stop) if masks is not None else
                    positions[:stop] > positions[offset:stop, None])
            output.append(attend(query[offset:stop], k[:, :stop], v[:, :stop], mask))

        # Bound score and K/V workspaces separately. A TP shard owns whole
        # groups of 32 query rows; all ranks compute the uneven suffix locally.
        def select(start, stop):
            parts = []
            for i in range(start, stop, 128):
                j = min(i + 128, stop)
                iq = self._queries(q[i:j], positions[i:j])
                bounds = masks.selection(i, j, len(self.keys)) if masks is not None else None
                parts.append(select_groups(iq, self.keys, positions[i:j], self.budget, bounds=bounds))
            return torch.cat(parts)

        for start in range(dense, n, 4096):
            stop = min(start + 4096, n)
            per_rank = (stop - start) // 64 * 32 if gather is not None and stop - start >= 256 else 0
            picks = []
            if per_rank:
                lo = start + rank * per_rank
                ids = gather(select(lo, lo + per_rank))
                if ids.shape != (per_rank * 2, self.budget // 4) or ids.dtype != torch.int32:
                    raise ValueError("unexpected entries from QSA group exchange")
                picks.append(ids)
            if start + per_rank * 2 != stop:
                picks.append(select(start + per_rank * 2, stop))
            # At most twice the selected width: trade extra QK/PV arithmetic
            # for a shared key/value matrix instead of a copy per query.
            reuse = shared_kv and stop <= 2 * self.budget
            tile = 128 if reuse else 16
            for offset, groups in enumerate(torch.cat(picks).split(tile)):
                lo = start + tile * offset
                hi = lo + len(groups)
                if reuse:
                    bounds = masks.sparse(lo, hi) if masks is not None else None
                    mask = group_mask(groups, positions[lo:hi], positions[:hi], bounds=bounds)
                    output.append(attend(query[lo:hi], k[:, :hi], v[:, :hi], mask))
                    continue
                rows, valid = expand_groups(groups, positions[lo:hi])
                output.append(attend_rows(query[lo:hi], self.pages, self.table, rows, valid, None))
        return torch.cat(output)

    def update(self, query, kv, projection, slots):
        # A 1..4 token verify range touches at most two groups. Recompute both:
        # a rejected suffix is overwritten before its group can become visible.
        n = len(query)
        if (not 1 <= n <= 4 or projection.shape != (n, 640) or slots.numel() != n
                or kv.shape != (n, *self.pages.shape[2:])):
            raise ValueError("invalid indexer batch")
        slots = slots.flatten()
        self._store_kv(slots, kv)
        q, raw = projection.split((512, 128), -1)
        self._write(self.raw, slots, raw)
        base = (slots[:1] // 4).clamp_max(len(self.keys) - 2)
        idx = base * 4 + self.offsets
        keys = compress_keys(self.raw.index_select(0, idx), self.key_norm, self.cos.index_select(0, idx),
                             self.sin.index_select(0, idx), self.eps)
        self._write(self.keys, base + self.offsets[:2], keys)
        q = self._queries(q, slots)
        return paged_attention(query, self.pages, self.table, slots, q, self.keys, self.budget, self.scales,
                               self.gather)
