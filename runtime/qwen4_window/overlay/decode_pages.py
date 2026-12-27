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


def _sort_prefill_ids(picks):
    # Integer sort is very slow on 310P. FP32 represents every group ID in
    # the supported range exactly; FP16 already aliases 2048 and 2049.
    return picks.float().sort(dim=1).values.int()


def select_groups(q, compressed, positions, budget, *, ratio=4, bounds=None, mask_only=False):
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
    if fast and not mask_only and bounds is not None and len(compressed) >= 4096:
        stats["guarded"] += 1
        picks = guarded(scores, count)
    else:
        picks = scores.argsort(dim=-1, descending=True, stable=True)[:, :count].int()
    if mask_only:
        # Only used past the dense prefix. Scatter needs membership, not key order.
        return picks
    # Short positions preserve natural order independent of scores.
    ordered = (_sort_prefill_ids(picks) if bounds is not None and len(compressed) <= 2**24
               else picks.sort(dim=1).values)
    return torch.where(groups[:, None] > count, ordered, ranks[None, :count])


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


def qsa_prefill_segments(dense, length, budget, shared_kv):
    """Yield bounded sparse segments without crossing the shared-KV boundary."""
    start = dense
    while start < length:
        stop = min(start + 4096, length)
        if shared_kv and start < 2 * budget < stop:
            stop = 2 * budget
        yield start, stop, shared_kv and stop <= 2 * budget
        start = stop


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


def pack_prefill_kv(kv):
    """Pack single-head FP16 K/V as [groups,16,4,16] for the 310P tile kernel."""
    if (kv.ndim != 4 or kv.size(1) != 2 or kv.size(2) != 1 or kv.size(3) != 256
            or kv.dtype != torch.float16 or not kv.is_contiguous()):
        raise ValueError("expected contiguous single-head FP16 QSA K/V")
    groups = (len(kv) + 3) // 4
    raw = kv[:, :, 0]
    if len(kv) < groups * 4:
        raw = torch.nn.functional.pad(raw, (0, 0, 0, 0, 0, groups * 4 - len(kv)))
    return tuple(raw[:, i].view(groups, 4, 16, 16).transpose(1, 2).contiguous() for i in range(2))


def attend_qsa_prefill(query, groups, positions, keys, values, kernel, first):
    """Fused-kernel QK/PV with the same group selection and causal tail as expand_groups."""
    rows = len(query)
    if (not rows or rows % 32 or query.shape != (rows, 8, 256) or groups.shape != (rows, 512)
            or positions.shape != (rows,) or keys.shape != values.shape
            or keys.shape[1:] != (16, 4, 16) or first < 2048):
        raise ValueError("invalid aligned QSA prefill tile")
    scores = kernel.qk(query, keys, groups, first) * (256 ** -0.5)
    # Only the first 0..3 tail columns are live, never the cube's replicas.
    if use_mask and first >= 4096 and first % 4 == 0 and rows <= len(periodic):
        # The 512 selected keys come from at least 1024 completed groups.
        stats["periodic"] += 1
        mask = periodic[:rows]
        if audit and not torch.equal(mask.cpu(), attention_mask(groups, positions).cpu()):
            raise ValueError("invalid compressed selection or mask")
    else:
        mask = attention_mask(groups, positions)
    scores.masked_fill_(mask[:, None, :], -float("inf"))
    probs = scores.softmax(-1, dtype=torch.float32).to(query.dtype).contiguous()
    return kernel.pv(probs, values, groups, first).reshape(rows, -1)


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
                 *, int8=False, gather=None, prefill_kernel=None, clip_index=False):
        if (block < 4 or capacity < 8 or budget < 4 or kv_heads not in (1, 2)
                or capacity % block or block % 4 or capacity < budget or budget % 4 or dim != 256):
            raise ValueError("invalid QSA page layout")
        self.capacity = capacity
        self.gather = gather
        self.prefill_kernel = prefill_kernel
        self.clip_index = clip_index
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
        global picks_hash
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
        packed = None
        heads = kv.size(2)
        if (self.prefill_kernel is not None and (4128 if shared_kv else 2080) <= n <= 81920
                and self.budget == 2048 and heads in (1, 2)
                and query.shape == (n, 8 * heads, 256) and query.is_contiguous()
                and kv.shape == (n, 2, heads, 256) and kv.is_contiguous()
                and query.dtype == kv.dtype == torch.float16):
            # TP1 has two independent GQA groups sharing the same index selection.
            packed = [pack_prefill_kv(head.contiguous()) for head in kv.split(1, dim=2)]
        if shared_kv and dense < n <= 2 * self.budget:
            k, v = k.contiguous(), v.contiguous()
        for offset in range(0, dense, 128):
            stop = min(offset + 128, dense)
            mask = (masks.causal(offset, stop) if masks is not None else
                    positions[:stop] > positions[offset:stop, None])
            output.append(attend(query[offset:stop], k[:, :stop], v[:, :stop], mask))

        # Bound score and K/V workspaces separately. A TP shard owns whole
        # groups of 32 query rows; all ranks compute the uneven suffix locally.
        key_pool = self.keys.float() if pool else self.keys
        def select(start, stop, reuse):
            batch = self._queries(q[start:stop], positions[start:stop]) if pool else None
            parts = []
            for i in range(start, stop, width):
                j = min(i + width, stop)
                iq = batch[i-start:j-start] if pool else self._queries(q[i:j], positions[i:j])
                # The last row can see exactly j // 4 completed groups. Each
                # earlier row still needs its own causal cutoff and live tail.
                keys = key_pool[:j // 4] if reuse or (packed is not None and self.clip_index) else self.keys
                bounds = masks.selection(i, j, len(keys)) if masks is not None else None
                parts.append(select_groups(iq, keys, positions[i:j], self.budget, bounds=bounds, mask_only=reuse))
            return torch.cat(parts)

        for start, stop, reuse in qsa_prefill_segments(dense, n, self.budget, shared_kv):
            per_rank = (stop - start) // 64 * 32 if gather is not None and stop - start >= 256 else 0
            picks = []
            if per_rank:
                lo = start + rank * per_rank
                ids = gather(select(lo, lo + per_rank, reuse))
                if ids.shape != (per_rank * 2, self.budget // 4) or ids.dtype != torch.int32:
                    raise ValueError("unexpected entries from QSA group exchange")
                picks.append(ids)
            if start + per_rank * 2 != stop:
                picks.append(select(start + per_rank * 2, stop, reuse))
            selected = torch.cat(picks)
            if audit:
                picks_hash.update(selected.cpu().numpy().tobytes())
            if not reuse and packed is not None:
                # Only the native path avoids expanding a full KV matrix per query.
                whole = len(selected) // 32 * 32
                for lo in range(start, start + whole, self.prefill_kernel.max_rows):
                    hi = min(start + whole, lo + self.prefill_kernel.max_rows)
                    groups = selected[lo-start:hi-start]
                    parts = [attend_qsa_prefill(qh.contiguous(), groups, positions[lo:hi],
                                                *pair, self.prefill_kernel, lo)
                             for qh, pair in zip(query[lo:hi].split(8, dim=1), packed)]
                    output.append(parts[0] if heads == 1 else torch.cat(parts, dim=1))
                start += whole
                selected = selected[whole:]
                if start == stop:
                    continue
            # At most twice the selected width: trade extra QK/PV arithmetic
            # for a shared key/value matrix instead of a copy per query.
            tile = 128 if reuse else 32
            for offset, groups in enumerate(selected.split(tile)):
                lo = start + tile * offset
                hi = lo + len(groups)
                if reuse:
                    bounds = masks.sparse(lo, hi) if masks is not None else None
                    mask = group_mask(groups, positions[lo:hi], positions[:hi], bounds=bounds)
                    output.append(attend(query[lo:hi], k[:, :hi], v[:, :hi], mask))
                    continue
                rows, valid = expand_groups(groups, positions[lo:hi])
                output.append(attend_rows(query[lo:hi], self.pages, self.table, rows, valid, None))
        result = torch.cat(output)
        if audit:
            stats["layers"].append((picks_hash.hexdigest(), fingerprint(result)))
            picks_hash = sha256()
        return result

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


"""Candidate operations only for fully populated sparse prefill tiles."""
import torch


def guarded(scores, count):
    # Only membership matters: the downstream step orders the 512 IDs by
    # position. Ties at the cutoff need the reference stable selection.
    values, idx = scores.topk(count+1, dim=-1, sorted=True)
    if not (values[:, count-1] > values[:, count]).all().item():
        stats["fallback"] += 1
        return scores.argsort(dim=-1, descending=True, stable=True)[:, :count].int()
    return idx[:, :count].int()


def attention_mask(groups, positions):
    complete = (positions + 1) // 4
    blocked = (groups < 0) | (groups >= complete[:, None])
    tail = torch.arange(16, device=positions.device, dtype=torch.int32)
    pad = tail[None] >= ((positions + 1) % 4)[:, None]
    return torch.cat((blocked[:, :, None].expand(-1, -1, 4).flatten(1), pad), 1)


def tail_mask(rows, device):
    # Only valid for 4-aligned starts with 512 valid causal groups per row.
    live = (torch.arange(rows, dtype=torch.int32, device=device) + 1) % 4
    return torch.arange(2064, dtype=torch.int32, device=device)[None] >= (2048 + live[:, None])


from hashlib import sha256

fast = audit = False
periodic = None
stats = {}
picks_hash = sha256()


def fingerprint(x):
    return sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

use_mask = pool = False
width = 128
