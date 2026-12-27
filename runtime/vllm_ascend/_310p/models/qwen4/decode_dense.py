# SPDX-License-Identifier: Apache-2.0
"""Optional per-row INT8 projections for the Qwen4 decoder and draft scorer."""
from __future__ import annotations

from dataclasses import dataclass

import torch


def symmetric_rows(weight):
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("expected a floating point matrix in [out, in] order")
    w = weight.float()
    scale = (w.abs().amax(-1) / 127).clamp_min(1e-8)
    return (w / scale[:, None]).round().clamp(-127, 127).to(torch.int8), scale


@dataclass
class DynamicProjection:
    packed: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def pack(cls, rows, npu):
        # Bound scratch for a vocabulary shard. The original checkpoint is immutable.
        pieces, scales = zip(*(symmetric_rows(tile) for tile in rows.split(4096)))
        return cls(npu.npu_format_cast(torch.cat(pieces), 29).T, torch.cat(scales))

    def __call__(self, x):
        import torch_npu

        q, scale = torch_npu.npu_dynamic_quant(x)
        return torch_npu.npu_quant_matmul(q.reshape_as(x), self.packed, self.scale,
                                          pertoken_scale=scale.flatten(), output_dtype=x.dtype)


def join_int8(banks, widths, npu):
    """Concatenate logical output rows, not physical NZ blocks. Never requantize."""
    weights, scales = [], []
    for (weight, scale), width in zip(banks, widths, strict=True):
        if (weight.dtype != torch.int8 or weight.ndim != 3 or weight.shape[:2] != (1, width)
                or scale.dtype != torch.float32 or scale.shape != (1, width)):
            raise ValueError("unexpected INT8 projection or per-output scale layout")
        weights.append(npu.npu_format_cast(weight, 2))
        scales.append(scale)
    return npu.npu_format_cast(torch.cat(weights, 1), 29), torch.cat(scales, 1)


class JointInputs:
    """Read-only target projection banks shared by every decode shape of one rank."""

    def __init__(self, layers, tp, npu):
        self.tp = tp
        self.qkv = tuple(n // tp for n in (8192, 512, 512))
        self.qkvzba = tuple(n // tp for n in (8192, 4096, 32, 32))
        self.banks, self.rates = {}, {}
        for i, layer in enumerate(layers):
            w = layer.attention
            if layer.kind == "linear_attention":
                proj, _, log_rate, _, _ = w
                self.rates[i] = -log_rate.float().exp()
                # Eco already shares QKVZ. Its FP16 B/A GEMMs are not
                # interchangeable with a wider projection on 310P3.
                if tp == 2:
                    parts = [proj["in_proj_" + k] for k in ("qkv", "z", "b", "a")]
                    self.banks[i] = join_int8(parts, self.qkvzba, npu)
            else:
                parts = [w[k + "_proj.weight"] for k in ("q", "k", "v")]
                self.banks[i] = join_int8(parts, self.qkv, npu)

    def gdn(self, i, x, dense, *, strided=False):
        y = dense(x, self.banks[i])
        raw, z, b, a = y.split(self.qkvzba, -1)
        # A one-row view can be contiguous yet keep the full QKVZBA stride.
        z = z[0].unsqueeze(0) if len(z) == 1 else z.contiguous()
        if strided:
            return raw, z, b, a
        return raw, z, b.contiguous(), a.contiguous()

    def qsa(self, i, x, dense):
        return tuple(t.contiguous() for t in dense(x, self.banks[i]).split(self.qkv, -1))


def candidate_ids(hidden, approx, vocab, k=32):
    """Draft only. Re-rank an INT8 shortlist with the original dense FP16 rows."""
    if hidden.ndim != 2 or approx.shape != (len(hidden), len(vocab)) or not 1 <= k <= len(vocab):
        raise ValueError("invalid draft vocabulary")
    idx = approx.topk(k, dim=-1).indices
    rows = vocab.index_select(0, idx.flatten()).view(len(hidden), k, -1)
    exact = torch.bmm(rows, hidden.unsqueeze(-1)).squeeze(-1)
    return local_best(exact, idx)


def local_best(logits, ids):
    """Greedy first-token tie break, including unsorted draft candidate IDs."""
    best = logits.amax(-1, keepdim=True)
    ranked = torch.where(logits == best, ids.float(), float("inf"))
    return ranked.amin(-1).long(), best.flatten()


@dataclass
class GreedyResult:
    # A sharded head never returns a partial logit tensor to a full-vocab consumer.
    pairs: torch.Tensor


class VocabShard:
    """Two equal, contiguous shards; all_gather must preserve rank order."""

    def __init__(self, rank, size, device, all_gather):
        if rank not in (0, 1) or not 0 < size <= 2**24 or size % 2:
            raise ValueError("expected equal vocabulary halves with exact FP32 IDs")
        self.rank = rank
        self.size = size // 2
        self.offset = self.size * rank
        self.ids = torch.arange(self.size, dtype=torch.float32, device=device)
        self.gather = all_gather

    def merge(self, token, value):
        pairs = torch.stack((token.float() + self.offset, value.float()), -1)
        both = self.gather(pairs)
        if both.shape != (2 * len(pairs), 2):
            raise ValueError("invalid TP vocabulary exchange")
        left, right = both.chunk(2)
        # Rank zero owns all smaller IDs. Preserve a nonfinite input as an
        # explicit error instead of letting comparisons silently discard it.
        result = torch.where(left[:, 1:] >= right[:, 1:], left, right)
        valid = (left.isfinite() & right.isfinite()).all(-1, keepdim=True)
        return result.masked_fill(~valid, float("nan"))

    def greedy(self, logits):
        if logits.ndim != 2 or logits.size(-1) != self.size:
            raise ValueError("invalid vocabulary shard width")
        ids, score = local_best(logits, self.ids)
        score = score.masked_fill(~logits.isfinite().all(-1), float("nan"))
        return GreedyResult(self.merge(ids, score))


def greedy_top2(logits):
    """Compact output for a greedy caller. A tie requires the normal full argmax."""
    if logits.ndim != 2 or logits.size(-1) < 2:
        raise ValueError("expected [tokens, vocabulary]")
    values, ids = logits.topk(2, dim=-1)
    valid = logits.isfinite().all(-1) & (values[:, 0] != values[:, 1])
    return torch.stack((ids[:, 0].int(), ids[:, 1].int(), valid.int()), -1)


def greedy_tokens(output):
    """For greedy sampling only. Retain CPU first-index selection in a tie."""
    if isinstance(output, GreedyResult):
        values = output.pairs.cpu()
        if not values.isfinite().all():
            raise ValueError("nonfinite TP target logits")
        return values[:, 0].long()
    if isinstance(output, tuple):
        logits, compact = output
        host = compact.cpu()
        if host[:, 2].all():
            return host[:, 0].long()
    else:
        logits = output
    values = logits.cpu()
    if not values.isfinite().all():
        raise ValueError("nonfinite target logits")
    return values.argmax(-1)
