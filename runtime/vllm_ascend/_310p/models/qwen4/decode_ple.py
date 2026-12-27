# SPDX-License-Identifier: Apache-2.0
"""Host PLE staging for a small decode wave; the caller owns the mapped table."""
from __future__ import annotations

import torch

from .loader_contract import qwen4_ple_hash_metadata
from .ple_mmap import qwen4_ngram_row_ids


def prompt_rows(ids, metadata, eos):
    """Vectorize prompt hashing without materializing one Python tuple per token."""
    if ids.device.type != "cpu" or ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected a vector of host token IDs")
    ids = ids.long()
    shape = (metadata.ngram_size - 1, metadata.heads_per_ngram)
    sizes = torch.tensor(metadata.vocab_sizes, dtype=torch.long).view(shape)
    offsets = torch.tensor(metadata.offsets, dtype=torch.long).view(shape)
    mixed = ids * metadata.multipliers[0]
    history = ids
    rows = []
    for i in range(metadata.ngram_size - 1):
        previous = torch.full_like(ids, eos)
        previous[1:] = torch.where(ids[:-1] == eos, eos, history[:-1])
        history = previous
        mixed = mixed ^ (previous * metadata.multipliers[i + 1])
        rows.append(mixed[:, None].remainder(sizes[i]) + offsets[i])
    return torch.cat(rows, dim=1)


def host_rows(context, tokens, metadata, eos):
    """Calculate only the new PLE rows. Metadata must never round-trip through FP16."""
    window = [eos] * (metadata.ngram_size - 1)
    rows = []
    for j, token in enumerate((*context, *tokens)):
        if j >= len(context):
            rows.append(qwen4_ngram_row_ids([int(token), *window], metadata))
        if token == eos:
            window = [eos] * len(window)
        else:
            window = [int(token), *window[:-1]]
    return rows


class DecodePle:
    """Use config-derived integer indices only after checking the checkpoint."""

    def __init__(self, config, layer_id, weights, table, *, prefetch=False, allow_bf16_rounding=False):
        self.metadata = meta = qwen4_ple_hash_metadata(config, layer_id)
        self.eos = config["text_config"]["eos_token_id"]
        self.table = table
        self.prefetch = prefetch
        self.restored = []
        for name, expected in (("layer_multipliers", meta.multipliers), ("ngram_heads_vocab_sizes", meta.vocab_sizes),
                               ("ngram_heads_offsets", meta.offsets)):
            actual = weights["ple_embedding." + name].flatten()
            reference = torch.tensor(expected, dtype=torch.int64)
            if actual.device.type != "cpu" or actual.dtype != torch.int64:
                raise ValueError("expected CPU int64 PLE metadata")
            if not torch.equal(actual, reference):
                if not allow_bf16_rounding or not torch.equal(actual, reference.bfloat16().long()):
                    raise ValueError("invalid PLE metadata: " + name)
                self.restored.append(name)

    def __call__(self, history, tokens):
        if (history.ndim != 1 or tokens.ndim != 1 or not 1 <= len(tokens) <= 4
                or any(t.device.type != "cpu" or t.dtype not in (torch.int32, torch.int64)
                       for t in (history, tokens))):
            raise ValueError("expected CPU token history and a verification window")
        ids = host_rows(history[-self.metadata.ngram_size+1:].tolist(), tokens.tolist(), self.metadata, self.eos)
        values = self.table.lookup_rows(torch.tensor(ids, dtype=torch.long), prefetch=self.prefetch)
        return values.flatten(1).half()
