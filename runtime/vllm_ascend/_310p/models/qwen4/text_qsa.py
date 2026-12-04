# SPDX-License-Identifier: Apache-2.0
"""CPU QSA with logical pages, independent of the indexer's token budget."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .adapter_interface import IndexState, MainKV, QsaState, Selection, TextStep
from .text_blocks import BF16, RMSNorm, check_tensor, linear

PAGE_SIZE = 16  # Logical CPU pages, not the NPU physical layout.


def rope_width(config) -> int:
    width = int(config["head_dim"] * config["rope_parameters"]["partial_rotary_factor"])
    if width <= 0 or width % 2 or width > min(config["head_dim"], config["indexer_head_dim"]):
        raise ValueError("invalid shared QSA rotary width")
    return width


@torch.no_grad()
def rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    prefix, rest = x.split((cos.size(-1), x.size(-1) - cos.size(-1)), dim=-1)
    first, second = prefix.float().chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return torch.cat(((prefix.float() * cos + rotated * sin).to(BF16), rest), dim=-1)


class QsaIndexer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config["hidden_size"]
        self.heads = config["indexer_n_heads"]
        self.dim = config["indexer_head_dim"]
        self.ratio = config["indexer_compress_ratio"]
        self.rope_width = rope_width(config)
        budget = config["indexer_budget"]
        if config["indexer_kv_heads"] != 1:
            raise ValueError("QSA indexer requires one key head")
        if self.ratio < 2 or budget < self.ratio or budget % self.ratio:
            raise ValueError("QSA indexer budget must contain whole compression groups")
        self.group_budget = budget // self.ratio
        self.index_qk_proj = linear(self.hidden_size, (self.heads + 1) * self.dim)
        self.q_layernorm = RMSNorm(self.dim, config["rms_norm_eps"], self.dim)
        self.k_layernorm = RMSNorm(self.dim, config["rms_norm_eps"], self.dim)

    def new_state(self) -> IndexState:
        return IndexState(torch.empty(0, self.dim, dtype=BF16),
                          torch.zeros(self.ratio - 1, self.dim + 2 * self.rope_width, dtype=BF16))

    @torch.no_grad()
    def select(self, hidden: Tensor, rope: tuple[Tensor, Tensor], step: TextStep,
               state: IndexState) -> Selection:
        count = len(step.token_ids)
        check_tensor("indexer hidden", hidden, BF16, (count, self.hidden_size))
        cos, sin = rope
        check_tensor("RoPE cosine", cos, BF16, (count, self.rope_width))
        check_tensor("RoPE sine", sin, BF16, (count, self.rope_width))
        groups_before, tail_before = divmod(step.start_pos, self.ratio)
        check_tensor("compressed keys", state.compressed_keys, BF16, (groups_before, self.dim))
        check_tensor("indexer tail", state.tail, BF16, (self.ratio - 1, self.dim + 2 * self.rope_width))

        q, k = self.index_qk_proj(hidden).split((self.heads * self.dim, self.dim), dim=-1)
        q = rotary(self.q_layernorm(q.reshape(count, self.heads, self.dim)), cos[:, None], sin[:, None])
        joined = torch.cat((state.tail[:tail_before], torch.cat((k, cos, sin), dim=-1)))
        consumed = len(joined) // self.ratio * self.ratio
        keys = state.compressed_keys
        if consumed:
            groups = joined[:consumed].unflatten(0, (-1, self.ratio))
            raw, group_cos, group_sin = groups.split((self.dim, self.rope_width, self.rope_width), dim=-1)
            mean = self.k_layernorm(raw.float().mean(dim=1).to(BF16))
            keys = torch.cat((keys, rotary(mean, group_cos[:, 0], group_sin[:, 0])))

        visible = torch.arange(step.start_pos + 1, step.start_pos + count + 1, dtype=torch.int32)
        full = visible // self.ratio
        indices = torch.full((count, self.group_budget), -1, dtype=torch.int32)
        for row, groups_visible in enumerate(full.tolist()):
            if groups_visible <= self.group_budget:
                indices[row, :groups_visible] = torch.arange(groups_visible, dtype=torch.int32)
            else:
                scores = (q[row].float() @ keys[:groups_visible].float().T).relu().sum(0) / self.dim**0.5
                best = scores.argsort(descending=True, stable=True)[:self.group_budget]
                indices[row] = best.sort().values.to(torch.int32)
        state.compressed_keys = keys
        state.tail.zero_()
        state.tail[:len(joined) - consumed] = joined[consumed:]
        return Selection(indices, full.clamp_max(self.group_budget), full * self.ratio, visible % self.ratio)


@dataclass
class _CpuMainKV(MainKV):
    length: int = 0


class Qsa(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config["hidden_size"]
        self.q_heads = config["num_attention_heads"]
        self.kv_heads = config["num_key_value_heads"]
        self.dim = config["head_dim"]
        if self.q_heads % self.kv_heads:
            raise ValueError("QSA query heads must be divisible by KV heads")
        self.q_proj = linear(self.hidden_size, 2 * self.q_heads * self.dim)
        self.k_proj = linear(self.hidden_size, self.kv_heads * self.dim)
        self.v_proj = linear(self.hidden_size, self.kv_heads * self.dim)
        self.o_proj = linear(self.q_heads * self.dim, self.hidden_size)
        self.q_norm = RMSNorm(self.dim, config["rms_norm_eps"], self.dim)
        self.k_norm = RMSNorm(self.dim, config["rms_norm_eps"], self.dim)
        self.indexer = QsaIndexer(config)

    def new_state(self, capacity: int) -> QsaState:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("QSA capacity must be a positive integer")
        pages = (capacity + PAGE_SIZE - 1) // PAGE_SIZE
        shape = (pages, PAGE_SIZE, self.kv_heads, self.dim)
        return QsaState(_CpuMainKV(torch.zeros(shape, dtype=torch.float16),
                                  torch.zeros(shape, dtype=torch.float16),
                                  torch.arange(pages, dtype=torch.int32)[None]), self.indexer.new_state())

    @torch.no_grad()
    def append_kv(self, kv: MainKV, start_pos: int, key: Tensor, value: Tensor) -> None:
        if not isinstance(kv, _CpuMainKV):
            raise TypeError("CPU main KV must be allocated by Qsa.new_state")
        if type(start_pos) is not int or start_pos < 0:
            raise ValueError("main KV start_pos must be a nonnegative integer")
        if start_pos != kv.length:
            raise ValueError(f"main KV append starts at {start_pos}, expected {kv.length}")
        shape = (len(key), self.kv_heads, self.dim)
        check_tensor("QSA key", key, BF16, shape)
        check_tensor("QSA value", value, BF16, shape)
        page_shape = (len(kv.key_pages), PAGE_SIZE, self.kv_heads, self.dim)
        check_tensor("QSA key pages", kv.key_pages, torch.float16, page_shape)
        check_tensor("QSA value pages", kv.value_pages, torch.float16, page_shape)
        if (kv.block_table.device.type != "cpu" or kv.block_table.dtype != torch.int32 or
                kv.block_table.ndim != 2 or kv.block_table.shape[0] != 1):
            raise TypeError("QSA block_table must be a CPU int32 [1, pages] tensor")
        if kv.block_table.shape[1] != page_shape[0]:
            raise ValueError("QSA block_table length must equal allocated page count")
        table = kv.block_table[0]
        end = start_pos + len(key)
        if end > len(table) * PAGE_SIZE:
            raise ValueError("main KV capacity exceeded")
        used_pages = table[:(end + PAGE_SIZE - 1) // PAGE_SIZE]
        if ((used_pages < 0).any() or (used_pages >= page_shape[0]).any() or
                len(used_pages.unique()) != len(used_pages)):
            raise ValueError("main KV has insufficient capacity or an invalid block table")
        positions = torch.arange(start_pos, end)
        page, offset = table[positions // PAGE_SIZE].long(), positions % PAGE_SIZE
        kv.key_pages[page, offset] = key.to(torch.float16)
        kv.value_pages[page, offset] = value.to(torch.float16)
        kv.length = end

    @torch.no_grad()
    def forward(self, hidden: Tensor, rope: tuple[Tensor, Tensor], step: TextStep, state: QsaState) -> Tensor:
        count = len(step.token_ids)
        check_tensor("QSA hidden", hidden, BF16, (count, self.hidden_size))
        cos, sin = rope
        check_tensor("RoPE cosine", cos, BF16, (count, self.indexer.rope_width))
        check_tensor("RoPE sine", sin, BF16, (count, self.indexer.rope_width))
        q, gate = self.q_proj(hidden).reshape(count, self.q_heads, 2 * self.dim).chunk(2, -1)
        q = rotary(self.q_norm(q), cos[:, None], sin[:, None]).to(torch.float16)
        key = self.k_proj(hidden).reshape(count, self.kv_heads, self.dim)
        key = rotary(self.k_norm(key), cos[:, None], sin[:, None])
        value = self.v_proj(hidden).reshape_as(key)
        self.append_kv(state.kv, step.start_pos, key, value)
        selection = self.indexer.select(hidden, rope, step, state.index)
        check_tensor("QSA group indices", selection.group_indices, torch.int32,
                     (count, self.indexer.group_budget))
        check_tensor("QSA group counts", selection.group_counts, torch.int32, (count,))
        check_tensor("QSA tail starts", selection.tail_starts, torch.int32, (count,))
        check_tensor("QSA tail counts", selection.tail_counts, torch.int32, (count,))

        kv = state.kv
        if not isinstance(kv, _CpuMainKV) or kv.length != step.start_pos + count:
            raise ValueError("main KV length does not match the QSA step")
        if (kv.block_table.device.type != "cpu" or kv.block_table.dtype != torch.int32 or
                kv.block_table.ndim != 2 or kv.block_table.shape[0] != 1 or
                kv.block_table.shape[1] != len(kv.key_pages)):
            raise TypeError("QSA block_table must be CPU int32 [1, allocated pages]")
        table = kv.block_table[0]
        end_pos = step.start_pos + count
        visible_pages = table[:(end_pos + PAGE_SIZE - 1) // PAGE_SIZE]
        if ((visible_pages < 0).any() or (visible_pages >= len(kv.key_pages)).any() or
                len(visible_pages.unique()) != len(visible_pages)):
            raise ValueError("QSA block_table contains invalid or duplicate page IDs")
        ratio = self.indexer.ratio
        slots = torch.arange(ratio)
        head_map = torch.arange(self.q_heads) // (self.q_heads // self.kv_heads)
        out = []
        for row, (groups, tail, tail_count) in enumerate(zip(selection.group_counts.tolist(),
                selection.tail_starts.tolist(), selection.tail_counts.tolist())):
            if groups < 0 or groups > self.indexer.group_budget:
                raise ValueError("QSA indexer returned invalid group count")
            selected_groups = selection.group_indices[row, :groups]
            if ((selected_groups < 0).any() or (selected_groups >= (step.start_pos + row + 1) // ratio).any() or
                    len(selected_groups.unique()) != groups):
                raise ValueError("QSA indexer selected invalid compression groups")
            visible_end = step.start_pos + row + 1
            expected_tail = visible_end // ratio * ratio
            expected_count = visible_end % ratio
            if tail != expected_tail or tail_count != expected_count:
                raise ValueError("QSA indexer returned an invalid causal tail")
            grouped = selected_groups[:, None] * ratio + slots
            positions = torch.cat((grouped.flatten(), torch.arange(tail, tail + tail_count)))
            if (positions >= visible_end).any():
                raise ValueError("QSA selection includes a future KV token")
            pages, offsets = kv.block_table[0, positions // PAGE_SIZE].long(), positions % PAGE_SIZE
            keys = kv.key_pages[pages, offsets][:, head_map].float()
            values = kv.value_pages[pages, offsets][:, head_map].float()
            logits = torch.einsum("hd,shd->hs", q[row].float(), keys) / self.dim**0.5
            out.append(torch.einsum("hs,shd->hd", logits.softmax(-1), values))
        return self.o_proj((torch.stack(out).to(BF16) * gate.sigmoid()).flatten(1))
