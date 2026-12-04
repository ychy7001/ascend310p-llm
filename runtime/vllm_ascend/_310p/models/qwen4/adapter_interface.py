# SPDX-License-Identifier: Apache-2.0
"""Text-only TP2/EP2 eager adapter contracts; no registration or execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from .loader_contract import Qwen4PleHashMetadata
from .ple_mmap import LazyPleEmbedding

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class TextStep:
    phase: Literal["prefill", "decode"]
    start_pos: int
    token_ids: tuple[int, ...]  # One unpadded request, chronological order.


@dataclass
class GdnState:
    conv: Tensor  # Logical history [4096, 3], local mixed QKV channels.
    recurrent: Tensor  # FP32 [1, 16, Dv=128, Dk=128].


@dataclass
class PleState:
    previous_ids: tuple[int, int]  # Oldest first; EOS-filled at request start.
    conv: Tensor  # [8192, 9], normalized gated values, not token history.


@dataclass
class MainKV:
    key_pages: Tensor
    value_pages: Tensor
    block_table: Tensor  # I32 [1, logical_pages], logical page -> pool page.


@dataclass
class IndexState:
    compressed_keys: Tensor  # Valid prefix [start_pos // 4, 128].
    tail: Tensor  # Up to three raw K with group RoPE cos/sin; [3, 256].


@dataclass
class QsaState:
    kv: MainKV
    index: IndexState


@dataclass
class RequestState:
    length: int
    layers: tuple[GdnState | QsaState, ...]  # 40 entries in checkpoint order.
    ple: PleState  # Owned only by layers.1.


class Ple(Protocol):
    def lookup(self, token_ids: tuple[int, ...], previous_ids: tuple[int, int],
               metadata: Qwen4PleHashMetadata, table: LazyPleEmbedding) -> Tensor:
        """CPU BF16 [T,2048], in token then hash-head order."""
        ...

    def forward(self, streams: Tensor, step: TextStep, state: PleState) -> Tensor:
        """Use bound metadata/table; advance both histories; return delta, not sum."""
        ...


class Gdn(Protocol):
    def forward(self, hidden: Tensor, step: TextStep, state: GdnState) -> Tensor: ...


@dataclass(frozen=True)
class Selection:
    group_indices: Tensor  # I32 [T,512]; only first group_counts[t] are live.
    group_counts: Tensor  # I32 [T].
    tail_starts: Tensor  # I32 [T], absolute logical token offsets.
    tail_counts: Tensor  # I32 [T], 0..3.


class QsaIndexer(Protocol):
    def select(self, hidden: Tensor, rope: tuple[Tensor, Tensor], step: TextStep,
               state: IndexState) -> Selection: ...


class Qsa(Protocol):
    indexer: QsaIndexer

    def append_kv(self, kv: MainKV, start_pos: int, key: Tensor, value: Tensor) -> None: ...

    def forward(self, hidden: Tensor, rope: tuple[Tensor, Tensor], step: TextStep,
                state: QsaState) -> Tensor: ...


@dataclass(frozen=True)
class Routes:
    expert_ids: Tensor  # I32 [T,8], global IDs.
    weights: Tensor  # BF16 [T,8], normalized before rounding.


@dataclass(frozen=True)
class ExpertGroup:
    hidden: Tensor  # BF16 [M,2048], grouped by rank-local expert.
    offsets: Tensor  # I32 [129], exclusive end in offsets[e+1].
    token: Tensor  # I32 [M], original token index.
    slot: Tensor  # I32 [M], top-k column in Routes.


class Moe(Protocol):
    def route(self, hidden: Tensor) -> Routes: ...

    def group(self, hidden: Tensor, routes: Routes, ep_rank: int) -> ExpertGroup: ...

    def experts_forward(self, group: ExpertGroup) -> Tensor: ...

    def shared_forward(self, hidden: Tensor) -> Tensor: ...

    def combine(self, group: ExpertGroup, expert_output: Tensor, routes: Routes,
                gated_shared: Tensor) -> Tensor: ...


class GatedResidual(Protocol):
    def mix(self, streams: Tensor) -> tuple[Tensor, Tensor]:
        """Return mixed [T,2048] and injection weights [T,4]."""
        ...

    def inject(self, streams: Tensor, block_output: Tensor, weights: Tensor) -> Tensor: ...


class FinalMixer(Protocol):
    def mix(self, streams: Tensor) -> Tensor: ...


class DecoderLayer(Protocol):
    layer_type: Literal["linear_attention", "full_attention"]

    def forward(self, streams: Tensor, rope: tuple[Tensor, Tensor], step: TextStep,
                state: GdnState | QsaState, ple: PleState | None) -> Tensor: ...


class Qwen4Moe(Protocol):
    def forward(self, step: TextStep, state: RequestState) -> Tensor:
        """Advance caller-owned request state; return final mixed hidden states."""
        ...

    def compute_logits(self, hidden: Tensor) -> Tensor: ...
