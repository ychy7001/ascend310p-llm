# SPDX-License-Identifier: Apache-2.0
"""Minimal pure-text Qwen4Moe eager adapter for CPU reference validation."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .adapter_interface import GdnState, PleState, QsaState, RequestState, TextStep
from .loader_contract import Qwen4PleHashMetadata, map_qwen4_ple_tensor, qwen4_ple_hash_metadata
from .ple_mmap import LazyPleEmbedding, qwen4_ngram_row_ids
from .text_blocks import BF16, GatedResidual, Gdn, Moe, RMSNorm, check_tensor, linear
from .text_qsa import Qsa


def _text(config: Mapping[str, object]) -> Mapping[str, object]:
    value = config.get("text_config", config)
    if not isinstance(value, Mapping):
        raise TypeError("config.text_config must be a mapping")
    return value


def _config(config: Mapping[str, object], key: str, default=None):
    value = _text(config)
    if key not in value and default is None:
        raise KeyError(f"missing text config field: {key}")
    return value.get(key, default)


class Ple(nn.Module):
    """CPU PLE layer; hash/layout and row bytes come from the existing contracts."""

    def __init__(self, config: Mapping[str, object], table: LazyPleEmbedding | object | None):
        super().__init__()
        self.table = table
        self.config_for_mapper = config if "text_config" in config else {"text_config": config}
        self.metadata: Qwen4PleHashMetadata = qwen4_ple_hash_metadata(self.config_for_mapper, 2)
        hidden = int(_config(config, "hidden_size"))
        self.embedding_dim = int(_config(config, "ple_embed_dim")) // len(self.metadata.vocab_sizes)
        if self.embedding_dim <= 0 or self.embedding_dim * len(self.metadata.vocab_sizes) != int(_config(config, "ple_embed_dim")):
            raise ValueError("ple_embed_dim must divide the configured hash-head count")
        count = int(_config(config, "hc_count"))
        self.vocab_size = int(_config(config, "vocab_size"))
        self.eos_token_id = int(_config(config, "eos_token_id", 248044))
        kernel = int(_config(config, "ple_conv_kernel_size"))
        self.hidden_size, self.count, self.dilation = hidden, count, int(_config(config, "ngram_size"))
        embedding_width = int(_config(config, "ple_embed_dim"))
        self.key_proj = linear(embedding_width, count * hidden)
        self.value_proj = linear(embedding_width, hidden)
        self.norm_key = RMSNorm(count * hidden, float(_config(config, "rms_norm_eps")), hidden)
        self.norm_query = RMSNorm(count * hidden, float(_config(config, "rms_norm_eps")), hidden)
        self.norm_conv = RMSNorm(count * hidden, float(_config(config, "rms_norm_eps")), hidden)
        self.conv1d = nn.Conv1d(count * hidden, count * hidden, kernel, groups=count * hidden,
                                dilation=self.dilation, bias=False, dtype=BF16)
        self.short_state = (kernel - 1) * self.dilation

    @staticmethod
    def _row_tensor(raw: bytes, width: int) -> Tensor:
        if len(raw) != width * 2:
            raise ValueError(f"PLE row has {len(raw)} bytes, expected {width * 2}")
        return torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(BF16).clone()

    @torch.no_grad()
    def bind_checkpoint_tensor(self, name: str, tensor: Tensor) -> None:
        """Bind mapped PLE parameters and verify checkpoint hash metadata."""
        target = map_qwen4_ple_tensor(name, self.config_for_mapper)
        if tensor.device.type != "cpu":
            raise ValueError("CPU PLE adapter accepts CPU checkpoint tensors only")
        suffix = target.source_name.split(".ple.", 1)[1]
        metadata_fields = {
            "ple_embedding.layer_multipliers": self.metadata.multipliers,
            "ple_embedding.ngram_heads_vocab_sizes": self.metadata.vocab_sizes,
            "ple_embedding.ngram_heads_offsets": self.metadata.offsets,
        }
        if suffix in metadata_fields:
            expected = metadata_fields[suffix]
            if tensor.dtype != torch.int64 or tuple(tensor.shape) != (len(expected),):
                raise ValueError(f"{name} must be int64 with shape {(len(expected),)}")
            if tuple(tensor.tolist()) != tuple(expected):
                raise ValueError(f"{name} disagrees with configured PLE hash metadata")
            return
        if target.shard_index is not None:
            raise ValueError(f"{name} is provided by LazyPleEmbedding, not a dense parameter")
        module_path = target.target_module_path.split(".ple.", 1)[1]
        module = self.get_submodule(module_path)
        parameter = getattr(module, target.parameter_name, None)
        if not isinstance(parameter, nn.Parameter):
            raise ValueError(f"mapped target {target.target_module_path}.{target.parameter_name} is not a parameter")
        if tensor.dtype != BF16 or tensor.shape != parameter.shape:
            raise ValueError(f"{name} must be BF16 with shape {tuple(parameter.shape)}")
        parameter.copy_(tensor)

    @torch.no_grad()
    def lookup(self, token_ids: tuple[int, ...], previous_ids: tuple[int, int],
               metadata: Qwen4PleHashMetadata, table: object) -> Tensor:
        if table is None:
            raise RuntimeError("PLE table is required for configured layer 1")
        if not token_ids:
            raise ValueError("PLE lookup requires at least one token")
        if len(previous_ids) != 2 or any(type(token) is not int for token in previous_ids):
            raise TypeError("PLE previous_ids must contain exactly two integer token IDs")
        if any(token < 0 or token >= self.vocab_size for token in previous_ids):
            raise ValueError("PLE previous token ID outside vocabulary")
        if any(type(token) is not int for token in token_ids):
            raise TypeError("PLE token IDs must be integers")
        if any(token < 0 or token >= self.vocab_size for token in token_ids):
            raise ValueError("PLE token ID outside vocabulary")
        rows = []
        history = [previous_ids[0], previous_ids[1]]
        for token in token_ids:
            if token == self.eos_token_id:
                window = (self.eos_token_id,) * 3
            elif history[-1] == self.eos_token_id:
                window = (token, self.eos_token_id, self.eos_token_id)
            else:
                window = (token, history[-1], history[-2])
            row_ids = qwen4_ngram_row_ids(window, metadata)
            values = [self._row_tensor(table.lookup_row(row), self.embedding_dim) for row in row_ids]
            rows.append(torch.cat(values))
            history = ([self.eos_token_id, self.eos_token_id] if token == self.eos_token_id
                       else [history[-1], token])
        return torch.stack(rows)

    @torch.no_grad()
    def forward(self, streams: Tensor, step: TextStep, state: PleState) -> Tensor:
        if self.table is None:
            raise RuntimeError("PLE table is required for configured layer 1")
        check_tensor("PLE streams", streams, BF16, (len(step.token_ids), self.count * self.hidden_size))
        check_tensor("PLE conv", state.conv, BF16, (self.count * self.hidden_size, self.short_state))
        embedding = self.lookup(step.token_ids, state.previous_ids, self.metadata, self.table)
        key = self.norm_key(self.key_proj(embedding)).unflatten(-1, (self.count, self.hidden_size))
        value = self.value_proj(embedding)
        query = self.norm_query(streams).unflatten(-1, (self.count, self.hidden_size))
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (gate.sigmoid() * value[:, None, :]).flatten(-2)
        normalized = self.norm_conv(gated)
        joined = torch.cat((state.conv, normalized.T), dim=1)
        window = joined.unfold(1, self.short_state + 1, 1)
        window = window[:, -len(step.token_ids):, ::self.dilation]
        conv = (window.float() * self.conv1d.weight[:, 0].float()[:, None, :]).sum(-1).T.to(BF16)
        result = gated + F.silu(conv)
        previous = state.previous_ids
        for token in step.token_ids:
            previous = ((self.eos_token_id, self.eos_token_id) if token == self.eos_token_id
                        else (previous[1], token))
        state.previous_ids, state.conv = previous, joined[:, -self.short_state:].clone()
        return result


class DecoderLayer(nn.Module):
    def __init__(self, config: Mapping[str, object], layer_index: int, ple: Ple | None):
        super().__init__()
        if type(layer_index) is not int or layer_index < 0 or layer_index >= len(_config(config, "layer_types")):
            raise ValueError(f"decoder layer index {layer_index} is outside configured layer_types")
        self.layer_index = layer_index
        self.layer_type = _config(config, "layer_types")[layer_index]
        if self.layer_type == "linear_attention":
            self.attention = Gdn(_text(config))
        elif self.layer_type == "full_attention":
            self.attention = Qsa(_text(config))
        else:
            raise ValueError(f"unsupported Qwen4 layer type: {self.layer_type}")
        self.attn_hyper_connection = GatedResidual(_text(config))
        self.mlp_hyper_connection = GatedResidual(_text(config))
        self.mlp = Moe(_text(config))
        self.ple = ple

    def new_state(self, capacity: int):
        return self.attention.new_state() if isinstance(self.attention, Gdn) else self.attention.new_state(capacity)

    @torch.no_grad()
    @torch.no_grad()
    def forward(self, streams: Tensor, rope, step: TextStep, state, ple_state: PleState | None) -> Tensor:
        expected_state = GdnState if isinstance(self.attention, Gdn) else QsaState
        if not isinstance(state, expected_state):
            raise TypeError(f"layer {self.layer_index} requires {expected_state.__name__}")
        if self.ple is not None:
            if self.layer_index != 1 or ple_state is None:
                raise RuntimeError("PLE state is required at zero-based decoder layer 1")
            streams = streams + self.ple(streams, step, ple_state)
        elif ple_state is not None:
            raise ValueError("PLE is only valid at zero-based decoder layer 1")
        mixed, weights = self.attn_hyper_connection.mix(streams)
        block = self.attention(mixed, step, state) if isinstance(self.attention, Gdn) else self.attention(mixed, rope, step, state)
        streams = self.attn_hyper_connection.inject(streams, block, weights)
        mixed, weights = self.mlp_hyper_connection.mix(streams)
        streams = self.mlp_hyper_connection.inject(streams, self.mlp(mixed), weights)
        return streams


class Qwen4Moe(nn.Module):
    """Single-request, TP=1/EP=1, BF16 CPU eager model."""

    def __init__(self, config: Mapping[str, object], ple_table: object | None = None,
                 *, tp_rank: int = 0, tp_world_size: int = 1, ep_rank: int = 0, ep_world_size: int = 1):
        super().__init__()
        if tp_world_size != 1 or ep_world_size != 1 or tp_rank != 0 or ep_rank != 0:
            raise ValueError("Qwen4 CPU eager adapter only supports TP=1 and EP=1")
        text = _text(config)
        self.config = config
        self.hidden_size = int(_config(config, "hidden_size"))
        self.vocab_size = int(_config(config, "vocab_size", 0) or 0)
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        layer_types = tuple(_config(config, "layer_types"))
        count = int(_config(config, "num_hidden_layers"))
        if len(layer_types) != count:
            raise ValueError("layer_types length must equal num_hidden_layers")
        ple_ids = tuple(_config(config, "ple_layer_ids", ()))
        if ple_ids not in ((), (2,)):
            raise ValueError("CPU adapter supports only the Qwen4 layers.1 PLE injection")
        if ple_ids and ple_table is None:
            raise RuntimeError("PLE table is required when text_config.ple_layer_ids includes layer 2")
        if ple_ids and count <= 1:
            raise ValueError("layers.1 is required when PLE layer 2 is configured")
        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size, dtype=BF16)
        ple = Ple(config, ple_table) if ple_ids else None
        self.layers = nn.ModuleList(DecoderLayer(config, i, ple if i == 1 else None)
                                     for i in range(count))
        object.__setattr__(self, "_ple", ple)
        self.hyper_connection_mixer = _FinalMixer(_text(config))
        self.lm_head = linear(self.hidden_size, self.vocab_size)
        self._capacity = 1

    @property
    def ple(self) -> Ple | None:
        return self._ple

    def new_request_state(self, capacity: int = 4096) -> RequestState:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("request capacity must be a positive integer")
        layers = tuple(layer.new_state(capacity) for layer in self.layers)
        count = int(_config(self.config, "hc_count"))
        hidden = self.hidden_size
        ple = PleState((int(_config(self.config, "eos_token_id", 248044)),) * 2,
                       torch.zeros(count * hidden, (int(_config(self.config, "ple_conv_kernel_size", 4)) - 1)
                                   * int(_config(self.config, "ngram_size", 3)), dtype=BF16))
        return RequestState(0, layers, ple)

    @torch.no_grad()
    def forward(self, step: TextStep, state: RequestState) -> Tensor:
        if not isinstance(state, RequestState):
            raise TypeError("state must be a caller-owned RequestState")
        if len(state.layers) != len(self.layers):
            raise ValueError(f"RequestState has {len(state.layers)} layer states, expected {len(self.layers)}")
        if self.ple is not None and not isinstance(state.ple, PleState):
            raise TypeError("RequestState.ple must be a PleState for configured layer 1")
        if step.phase not in ("prefill", "decode"):
            raise ValueError(f"unsupported phase {step.phase!r}")
        if type(step.start_pos) is not int or step.start_pos < 0:
            raise ValueError("start_pos must be a nonnegative integer")
        if not isinstance(step.token_ids, tuple) or any(type(token) is not int for token in step.token_ids):
            raise TypeError("TextStep.token_ids must be a tuple of integer token IDs")
        if not step.token_ids:
            raise ValueError("TextStep must contain at least one token")
        if step.start_pos != state.length:
            raise ValueError(f"step starts at {step.start_pos}, request length is {state.length}")
        if step.phase == "decode" and (state.length == 0 or len(step.token_ids) != 1):
            raise ValueError("decode requires an existing request and exactly one token")
        ids = torch.tensor(step.token_ids, dtype=torch.long)
        if (ids < 0).any() or (ids >= self.vocab_size).any():
            raise ValueError("token ID outside vocabulary")
        streams = self.embed_tokens(ids).repeat(1, int(_config(self.config, "hc_count")))
        rope = _rope(self.config, step.start_pos, len(step.token_ids))
        for index, layer in enumerate(self.layers):
            streams = layer(streams, rope, step, state.layers[index], state.ple if layer.ple is not None else None)
        mixed = self.hyper_connection_mixer(streams)
        state.length += len(step.token_ids)
        return mixed

    @torch.no_grad()
    def compute_logits(self, hidden: Tensor) -> Tensor:
        check_tensor("hidden", hidden, BF16, (len(hidden), self.hidden_size))
        return F.linear(hidden.float(), self.lm_head.weight.float())


class _FinalMixer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.count = int(config["hc_count"])
        self.hidden = int(config["hidden_size"])
        self.hc_norm = RMSNorm(self.count * self.hidden, float(config["rms_norm_eps"]), self.hidden)
        self.input_mix_weight_down = linear(self.count * self.hidden, int(config["hc_lowrank"]))
        self.input_mix_weight_up = linear(int(config["hc_lowrank"]), self.count * self.hidden)

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        normed = self.hc_norm(x)
        low = F.silu(self.input_mix_weight_down(normed) / self.count)
        return (self.input_mix_weight_up(low).sigmoid() * normed).unflatten(-1, (self.count, self.hidden)).mean(-2)


@torch.no_grad()
def _rope(config, start: int, count: int) -> tuple[Tensor, Tensor]:
    text = _text(config)
    width = int(text["head_dim"] * text["partial_rotary_factor"])
    theta = float(text["rope_parameters"].get("rope_theta", 10000000))
    positions = torch.arange(start, start + count, dtype=torch.float32)
    inv = 1.0 / (theta ** (torch.arange(0, width, 2, dtype=torch.float32) / width))
    angles = positions[:, None] * inv[None]
    return torch.cat((angles.cos(), angles.cos()), -1).to(BF16), torch.cat((angles.sin(), angles.sin()), -1).to(BF16)


__all__ = ["DecoderLayer", "Ple", "Qwen4Moe"]
