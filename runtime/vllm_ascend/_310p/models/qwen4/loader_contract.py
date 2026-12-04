# SPDX-License-Identifier: Apache-2.0
"""CPU-only namespace and row-placement contract for Qwen4 PLE tensors."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_LAYER_RE = re.compile(
    r"^model\.language_model\.layers\.(?P<layer>\d+)\.ple\.(?P<suffix>.+)$"
)
_SHARD_RE = re.compile(r"^ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
_PLE_BASE_TENSORS = (
    "key_proj.weight",
    "value_proj.weight",
    "conv1d.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
    "ple_embedding.layer_multipliers",
    "ple_embedding.ngram_heads_vocab_sizes",
    "ple_embedding.ngram_heads_offsets",
)
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PLE_LAYER_PRIME = 10007


@dataclass(frozen=True)
class Qwen4PleTensorTarget:
    source_name: str
    target_module_path: str
    parameter_name: str
    kind: str
    shard_index: int | None = None
    row_start: int | None = None
    row_stop: int | None = None


@dataclass(frozen=True)
class Qwen4PleInventory:
    expected: tuple[str, ...]
    found: tuple[str, ...]
    missing: tuple[str, ...]
    unexpected_ple: tuple[str, ...]


@dataclass(frozen=True)
class Qwen4PleHashMetadata:
    ngram_size: int
    heads_per_ngram: int
    multipliers: tuple[int, ...]
    vocab_sizes: tuple[int, ...]
    offsets: tuple[int, ...]
    num_embeddings: int


def _text_config(config: Mapping[str, object]) -> Mapping[str, object]:
    text = config["text_config"]
    if not isinstance(text, Mapping):
        raise TypeError("config.text_config must be a mapping")
    return text


def _configured_ple_ids(config: Mapping[str, object]) -> tuple[int, ...]:
    values = _text_config(config)["ple_layer_ids"]
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError("config.text_config.ple_layer_ids must be a sequence")
    ids = tuple(sorted({int(value) for value in values}))
    if any(value <= 0 for value in ids):
        raise ValueError("ple_layer_ids are one-indexed positive decoder IDs")
    return ids


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def qwen4_ple_hash_metadata(
    config: Mapping[str, object], config_layer_id: int
) -> Qwen4PleHashMetadata:
    """Derive the model-defined hash layout for one configured PLE layer."""
    text = _text_config(config)
    layer_ids = _configured_ple_ids(config)
    if config_layer_id not in layer_ids:
        raise ValueError(f"decoder layer {config_layer_id} is not configured for PLE")

    ngram_size = int(text["ngram_size"])
    heads_per_ngram = int(text["heads_per_ngram"])
    heads = (ngram_size - 1) * heads_per_ngram
    ple_layer_index = layer_ids.index(config_layer_id)
    unigram_vocab_size = int(text["vocab_size"])
    seed = int(text.get("seed", 1234))
    multiplier_bound = max(1, (((1 << 63) - 1) // unigram_vocab_size) // 2)
    base_seed = seed + _PLE_LAYER_PRIME * ple_layer_index
    multipliers = tuple(
        2 * (
            _splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64)
            % multiplier_bound
        )
        + 1
        for i in range(ngram_size)
    )

    base_vocab = int(text["ngram_vocab_size_base"])
    sizes: list[int] = []
    offsets: list[int] = []
    total = 0
    for head in range(heads):
        global_head = ple_layer_index * heads + head
        size = _nth_prime_after(base_vocab - 1, global_head + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    divisor = int(text["make_ngram_vocab_size_divisible_by"])
    num_embeddings = ((total + divisor - 1) // divisor) * divisor
    return Qwen4PleHashMetadata(
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        multipliers=multipliers,
        vocab_sizes=tuple(sizes),
        offsets=tuple(offsets),
        num_embeddings=num_embeddings,
    )


def expected_qwen4_ple_tensor_names(config: Mapping[str, object]) -> tuple[str, ...]:
    text = _text_config(config)
    parts = int(text["split_ngram_parts"])
    names = []
    for config_layer_id in _configured_ple_ids(config):
        layer_index = config_layer_id - 1
        prefix = f"model.language_model.layers.{layer_index}.ple"
        names.extend(f"{prefix}.{suffix}" for suffix in _PLE_BASE_TENSORS)
        names.extend(
            f"{prefix}.ple_embedding.ngram_embedding.shard_{shard}.weight"
            for shard in range(parts)
        )
    return tuple(sorted(names))


def inspect_qwen4_ple_inventory(
    weight_map: Mapping[str, str], config: Mapping[str, object]
) -> Qwen4PleInventory:
    expected = expected_qwen4_ple_tensor_names(config)
    expected_set = set(expected)
    ple_names = {name for name in weight_map if ".ple." in name}
    found = expected_set & ple_names
    return Qwen4PleInventory(
        expected=expected,
        found=tuple(sorted(found)),
        missing=tuple(sorted(expected_set - found)),
        unexpected_ple=tuple(sorted(ple_names - expected_set)),
    )


def map_qwen4_ple_tensor(
    name: str, config: Mapping[str, object]
) -> Qwen4PleTensorTarget:
    """Map one checkpoint name to its canonical module and state-dict leaf."""
    match = _LAYER_RE.fullmatch(name)
    if match is None:
        raise ValueError(f"not a Qwen4 PLE checkpoint tensor: {name}")

    layer_index = int(match.group("layer"))
    config_layer_id = layer_index + 1
    layer_ids = _configured_ple_ids(config)
    if config_layer_id not in layer_ids:
        raise ValueError(
            f"checkpoint decoder layer {layer_index} maps to config layer "
            f"{config_layer_id}, which is not configured for PLE"
        )
    suffix = match.group("suffix")
    shard_match = _SHARD_RE.fullmatch(suffix)
    if shard_match is not None:
        shard = int(shard_match.group(1))
        parts = int(_text_config(config)["split_ngram_parts"])
        if shard >= parts:
            raise ValueError(f"PLE shard {shard} is outside split_ngram_parts={parts}")
        layout = qwen4_ple_hash_metadata(config, config_layer_id)
        rows_per_shard = (layout.num_embeddings + parts - 1) // parts
        row_start = shard * rows_per_shard
        row_stop = min(row_start + rows_per_shard, layout.num_embeddings)
        return Qwen4PleTensorTarget(
            source_name=name,
            target_module_path=(
                f"model.language_model.layers.{layer_index}.ple.ple_embedding.ngram_embedding"
            ),
            parameter_name="weight",
            kind="parameter",
            shard_index=shard,
            row_start=row_start,
            row_stop=row_stop,
        )

    if suffix not in _PLE_BASE_TENSORS:
        raise ValueError(f"unrecognized Qwen4 PLE tensor name: {name}")
    leaf = suffix.rsplit(".", 1)[-1]
    module_suffix = suffix[: -(len(leaf) + 1)] if "." in suffix else ""
    module_path = f"model.language_model.layers.{layer_index}.ple"
    if module_suffix:
        module_path = f"{module_path}.{module_suffix}"
    return Qwen4PleTensorTarget(
        source_name=name,
        target_module_path=module_path,
        parameter_name=leaf,
        kind="parameter" if leaf == "weight" else "buffer",
    )
