# SPDX-License-Identifier: Apache-2.0
"""Read immutable Qwen4 W4 TP1 or W8 TP2 artifacts into 310P layouts."""
from __future__ import annotations

from contextlib import ExitStack
from hashlib import file_digest
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

BASE = "model.language_model."
CONFIG_SHA = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
ECO_INDEX_SHA = "f2cc7ce5ea34ef20505a9d7006a6c5e9300d5453e3d47c36f1e68cacede37d05"
W8_REVISION = "04cbdb17f3178938b2528c7056c7115056fa285c"


def verify(path, expected):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Qwen4 file digest mismatch: {path.name}")


def tp_rows(x, rank, widths=None):
    """Split each logical projection before concatenating local rows."""
    if rank not in (0, 1) or any(n % 2 for n in (widths or [len(x)])):
        raise ValueError("Qwen4 TP2 expects even projection widths")
    if widths:
        return torch.cat([part.chunk(2)[rank] for part in x.split(widths)])
    return x.chunk(2)[rank].contiguous()


def local_dense(name, tensor, rank):
    if name.endswith(("in_proj_qkv.weight", "in_proj_qkv.weight_scale", "conv1d.weight")):
        return tp_rows(tensor, rank, (2048, 2048, 4096))
    if name in ("out_proj.weight", "o_proj.weight", "down_proj.weight"):
        return tensor.chunk(2, dim=1)[rank].contiguous()
    if name in ("A_log", "dt_bias") or name.startswith((
            "in_proj_", "q_proj.", "k_proj.", "v_proj.", "gate_proj.", "up_proj.")):
        return tp_rows(tensor, rank)
    return tensor


def local_experts(shard, name, rank):
    if rank not in (0, 1):
        raise ValueError("invalid expert rank")
    lo = 256 * rank
    hi = lo + 256

    def sides(suffix):
        view = shard.get_slice(name + "gate_up_proj" + suffix)
        return torch.cat((view[:, lo:hi], view[:, 512+lo:512+hi]), dim=1)

    down = shard.get_slice(name + "down_proj")[:, :, lo:hi].contiguous()
    return sides(""), sides("_scale"), down, shard.get_tensor(name + "down_proj_scale")


def nz(tensor):
    import torch_npu
    return torch_npu.npu_format_cast(tensor.contiguous().npu(), 29)


def int8_bank(w, scale):
    if (w.ndim != 3 or w.dtype != torch.int8 or scale.shape != w.shape[:2]
            or scale.dtype != torch.float32 or not (torch.isfinite(scale) & (scale > 0)).all()):
        raise ValueError("expected symmetric INT8 matrices with one FP32 scale per output")
    return nz(w), scale.contiguous().npu()


def native_banks(shard):
    result = []
    for key, rows, cols in (("gate_up_proj", 1024, 2048), ("down_proj", 2048, 512)):
        group = []
        for field in ("weight", "weight_scale", "weight_offset", "weight_sum"):
            name = f"{key}.{field}"
            value = shard.get_tensor(name)
            width, dtype = (cols // 2, torch.int8) if field == "weight" else (cols // 128, torch.float16)
            if value.shape != (256, rows, width) or value.dtype != dtype:
                raise ValueError(f"invalid native INT4 bank: {name}")
            group.append(value.npu())
        result.append(tuple(group))
    return result


def sections(weights, prefix):
    return {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}


def hc(weights):
    def convert(key, value):
        if key == "input_mix_weight_down.weight":
            return nz(value.half().T[None])
        if key == "input_mix_weight_up.weight":
            return nz(value.half())
        return value.half().npu()
    return {k: convert(k, v) for k, v in weights.items()}


def linear(weights, key):
    matrix = weights[key]
    if matrix.dtype == torch.int8:
        offset = weights.get(key + "_offset")
        if offset is not None and offset.count_nonzero():
            raise ValueError(f"asymmetric Qwen4 projection: {key}")
        return int8_bank(matrix[None], weights[key + "_scale"].reshape(1, -1))
    if matrix.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"unexpected dense dtype: {key}")
    if key in ("out_proj.weight", "o_proj.weight"):
        return nz(matrix.half().T[None])
    return matrix.half().npu()


def attention(weights, gdn):
    if gdn:
        proj = {k: linear(weights, k + ".weight")
                for k in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")}
        conv = weights["conv1d.weight"][:, 0].T.contiguous().half().npu()
        return (proj, conv, weights["A_log"].float().npu(), weights["dt_bias"].half().npu(),
                weights["norm.weight"].half().npu())
    result = {k: linear(weights, k) for k in ("q_proj.weight", "k_proj.weight", "v_proj.weight",
                                               "o_proj.weight", "indexer.index_qk_proj.weight")}
    for k in ("q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight"):
        result[k] = weights[k].half().npu()
    return result


SHARED_KEYS = ("gate_proj.weight", "up_proj.weight", "down_proj.weight")


def shared_matrix(weights, items):
    return (torch.cat([weights[k] for k in items]),
            torch.cat([weights[k + "_scale"] for k in items]))


def append_expert(bank, scales, extra):
    weight, scale = extra
    if (bank.size(0) != 256 or bank.shape[1:] != weight.shape or scales.shape != bank.shape[:2]
            or scale.shape != scales.shape[1:] or weight.dtype != bank.dtype or scale.dtype != scales.dtype):
        raise ValueError("incompatible shared expert")
    return torch.cat((bank, weight[None])), torch.cat((scales, scale[None]))


def shared(weights, tp):
    if tp == 1:
        return [weights[k].half().npu() for k in SHARED_KEYS]

    def bank(items):
        w, scales = shared_matrix(weights, items)
        # The 310P shared GMM consumes two banks; the second has zero rows.
        return int8_bank(torch.stack((w, torch.zeros_like(w))),
                         torch.stack((scales, torch.ones_like(scales))))

    return bank(SHARED_KEYS[:2]), bank(SHARED_KEYS[2:])


class ResidentWeights:
    def __init__(self, root, banks, tp, rank, *, fuse_shared=False):
        if tp not in (1, 2) or not 0 <= rank < tp:
            raise ValueError("expected W4 TP1 or W8 TP2")
        self.tp, self.rank = tp, rank
        if fuse_shared and tp != 2:
            raise ValueError("only W8 TP2 has matching expert shards")
        self.fuse_shared = fuse_shared
        self.root, self.banks = Path(root), Path(banks)
        verify(self.root / "config.json", CONFIG_SHA)
        self.config = json.loads((self.root / "config.json").read_text())
        self.cfg = SimpleNamespace(**self.config["text_config"])
        index = self.root / ("quant_model_weights.safetensors.index.json" if tp == 1
                             else "model.safetensors.index.json")
        manifest = json.loads((self.banks / "manifest.json").read_text())
        if tp == 1:
            verify(index, ECO_INDEX_SHA)
            if (manifest["source_index"] != ECO_INDEX_SHA or manifest.get("requantized", False)
                    or manifest.get("packing", "N16_G128") != "N16_G128"):
                raise ValueError("incompatible Eco W4 tile cache")
            self.files = manifest["files"]
            expected = {f"{i:02}.safetensors" for i in range(40)}
        else:
            if (manifest["source_revision"] != W8_REVISION or len(manifest["files"]) != 41
                    or manifest["quantization"]["scale_suffix"] != "_scale"
                    or manifest["quantization"]["formula_version"] != "symmetric-per-output-channel-int8-v1-scale-trunc10"):
                raise ValueError("unsupported W8 export")
            self.files = {item["path"]: item["sha256"] for item in manifest["files"]}
            expected = {f"layer-{i:02}.safetensors" for i in range(40)} | {"non-layer.safetensors"}
        if set(self.files) != expected:
            raise ValueError("incomplete or unexpected expert inventory")
        self.index = json.loads(index.read_text())["weight_map"]
        if any(Path(name).name != name for name in self.index.values()):
            raise ValueError("expected flat checkpoint paths")
        self.layers = []

    def _read(self, prefix):
        with ExitStack() as stack:
            shards, result = {}, {}
            for name, path in self.index.items():
                if not name.startswith(prefix) or ".experts." in name or ".ngram_embedding." in name:
                    continue
                if path not in shards:
                    shards[path] = stack.enter_context(safe_open(self.root / path, framework="pt"))
                result[name[len(prefix):]] = shards[path].get_tensor(name)
            return result

    def _vocab(self, key):
        rows = []
        with safe_open(self.root / self.index[key], framework="pt") as shard:
            source = shard.get_slice(key)
            if source.get_shape() != [248320, 2048] or source.get_dtype() != "BF16":
                raise ValueError(f"invalid Qwen4 vocabulary: {key}")
            # Keep host scratch below one vocabulary tile.
            for start in range(0, 248320, 62080):
                block = source[start:start+62080].half()
                rows.append(nz(block.T[None]) if key == "lm_head.weight" else block.npu())
        return tuple(rows) if key == "lm_head.weight" else torch.cat(rows)

    def _file(self, name):
        path = self.banks / name
        verify(path, self.files[name])
        return safe_open(path, framework="pt")

    def _layer(self, i, kind):
        prefix = BASE + f"layers.{i}."
        if self.tp == 1:
            weights = self._read(prefix)
            with self._file(f"{i:02}.safetensors") as shard:
                routed = native_banks(shard)
        else:
            with self._file(f"layer-{i:02d}.safetensors") as shard:
                weights = {k[len(prefix):]: shard.get_tensor(k) for k in shard.keys()
                           if k.startswith(prefix) and ".experts." not in k and ".ngram_embedding." not in k}
                up, s_up, down, s_down = local_experts(shard, prefix + "mlp.experts.", self.rank)

        def rank_weights(section):
            block = sections(weights, section)
            if self.tp == 2:
                block = {k: local_dense(k, v, self.rank) for k, v in block.items()}
            return block

        common = rank_weights("mlp.shared_expert.")
        if self.tp == 2:
            if self.fuse_shared:
                up, s_up = append_expert(up, s_up, shared_matrix(common, SHARED_KEYS[:2]))
                down, s_down = append_expert(down, s_down, shared_matrix(common, SHARED_KEYS[2:]))
            routed = (*int8_bank(up, s_up), *int8_bank(down, s_down))
        gdn = kind == "linear_attention"
        attn = attention(rank_weights("linear_attn." if gdn else "self_attn."), gdn)
        ple = None
        if i + 1 in self.cfg.ple_layer_ids:
            fields = sections(weights, "ple.")
            fields["conv1d.weight"] = fields["conv1d.weight"][:, 0].T.contiguous()
            ple = {k: t.clone() if t.dtype == torch.int64 else t.half().npu() for k, t in fields.items()}
        return SimpleNamespace(kind=kind, attention=attn, routed=routed, ple=ple,
                               router=weights["mlp.gate.weight"].half(),
                               shared_gate=weights["mlp.shared_expert_gate.weight"].half().npu(),
                               shared=shared(common, self.tp),
                               hc=tuple(hc(sections(weights, branch + "_hyper_connection."))
                                        for branch in ("attn", "mlp")))

    def load(self):
        if self.layers:
            raise RuntimeError("weights already staged")
        self.embedding = self._vocab(BASE + "embed_tokens.weight")
        self.head = self._vocab("lm_head.weight")
        prefix = BASE + "hyper_connection_mixer."
        if self.tp == 1:
            self.mixer = hc(self._read(prefix))
        else:
            with self._file("non-layer.safetensors") as shard:
                self.mixer = hc({k[len(prefix):]: shard.get_tensor(k)
                                 for k in shard.keys() if k.startswith(prefix)})
        for i, kind in enumerate(self.cfg.layer_types):
            self.layers.append(self._layer(i, kind))
            torch.npu.synchronize()
            if torch.npu.mem_get_info()[0] < 5 * 2**30:
                raise MemoryError(f"Qwen4 workspace reserve at layer {i}")
        return self
