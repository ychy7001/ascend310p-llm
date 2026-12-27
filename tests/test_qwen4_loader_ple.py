# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for Qwen4 PLE namespace mapping and lazy safetensors access."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))

from vllm_ascend._310p.models.qwen4.loader_contract import (
    expected_qwen4_ple_tensor_names,
    inspect_qwen4_ple_inventory,
    map_qwen4_ple_tensor,
    qwen4_ple_hash_metadata,
)
from vllm_ascend._310p.models.qwen4.ple_mmap import (
    LazyPleEmbedding,
    PleNgramMissError,
    PleShardUnavailableError,
    qwen4_ngram_row_ids,
)
from vllm_ascend._310p.models.qwen4.ple_memory_bench import (
    PleRowReader,
    STRATEGIES,
)


def _config() -> dict:
    return {
        "text_config": {
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "vocab_size": 248320,
            "ngram_vocab_size_base": 10_000_000,
            "make_ngram_vocab_size_divisible_by": 512,
            "split_ngram_parts": 128,
        }
    }


def _write_safetensors(path: Path, tensors: dict[str, tuple[list[int], bytes]]) -> None:
    header = {}
    payload = bytearray()
    for name, (shape, data) in tensors.items():
        start = len(payload)
        payload.extend(data)
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [start, len(payload)]}
    raw_header = json.dumps(header, separators=(",", ":")).encode()
    raw_header += b" " * (-len(raw_header) % 8)
    path.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + payload)


class Qwen4LoaderContractTest(unittest.TestCase):
    def test_decode_rechecks_metadata_and_never_silently_repairs(self):
        import torch
        from vllm_ascend._310p.models.qwen4.decode_ple import DecodePle

        config = _config()
        config["text_config"]["eos_token_id"] = 4
        meta = qwen4_ple_hash_metadata(config, 2)
        banks = {"ple_embedding.layer_multipliers": torch.tensor(meta.multipliers),
                 "ple_embedding.ngram_heads_vocab_sizes": torch.tensor(meta.vocab_sizes),
                 "ple_embedding.ngram_heads_offsets": torch.tensor(meta.offsets)}

        class Rows:
            @staticmethod
            def lookup_rows(ids, *, prefetch):
                if not prefetch:
                    raise AssertionError("missing prefetch")
                return (ids % 997).unsqueeze(-1).expand(-1, -1, 128)

        before, now = torch.tensor([2, 4]), torch.tensor([9, 7])
        stage = DecodePle(config, 2, banks, Rows(), prefetch=True)
        self.assertEqual(stage.restored, [])
        ref = stage(before, now)
        self.assertEqual(ref.shape, (2, 2048))
        self.assertTrue(torch.equal(ref, stage(torch.tensor([99, 4]), now)))
        name = "ple_embedding.layer_multipliers"
        banks[name] = banks[name].bfloat16().long()
        with self.assertRaises(ValueError):
            DecodePle(config, 2, banks, Rows())
        repaired = DecodePle(config, 2, banks, Rows(), prefetch=True, allow_bf16_rounding=True)
        self.assertEqual(repaired.restored, ["layer_multipliers"])
        self.assertTrue(torch.equal(ref, repaired(before, now)))
        banks[name][0] += 1
        with self.assertRaises(ValueError):
            DecodePle(config, 2, banks, Rows(), allow_bf16_rounding=True)

    def test_config_layer_two_maps_to_checkpoint_layer_one(self) -> None:
        config = _config()
        name = (
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
            "shard_127.weight"
        )
        target = map_qwen4_ple_tensor(name, config)
        self.assertEqual(target.target_module_path, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding")
        self.assertEqual(target.parameter_name, "weight")
        self.assertEqual(target.kind, "parameter")
        self.assertEqual((target.row_start, target.row_stop), (158_753_556, 160_003_584))
        with self.assertRaises(ValueError):
            map_qwen4_ple_tensor(name.replace("layers.1", "layers.2"), config)

    def test_complete_required_ple_inventory_has_no_unknown_names(self) -> None:
        config = _config()
        names = expected_qwen4_ple_tensor_names(config)
        self.assertEqual(len(names), 137)
        inventory = inspect_qwen4_ple_inventory({name: "weights.safetensors" for name in names}, config)
        self.assertEqual(len(inventory.found), 137)
        self.assertEqual(inventory.missing, ())
        self.assertEqual(inventory.unexpected_ple, ())
        self.assertEqual(len([map_qwen4_ple_tensor(name, config) for name in names]), 137)
        metadata = map_qwen4_ple_tensor(
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers", config
        )
        self.assertEqual(metadata.target_module_path, "model.language_model.layers.1.ple.ple_embedding")
        self.assertEqual(metadata.parameter_name, "layer_multipliers")
        self.assertEqual(metadata.kind, "buffer")

    def test_inventory_reports_missing_and_extra_separately(self) -> None:
        config = _config()
        names = list(expected_qwen4_ple_tensor_names(config))
        missing = names.pop()
        extra = "model.language_model.layers.1.ple.unknown.weight"
        inventory = inspect_qwen4_ple_inventory({name: "f" for name in names} | {extra: "f"}, config)
        self.assertEqual(inventory.missing, (missing,))
        self.assertEqual(inventory.unexpected_ple, (extra,))
        with self.assertRaises(ValueError):
            map_qwen4_ple_tensor(extra, config)

    def test_ngram_hash_layout_matches_checkpoint_geometry(self) -> None:
        config = _config()
        metadata = qwen4_ple_hash_metadata(config, 2)
        self.assertEqual(metadata.num_embeddings, 160_003_584)
        self.assertEqual(len(metadata.vocab_sizes), 16)
        ids = qwen4_ngram_row_ids((17, 23, 41), metadata)
        self.assertEqual(len(ids), 16)
        self.assertTrue(all(0 <= row_id < metadata.num_embeddings for row_id in ids))


class LazyPleEmbeddingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)
        self.tensor0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
        row_values = [tuple(range(i * 2, i * 2 + 2)) for i in range(4)]
        raw0 = b"".join(struct.pack("<2H", *row) for row in row_values)
        _write_safetensors(self.directory / "weights.safetensors", {self.tensor0: ([4, 2], raw0)})
        index = {
            "weight_map": {
                self.tensor0: "weights.safetensors",
                self.tensor0.replace("shard_0", "shard_1"): "not-downloaded.safetensors",
            }
        }
        (self.directory / "model.safetensors.index.json").write_text(json.dumps(index))

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_lazy_map_reads_rows_and_missing_shard_raises(self) -> None:
        store = LazyPleEmbedding(self.directory, num_embeddings=8, embedding_dim=2, split_ngram_parts=2)
        with store:
            self.assertEqual(store.mapped_shards, ())
            self.assertEqual(store.lookup_row(0), struct.pack("<2H", 0, 1))
            self.assertEqual(store.lookup_row(3), struct.pack("<2H", 6, 7))
            self.assertEqual(store.mapped_shards, (0,))
            with self.assertRaises(PleShardUnavailableError):
                store.lookup_row(4)
        self.assertEqual(store.mapped_shards, ())
        with self.assertRaises(RuntimeError):
            store.lookup_row(0)

    def test_invalid_and_missing_ngram_ids_never_return_zero(self) -> None:
        store = LazyPleEmbedding(self.directory, num_embeddings=8, embedding_dim=2, split_ngram_parts=2)
        with store:
            with self.assertRaises(PleNgramMissError):
                store.lookup_row(None)
            with self.assertRaises(IndexError):
                store.lookup_row(-1)
            with self.assertRaises(IndexError):
                store.lookup_row(8)

    def test_batched_bf16_preload_preserves_payload_and_order(self) -> None:
        import torch

        ids = torch.tensor([[3, 0, 2, 0]])
        with LazyPleEmbedding(self.directory, 8, 2, 2, random_access=True) as store:
            plain = store.lookup_rows(ids)
            result = store.lookup_rows(ids, prefetch=True)
            self.assertTrue(torch.equal(store.lookup_rows(ids.repeat(129, 1), prefetch=True),
                                        result.repeat(129, 1, 1)))
            with self.assertRaises(PleShardUnavailableError):
                store.lookup_rows(torch.tensor([0, 4]), prefetch=True)
        self.assertTrue(torch.equal(plain, result))
        self.assertEqual(result.view(torch.int16).tolist(), [[[6, 7], [0, 1], [4, 5], [0, 1]]])
        with self.assertRaises(RuntimeError):
            store.lookup_rows(ids)

    def test_exception_exit_releases_open_mapping(self) -> None:
        store = LazyPleEmbedding(self.directory, num_embeddings=8, embedding_dim=2, split_ngram_parts=2)
        with self.assertRaisesRegex(RuntimeError, "probe failure"):
            with store:
                store.lookup_row(0)
                raise RuntimeError("probe failure")
        self.assertEqual(store.mapped_shards, ())


class PleMemoryStrategyTest(unittest.TestCase):
    def test_all_strategies_return_identical_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "weights.safetensors"
            name = (
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
                "shard_0.weight"
            )
            rows = 32768
            payload = b"".join(struct.pack("<128H", *([row % 65536] * 128)) for row in range(rows))
            _write_safetensors(path, {name: ([rows, 128], payload)})
            from vllm_ascend._310p.models.qwen4.ple_mmap import read_safetensors_header

            header, data_start = read_safetensors_header(path)
            expected = struct.pack("<128H", *([4097] * 128))
            for strategy in STRATEGIES:
                reader = PleRowReader(
                    path,
                    header,
                    data_start,
                    [0],
                    rows,
                    4 * 1024 * 1024,
                    strategy,
                )
                try:
                    self.assertEqual(reader.row(4097), expected, strategy)
                    self.assertEqual(
                        reader.row(20000),
                        struct.pack("<128H", *([20000] * 128)),
                        strategy,
                    )
                    if strategy == "madv_dontneed":
                        self.assertEqual(len(reader.segment_lru), 1)
                finally:
                    reader.close()

if __name__ == "__main__":
    unittest.main(verbosity=2)
