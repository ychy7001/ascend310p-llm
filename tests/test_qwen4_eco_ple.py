# SPDX-License-Identifier: Apache-2.0
"""Check the CPU adapter contract and batched Eco-Tech row lookup."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from vllm_ascend._310p.models.qwen4.ple_eco import EcoPleEmbedding


class PleTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.codes = (torch.arange(5 * 128) - 128).char().view(5, 128)
        self.scales = torch.arange(1, 21).float().view(5, 4) / 7
        self.write()

    def write(self):
        index = {}
        for field, tensor in (("weight", self.codes), ("scale", self.scales)):
            name = field + ".safetensors"
            values = {}
            for i, part in enumerate(tensor.split(3)):
                key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.{field}"
                values[key] = part
                index[key] = name
            save_file(values, self.root / name)
        (self.root / "quant_model_weights.safetensors.index.json").write_text(
            json.dumps({"weight_map": index}))

    def test_cross_shard_groups_order_and_lifetime(self):
        ref = self.codes.float() * self.scales.repeat_interleave(32, dim=1)
        ids = torch.tensor([[4, 0, 2], [3, 2, 1]])
        with EcoPleEmbedding(self.root, 5, 2) as table:
            rows = table.lookup_rows(ids)
            self.assertTrue(torch.equal(rows, table.lookup_rows(ids, prefetch=True)))
            self.assertTrue(torch.equal(rows.repeat(87, 1, 1), table.lookup_rows(ids.repeat(87, 1), prefetch=True)))
            raw = table.lookup_row(3)
            self.assertEqual(table.lookup_rows(ids[:0]).shape, (0, 3, 128))
        self.assertTrue(torch.equal(rows, ref[ids]))
        self.assertTrue(torch.equal(torch.frombuffer(bytearray(raw), dtype=torch.bfloat16),
                                    ref[3].bfloat16()))
        with self.assertRaisesRegex(RuntimeError, "closed"):
            table.lookup_row(2)

    def test_invalid_rows(self):
        with EcoPleEmbedding(self.root, 5, 2) as table:
            for row in (-1, 5):
                with self.assertRaises(IndexError):
                    table.lookup_row(row)
            with self.assertRaises(TypeError):
                table.lookup_rows(torch.tensor([1.5]))

    def test_invalid_payload(self):
        with self.assertRaisesRegex(ValueError, "payload"):
            EcoPleEmbedding(self.root, 6, 2)
        self.scales[4, 0] = float("nan")
        self.write()
        with EcoPleEmbedding(self.root, 5, 2) as table:
            with self.assertRaisesRegex(ValueError, "scale"):
                table.lookup_row(4)


if __name__ == "__main__":
    unittest.main()
