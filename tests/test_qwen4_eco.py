# SPDX-License-Identifier: Apache-2.0
"""CPU-only fixtures for the Eco-Tech INT4 transport format."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import convert_qwen4_eco as eco
import cache_qwen4_eco as cache


def fixture(proj):
    n, k, parts = eco.SHAPES[proj]
    generator = torch.Generator().manual_seed(31)
    codes = torch.randint(-8, 8, (n, k), dtype=torch.int8, generator=generator)
    raw = ((codes[::2].int() % 16) + 16 * (codes[1::2].int() % 16)).char()
    scale = torch.arange(1, n + 1).float().view(-1, 1) / 2048
    bias = 8 * codes.view(n, parts, -1).sum(-1) * scale
    return codes, [raw, scale, torch.zeros_like(scale), bias]


class EcoTests(unittest.TestCase):
    def test_without_quantizer(self):
        tools = Path(__file__).resolve().parents[1] / "tools"
        subprocess.run([sys.executable, "-B", "-c", """
import sys
for name in ("convert_qwen4_ssz", "convert_modelslim_w4a8", "modelslim_ssz_adapter", "msmodelslim"):
    sys.modules[name] = None
import cache_qwen4_eco
import convert_qwen4_eco
"""], cwd=tools, check=True)

    def test_signed_pairs(self):
        codes = torch.arange(-8, 8, dtype=torch.int8)
        pairs = torch.cartesian_prod(codes, codes)
        actual = eco.pack_signed(pairs)
        expected = bytes((lo % 16) + (hi % 16) * 16 for lo, hi in pairs.tolist())
        self.assertTrue(actual.is_contiguous())
        self.assertEqual(bytes(actual.view(torch.uint8).flatten().tolist()), expected)
        for bad in (pairs.float(), pairs[:0], pairs[:, :1], pairs.flatten(), pairs - 1, pairs + 1):
            with self.assertRaises(ValueError):
                eco.pack_signed(bad)

    def test_layer_readback(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            fields, files, expected = {}, {}, {}
            for proj in eco.SHAPES:
                key = eco.prefix(20) + "0." + proj
                codes, values = fixture(proj)
                files[key] = "input.safetensors"
                fields.update({key + "." + k: v for k, v in zip(eco.FIELDS, values)})
                expected[key] = codes
            save_file(fields, root / "input.safetensors")
            record, = eco.convert_layer((root, root, 20, 1, files))
            data = load_file(root / record["file"])
            native_path, digest = cache.build_layer((root, root, 20, 1, files))
            self.assertEqual(digest, eco.digest(root / native_path))
            native = load_file(root / native_path)
            self.assertEqual(len(data), 9)
            for key, codes in expected.items():
                packed = data[key + ".weight"]
                ondisk = torch.stack([packed & 15, (packed >> 4) & 15], dim=-1).flatten(1)
                self.assertTrue(torch.equal((ondisk ^ 8) - 8, codes))
                self.assertFalse(data[key + ".weight_offset"].count_nonzero())
                actual = data[key + ".weight_scale"]
                self.assertEqual(actual.dtype, torch.float16)
                self.assertTrue(torch.equal(actual.float(), fields[key + ".weight_scale"].expand_as(actual)))
                bank = "down_proj" if key.endswith(".down_proj") else "gate_up_proj"
                n, k = codes.shape
                start = n if key.endswith(".up_proj") else 0
                slot = (0, slice(start, start + n))
                tiles = native[bank + ".weight"][slot].view(n // 16, k // 128, 2, 16, 32)
                self.assertTrue(torch.equal(tiles.permute(0, 3, 1, 2, 4).reshape(n, -1), packed))
                for field, ref in (("weight_sum", codes.view(n, -1, 128).sum(-1)),
                                   ("weight_scale", actual), ("weight_offset", torch.zeros_like(actual))):
                    rows = native[bank + "." + field][slot].view(n // 16, -1, 16)
                    self.assertTrue(torch.equal(rows.transpose(1, 2).reshape(n, -1).float(), ref.float()))

    def test_rejects_lossy_metadata(self):
        for field, value in ((1, 0.0), (1, 0.1), (1, float("nan")), (1, float("inf")), (2, 1)):
            with self.subTest(field=field, value=value):
                _, raw = fixture("gate_proj")
                raw[field][0, 0] = value
                with self.assertRaisesRegex(ValueError, "offset or scale"):
                    eco.repack("gate_proj", *raw)

    def test_down_partition_corruption_even_if_total_matches(self):
        _, raw = fixture("down_proj")
        raw[-1][0, :2] += torch.tensor([1., -1.])
        with self.assertRaisesRegex(ValueError, "scale_bias"):
            eco.repack("down_proj", *raw)
        raw[-1] = raw[-1].sum(1, keepdim=True)
        with self.assertRaisesRegex(ValueError, "geometry"):
            eco.repack("down_proj", *raw)

    def test_wrong_checkpoint_rejected_before_reading_shards(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            (path / eco.INDEX).write_text("{}")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                eco.inventory(path)


if __name__ == "__main__":
    unittest.main()
