# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bundle_qwen4_w8 as bundle
import export_qwen4_w8 as export


class W8Bundle(unittest.TestCase):
    def test_staged_copy_preserves_mtp_and_ple_without_source_links(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "out"
            source = root / "model-00001-of-00033.safetensors"
            source.write_bytes(b"skipPLE!MTP!")
            (root / "manifest.json").write_text("{}")
            bank = root / "non-layer.safetensors"
            bank.write_bytes(b"vocab")
            for asset in bundle.ASSETS:
                (root / asset).write_text(asset)
            pins = {k: export.sha256(root / k) for k in (*bundle.ASSETS, source.name)}
            extra = {}
            for key, offset in (("ple", 4), ("mtp", 8)):
                extra[key + ".safetensors"] = [
                    export.Tensor(key, source.name, offset, 4, "BF16", (2,), "preserved", key, None)
                ]
            index = dict(vocab=bank.name, ple="ple.safetensors", mtp="mtp.safetensors")
            record = dict(path=bank.name, bytes=5, sha256=export.sha256(bank))
            plan = (dict(files=[record]), pins, extra, index)
            with (patch.object(bundle, "inventory", return_value=plan),
                  patch.object(export, "MANIFEST_SHA", export.sha256(root / "manifest.json")),
                  patch.object(export, "FREE_BYTES", 0)):
                bank.write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "copy mismatch"):
                    bundle.assemble(root, root, output)
                self.assertFalse(output.exists())
                bank.write_bytes(b"vocab")
                bundle.assemble(root, root, output)
                with self.assertRaises(FileExistsError):
                    bundle.assemble(root, root, output)
            self.assertEqual(json.loads((output / bundle.INDEX).read_text())["weight_map"], index)
            self.assertFalse(bank.samefile(output / bank.name))
            for key in ("ple", "mtp"):
                raw = (output / index[key]).read_bytes()
                payload = 8 + int.from_bytes(raw[:8], "little")
                self.assertEqual(json.loads(raw[8:payload])[key]["data_offsets"], [0, 4])
                self.assertEqual(raw[payload:], key.upper().encode() + b"!")
            for line in (output / "SHA256SUMS").read_text().splitlines():
                expected, name = line.split()
                self.assertEqual(export.sha256(output / name), expected)
