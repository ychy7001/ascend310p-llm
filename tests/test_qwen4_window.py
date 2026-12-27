# SPDX-License-Identifier: Apache-2.0
"""Host-only tests of the two immutable runtime selections."""
from pathlib import Path
import runpy
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from runtime.qwen4_window import stage, stage_opp


class Window(unittest.TestCase):
    def test_staged_opp(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "opp"
            stage_opp.stage(root)
            header, = root.rglob("native_int4_schedule.h")
            self.assertEqual(header.read_bytes().count(stage_opp.SYNC), 1)
            with self.assertRaises(FileExistsError):
                stage_opp.stage(root)
            # Reject double patching before creating a partial tree.
            with self.assertRaisesRegex(ValueError, "native_int4_schedule"):
                stage_opp.stage(root.parent / "again", source=root)
            self.assertFalse((root.parent / "again").exists())

    def test_selection(self):
        for tag, n, limit in [('w4-long', 81920, 2048), ('w4-extended', 98304, 512)]:
            with TemporaryDirectory() as tmp:
                root = Path(tmp)/tag
                stage.stage(tag, root)
                self.assertEqual(len(stage.sources(tag)), 24)
                self.assertEqual(len(list((root/'qwen4').glob('*.py'))), 23)
                run = runpy.run_path(str(root/'window.py'))
                self.assertEqual((run['INPUT'],run['OUTPUT']), (n,limit))
                run['validate'](n,limit)
                for args in [(0,1),(n+1,1),(n,limit+1),(n,0)]:
                    with self.assertRaises(ValueError):
                        run['validate'](*args)
                with self.assertRaises(FileExistsError):
                    stage.stage(tag,root)

    def test_tamper(self):
        for tag in stage.PINS:
            with patch.dict(stage.PINS[tag], {'split_w4.py':'0'*64}):
                with self.assertRaisesRegex(ValueError,'split_w4'):
                    stage.sources(tag)
        with self.assertRaises(KeyError):
            stage.sources('dynamic')

    def test_fixtures(self):
        for name, count in [('LIBRARIES',14),('OPP',55),('INT4',6)]:
            lines = (stage.HERE/f'{name}.sha256').read_text().splitlines()
            self.assertEqual(len(lines),count)
            self.assertEqual(len({line[66:] for line in lines}),count)
            for line in lines:
                self.assertRegex(line, r'^[0-9a-f]{64}  [^/]+')
                self.assertNotIn('..',Path(line[66:]).parts)

    def test_split(self):
        with TemporaryDirectory() as tmp:
            for tag,n in [('w4-long',81920),('w4-extended',98304)]:
                root=Path(tmp)/tag
                stage.stage(tag,root)
                tiles=runpy.run_path(str(root/'split_w4.py'))['tiles']
                for length in [4096,8192,8193,32768,65536,n]:
                    parts=list(tiles(length))
                    self.assertEqual(parts[0].start,0)
                    self.assertEqual(parts[-1].stop,length)
                    for a,b in zip(parts,parts[1:]):
                        self.assertEqual(a.stop,b.start)
                    for part in parts:
                        self.assertTrue(4096<=part.stop-part.start<=8192)
                with self.assertRaises(ValueError):
                    list(tiles(n+1))
