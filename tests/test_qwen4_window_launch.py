# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from runtime.qwen4_window import local_image, serve, verify_opp


class Launch(unittest.TestCase):
    def test_card_mapping(self):
        row = "5 0 3 Ascend 310P3\n"
        self.assertEqual(serve.topology(row, 3), (5, 0))
        for text in ("", row * 2, row.replace("310P3", "910B")):
            with self.assertRaises(ValueError):
                serve.topology(text, 3)
        with patch.object(serve, "output", return_value="| No running processes found in NPU 50 |"):
            with self.assertRaises(RuntimeError):
                serve.idle(5)

    def test_lock_conflict(self):
        node = SimpleNamespace(stat=lambda: SimpleNamespace(st_mode=stat.S_IFCHR, st_rdev=os.makedev(1, 3)))
        with TemporaryDirectory() as tmp, patch.object(serve, "Path", return_value=Path(tmp)), \
             patch.object(serve, "output", return_value="5 0 3 Ascend 310P3"), patch.object(serve, "idle") as idle:
            (Path(tmp) / "1:3").mkdir()
            with serve.exclusive(3, node):
                with self.assertRaises(BlockingIOError), serve.exclusive(3, node):
                    self.fail("lock conflict")
            self.assertEqual(idle.call_count, 2)
            with serve.exclusive(3, node):
                pass

    def test_arguments(self):
        for args in ([], ["--device", "-1", "--opp-version", "9.3"], ["--opp-version", "9.2"]):
            with patch.dict(serve.os.environ, {}, clear=True), patch("sys.stderr"), \
                 patch("sys.argv", ["serve", "w4-long", "1", *args]), self.assertRaises(SystemExit):
                serve.main()

    def test_resolve_and_recheck(self):
        with patch.dict(serve.os.environ, {"WINDOW_IMAGE": "mutable", "WINDOW_BUILD": ""}), \
             patch("sys.argv", ["serve", "w4-extended", "512", "--opp-version", "9.3"]), \
             patch.object(serve, "asset", return_value=Path("/data")), \
             patch.object(Path, "is_char_device", return_value=True), \
             patch.object(serve, "exclusive", return_value=nullcontext(5)), \
             patch.object(verify_opp, "verify"), patch.object(serve, "verify_weights"), \
             patch.object(serve, "output", return_value=serve.IMAGE) as output, \
             patch.object(serve, "idle", side_effect=RuntimeError) as idle, \
             patch.object(serve.subprocess, "run") as run:
            with self.assertRaises(RuntimeError):
                serve.main()
            run.assert_not_called()
            idle.side_effect = None
            serve.main()
            self.assertEqual(run.call_args.args[0][-4:], [serve.IMAGE, "w4-extended", "--max-tokens", "512"])
            output.return_value = "unknown"
            with self.assertRaises(ValueError):
                serve.main()
            run.assert_called_once()
            output.return_value = "a" * 64
            with patch.dict(serve.os.environ, {"WINDOW_BUILD": "local"}), \
                 patch.object(local_image, "check_registration", side_effect=ValueError) as verify:
                with self.assertRaises(ValueError):
                    serve.main()
                run.assert_called_once()
                verify.side_effect = None
                serve.main()
                verify.assert_called_with(Path("local"), "a" * 64)
                self.assertEqual(run.call_args.args[0][-4], "a" * 64)

    def test_local_registration(self):
        image = dict(Id="a" * 64, Digest="sha256:" + "b" * 64, Config={"Cmd": ["check"]},
                     RootFS={"Layers": ["base", "payload", "links"]}, Os="linux", Architecture="amd64", User="")
        base = dict(Id=local_image.BASE, RootFS={"Layers": ["base"]})
        with TemporaryDirectory() as tmp, patch.object(local_image, "RUNTIME", local_image.fingerprint(image)), \
             patch.object(local_image, "PAYLOAD", sha256(b"pins").hexdigest()), \
             patch.object(local_image.subprocess, "check_output", side_effect=lambda *a, **kw: json.dumps([image, base])), \
             patch.object(local_image.subprocess, "run") as run:
            build = Path(tmp)
            (build / "files.sha256").write_bytes(b"pins")
            (build / "id").write_text("sha256:" + image["Id"])
            (build / "image").write_text(image["Id"] + " " + image["Digest"])
            local_image.register(build)
            run.assert_called_once()
            local_image.check_registration(build, image["Id"])
            for obj, key in [(image["Config"], "Cmd"), (image["RootFS"], "Layers"), (base, "Id"),
                             (base["RootFS"], "Layers"), (image, "Digest")]:
                with patch.dict(obj, {key: ["changed"]}), self.assertRaises(ValueError):
                    local_image.check_registration(build, image["Id"])
            (build / "registration.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "registration"):
                local_image.check_registration(build, image["Id"])
            (build / "files.sha256").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "payload"):
                local_image.register(build)
            run.assert_called_once()

    def test_install_link_and_digest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "opp"
            link = root / verify_opp.LINK
            target = link.parent / verify_opp.TARGET
            target.parent.mkdir(parents=True)
            target.write_bytes(b"test")
            link.symlink_to(verify_opp.TARGET)
            pin = sha256(b"test").hexdigest()
            manifest = Path(tmp) / "pins"
            manifest.write_text("".join(f"{pin}  {p.relative_to(root)}\n" for p in (target, link)))
            with patch.object(verify_opp, "ROOT", Path(tmp)), patch.dict(
                verify_opp.PINS, {"9.3": ("pins", sha256(manifest.read_bytes()).hexdigest())}
            ):
                verify_opp.verify(root, "9.3")
                link.unlink()
                link.symlink_to(target)
                with self.assertRaises(ValueError):
                    verify_opp.verify(root, "9.3")
                link.unlink()
                link.symlink_to(verify_opp.TARGET)
                target.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    verify_opp.verify(root, "9.3")
                with self.assertRaises(ValueError):
                    serve.check_file((target, pin))
