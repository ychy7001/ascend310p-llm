# SPDX-License-Identifier: Apache-2.0
"""Check the complete installed tree, including the sole supported symlink."""
import argparse
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PINS = {
    "9.1": ("OPP.sha256", "735355cfb2caed590db55a7e7eb86c2a3653834f1939436762af9c7663e03d1e"),
    "9.3": ("OPP-9.3.sha256", "5dccba1e43bb5f0f6692c0b7407834336f6ec3cc02f0374f76e1b0e4707c53b9"),
}
LINK = "op_impl/ai_core/tbe/op_tiling/liboptiling.so"
TARGET = "lib/linux/x86_64/libcust_opmaster_rt2.0.so"


def verify(root, version):
    name, digest = PINS[version]
    manifest = (ROOT / name).read_bytes()
    if sha256(manifest).hexdigest() != digest:
        raise ValueError("OPP manifest drift")
    expected = {line[66:]: line[:64] for line in manifest.decode().splitlines()}
    links = {}
    files = set()
    for path in root.rglob("*"):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            links[rel] = str(path.readlink())
        elif path.is_dir():
            continue
        elif not path.is_file():
            raise ValueError(rel)
        files.add(rel)
    if links != ({LINK: TARGET} if version == "9.3" else {}) or files != expected.keys():
        raise ValueError("unexpected OPP files or links")
    for rel, pin in expected.items():
        if sha256((root / rel).read_bytes()).hexdigest() != pin:
            raise ValueError(f"OPP digest mismatch: {rel}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("version", choices=PINS)
    args = parser.parse_args()
    verify(args.root, args.version)
