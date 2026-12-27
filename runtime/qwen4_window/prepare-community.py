# SPDX-License-Identifier: Apache-2.0
"""Stage offline INT4 inputs from the two documented upstream revisions."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import tarfile

import stage_opp

COMMUNITY = "0637d3baa6bc2000ba6433b301f233c6516847b4"
CATLASS = "41bf90da655bba3c66d0acd7e00abe33960ecfd6"


def unpack(archive, prefix, out):
    for entry in archive:
        if entry.isdir():
            continue
        if not entry.isfile() or not entry.name.startswith(prefix):
            raise ValueError(entry.name)
        rel = Path(entry.name[len(prefix):])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(entry.name)
        if prefix and rel.parts[0] not in ("LICENSE", "csrc"):
            continue
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(archive.extractfile(entry).read())
        path.chmod(0o755 if entry.mode & 0o111 else 0o644)


def verify_tree(root, pin, prefix=""):
    records = []
    for path in sorted((p for p in root.rglob("*") if p.is_file()), key=str):
        mode = int(bool(path.stat().st_mode & 0o111))
        records.append(f"{mode} {sha256(path.read_bytes()).hexdigest()}  {prefix}{path.relative_to(root)}\n")
    if sha256("".join(records).encode()).hexdigest() != pin:
        raise ValueError(f"input tree differs: {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("community_tar", type=Path)
    parser.add_argument("catlass_repo", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    tree = args.out / "community"
    with tarfile.open(args.community_tar) as archive:
        unpack(archive, f"vllm-ascend-{COMMUNITY}/", tree)
    verify_tree(tree / "csrc", "ce960611ce462f41dca4aac89b12b3f2a8555ee58186403969aceb5be6a31d68", "csrc/")
    local = args.out / "local"
    stage_opp.stage(local)
    for src in local.rglob("*"):
        if src.is_file():
            dest = tree / "csrc" / src.relative_to(local)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(src.read_bytes())
            dest.chmod(0o644)
    verify_tree(tree, "2e608825afa1c8293f8583e6dc9ce0a07f9e84aad77837c7fdfaa31bab07f253")
    raw = subprocess.check_output(["git", "-C", str(args.catlass_repo), "archive", CATLASS,
                                   "include", "LICENSE", "Third_Party_Open_Source_Software_Notice"])
    catlass = tree / "csrc/third_party/catlass"
    with tarfile.open(fileobj=BytesIO(raw)) as archive:
        unpack(archive, "", catlass)
    verify_tree(catlass, "2a9d9a14c1372babb57ba7b73867bf6ab3ad3589f83345825813905a79103ab8")


if __name__ == "__main__":
    main()
