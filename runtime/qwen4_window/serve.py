# SPDX-License-Identifier: Apache-2.0
"""Run one offline W4 request against a locally built and pinned Podman image."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

if __package__:
    from . import local_image, verify_opp
else:
    import local_image
    import verify_opp

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[1] / "tools"
IMAGE = "4b2db0848d27546b5d57686cc1c3f932c24a885c6701a95f9fad18752979af4c"
IMPORTED_IMAGE = "f73776a29c2c6bd1cc6702e21ad53893f7db69bae7dc1357745cd5356ea1bbd5"
BANKS = "593f7c8e586922adf1cb6454cf4d4a1aad3951db5887360ca2dcd15094418d5a"
LIMITS = {"w4-long": 2048, "w4-extended": 512}


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def topology(info, device):
    matches = []
    for line in info.splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[2] == str(device):
            if not all(x.isdecimal() for x in fields[:2]) or "310P3" not in fields[3:]:
                raise ValueError("expected an Ascend 310P3 device")
            matches.append((int(fields[0]), int(fields[1])))
    if len(matches) != 1:
        raise ValueError("device must have exactly one entry in npu-smi info -m")
    return matches[0]


def idle(card):
    info = output("npu-smi", "info")
    if not re.search(rf"^\|\s*No running processes found in NPU {card}\s*\|\s*$", info, re.M):
        raise RuntimeError(f"NPU {card} is busy or its status is unknown")


@contextmanager
def exclusive(device, node):
    card, _ = topology(output("npu-smi", "info", "-m"), device)
    meta = node.stat()
    if not stat.S_ISCHR(meta.st_mode) or os.minor(meta.st_rdev) != device:
        raise ValueError(f"invalid device node: {node}")
    # An inode shared across users and Podman stores, without opening the NPU.
    lock = Path("/sys/dev/char") / f"{os.major(meta.st_rdev)}:{device}"
    fd = os.open(lock, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle(card)
        try:
            yield card
        finally:
            idle(card)
    finally:
        os.close(fd)


def asset(name, default=None):
    value = os.environ.get(name, default)
    if not value:
        raise ValueError(f"set {name}")
    path = Path(value).resolve(strict=True)
    if any(c in str(path) for c in ":\n\r") or path == Path("/"):
        raise ValueError(f"invalid mount source: {name}")
    if not (path.is_file() if name == "INSTALL_INFO" else path.is_dir()):
        raise ValueError(f"unexpected mount type: {name}")
    return path


def check_file(item):
    path, expected = item
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch: {path}")


def verify_weights(bf, eco, banks):
    manifest = banks / "manifest.json"
    raw = manifest.read_bytes()
    if sha256(raw).hexdigest() != BANKS:
        raise ValueError("expected the complete public N16/G128 cache manifest")
    checks = {banks / name: pin for name, pin in json.loads(raw)["files"].items()}
    for directory, filename in [(bf, "qwen4_bf16.sha256"), (eco, "qwen4_eco_2b3c6317.sha256")]:
        for line in (TOOLS / filename).read_text().splitlines():
            pin, name = line.split("  ", 1)
            if name.endswith((".safetensors", ".json", ".py", ".model")) and "/" not in name:
                checks[directory / name] = pin
    for directory in (bf, eco, banks):
        if set(directory.glob("*.safetensors")) != {
            p for p in checks if p.parent == directory and p.suffix == ".safetensors"
        }:
            raise ValueError(f"unexpected shard set: {directory}")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(check_file, checks.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=LIMITS)
    parser.add_argument("budget", type=int)
    parser.add_argument("--device", type=int, default=os.getenv("DEVICE_ID", "0"))
    parser.add_argument("--opp-version", choices=verify_opp.PINS, default=os.getenv("OPP_VERSION"))
    parser.add_argument("--check", action="store_true", help="validate inputs and idle device, without inference")
    args = parser.parse_args()
    if args.device < 0 or not 1 <= args.budget <= LIMITS[args.profile]:
        parser.error("invalid device or token budget")
    if args.opp_version not in verify_opp.PINS:
        parser.error("select --opp-version 9.3 or 9.1")
    image = os.getenv("WINDOW_IMAGE", IMAGE)
    resolved = output("podman", "image", "inspect", "--format", "{{.Id}}", "--", image)
    build = os.getenv("WINDOW_BUILD")
    if build:
        local_image.check_registration(Path(build), resolved)
    elif resolved not in (IMAGE, IMPORTED_IMAGE):
        raise ValueError("unknown image; register an equivalent local build with local_image.py and set WINDOW_BUILD")
    bf, eco, banks, opp = (asset(k) for k in ("BF", "ECO", "BANKS", "OPP"))
    mounts = [(bf, "/source"), (eco, "/eco"), (banks, "/banks"), (opp, "/opt/int4/custom_transformer")]
    for name, target in (("DRIVER", "/usr/local/Ascend/driver"), ("DCMI", "/usr/local/dcmi"),
                         ("INSTALL_INFO", "/etc/ascend_install.info")):
        mounts.append((asset(name, target), target))
    node = Path(f"/dev/davinci{args.device}")
    command = ["podman", "run", "-i", "--rm", "--pull=never", "--network", "none",
               "--timeout", "1400", "--group-add", "keep-groups", "--shm-size", "4g",
               "-e", f"ASCEND_RT_VISIBLE_DEVICES={args.device}", "-e", f"OPP_VERSION={args.opp_version}"]
    for path in (node, Path("/dev/davinci_manager"), Path("/dev/devmm_svm"), Path("/dev/hisi_hdc")):
        if not path.is_char_device():
            raise ValueError(f"expected character device: {path}")
        command.extend(["--device", str(path)])
    for src, dst in mounts:
        command.extend(["-v", f"{src}:{dst}:ro"])
    with exclusive(args.device, node) as card:
        verify_opp.verify(opp, args.opp_version)
        verify_weights(bf, eco, banks)
        idle(card)
        if args.check:
            subprocess.run(["podman", "run", "--rm", "--network", "none", "--pull=never", resolved, "check"],
                           check=True)
        else:
            subprocess.run([*command, resolved, args.profile, "--max-tokens", str(args.budget)], check=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"window launch failed: {exc}")
