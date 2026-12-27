# SPDX-License-Identifier: Apache-2.0
"""Register a local build only when it matches the reviewed executable image."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

BASE = "c1b5e010d3cb04d31e2de254766b1345cbaa476096d123b26620cee13dd53add"
PAYLOAD = "ed9bbafba10ac9773675fa2c3ffec4ef839f0c0d63947a0cab9367d51c4e9af1"
RUNTIME = "046d039a562212dec0842e5a38babadda696bdfc068a616fa18cc676d4ee2192"


def fingerprint(info):
    # Include every config field (not just the entrypoint) and all ordered layer diff IDs.
    runtime = {key: info[key] for key in ("Config", "RootFS", "Os", "Architecture", "User")}
    return sha256(json.dumps(runtime, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify(build, resolved):
    if not re.fullmatch("[a-f0-9]{64}", resolved):
        raise ValueError("expected full local image ID")
    if sha256((build / "files.sha256").read_bytes()).hexdigest() != PAYLOAD:
        raise ValueError("unexpected payload manifest; compare files.sha256 with the reviewed build")
    image, base = json.loads(subprocess.check_output(
        ["podman", "image", "inspect", "--", resolved, BASE], text=True))
    if base["Id"] != BASE or image["Id"] != resolved:
        raise ValueError("local image or base ID mismatch")
    if image["RootFS"]["Layers"][:-2] != base["RootFS"]["Layers"]:
        raise ValueError("base layer mismatch")
    if fingerprint(image) != RUNTIME:
        raise ValueError("unexpected runtime config or layers; see BUILD.md")
    record = (build / "image").read_text().split()
    if record != [resolved, image["Digest"]] or not re.fullmatch("sha256:[a-f0-9]{64}", record[1]):
        raise ValueError("build record does not match local image")
    return dict(image=resolved, manifest=record[1], base=BASE, runtime=RUNTIME, payload=PAYLOAD)


def check_registration(build, resolved):
    expected = verify(build, resolved)
    if json.loads((build / "registration.json").read_text()) != expected:
        raise ValueError("local registration mismatch")


def register(build):
    resolved = (build / "id").read_text().strip().removeprefix("sha256:")
    record = verify(build, resolved)
    subprocess.run(["podman", "run", "--rm", "--network", "none", "--pull=never", resolved, "check"],
                   check=True)
    with (build / "registration.json").open("x") as stream:
        json.dump(record, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print("Registered local image:", resolved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="fresh output of build-image.sh --build")
    try:
        register(parser.parse_args().build)
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"registration failed: {exc}")
