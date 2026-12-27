#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Assemble the offline 310P W8 text worker's source and banks in one directory."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import export_qwen4_w8 as export


INDEX = "model.safetensors.index.json"
ASSETS = ("config.json", "encoding_qwen4.py", "tokenization_qwen4.py", "tiktoken.model",
          "tokenizer_config.json", "LICENSE")


def inventory(source, banks):
    if export.sha256(banks / "manifest.json") != export.MANIFEST_SHA:
        raise ValueError("expected the frozen W8 export manifest")
    manifest = json.loads((banks / "manifest.json").read_text())
    lines = Path(__file__).with_name("qwen4_bf16.sha256").read_text().splitlines()
    pins = {name: digest for digest, name in (line.split() for line in lines)}
    pins["LICENSE"] = "50cbab8a892c5f2993b8c7351a99182507472def3b1374558308605d99b86b32"
    for name in (*ASSETS, INDEX):
        if export.sha256(source / name) != pins[name]:
            raise ValueError(f"source mismatch: {name}")
    source_index = json.loads((source / INDEX).read_text())["weight_map"]
    tensors = export.scan(source)
    export.assert_inventory(tensors, export.summarize(tensors))
    if {k: t.shard for k, t in tensors.items()} != source_index:
        raise ValueError("BF16 inventory does not match the pinned index")

    extra = defaultdict(list)
    for t in tensors.values():
        if t.category == "ple_table":
            name = "ple-" + t.shard.removeprefix("model-")
        elif t.category == "mtp":
            name = "mtp.safetensors"
        else:
            continue
        extra[name].append(replace(t, classification="preserved"))
    weight_map = {key: item["path"] for key, item in manifest["tensors"].items()}
    for name, group in extra.items():
        weight_map.update({t.name: name for t in group})
    expected = {t.name for t in tensors.values() if not t.name.startswith("model.visual.")}
    expected.update(t.name + export.SCALE_SUFFIX for t in tensors.values() if t.classification == "quantized")
    if set(weight_map) != expected:
        raise ValueError("incomplete W8 text inventory")
    return manifest, pins, extra, weight_map


def assemble(source, banks, output):
    manifest, pins, extra, weight_map = inventory(source, banks)
    records = manifest["files"]
    payload = sum(r["bytes"] for r in records) + sum(t.bytes for group in extra.values() for t in group)
    print(json.dumps(dict(tensors=len(weight_map), banks=len(records), supplemental=len(extra),
                          weight_bytes_before_extra_headers=payload)), flush=True)
    if output is None:
        return
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    export.check_disk(output.parent, payload)
    # Verify each contributing BF16 shard before copying any of its ranges.
    for name in sorted({t.shard for group in extra.values() for t in group}):
        if export.sha256(source / name) != pins[name]:
            raise ValueError(f"BF16 mismatch: {name}")
    with TemporaryDirectory(dir=output.parent, prefix=".w8-") as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        checksums = {}

        def copy(root, name, expected):
            shutil.copyfile(root / name, stage / name)
            if export.sha256(stage / name) != expected:
                raise ValueError(f"copy mismatch: {name}")
            checksums[name] = expected

        for name in ASSETS:
            copy(source, name, pins[name])
        copy(banks, "manifest.json", export.MANIFEST_SHA)
        for record in records:
            copy(banks, record["path"], record["sha256"])
        for name, group in sorted(extra.items()):
            record, _ = export.write_safetensors(source, stage / name, group)
            checksums[name] = record["sha256"]
        index = dict(weight_map=weight_map)
        (stage / INDEX).write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
        checksums[INDEX] = export.sha256(stage / INDEX)
        (stage / "SHA256SUMS").write_text("".join(f"{h}  {k}\n" for k, h in sorted(checksums.items())))
        stage.rename(output)
    print(json.dumps(dict(bundle=output.name, sha256sums=export.sha256(output / "SHA256SUMS"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="original BF16 checkpoint")
    parser.add_argument("--banks", type=Path, required=True, help="41-shard W8 export")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="check headers and inventory without copying data")
    mode.add_argument("--output", type=Path, help="new directory for both --source and --banks")
    args = parser.parse_args()
    assemble(args.source, args.banks, args.output)
