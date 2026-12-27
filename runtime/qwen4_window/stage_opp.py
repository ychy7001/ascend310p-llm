# SPDX-License-Identifier: Apache-2.0
"""Export the 26 local OPP inputs only. Do not edit the shared overlay."""
import argparse
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "native-overlay/csrc"
ANCHOR = b"    DataCopy(a1_.Get<int8_t>(), packed, 2 * A_BYTES);\n"
SYNC = b"""    if constexpr (CHANNEL_ACCUM) {
      // The next group's vector clear must not overtake the UB -> A1 read.
      SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
      WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
"""


def stage(out, source=SOURCE):
    inputs = {}
    for line in (HERE / "OPP-SOURCES.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or rel.parts[0] != "gmm" or rel in inputs:
            raise ValueError(name)
        data = (source / rel).read_bytes()
        if rel.name == "native_int4_schedule.h":
            if data.count(ANCHOR) != 1:
                raise ValueError(name)
            data = data.replace(ANCHOR, ANCHOR + SYNC)
        if sha256(data).hexdigest() != digest:
            raise ValueError(name)
        inputs[rel] = data
    if len(inputs) != 26:
        raise ValueError("incomplete source manifest")
    out.mkdir(exist_ok=False)
    for rel, data in inputs.items():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    stage(parser.parse_args().out)
