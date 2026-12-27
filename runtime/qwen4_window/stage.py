# SPDX-License-Identifier: Apache-2.0
"""Materialize only an audited 9.3 single-slot K0 profile. Never edit the short runtime."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent / 'vllm_ascend/_310p/models/qwen4'
PINS = json.loads((HERE/'runtime.json').read_text())
WIDE = {'decode_native.py', 'decode_pages.py', 'engine_config.py', 'engine_prefill.py',
        'engine_schedule.py', 'split_w4.py'}


def sources(profile):
    files = {}
    for rel, digest in PINS[profile].items():
        name = Path(rel).name
        src = HERE/'overlay'/name
        if name == 'split_w4.py':
            src = HERE/name
        elif not src.is_file():
            src = SHORT/name
        data = src.read_bytes()
        if profile == 'w4-extended' and name in WIDE:
            data = data.replace(b'81920', b'98304').replace(b'83968', b'98816')
            if name == 'decode_pages.py':
                data = data.replace(b'if bounds is not None and len(compressed) <= 2**24',
                                    b'if len(compressed) <= 2**24')
        if sha256(data).hexdigest() != digest:
            raise ValueError(f'{profile}: changed input {rel}')
        files[rel] = data
    return files


def stage(profile, out):
    files = sources(profile)
    out.mkdir(exist_ok=False)
    (out/'qwen4').mkdir()
    for rel, data in files.items():
        (out/rel).write_bytes(data)
    for name in ['window.py','window_worker.py','LIBRARIES.sha256','OPP.sha256']:
        (out/name).write_bytes((HERE/name).read_bytes())
    (out/'profile').write_text(profile+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=sorted(PINS))
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    stage(args.profile, args.out)
