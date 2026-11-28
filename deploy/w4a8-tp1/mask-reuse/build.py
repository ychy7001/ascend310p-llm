#!/usr/bin/env python3
"""Build the W4A8 TP1 eager-mask overlay locally and offline."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

BASE_ID = 'b381d8e5ed45c11633a7bd07a50a0f5fcf8cf71bc797f1b543d589ab07dd759d'
SOURCE_SHA = '04540ffa5eca866d7f3960dc987bc721757f90e76f62daa427aed70af97c145a'
TAG = 'localhost/qwen36-w4a8-mask-reuse:20261128'


def run(*args):
    return subprocess.check_output(['podman', *args])


def sha(data):
    return hashlib.sha256(data).hexdigest()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--base', default='localhost/qwen36:c9fd1da-amd64')
parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[3] / 'runtime/wy_compat/eager_mask_reuse.py')
parser.add_argument('--tag', default=TAG)
parser.add_argument('--manifest', type=Path, required=True)
args = parser.parse_args()

base = json.loads(run('image', 'inspect', args.base))[0]
assert base['Id'].split(':', 1)[-1] == BASE_ID, base['Id']
source = args.source.read_bytes()
assert sha(source) == SOURCE_SHA, sha(source)
hook = run('run', '--rm', '--network=none', '--entrypoint', 'cat', args.base, '/c8bootstrap/sitecustomize.py')
needle = "if os.environ.get('QWEN36_SYNC_METADATA', '0') == '1':\n    import sync_metadata_310\n    sync_metadata_310.install()\n"
assert hook.decode().count(needle) == 1
extra = (
    "\nif os.environ.get('QWEN36_EAGER_MASK_REUSE') == '1':\n"
    "    sys.path.insert(0, '/opt/qwen36/w4-mask-reuse')\n"
    "    import eager_mask_reuse\n"
    "    eager_mask_reuse.install()\n"
)
patched = hook.decode().replace(needle, needle + extra).encode()

with tempfile.TemporaryDirectory(prefix='qwen36-w4a8-mask-') as tmp:
    root = Path(tmp)
    shutil.copyfile(Path(__file__).with_name('Containerfile'), root / 'Containerfile')
    (root / 'eager_mask_reuse.py').write_bytes(source)
    (root / 'sitecustomize.py').write_bytes(patched)
    subprocess.run([
        'podman', 'build', '--pull=never', '--network=none', '--format=docker',
        '--build-arg', f'BASE_IMAGE={args.base}', '-t', args.tag, str(root),
    ], check=True)

image = json.loads(run('image', 'inspect', args.tag))[0]
for key in ('Entrypoint', 'Cmd', 'WorkingDir', 'User'):
    assert image['Config'].get(key) == base['Config'].get(key), key
base_env = base['Config']['Env']
env = image['Config']['Env']
assert [x for x in env if not x.startswith('QWEN36_EAGER_MASK_REUSE=')] == base_env
assert [x for x in env if x.startswith('QWEN36_EAGER_MASK_REUSE=')] == ['QWEN36_EAGER_MASK_REUSE=1']
assert image['RootFS']['Layers'][:len(base['RootFS']['Layers'])] == base['RootFS']['Layers']
assert run('run', '--rm', '--network=none', '--entrypoint', 'cat', args.tag, '/opt/qwen36/start.sh') == run(
    'run', '--rm', '--network=none', '--entrypoint', 'cat', args.base, '/opt/qwen36/start.sh')
assert run('run', '--rm', '--network=none', '--entrypoint', 'cat', args.tag, '/opt/qwen36/w4-mask-reuse/eager_mask_reuse.py') == source
assert run('run', '--rm', '--network=none', '--entrypoint', 'cat', args.tag, '/c8bootstrap/sitecustomize.py') == patched

manifest = {
    'base_image': args.base,
    'base_image_id': BASE_ID,
    'image_id': image['Id'],
    'tag': args.tag,
    'source_sha256': SOURCE_SHA,
    'sitecustomize_sha256': sha(patched),
    'rollback_env': {'QWEN36_EAGER_MASK_REUSE': '0'},
    'registry_push': False,
}
args.manifest.parent.mkdir(parents=True, exist_ok=True)
args.manifest.write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps(manifest, indent=2))
