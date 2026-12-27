# SPDX-License-Identifier: Apache-2.0
import contextlib
import io
import unittest
from tools.run_qwen4_310p import arguments, KIT
from runtime.vllm_ascend._310p.models.qwen4.engine_schedule import graph_layout
from runtime.vllm_ascend._310p.models.qwen4.engine_config import worker_args

BASE = '--source a --banks b'.split()
W4 = BASE + '--eco c --extension d'.split()


class LongK0(unittest.TestCase):
    def test_profile(self):
        a = arguments(W4 + ['--w4-8k', 'test'])
        self.assertEqual((a.capacity, a.max_seqs, a.mtp, a.max_tokens), (8448, 1, 0, 64))
        self.assertEqual(graph_layout(8448, 1, 0), (8448, True))
        self.assertEqual(arguments(BASE + ['test']).capacity, 1024)

    def test_exclusive(self):
        flags = ['--capacity 4096', '--max-tokens 65', '--max-tokens 0', '--max-seqs 2',
                 '--mtp 1', '--kv-int8', '--decode-kit x', '--packed-prefill', 'extra']
        flags.extend('--' + k.replace('_', '-') + ' x' for k in KIT)
        for argv in [BASE + ['--w4-8k'], W4 + ['--capacity', '8448']] + [
                W4 + ['--w4-8k'] + f.split() for f in flags]:
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                arguments(argv + ['test'])

    def test_worker(self):
        for opts in ({'max_seqs': 2}, {'mtp': 1}, {'kv_int8': True}, {'route_dir': 'a'},
                     {'capacity': 8192}, {'eco': None, 'extension': None}):
            kwargs = dict(capacity=8448, max_seqs=1, eco='a', extension='b')
            kwargs.update(opts)
            with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, 'long profile'):
                with worker_args('a', 'b', **kwargs):
                    self.fail('bad profile accepted')
