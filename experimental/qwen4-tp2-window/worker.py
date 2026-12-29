# SPDX-License-Identifier: Apache-2.0
"""Isolate tiled W8 prefill to the experimental worker process."""
from types import SimpleNamespace

from window_worker import WindowWorker
from tiles import project_w8


class DualWorker(WindowWorker):
    def load_backend(self):
        from qwen4 import engine_prefill
        from qwen4 import decode_ops
        from functools import partial

        if self.vllm_config.parallel_config.tensor_parallel_size != 2:
            raise ValueError("expected W8 TP2")
        # Only prefill uses the tiled path. Never change decode_ops itself.
        ops = SimpleNamespace(**vars(decode_ops))
        ops.w8_local = partial(project_w8, decode_ops.w8_local)
        engine_prefill.ops = ops
        return super().load_backend()
