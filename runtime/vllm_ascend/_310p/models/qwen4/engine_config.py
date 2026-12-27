# SPDX-License-Identifier: Apache-2.0
"""Build explicit vLLM arguments for a local, text-only Qwen4 310P worker."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from .engine_weights import CONFIG_SHA, verify
from .engine_schedule import graph_layout


TOKENIZER = {
    "tokenization_qwen4.py": "90acaf772ae289794cd66414b96daf338ec5620443393ff81db9bd74d7da799f",
    "encoding_qwen4.py": "eb8360a87317b04d53d219b6fdad84424c97af352f7787ede0148855c4cb439b",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
}
STOP_IDS = (248046, 248044)


@contextmanager
def worker_args(source, banks, *, eco=None, extension=None, capacity=1024, max_seqs=4,
                metrics=False, mtp=0, kv_int8=False, packed_prefill=False,
                merge_dir=None, hc_dir=None, gdn_dir=None, vector_dir=None, join_projections=False, gate_dir=None,
                pages_dir=None, route_dir=None, router_dir=None, scale_dir=None, pack_shared=False,
                fuse_shared=False):
    """Keep the context open while the engine and tokenizer are in use."""
    if (eco is None) != (extension is None):
        raise ValueError("W4 needs both an Eco checkpoint and the native INT4 extension")
    if capacity > 4096 and (
            capacity != 8448 or eco is None or max_seqs != 1 or mtp or kv_int8 or packed_prefill
            or join_projections or pack_shared or fuse_shared or any(d is not None for d in (
                merge_dir, hc_dir, gdn_dir, vector_dir, gate_dir, pages_dir, route_dir, router_dir, scale_dir))):
        raise ValueError("long profile requires plain Eco W4 K0, FP16 KV, one slot, capacity 8448")
    if capacity < 16:
        raise ValueError("unsupported Qwen4 graph limits")
    _, paged = graph_layout(capacity, max_seqs, mtp, kv_int8=kv_int8)
    if pages_dir is not None and not paged:
        raise ValueError("native page lookup requires paged QSA")
    if route_dir is not None and eco is not None and not mtp:
        raise ValueError("Eco uses grouped W8 routing only in the draft")
    if pack_shared and eco is None:
        raise ValueError("shared FP16 packing requires Eco W4")
    if fuse_shared and (eco is not None or route_dir is None):
        raise ValueError("joint expert groups require W8 TP2 and native routing")
    if packed_prefill and max_seqs == 1:
        raise ValueError("packed prefill needs multiple slots")
    source = Path(source).resolve(strict=True)
    paths = dict(source=str(source), root=str(source), banks=str(Path(banks).resolve(strict=True)),
                 mtp=mtp, kv_int8=kv_int8, packed_prefill=packed_prefill, join_projections=join_projections,
                 pack_shared=pack_shared, fuse_shared=fuse_shared)
    for key, directory in (("merge_dir", merge_dir), ("hc_dir", hc_dir),
                           ("gdn_dir", gdn_dir), ("vector_dir", vector_dir), ("gate_dir", gate_dir),
                           ("pages_dir", pages_dir), ("route_dir", route_dir), ("router_dir", router_dir),
                           ("scale_dir", scale_dir)):
        if directory is not None:
            paths[key] = str(Path(directory).resolve(strict=True))
    tp = 2
    if eco is not None:
        paths.update(root=str(Path(eco).resolve(strict=True)), extension=str(Path(extension).resolve(strict=True)))
        tp = 1
    verify(source / "config.json", CONFIG_SHA)
    text = json.loads((source / "config.json").read_text())["text_config"]
    # vLLM's pinned model registry recognizes the text architecture only.
    text.update(model_type="qwen4_exp_text", architectures=["Qwen4ExpForCausalLM"])
    with TemporaryDirectory(prefix="qwen4_310p_") as directory:
        for name, expected in TOKENIZER.items():
            path = Path(directory, name)
            copyfile(source / name, path)
            verify(path, expected)
        Path(directory, "config.json").write_text(json.dumps(text))
        yield dict(
            model=directory, tokenizer=directory, trust_remote_code=True, generation_config="vllm",
            dtype="float16", enforce_eager=True, max_model_len=capacity, max_num_seqs=max_seqs,
            max_num_batched_tokens=capacity * max_seqs, enable_prefix_caching=False,
            async_scheduling=False, enable_chunked_prefill=False, disable_log_stats=not metrics,
            distributed_executor_backend="uni" if tp == 1 else "mp", tensor_parallel_size=tp,
            speculative_config=dict(method="mtp", num_speculative_tokens=mtp) if mtp else None,
            worker_cls=__package__ + ".engine_worker.Qwen4Worker310",
            model_loader_extra_config={"qwen4_310p": paths})


@contextmanager
def offline_engine(*args, **kwargs):
    """Release the engine before Python's process-group finalizers run."""
    from vllm import LLM

    with worker_args(*args, **kwargs) as options:
        engine = LLM(**options)
        try:
            yield engine
        finally:
            engine.llm_engine.engine_core.shutdown()
