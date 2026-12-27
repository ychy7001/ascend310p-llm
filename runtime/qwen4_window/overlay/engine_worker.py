# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen4 V1 worker. Always leave the default NPU worker untouched."""
from __future__ import annotations

from copy import deepcopy
import inspect
import math

import torch
try:
    from vllm.v1.kv_cache_interface import FullAttentionSpec
except ImportError:  # vLLM main renamed the generic V1 cache spec.
    from vllm.v1.kv_cache_interface import AttentionSpec as FullAttentionSpec
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes
from vllm_ascend._310p.worker_310p import NPUWorker310

from .engine_schedule import ScheduledDecode, graph_layout


class _NoopKVConnector:
    """Keep V1 worker polling hooks inert for Qwen4's private KV state."""

    def next_poll_time(self):
        return None

    def poll(self):
        return None

    def set_disabled(self, disabled):
        return None


class Qwen4Runner:
    is_pooling_model = False

    def __init__(self, config, loader):
        self.config = config
        self.capacity = config.model_config.max_model_len
        self.limit = config.scheduler_config.max_num_seqs
        self.loader = loader
        self.backend = None
        self.decode = None
        # Newer vLLM workers call this hook even when KV transfer is disabled.
        self.kv_connector = _NoopKVConnector()
        spec = config.speculative_config
        self.depth = spec.num_speculative_tokens if spec is not None else 0
        graph_layout(self.capacity, self.limit, self.depth)
        if spec is not None and (spec.method != "mtp" or not self.depth):
            raise ValueError("unsupported Qwen4 draft configuration")
        if (config.cache_config.enable_prefix_caching or config.scheduler_config.async_scheduling
                or config.scheduler_config.enable_chunked_prefill
                or config.parallel_config.pipeline_parallel_size != 1
                or config.parallel_config.data_parallel_size != 1
                or config.parallel_config.tensor_parallel_size not in (1, 2)
                or config.kv_transfer_config is not None or config.lora_config is not None
                or self.capacity < 16):
            raise ValueError("Qwen4 requires synchronous, private request state")

    def load_model(self):
        self.backend = self.loader()
        options = self.config.load_config.model_loader_extra_config["qwen4_310p"]
        self.decode = ScheduledDecode(self.backend, self.capacity, self.limit, self.depth,
                                      packed_prefill=options.get("packed_prefill", False))

    @torch.no_grad()
    def take_draft_token_ids(self):
        draft = self.decode.take_drafts()
        if draft is None:
            return None
        return DraftTokenIds(req_ids=list(draft), draft_token_ids=list(draft.values()))

    def get_supported_tasks(self):
        return ("generate",)

    def get_kv_cache_spec(self):
        # One logical page pool per QSA layer. Private dense slots use the
        # scheduler's block quota for admission, never shared physical pages.
        tp = self.config.parallel_config.tensor_parallel_size
        return {f"model.layers.{i}.self_attn": FullAttentionSpec(
            block_size=self.config.cache_config.block_size, num_kv_heads=2 // tp,
            head_size=256, dtype=torch.float16) for i in range(3, 40, 4)}

    def get_kv_cache_layer_configs(self):
        """Adapt the legacy Qwen4 specs to the current V1 planner contract."""
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

        return {
            name: FullAttentionManager.layer_config(spec)
            for name, spec in self.get_kv_cache_spec().items()
        }

    def quota(self):
        # One reserved null page plus a complete context for each active slot.
        return 1 + self.limit * math.ceil(self.capacity / self.config.cache_config.block_size)

    def initialize_kv_cache(self, kv_cache_config, **kwargs):
        if kv_cache_config.num_blocks < self.quota():
            raise RuntimeError("insufficient private Qwen4 cache quota")

    @torch.no_grad()
    def execute_model(self, scheduler_output, intermediate_tensors=None):
        if intermediate_tensors is not None:
            raise ValueError("pipeline parallelism not supported")
        result = self.decode.run(scheduler_output)
        keys = list(result)
        output = dict(req_ids=keys, sampled_token_ids=[result[k] for k in keys])
        if "req_id_to_index" in inspect.signature(ModelRunnerOutput).parameters:
            output["req_id_to_index"] = {k: i for i, k in enumerate(keys)}
        return ModelRunnerOutput(**output)

    def reset_encoder_cache(self):
        pass  # Text-only, no encoder state.

    def reset_mm_cache(self):
        pass  # Text-only, no multimodal cache.

    def shutdown(self):
        try:
            if self.backend is not None:
                self.backend.close()
        finally:
            self.decode = self.backend = self.loader = None


class Qwen4Worker310(NPUWorker310):
    """Select the resident loader only when the user explicitly selects this worker."""

    def _create_model_runner(self):
        return Qwen4Runner(self.vllm_config, self.load_backend)

    def load_backend(self):
        from .engine_backend import Backend
        return Backend(self.vllm_config)

    def determine_available_memory(self):
        runner = self.model_runner
        size = sum(spec.page_size_bytes for spec in runner.get_kv_cache_spec().values()) * runner.quota()
        if torch.npu.mem_get_info()[0] < size + 2 * 2**30:
            raise MemoryError("insufficient memory for Qwen4 state and graph workspace")
        return size

    def compile_or_warm_up_model(self):
        # Graphs need the actual GDN/PLE prefix layout; capture on first use.
        return CompilationTimes(0., 0.)

    def qwen4_stats(self):
        # The single-process executor returns by reference, unlike TP RPC.
        stats = deepcopy(self.model_runner.decode.stats)
        backend = self.model_runner.backend
        if backend.causal is not None:
            # Unlike graph counters, prefill calls continue after capture.
            counts = backend.causal.calls
            stats["causal_build_calls"] = {k: v for k, v in counts.items() if k.startswith("step")}
            stats["causal_prefill"] = {k: v for k, v in counts.items() if not k.startswith("step")}
        for key, op in (("merge", backend.merge), ("hc", backend.hc_norm),
                        ("gdn", backend.gdn_vector), ("vector", backend.vector), ("gate", backend.gdn_gate),
                        ("pages", backend.qsa_pages), ("route", backend.planner),
                        ("router", backend.router_projection), ("scale", backend.row_scale)):
            if op is not None:
                stats[key + "_build_calls"] = op.calls.copy()
        return stats
