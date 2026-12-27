# SPDX-License-Identifier: Apache-2.0
"""Resident, text-only 310P backend for the opt-in vLLM worker."""
from __future__ import annotations

from contextlib import ExitStack
import os
from pathlib import Path

import torch
import torch.distributed as dist

from .decode_bucket import DecodeBucket
from .decode_dense import JointInputs, VocabShard
from .decode_graph import DecodeStep
from .decode_native import (
    CausalFour, DecodeVector, ExpertMerge, ExpertRoute, GdnGate, GdnVector, HcNorm,
    PrefillGdn, PrefillMerge, PrefillScale, PrefillSwiglu, QsaPages, QsaPrefill, SegmentedPrefillHC,
    RouterProjection, W4Expand, W8Scale,
)
from .decode_mtp import Draft, WaveDraft
from .decode_pages import PagedIndex
from .decode_ple import DecodePle, host_rows
from .decode_session import GreedySession
from .engine_prefill import Prefill, rotary_table
from .engine_schedule import graph_layout
from .engine_weights import ResidentWeights, verify
from .loader_contract import qwen4_ple_hash_metadata
from .ple_eco import EcoPleEmbedding
from .ple_mmap import LazyPleEmbedding


def gather_rows(local):
    output = local.new_empty(2 * len(local), local.size(-1))
    dist.all_gather_into_tensor(output, local.contiguous())
    return output


class Backend:
    eager_decode = False

    def __init__(self, config):
        from vllm_ascend.utils import enable_custom_op

        paths = config.load_config.model_loader_extra_config["qwen4_310p"]
        self.source = Path(paths["source"])
        depth = config.speculative_config.num_speculative_tokens if config.speculative_config else 0
        if paths["mtp"] != depth:
            raise ValueError("MTP configuration mismatch")
        tp = config.parallel_config.tensor_parallel_size
        self.communication = None
        self.merge = ExpertMerge(paths["merge_dir"]) if paths.get("merge_dir") else None
        self.planner = ExpertRoute(paths["route_dir"]) if paths.get("route_dir") else None
        self.router_projection = RouterProjection(paths["router_dir"]) if paths.get("router_dir") else None
        self.row_scale = W8Scale(paths["scale_dir"]) if paths.get("scale_dir") else None
        self.causal = CausalFour(paths["causal_dir"]) if paths.get("causal_dir") else None
        self.hc_norm = HcNorm(paths["hc_dir"]) if paths.get("hc_dir") else None
        self.gdn_vector = GdnVector(paths["gdn_dir"]) if paths.get("gdn_dir") else None
        self.gdn_gate = GdnGate(paths["gate_dir"]) if paths.get("gate_dir") else None
        self.qsa_pages = QsaPages(paths["pages_dir"]) if paths.get("pages_dir") else None
        self.qsa_prefill = QsaPrefill(paths["qsa_prefill_dir"]) if paths.get("qsa_prefill_dir") else None
        self.clip_index = tp == 1 and self.qsa_prefill is not None
        self.vector = DecodeVector(paths["vector_dir"]) if paths.get("vector_dir") else None
        self.join_projections = paths.get("join_projections", False)
        self.pack_shared = paths.get("pack_shared", False)
        self.fuse_shared = paths.get("fuse_shared", False)
        self._shared_banks = None
        self._joint = None
        self.current_stream_sum = tp == 2 and config.scheduler_config.max_num_seqs == 8
        if self.current_stream_sum and os.environ.get("TASK_QUEUE_ENABLE") != "0":
            raise ValueError("set TASK_QUEUE_ENABLE=0 before starting the eight-slot TP2 worker")
        if not dist.is_initialized() or dist.get_world_size() != tp:
            raise RuntimeError("Qwen4 needs a dedicated TP process group")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.npu.config.allow_internal_format = True
        if not enable_custom_op():
            raise RuntimeError("missing 310P operators")
        if tp == 1:
            extension = Path(paths["extension"])
            # Torch 2.13 changed the torch::Library registration ABI.
            digest = ("b7f00d47ffd908a4c9cd3e328af1cc5800183600a74cad822290c551e125ae05"
                      if torch.__version__ == "2.13.0+cpu" else
                      "a8ac855968ddc3a56db676c1ac8dd9a8657dbae2fffb28c4276ddb7fef4b5950")
            verify(extension, digest)
            torch.ops.load_library(str(extension))
        self.model = m = ResidentWeights(paths["root"], paths["banks"], tp, dist.get_rank(),
                                         fuse_shared=self.fuse_shared).load()
        self.vocab_size = m.cfg.vocab_size
        self.depth = depth
        self.eager_decode = paths.get("eager_decode", False)
        if self.eager_decode and (depth or config.scheduler_config.max_num_seqs != 1):
            raise ValueError("eager decode requires one K0 slot")
        self.weight_owner = None
        self.shard = (VocabShard(m.rank, self.vocab_size, m.embedding.device, gather_rows)
                      if depth and tp == 2 and config.scheduler_config.max_num_seqs > 1 else None)
        self.reduce = dist.all_reduce if tp == 2 else None
        self.kv_int8 = paths["kv_int8"]
        self.capacity, self.paged = graph_layout(config.model_config.max_model_len,
                                                 config.scheduler_config.max_num_seqs,
                                                 depth, kv_int8=self.kv_int8)
        self.rotary = rotary_table(m.cfg, self.capacity, m.embedding.device)
        meta = qwen4_ple_hash_metadata(m.config, 2)
        self.table = (EcoPleEmbedding(m.root, meta.num_embeddings) if tp == 1 else
                      LazyPleEmbedding(m.root, meta.num_embeddings, random_access=True))
        self._resources = ExitStack()
        self._resources.callback(self.table.close)
        self.prefill = None
        try:
            self.stage = DecodePle(m.config, 2, m.layers[1].ple, self.table, prefetch=True)
            self.prefill = Prefill(m, self.rotary, self.stage, self.reduce, keep_hidden=bool(depth),
                                   page_factory=self._page if self.paged else None,
                                   whole_wy=paths.get("whole_wy", False),
                                   align_hc_inject=paths.get("align_hc_inject", False),
                                   join_hc_inject=paths.get("join_hc_inject", False),
                                   join_prefill_inputs=paths.get("join_prefill_inputs", False),
                                   reuse_input_scale=paths.get("reuse_input_scale", False),
                                   half_attention_sum=paths.get("half_attention_sum", False),
                                   prefill_scale=(PrefillScale(paths["prefill_scale_dir"])
                                                  if paths.get("prefill_scale_dir") else None),
                                   prefill_swiglu=(PrefillSwiglu(paths["prefill_swiglu_dir"])
                                                   if paths.get("prefill_swiglu_dir") else None),
                                   prefill_gdn=(PrefillGdn(paths["prefill_gdn_dir"])
                                                if paths.get("prefill_gdn_dir") else None),
                                   group_w4_prefill=paths.get("group_w4_prefill", False),
                                   w4_expand=(W4Expand(paths["w4_expand_dir"], m.layers,
                                                       cache_layers=paths.get("w4_cache_layers", 0))
                                              if paths.get("w4_expand_dir") else None),
                                   prefill_merge=(PrefillMerge(paths["prefill_merge_dir"])
                                                  if paths.get("prefill_merge_dir") else None),
                                   gather=gather_rows if tp == 2 else None, causal=self.causal,
                                   prefill_hc=(SegmentedPrefillHC(paths["prefill_hc_dir"])
                                               if paths.get("prefill_hc_dir") else None),
                                   )
        except BaseException:
            self.close()
            raise

    def close(self):
        resources, self._resources = self._resources, None
        if resources is None:
            return
        try:
            torch.npu.synchronize(self.model.embedding.device)
        finally:
            # Graphs borrow addresses and HCCL handles. Reset in reverse
            # capture order, before the worker tears down the device.
            try:
                resources.close()
            finally:
                self.weight_owner = self.prefill = self.communication = None

    @staticmethod
    def _reset_graph(owner):
        try:
            if owner.graph is not None:
                owner.graph.reset()
        finally:
            owner.graph = None
            if isinstance(owner, DecodeBucket):
                owner.draft = None  # Break the bucket <-> WaveDraft reference cycle.

    def _capture(self, owner):
        self._resources.callback(self._reset_graph, owner)
        if self.eager_decode:
            owner.eager_decode = True
            return
        owner.capture()

    def _graph_sum(self, total):
        stream = torch.npu.current_stream(total.device)
        total.copy_(self.communication.all_reduce(total, stream=stream))

    def _shared_inputs(self):
        if not self.pack_shared:
            return None
        if self._shared_banks is None:
            import torch_npu
            from .decode_ops import pack_shared
            self._shared_banks = tuple(pack_shared(w.shared, torch_npu) for w in self.model.layers)
        return self._shared_banks

    def _inputs(self):
        if not self.join_projections:
            return None
        if self._joint is None:
            import torch_npu
            self._joint = JointInputs(self.model.layers, self.model.tp, torch_npu)
        return self._joint

    def _page(self, layer, *, int8=False):
        m = self.model
        w = m.layers[layer].attention
        return PagedIndex(self.capacity, 16, 2 // m.tp, m.cfg.head_dim, m.cfg.indexer_budget,
                          w["indexer.k_layernorm.weight"], w["indexer.q_layernorm.weight"],
                          self.rotary, m.cfg.rms_norm_eps, int8=int8, gather=self.qsa_pages,
                          prefill_kernel=self.qsa_prefill, clip_index=self.clip_index)

    def new_session(self, prefix, depth):
        m = self.model
        shard = VocabShard(m.rank, self.vocab_size, m.embedding.device, gather_rows) if m.tp == 2 else None
        pages = {i: self._page(i, int8=self.kv_int8) for i in prefix.kv} if self.paged else None
        target = DecodeStep(m.cfg, m.layers, m.embedding, m.mixer, m.head, prefix, self.rotary,
                            tp=m.tp, reduce=self.reduce, dynamic=True, compact=True, width=depth + 1,
                            shard=shard, pages=pages, merge=self.merge, hc_norm=self.hc_norm,
                            gdn_vector=self.gdn_vector, vector=self.vector, joint=self._inputs(),
                            gdn_gate=self.gdn_gate, planner=self.planner, router_projection=self.router_projection,
                            row_scale=self.row_scale, packed_shared=self._shared_inputs(), fuse_shared=self.fuse_shared,
                            causal=self.causal)
        self._capture(target)
        draft = Draft(target, self.source) if depth else None
        if draft is not None:
            self._capture(draft)
        broadcast = (lambda ids: dist.broadcast(ids, src=0)) if m.tp == 2 else None
        return GreedySession(target, self.rotary, self.stage, draft=draft, broadcast=broadcast)

    def new_bucket(self, size, prefix):
        m = self.model
        # Eight slots can keep four verification graphs alive. ProcessGroup
        # stream handoffs for 80 sums per graph exhaust the 310P event pool.
        if self.current_stream_sum and self.communication is None:
            from vllm.distributed.parallel_state import get_tp_group
            from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator

            self.communication = PyHcclCommunicator(get_tp_group().cpu_group, m.embedding.device)
            self._resources.callback(self.communication.close)
            if (self.communication.disabled or self.communication.world_size != 2
                    or self.communication.rank != m.rank):
                raise RuntimeError("current-stream TP2 communicator unavailable or mismatched")
        bucket = DecodeBucket(m.cfg, m.layers, m.embedding, m.mixer, m.head, prefix, self.rotary,
                              tp=m.tp, reduce=self._graph_sum if self.current_stream_sum else self.reduce,
                              dynamic=True, compact=True, batch_size=size,
                              width=1 + self.depth, shared=self.weight_owner, shard=self.shard,
                              merge=self.merge, hc_norm=self.hc_norm, gdn_vector=self.gdn_vector,
                              vector=self.vector, joint=self._inputs(), gdn_gate=self.gdn_gate, planner=self.planner,
                              router_projection=self.router_projection, row_scale=self.row_scale,
                              packed_shared=self._shared_inputs(), fuse_shared=self.fuse_shared, causal=self.causal)
        if self.depth:
            owner = self.weight_owner
            bucket.draft = WaveDraft(bucket, self.source, self.rotary, owner.draft if owner else None)
            self._capture(bucket.draft)
            bucket.slot.fill_(1)  # Correction also reads rotary at (position - 1).
        self._capture(bucket)
        if self.weight_owner is None:
            self.weight_owner = bucket
        return bucket

    def lookup(self, contexts, tokens):
        ids = [host_rows(ctx, row, self.stage.metadata, self.stage.eos)
               for ctx, row in zip(contexts, tokens.tolist(), strict=True)]
        return self.table.lookup_rows(torch.tensor(ids), prefetch=True).reshape(tokens.numel(), -1).half()

    def agree(self, result):
        if self.model.tp == 1:
            return result
        # Feed both workers the same next token, including near-ties in the head.
        tokens = result.int().to(self.model.embedding.device)
        dist.broadcast(tokens, src=0)
        return tokens.cpu().long()
