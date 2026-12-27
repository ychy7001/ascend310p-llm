# SPDX-License-Identifier: Apache-2.0
"""Worker state transitions with a prefix-sensitive CPU backend."""
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from tools.run_qwen4_310p import KIT, arguments
from vllm_ascend._310p.models.qwen4.decode_bucket import DecodeBucket
from vllm_ascend._310p.models.qwen4.decode_mtp import WaveDraft
from vllm_ascend._310p.models.qwen4.decode_session import GreedySession
from vllm_ascend._310p.models.qwen4.engine_schedule import ScheduledDecode, graph_layout, prompt_packs, wave_sizes


def scheduled(new=None, cached=None, finished=(), preempted=(), resume=None):
    new, cached, resume = new or {}, cached or {}, resume or {}
    requests = []
    for key, ids in new.items():
        sampling = NS(temperature=0., n=1, logprobs=None, prompt_logprobs=None, frequency_penalty=0.,
                      presence_penalty=0., repetition_penalty=1., min_tokens=0,
                      max_tokens=None, ignore_eos=True, stop_token_ids=[])
        requests.append(NS(req_id=key, prompt_token_ids=ids, num_computed_tokens=0, sampling_params=sampling,
                           prompt_embeds=None, lora_request=None, mm_features=[], prefill_token_ids=None))
    cached = {**cached, **dict.fromkeys(resume, 0)}
    counts = {**dict.fromkeys(cached, 1), **{k: len(v) for k, v in {**new, **resume}.items()}}
    return NS(scheduled_new_reqs=requests, finished_req_ids=set(finished), preempted_req_ids=set(preempted),
              scheduled_cached_reqs=NS(req_ids=list(cached), num_computed_tokens=list(cached.values()),
                                       resumed_req_ids=set(resume), all_token_ids=resume),
              num_scheduled_tokens=counts, total_num_scheduled_tokens=sum(counts.values()),
              scheduled_encoder_inputs={}, scheduled_spec_decode_tokens={}, kv_cache_block_copies=None,
              has_structured_output_requests=False, kv_connector_metadata=None)


class FakeBucket:
    shard = None

    def seed(self, prefixes):
        self.owners = tuple(prefixes)
        self.length = [len(t) for t in prefixes.values()]
        self.contexts = [list(t) for t in prefixes.values()]

    def replay(self, tokens, rotary, rows):
        for history, row in zip(self.contexts, tokens.tolist(), strict=True):
            history.extend(row)
        return torch.eye(101)[[sum(h) % 101 for h in self.contexts]]

    def commit(self, counts):
        self.length = [a + b for a, b in zip(self.length, counts, strict=True)]

    def snapshot(self, slot, tokens):
        if self.contexts[slot] != tokens:
            raise ValueError("lost token on migration")
        return tokens.copy()


class PredictBucket(FakeBucket):
    """Target predicts t+1. Proposals can be wrong independently in each slot."""
    width = 4

    def propose(self, anchors, rotary):
        guess = anchors[:, None] + torch.arange(1, self.width)
        for i, key in enumerate(self.owners):
            if key == "b":
                guess[i, 1] += 5
            if key == "c":
                guess[i, 0] += 5
        return guess

    def replay(self, tokens, rotary, rows):
        self.inputs = tokens.tolist()
        return torch.eye(101)[tokens.flatten() + 1]

    def commit(self, counts):
        super().commit(counts)
        for ctx, row, count in zip(self.contexts, self.inputs, counts, strict=True):
            ctx.extend(row[:count])


def batch_runner():
    backend = NS(prefill=lambda t: (t.copy(), torch.eye(101)[t[-1] + 1]),
                 lookup=lambda ctx, ids: None, rotary=None, agree=lambda v: v,
                 vocab_size=101, new_bucket=lambda size, prefix: PredictBucket())
    return ScheduledDecode(backend, 72, 8, depth=3)


def verify_step(positions, proposals, **kwargs):
    batch = scheduled(cached=positions, **kwargs)
    batch.scheduled_spec_decode_tokens = proposals
    for key, ids in proposals.items():
        batch.num_scheduled_tokens[key] += len(ids)
        batch.total_num_scheduled_tokens += len(ids)
    return batch


class WorkerState(unittest.TestCase):
    def setUp(self):
        backend = NS(prefill=lambda t: (t.copy(), torch.eye(101)[sum(t) % 101]),
                     lookup=lambda ctx, ids: None, rotary=None, agree=lambda v: v,
                     vocab_size=101, new_bucket=lambda size, prefix: FakeBucket())
        self.runner = ScheduledDecode(backend, 64, 8)

    def test_continuous_and_paused_requests(self):
        run = self.runner.run
        self.assertEqual(run(scheduled({"a": [1, 2], "b": [4]})), {"a": [3], "b": [4]})
        self.assertEqual(run(scheduled(cached={"b": 1, "a": 2})), {"b": [8], "a": [6]})
        self.assertEqual(run(scheduled(cached={"a": 3, "b": 2})), {"a": [12], "b": [16]})
        self.assertEqual(self.runner.stats["moved"], 0)
        self.assertEqual(run(scheduled({"c": [11]}, {"a": 4})), {"a": [24], "c": [11]})
        self.assertEqual(run(scheduled(cached={"c": 1, "a": 5, "b": 3})), {"c": [22], "a": [48], "b": [32]})
        self.assertEqual(run(scheduled(cached={"a": 6}, finished={"b", "c"})), {"a": [96]})
        self.assertEqual(len(self.runner.requests), 1)
        self.assertEqual(wave_sizes(7), [4, 2, 1])

    def test_packed_admission_validates_before_work_and_keeps_request_order(self):
        backend = self.runner.backend
        calls = []
        agree = []

        def packed(rows):
            calls.append(rows)
            scores = torch.eye(101)[[sum(row) % 101 for row in rows]]
            scores[1, 5] = 1  # Top2 tie: take the lowest ID in the original vocabulary.
            return [row.copy() for row in rows], scores

        backend.prefill.packed = packed
        backend.agree = lambda ids: agree.append(ids.tolist()) or ids
        runner = ScheduledDecode(backend, 64, 8, packed_prefill=True)
        with self.assertRaises(ValueError):
            runner.run(scheduled({"b": [1], "a": [9, 102]}))
        self.assertFalse(calls or runner.requests)
        self.assertEqual(runner.run(scheduled({"b": [1], "a": [7, 2]})), {"b": [1], "a": [5]})
        self.assertEqual(calls, [[[1], [7, 2]]])
        self.assertEqual(agree, [[1, 5]])
        self.assertEqual(runner.run(scheduled({"z": [3]}, {"a": 2, "b": 1})), {"a": [14], "b": [2], "z": [3]})
        self.assertEqual(runner.stats["packs"], {2: 1})
        self.assertEqual(runner.stats["prefill"], 3)
        with self.assertRaises(ValueError):
            ScheduledDecode(backend, 64, 1, packed_prefill=True)

    def test_pack_boundary_never_splits_a_prompt(self):
        new = {n: range(k) for n, k in enumerate([2047, 2047, 2, 1, 2047, 2047, 2])}
        self.assertEqual(list(prompt_packs(new)), [[0, 1, 2], [3, 4, 5], [6]])
        self.assertEqual(list(prompt_packs({})), [])

    def test_same_id_reuse_preemption_and_resume(self):
        run = self.runner.run
        run(scheduled({"x": [73]}))
        run(scheduled(cached={"x": 1}))
        self.assertEqual(run(scheduled({"x": [9]}, finished={"x"})), {"x": [9]})
        self.assertEqual(run(scheduled(cached={"x": 1})), {"x": [18]})
        self.assertEqual(run(scheduled(preempted={"x"})), {})
        self.assertEqual(run(scheduled(resume={"x": [9, 9, 18]})), {"x": [36]})
        self.assertEqual(run(scheduled(cached={"x": 3})), {"x": [72]})

    def test_scheduling_guards(self):
        run = self.runner.run
        req = scheduled({"a": [1, 2]})
        req.scheduled_new_reqs[0].sampling_params.temperature = 0.8
        with self.assertRaises(ValueError):
            run(req)
        self.assertFalse(self.runner.requests)
        run(scheduled({"a": [1, 2]}))
        with self.assertRaises(ValueError):
            run(scheduled(cached={"a": 3}))
        with self.assertRaises(ValueError):
            run(scheduled({"b": [102]}))
        self.assertEqual(run(scheduled(cached={"a": 2})), {"a": [6]})

    def test_snapshot_is_an_owned_copy(self):
        graph = object.__new__(DecodeBucket)
        graph.pending = False
        graph.width, graph.owners, graph.length = 1, ("x", "y"), [4, 5]
        graph.ple_layer = 1
        graph.tails = torch.arange(2*3*4).reshape(2, 3, 4)
        graph.gdn = {2: (torch.ones(2, 4, 9), torch.ones(2, 3, 4, 4))}
        graph.kv = {3: torch.ones(2, 16, 2, 2, 8)}
        prefix = graph.snapshot(1, [5, 6, 7, 8, 9])
        graph.tails.zero_()
        graph.kv[3].zero_()
        graph.gdn[2][1].zero_()
        self.assertEqual(prefix.ple[1].sum(), sum(range(12, 24)))
        self.assertEqual(prefix.kv[3][1].shape, (1, 2, 5, 8))
        self.assertTrue(prefix.kv[3][0].all())
        self.assertTrue(prefix.gdn[2][1].all())
        graph.pending = True
        with self.assertRaises(ValueError):
            graph.snapshot(1, [5, 6, 7, 8, 9])

    def test_mtp_corrects_then_migrates_only_committed_slots(self):
        graph = object.__new__(DecodeBucket)
        graph.width, graph.capacity, graph.batch_size = 4, 12, 2
        graph.length, graph.owners, graph.pending = [3, 4], ("a", "b"), True
        graph.cfg, graph.ple_layer = NS(ngram_size=3), 1
        graph.contexts = [[0, 1], [1, 2]]
        graph.inputs = [[1, 2, 3, 4], [5, 6, 7, 8]]
        graph.token = torch.tensor(graph.inputs).flatten()
        graph.slot = torch.tensor(graph.length).view(-1, 1)
        graph.kv_base = torch.tensor([[0], [12]])
        graph.within = torch.arange(4)
        graph.resume_base = torch.tensor([0, 4])
        graph.accepted = torch.tensor([3, 1], dtype=torch.int32)
        graph.hidden = torch.arange(10., 18.).view(-1, 1)
        graph.tails = torch.arange(8.).view(-1, 1, 1).expand(-1, 3, 2).clone()
        graph.tail = graph.tails[0]
        graph.gdn = {2: (torch.arange(12.).view(2, 6, 1), torch.arange(8.).view(8, 1, 1, 1))}
        graph.kv = {3: torch.randn(2, 12, 2, 1, 4)}
        draft = graph.draft = object.__new__(WaveDraft)
        draft.target = graph
        draft.states = torch.arange(20., 28.).view(-1, 1)
        draft.kv = torch.zeros(2, 12, 1)
        draft.npu = NS(npu_scatter_nd_update_=lambda dst, ix, rows: dst.index_copy_(0, ix.flatten(), rows))
        draft._rows = lambda prior, inputs, positions: prior * 100 + inputs[:, None]
        draft.correct()
        self.assertEqual(draft.kv[0, 2:6, 0].tolist(), [2201, 1002, 1103, 1204])
        self.assertEqual(draft.kv[1, 3:7, 0].tolist(), [2405, 1406, 1507, 1608])
        graph.commit([1, 3])
        a = graph.snapshot(0, list(range(4)))
        b = graph.snapshot(1, list(range(7)))
        draft.kv.fill_(99)
        draft.states.fill_(99)
        graph.tails.fill_(99)
        graph.gdn[2][0].fill_(99)
        graph.gdn[2][1].fill_(99)
        graph.seed({"b": b, "a": a})
        self.assertEqual(graph.accepted.tolist(), [3, 1])
        self.assertEqual(graph.length, [7, 4])
        self.assertEqual(graph.gdn[2][0][:, 0, 0].tolist(), [6, 0])
        self.assertEqual(graph.gdn[2][1][[2, 4]].flatten().tolist(), [6, 0])
        self.assertEqual(graph.tails[[2, 4], 0, 0].tolist(), [6, 0])
        self.assertEqual(draft._initial().flatten().tolist(), [16, 10])
        self.assertEqual(draft.kv[0, 3:7, 0].tolist(), [2405, 1406, 1507, 0])
        self.assertEqual(draft.kv[1, 2:6, 0].tolist(), [2201, 0, 0, 0])

    def test_scheduler_shortens_a_draft(self):
        offers = []
        ref = torch.eye(12)[[5, 6, 7, 8]]
        target = NS(width=4, tp=1, capacity=35, cfg=NS(ngram_size=3), replay=lambda *args: ref)
        target.seed = lambda cache: setattr(target, "length", len(cache.ids))
        draft = NS(target=target, seed=lambda *args: None,
                   propose=lambda *args: offers.append(1) or torch.tensor([5, 6, 9]),
                   commit=lambda _, n, rotary: setattr(target, "length", target.length + n))
        session = GreedySession(target, None, lambda *args: None, draft=draft)
        backend = NS(vocab_size=12, new_session=lambda *args: session,
                     prefill=lambda t: (NS(ids=torch.tensor(t), hidden=torch.zeros(len(t), 4)), torch.eye(12)[4]))
        runner = ScheduledDecode(backend, 32, 1, depth=3)
        self.assertEqual(runner.run(scheduled({"a": [1, 2]})), {"a": [4]})
        self.assertEqual(runner.take_drafts(), {"a": [5, 6, 9]})
        self.assertIsNone(runner.take_drafts())

        def verify(pos, ids):
            req = scheduled(cached={"a": pos})
            req.scheduled_spec_decode_tokens = {"a": ids}
            req.num_scheduled_tokens["a"] = req.total_num_scheduled_tokens = len(ids) + 1
            return runner.run(req)

        with self.assertRaisesRegex(ValueError, "offered prefix"):
            verify(2, [6])
        self.assertEqual(verify(2, [5]), {"a": [5, 6]})
        self.assertEqual(target.length, 4)
        self.assertEqual(offers, [1])
        self.assertEqual(runner.take_drafts(), {"a": [5, 6, 9]})
        self.assertEqual(verify(4, [5, 6, 9]), {"a": [5, 6, 7]})
        self.assertEqual((runner.stats["accepted"], runner.stats["proposed"]), (3, 4))
        self.assertEqual(runner.run(scheduled(cached={"a": 7})), {"a": [5]})
        self.assertEqual(target.length, 8)
        self.assertEqual(runner.run(scheduled(finished={"a"})), {})
        self.assertIsNone(runner.take_drafts())
        req = scheduled({"b": [1, 2]})
        req.scheduled_new_reqs[0].sampling_params.max_tokens = 3
        runner.run(req)
        self.assertEqual(runner.take_drafts(), {"b": [5]})

    def test_batch_draft_per_slot_rollback_stop_and_migration(self):
        runner = batch_runner()
        start = scheduled({"a": [0, 1], "b": [10], "c": [20], "d": [30]})
        start.scheduled_new_reqs[3].sampling_params.stop_token_ids = [33]
        self.assertEqual(runner.run(start), {"a": [2], "b": [11], "c": [21], "d": [31]})
        offers = runner.take_drafts()
        self.assertEqual(offers, {"a": [3, 4, 5], "b": [12, 18, 14], "c": [27, 23, 24], "d": [32, 33, 34]})
        self.assertIsNone(runner.take_drafts())
        pos = {"b": 1, "a": 2, "d": 1, "c": 1}
        with self.assertRaisesRegex(ValueError, "offered prefix"):
            runner.run(verify_step(pos, {"a": offers["b"]}))
        self.assertEqual(runner.run(verify_step(pos, offers)),
                         {"a": [3, 4, 5, 6], "b": [12, 13], "c": [22], "d": [32, 33]})
        self.assertEqual(runner.stats["accepted"], 5)
        self.assertEqual(runner.stats["proposed"], 12)
        more = runner.take_drafts()
        self.assertEqual(set(more), {"a", "b", "c"})
        result = runner.run(verify_step({"b": 3, "a": 6}, {"b": more["b"][:1]}, finished=["d"]))
        self.assertEqual(result, {"a": [7], "b": [14, 15]})
        self.assertEqual(runner.run(verify_step({"c": 2}, {"c": more["c"]})), {"c": [23]})
        self.assertGreater(runner.stats["moved"], 0)
        self.assertEqual(runner.stats["waves"], {4: 1, 2: 1, 1: 1})

    def test_batch_draft_budget_preemption_and_replacement(self):
        runner = batch_runner()
        start = scheduled({"a": [4], "b": [15], "c": [24]})
        for i, req in enumerate(start.scheduled_new_reqs):
            req.sampling_params.max_tokens = i + 1
        runner.run(start)
        self.assertEqual(runner.take_drafts(), {"c": [31]})
        result = runner.run(verify_step({"b": 1}, {}, preempted=["c"], finished=["a"], new={"a": [40]}))
        self.assertEqual(result, {"a": [41], "b": [17]})
        self.assertEqual(runner.take_drafts(), {"a": [42, 43, 44]})
        self.assertEqual(runner.run(scheduled(resume={"c": [24, 25]}, finished=["b"])), {"c": [26]})
        self.assertIsNone(runner.take_drafts())
        with self.assertRaises(ValueError):
            runner.run(verify_step({"c": 2}, {"c": [31]}))

    def test_only_gathered_wave_results_skip_broadcast(self):
        for sharded in (False, True):
            runner = batch_runner()
            calls = []
            runner.backend.agree = lambda v: calls.append(tuple(v.shape)) or v
            runner.run(scheduled({"a": [1], "b": [9]}))
            self.assertEqual(calls, [(1,), (1,)])
            calls.clear()
            with patch.object(PredictBucket, "shard", object() if sharded else None):
                guess = runner.take_drafts()
                runner.run(verify_step({"a": 1, "b": 1}, guess))
            self.assertEqual(calls, [] if sharded else [(2, 3), (8,)])

    def test_private_capacity(self):
        self.assertEqual(graph_layout(2048, 8, 0), (2048, False))
        self.assertEqual(graph_layout(2045, 1, 3), (2048, False))
        self.assertEqual(graph_layout(2046, 1, 3), (2064, True))
        for depth in range(4):
            size, paged = graph_layout(4096, 1, depth, kv_int8=True)
            self.assertTrue(paged)
            self.assertEqual(size % 16, 0)
            self.assertGreaterEqual(size, 4096 + depth)
        for args in ((4097, 1, 0), (2049, 2, 0), (4096, 2, 1)):
            with self.assertRaises(ValueError):
                graph_layout(*args)
        with self.assertRaises(ValueError):
            graph_layout(512, 1, 0, kv_int8=True)

    def test_cli_rejects_unsupported_profiles_before_npu_init(self):
        files = ["--source", "/src", "--banks", "/banks"]
        self.assertEqual(arguments(files + ["q"]).max_seqs, 1)
        self.assertEqual(arguments(files + ["--mtp", "3", "a", "b"]).max_seqs, 2)
        self.assertTrue(arguments(files + ["--packed-prefill", "a", "b"]).packed_prefill)
        with patch.dict(os.environ, TASK_QUEUE_ENABLE="0"):
            self.assertEqual(arguments(files + ["q"] * 8).max_seqs, 8)
            self.assertEqual(arguments(files + ["--merge-dir", "/op", "q"]).merge_dir, Path("/op"))
            self.assertEqual(arguments(files + ["--hc-dir", "/hc", "q"]).hc_dir, Path("/hc"))
            self.assertEqual(arguments(files + ["--gdn-dir", "/gdn", "q"]).gdn_dir, Path("/gdn"))
            self.assertEqual(arguments(files + ["--vector-dir", "/v", "q"]).vector_dir, Path("/v"))
            self.assertEqual(arguments(files + ["--gdn-gate-dir", "/g", "q"]).gdn_gate_dir, Path("/g"))
            pages = ["--qsa-pages-dir", "/p", "q"]
            self.assertEqual(arguments(files + ["--route-dir", "/r", "q"]).route_dir, Path("/r"))
            self.assertEqual(arguments(files + ["--router-dir", "/p", "q"]).router_dir, Path("/p"))
            self.assertEqual(arguments(files + ["--scale-dir", "/s", "q"]).scale_dir, Path("/s"))
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                arguments(files + ["--pack-shared", "q"])
            self.assertTrue(arguments(files + ["--eco", "/e", "--extension", "/x", "--pack-shared", "q"]).pack_shared)
            self.assertTrue(arguments(files + ["--route-dir", "/r", "--fuse-shared", "q"]).fuse_shared)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                arguments(files + ["--fuse-shared", "q"])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                arguments(files + ["--eco", "/e", "--extension", "/x", "--mtp", "1",
                                   "--route-dir", "/r", "--fuse-shared", "q"])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                arguments(files + ["--eco", "/e", "--extension", "/lib", "--route-dir", "/r", "q"])
            self.assertEqual(arguments(files + ["--capacity", "4096"] + pages).qsa_pages_dir, Path("/p"))
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                arguments(files + pages)
        with patch.dict(os.environ, TASK_QUEUE_ENABLE="1"), redirect_stderr(StringIO()):
            for case in (["--max-seqs", "8", "a"], ["a"] * 9, ["--capacity", "4096", "a", "b"],
                         ["--capacity", "2048", "--mtp", "3", "a", "b"], ["--kv-int8", "x"],
                         ["--packed-prefill", "a"], ["--merge-dir", "/op", "a"], ["--hc-dir", "/op", "a"],
                         ["--gdn-dir", "/op", "a"], ["--vector-dir", "/v", "a"], ["--gdn-gate-dir", "/g", "a"],
                         ["--capacity", "4096"] + pages, ["--route-dir", "/r", "q"], ["--router-dir", "/p", "q"],
                         ["--scale-dir", "/s", "q"]):
                with self.subTest(case=case), self.assertRaises(SystemExit):
                    arguments(files + case)

    def test_decode_kit_profiles_and_failures(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, TASK_QUEUE_ENABLE="0"), redirect_stderr(StringIO()):
            root = Path(tmp)
            listing = root / "LIBRARIES.sha256"
            inventory = []
            for op, device in KIT.values():
                folder = root / op / "lib"
                folder.mkdir(parents=True)
                for name in (op.replace("-", "_"), device + "_device"):
                    lib = folder / f"lib{name}.so"
                    lib.write_bytes(name.encode())
                    inventory.append(f"{sha256(lib.read_bytes()).hexdigest()}  {lib.relative_to(root)}\n")
            listing.write_text("".join(inventory))
            base = ["--source", "/src", "--banks", "/banks", "--decode-kit", tmp]
            w8 = base + ["--mtp", "3"]
            w4 = base + ["--eco", "/eco", "--extension", "/lib", "--mtp", "1"]
            for flags in (w4, w8):
                a = arguments(flags + ["a"])
                self.assertEqual((a.max_seqs, a.join_projections), (8, flags is w8))
                self.assertEqual(a.route_dir, root / "moe-route/lib" if flags is w8 else None)
                self.assertEqual(a.router_dir, root / "moe-router/lib")
                self.assertEqual(a.scale_dir, root / "w8-scale/lib")
                self.assertEqual(a.pack_shared, flags is w4)
                self.assertEqual(a.gdn_gate_dir, root / "gdn-gate/lib" if flags is w8 else None)
                self.assertIsNone(a.qsa_pages_dir)
                b = arguments(flags + ["--capacity", "4096", "a"])
                self.assertEqual(b.max_seqs, 1)
                self.assertEqual(b.route_dir, a.route_dir)
                self.assertEqual(b.router_dir, a.router_dir)
                self.assertEqual(b.scale_dir, a.scale_dir)
                self.assertEqual(b.pack_shared, a.pack_shared)
                self.assertEqual(b.gdn_gate_dir, root / "gdn-gate/lib")
                self.assertEqual(b.qsa_pages_dir, root / "qsa-pages/lib")
                multi = arguments((flags[:-1] + ["1"]) + ["a", "b"])
                self.assertEqual((multi.max_seqs, multi.merge_dir), (8, root / "moe-merge/lib"))
                self.assertFalse(multi.packed_prefill or multi.fuse_shared or multi.qsa_pages_dir)
                self.assertEqual(multi.join_projections, a.join_projections)
                self.assertEqual(multi.pack_shared, a.pack_shared)
                for key in KIT:
                    self.assertEqual(getattr(multi, key), getattr(a, key))
            packed = base + ["--mtp", "1", "--packed-prefill", "a", "b"]
            enabled = arguments(packed)
            self.assertTrue(enabled.packed_prefill and enabled.join_projections)
            self.assertEqual(enabled.scale_dir, root / "w8-scale/lib")
            self.assertEqual(enabled.route_dir, root / "moe-route/lib")
            for invalid in (w4 + ["--packed-prefill", "a", "b"], w8 + ["--packed-prefill", "a"],
                            w8 + ["--packed-prefill", "a", "b"], packed[:-1]):
                with self.assertRaises(SystemExit):
                    arguments(invalid)
            self.assertFalse(arguments(w8 + ["a"]).fuse_shared)
            self.assertTrue(arguments(w8 + ["--fuse-shared", "a"]).fuse_shared)
            for flags in (w4, w8 + ["--capacity", "4096"], base + ["--mtp", "1", "a"]):
                with self.assertRaises(SystemExit):
                    arguments(flags + ["--fuse-shared", "b"])
            int8 = arguments(w8 + ["--capacity", "4096", "--kv-int8", "a"])
            self.assertTrue(int8.kv_int8)
            self.assertFalse(int8.route_dir or int8.router_dir or int8.scale_dir or int8.pack_shared)
            for flags in (base, w4 + ["--capacity", "4096", "--kv-int8"], w8 + ["--max-seqs", "1"],
                          w8 + ["--merge-dir", "/other"], w8 + ["--join-projections"], w8 + ["a"]):
                with self.assertRaises(SystemExit):
                    arguments(flags + ["q"])
            eight = [line for line in inventory if "w8-scale/" not in line]
            listing.write_text("".join(eight))
            with self.assertRaises(SystemExit):
                arguments(w8 + ["a"])
            (root / "w8-scale").rename(root / "no-scale")
            with self.assertRaises(SystemExit):
                arguments(packed)
            self.assertIsNone(arguments(w8 + ["a"]).scale_dir)
            for flags in (w4, w8):
                old = arguments(flags + ["--capacity", "4096", "a"])
                self.assertFalse(old.route_dir or old.router_dir or old.scale_dir or old.pack_shared)
                old = arguments(flags[:-1] + ["1", "a", "b"])
                self.assertFalse(old.join_projections or old.route_dir or old.gdn_gate_dir or old.qsa_pages_dir)
                self.assertFalse(old.router_dir or old.scale_dir or old.pack_shared)
            with self.assertRaises(SystemExit):
                arguments(w8 + ["--fuse-shared", "a"])
            self.assertFalse(arguments(w4 + ["a"]).pack_shared)
            self.assertEqual(arguments(w4 + ["a"]).router_dir, root / "moe-router/lib")
            listing.write_text("".join(line for line in eight if "moe-router/" not in line))
            with self.assertRaises(SystemExit):
                arguments(w4 + ["a"])
            (root / "moe-router").rename(root / "unused")
            with self.assertRaises(SystemExit):
                arguments(packed)
            self.assertIsNone(arguments(w4 + ["a"]).router_dir)
            self.assertIsNone(arguments(w8 + ["a"]).router_dir)
            (root / "no-scale").rename(root / "w8-scale")
            listing.write_text("".join(line for line in inventory if "moe-router/" not in line))
            with self.assertRaises(SystemExit):
                arguments(w8 + ["a"])
            listing.write_text("".join(inventory))
            with self.assertRaises(SystemExit):
                arguments(w8 + ["a"])
            (root / "unused").rename(root / "moe-router")
            path = root / "moe-route/lib/libroute_device.so"
            path.write_bytes(b"changed")
            with self.assertRaises(SystemExit):
                arguments(w8 + ["a"])
            path.unlink()
            with self.assertRaises(SystemExit):
                arguments(w8 + ["a"])

    def test_paged_k0_crossing_flat_limit_reseeds(self):
        target = NS(width=1, tp=1, capacity=4096, cfg=NS(ngram_size=3))

        def seed(cache):
            target.length = len(cache.ids)

        def replay(tokens, pos, *rest):
            self.assertEqual(pos, target.length)
            target.length += 1
            return torch.eye(8)[(tokens + 1) % 8]

        target.seed, target.replay = seed, replay
        session = GreedySession(target, None, lambda *args: None)
        backend = NS(vocab_size=8, kv_int8=True, new_session=lambda *args: session,
                     prefill=lambda t: (NS(ids=torch.tensor(t)), torch.eye(8)[t[-1]]))
        runner = ScheduledDecode(backend, 4096, 1)
        self.assertEqual(runner.run(scheduled({"a": [4] * 2047})), {"a": [4]})
        self.assertEqual(runner.run(scheduled(cached={"a": 2047})), {"a": [5]})
        self.assertEqual(runner.run(scheduled(cached={"a": 2048})), {"a": [6]})
        self.assertEqual(runner.run(scheduled({"b": [2]}, finished=["a"])), {"b": [2]})
        self.assertEqual(runner.run(scheduled(cached={"b": 1})), {"b": [3]})
        self.assertEqual(session.context.tolist(), [2, 2])
        self.assertIsNone(runner.take_drafts())
        self.assertEqual(runner.run(scheduled({"c": [1] * 4094}, finished=["b"])), {"c": [1]})
        self.assertEqual(runner.run(scheduled(cached={"c": 4094})), {"c": [2]})
        with self.assertRaises(ValueError):
            runner.run(scheduled(cached={"c": 4095}))
