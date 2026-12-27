# SPDX-License-Identifier: Apache-2.0
"""Check worker projection layouts without an Ascend runtime."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from vllm_ascend._310p.models.qwen4 import engine_config as config
from vllm_ascend._310p.models.qwen4.decode_bucket import DecodeBucket
from vllm_ascend._310p.models.qwen4.decode_dense import JointInputs, join_int8
from vllm_ascend._310p.models.qwen4.engine_backend import Backend
from vllm_ascend._310p.models.qwen4.engine_prefill import Prefill, gdn_blocks, packed_router, rotary_table
from vllm_ascend._310p.models.qwen4.engine_weights import append_expert, int8_bank, local_dense, local_experts


class SharedGroup(unittest.TestCase):
    def test_append_preserves_existing_rows_and_scale_layout(self):
        w = torch.randint(-127, 128, (256, 4, 8), dtype=torch.int8)
        scale = torch.rand(256, 4)
        common = torch.full((4, 8), 19, dtype=torch.int8)
        s = torch.tensor([1., 2., 3., 4.])
        a, b = append_expert(w, scale, (common, s))
        self.assertTrue(torch.equal(a[:-1], w) and torch.equal(a[-1], common))
        self.assertTrue(torch.equal(b[:-1], scale) and torch.equal(b[-1], s))
        for wrong in ((common.float(), s), (common, s.half()), (common, s[None]), (common[:, :2], s)):
            with self.assertRaises(ValueError):
                append_expert(w, scale, wrong)
        with self.assertRaises(ValueError):
            append_expert(a, b, (common, s))


class GraphLifetime(unittest.TestCase):
    def test_graphs_precede_communication_and_mapping_even_on_error(self):
        for error in (None, "capture", "sync", "reset"):
            with self.subTest(error=error):
                events = []

                def mark(key):
                    events.append(key)
                    if key == error:
                        raise RuntimeError(key)

                backend = Backend.__new__(Backend)
                backend.model = NS(embedding=NS(device="npu:0"))
                backend._resources = ExitStack()
                backend._resources.callback(mark, "table")
                backend._resources.callback(mark, "comm")
                target = DecodeBucket.__new__(DecodeBucket)
                target.capture = lambda: mark("capture")
                target.graph = NS(reset=lambda: mark("reset"))
                draft = NS(target=target, graph=NS(reset=lambda: mark("draft")), capture=lambda: None)
                target.draft = draft
                backend.weight_owner = target
                backend._capture(draft)
                if error == "capture":
                    with self.assertRaisesRegex(RuntimeError, "capture"):
                        backend._capture(target)
                else:
                    backend._capture(target)
                with patch.object(torch, "npu", NS(synchronize=lambda device: mark("sync")), create=True):
                    if error in ("sync", "reset"):
                        with self.assertRaisesRegex(RuntimeError, error):
                            backend.close()
                    else:
                        backend.close()
                    backend.close()
                self.assertEqual(events, ["capture", "sync", "reset", "draft", "comm", "table"])
                self.assertIsNone(target.draft)
                self.assertIsNone(target.graph)
                self.assertIsNone(draft.graph)
                self.assertIsNone(backend.weight_owner)


class ResidentLayouts(unittest.TestCase):
    def test_joint_local_projections_preserve_rows_scales_and_strides(self):
        npu = NS(npu_format_cast=lambda w, mode: w)

        def bank(width, j):
            return (torch.full((1, width, 2), j, dtype=torch.int8),
                    torch.arange(1, width + 1).view(1, -1).float() / (j + 1))

        def dense(x, packed):
            if isinstance(packed, torch.Tensor):
                return torch.nn.functional.linear(x, packed)
            w, scale = packed
            return ((x.float() @ w[0].float().T) * scale).half()

        for tp in (1, 2):
            proj = {"in_proj_" + k: bank(w // tp, j) for j, (k, w) in
                    enumerate(zip(("qkv", "z", "b", "a"), (8192, 4096, 32, 32)), 1)}
            if tp == 1:
                for j, k in enumerate(("b", "a"), 1):
                    proj["in_proj_" + k] = torch.full((32, 2), float(j)).half()
            qsa = {k + "_proj.weight": bank(w // tp, j) for j, (k, w) in
                   enumerate(zip(("q", "k", "v"), (8192, 512, 512)), 1)}
            rate = torch.linspace(-3, 3, 32 // tp)
            layers = (NS(kind="linear_attention", attention=(proj, None, rate, None, None)),
                      NS(kind="full_attention", attention=qsa))
            joint = JointInputs(layers, tp, npu)
            self.assertEqual(set(joint.banks), {1} if tp == 1 else {0, 1})
            self.assertTrue(torch.equal(joint.rates[0], -rate.exp()))
            for n in (1, 2, 4, 16):
                x = torch.arange(n * 2).reshape(n, 2).half() / 128
                if tp == 2:
                    actual = joint.gdn(0, x, dense)
                    self.assertEqual(actual[1].stride(0), 2048)
                    views = joint.gdn(0, x, dense, strided=True)
                    self.assertEqual([t.stride() for t in views[2:]], [(6176, 1)]*2)
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(views, actual, strict=True)))
                    for got, weight in zip(actual, proj.values(), strict=True):
                        self.assertTrue(torch.equal(got, dense(x, weight)))
                for got, weight in zip(joint.qsa(1, x, dense), qsa.values(), strict=True):
                    self.assertTrue(got.is_contiguous() and torch.equal(got, dense(x, weight)))
        with self.assertRaisesRegex(ValueError, "scale layout"):
            join_int8([bank(7, 1)], (8,), npu)

    def test_packed_qsa_restarts_positions_and_keeps_per_request_tails(self):
        # Tiny CPU attention layer with real rotary, grouped causal attention
        # and final logits. Stub unrelated PLE/MoE work, not the segment logic.
        from vllm_ascend._310p.models.qwen4 import decode_ops

        pre = object.__new__(Prefill)
        pre.cfg = NS(head_dim=4, partial_rotary_factor=1., rope_parameters={"rope_theta": 10000.},
                     hc_count=4, indexer_budget=32, rms_norm_eps=1e-6)
        pre.rotary = rotary_table(pre.cfg, 40, "cpu")
        pre.device, pre.tp, pre.page_factory, pre.keep_hidden = "cpu", 1, None, True
        pre.npu = NS(npu_rms_norm=lambda x, gain, epsilon: (x * gain,))
        def mix(x, w, *, gate_slices=None):
            self.assertIsNone(gate_slices)  # TP1 stays on the original packed path.
            return x[:, :4], torch.ones(len(x), 4)

        pre._mix = mix
        pre.routers, pre.experts = [None], None
        w = {k + "_proj.weight": torch.eye(4) for k in ("k", "v", "o")}
        w["q_proj.weight"] = torch.eye(4).repeat(2, 1)
        w["q_norm.weight"] = w["k_norm.weight"] = torch.zeros(4)
        layer = NS(ple=None, hc=(None, None), attention=w, kind="attention")
        pre.weights = NS(embedding=torch.arange(64).view(16, 4).float()/32, layers=[layer],
                         mixer=None, head=torch.eye(4).chunk(2))
        rows = [[1, 2, 3], [9], [3, 4, 8, 0, 7]]
        with patch.object(decode_ops, "route", return_value=(None, None)), \
                patch.object(decode_ops, "w4_local", side_effect=lambda x, *a, **kw: torch.zeros_like(x)):
            caches, heads = pre.packed(rows)
            for i, tokens in enumerate(rows):
                single, logits = pre(tokens)
                torch.testing.assert_close(single.hidden, caches[i].hidden)
                torch.testing.assert_close(single.kv[0], caches[i].kv[0])
                torch.testing.assert_close(logits, heads[i])
                self.assertEqual(caches[i].ids.tolist(), tokens)
            altered, _ = pre.packed([[14, 14, 14], rows[1], [2, 2, 2, 2, 2]])
            torch.testing.assert_close(caches[1].hidden, altered[1].hidden)
        for bad in ([], [[], [1]], [[1]] * 9, [range(33)]):
            with self.assertRaises(ValueError):
                pre.packed(bad)
        pre.page_factory = object()
        with self.assertRaises(ValueError):
            pre.packed(rows)

    def test_packed_router_preserves_linear_shape_class_and_order(self):
        for sizes in ([1], [96], [97], [31, 65], [97, 128, 512], [176, 512]):
            self.assertIsNone(packed_router(sizes))
        with self.assertRaises(ValueError):
            packed_router([32, 0])
        weights = torch.eye(4)
        calls = []

        def linear(rows, bank):
            self.assertIs(bank, weights)
            self.assertEqual(rows.dtype, torch.float32)
            calls.append(len(rows))
            # Model a reduction that changes with M, not with neighbouring row values.
            return rows + (len(rows) > 96)

        for lengths, expected in (([31, 65, 1], [96, 1]), ([96, 97], [96, 97]),
                                  ([1, 97, 1], [1, 97, 1]),
                                  ([1, 7, 9, 54, 64, 128, 129, 800], [71, 64, 1057]),
                                  ([800, 129, 128, 64, 54, 9, 7, 1], [1057, 64, 71])):
            x = torch.arange(sum(lengths)*4).reshape(-1, 4).half()
            project = packed_router(iter(lengths))
            solo = torch.cat([t.float() + (len(t) > 96) for t in x.split(lengths)])
            with patch("torch.nn.functional.linear", side_effect=linear):
                for _ in range(2):
                    calls.clear()
                    self.assertTrue(torch.equal(project(x, weights), solo))
                    self.assertEqual(calls, expected)

    def test_logical_tp(self):
        rows = torch.arange(8192)
        for name in ("in_proj_qkv.weight", "conv1d.weight", "in_proj_qkv.weight_scale"):
            right = local_dense(name, rows, 1)
            self.assertEqual(right.tolist(), torch.cat((rows[1024:2048], rows[3072:4096], rows[6144:])).tolist())
        weight = rows.reshape(2048, 4)
        torch.testing.assert_close(local_dense("o_proj.weight", weight, 0), weight[:, :2])
        self.assertIs(local_dense("o_proj.weight_scale", rows, 0), rows)
        self.assertIs(local_dense("indexer.index_qk_proj.weight", rows, 1), rows)

    def test_experts(self):
        values = torch.arange(1024).reshape(1, -1)
        data = {"gate_up_proj": values[..., None], "gate_up_proj_scale": values.float(),
                "down_proj": values.view(1, 2, 512), "down_proj_scale": torch.ones(1, 2)}
        source = NS(get_slice=data.__getitem__, get_tensor=data.__getitem__)
        gate, scale, down, s2 = local_experts(source, "", 1)
        ref = torch.cat([values[:, 256:512], values[:, 768:]], dim=1)
        torch.testing.assert_close(gate[:, :, 0], ref)
        torch.testing.assert_close(scale, ref.float())
        torch.testing.assert_close(down, data["down_proj"][:, :, 256:])
        self.assertIs(s2, data["down_proj_scale"])
        with self.assertRaises(ValueError):
            local_experts(source, "", 2)

    def test_scale_contract_before_transfer(self):
        for bad in (torch.ones(1, 3), torch.ones(1, 2).half(), torch.full((1, 2), float("nan"))):
            with self.assertRaises(ValueError):
                int8_bank(torch.zeros(1, 2, 4, dtype=torch.int8), bad)

    def test_gdn_tail_and_rotary(self):
        for length in (1, 63, 64, 65, 255, 256, 257, 2048):
            spans = list(gdn_blocks(length))
            self.assertEqual([i for lo, hi in spans for i in range(lo, hi)], list(range(length)))
            self.assertTrue(all(hi-lo in (1, 64, 128, 192, 256) for lo, hi in spans))
            self.assertEqual(sum(hi-lo == 1 for lo, hi in spans), length % 64)
        cfg = NS(head_dim=256, partial_rotary_factor=.25, rope_parameters={"rope_theta": 10000000})
        cos, sin = rotary_table(cfg, 17, "cpu")
        self.assertEqual(tuple(cos.shape), (1, 1, 17, 64))
        torch.testing.assert_close(cos[..., :32], cos[..., 32:])
        torch.testing.assert_close(sin[0, 0, 0], torch.zeros(64).half())

    def test_config_isolation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            meta = json.dumps({"text_config": {"model_type": "raw"}}).encode()
            (root / "config.json").write_bytes(meta)
            (root / "tok.py").write_bytes(b"")
            (root / "untrusted.py").touch()
            with patch.object(config, "CONFIG_SHA", sha256(meta).hexdigest()), \
                    patch.object(config, "TOKENIZER", {"tok.py": sha256(b"").hexdigest()}):
                for tp, kwargs in ((1, dict(eco=root, extension=root / "tok.py", join_projections=True)), (2, {})):
                    with config.worker_args(root, root, **kwargs) as args:
                        self.assertIs(args["model_loader_extra_config"]["qwen4_310p"]["join_projections"], tp == 1)
                        self.assertEqual(args["tensor_parallel_size"], tp)
                        self.assertEqual(args["distributed_executor_backend"], "uni" if tp == 1 else "mp")
                        target = Path(args["model"])
                        self.assertEqual({f.name for f in target.iterdir()}, {"tok.py", "config.json"})
                        self.assertEqual(json.loads((target / "config.json").read_text())["model_type"],
                                         "qwen4_exp_text")
                    self.assertFalse(target.exists())
                self.assertEqual((root / "config.json").read_bytes(), meta)
                (root / "tok.py").write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError, "digest mismatch"), config.worker_args(root, root):
                    self.fail("corrupt tokenizer accepted")
