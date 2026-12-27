# SPDX-License-Identifier: Apache-2.0
"""Check the math and state transitions used by the single-token 310P graph."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from vllm_ascend._310p.models.qwen4 import decode_ops as ops
from vllm_ascend._310p.models.qwen4 import decode_dense as dense
from vllm_ascend._310p.models.qwen4.decode_mtp import accept_prefix
from vllm_ascend._310p.models.qwen4.decode_graph import DecodeStep, LayerOps
from vllm_ascend._310p.models.qwen4.decode_native import (
    DecodeVector, ExpertRoute, GdnGate, GdnVector, HcNorm, RouterProjection, W8Scale, validate_rows,
)
from vllm_ascend._310p.models.qwen4.decode_bucket import DecodeBucket, batch_tokens, host_rows
from vllm_ascend._310p.models.qwen4.loader_contract import Qwen4PleHashMetadata
from vllm_ascend._310p.models.qwen4.decode_session import GreedySession
from vllm_ascend._310p.models.qwen4.decode_ple import prompt_rows


class DeviceMath(unittest.TestCase):
    def test_explicit_scale_keeps_padding_private(self):
        calls = []
        scale = object.__new__(W8Scale)

        def submit(n, key, pair, width):
            src, dst = pair
            calls.append((n, key, width, dst.numel()))
            dst[:n].copy_(src.float().abs().amax(-1) / 127.)

        scale.submit = submit
        layer = LayerOps()
        layer.npu = SimpleNamespace(npu_quant_grouped_matmul_dequant=lambda **kw: kw)
        for n, w in ((1, 512), (8, 2048), (9, 4096), (256, 256)):
            x = torch.randn(n, w).half()
            layer.row_scale = None
            original = layer._w8(x, ("weights", "scales"), "ends")
            layer.row_scale = scale
            fused = layer._w8(x, ("weights", "scales"), "ends")
            self.assertEqual(calls[-1], (n, f"scale{n}x{w}", w, (n+7)//8*8))
            self.assertEqual(fused["x_scale"].dtype, torch.float32)
            self.assertTrue(torch.equal(original.pop("x_scale"), fused.pop("x_scale")))
            self.assertEqual(fused, original)
        for bad in (x.float(), x.t(), x[:0], x[:1].flatten(), x[:, :128].contiguous(),
                    x.new_empty((257, 256)), x.clone().requires_grad_()):
            with self.assertRaises(ValueError):
                scale(bad)
        self.assertEqual(len(calls), 4)

    def test_vector_operands_and_projection_strides(self):
        native = object.__new__(DecodeVector)
        native._low, native._rotate, native._gate, native._swiglu = range(4)
        calls = []
        native.submit = lambda n, key, args, *dims, **kw: calls.append((key, n, args, dims))
        x = torch.randn(2, 8192).half()
        k = torch.randn(2, 512).half()
        angles = torch.randn(2, 1, 1, 64).half()
        gains = [torch.randn(256).half() for _ in range(2)]
        q, key = native.rotate(x, k, gains, angles, angles)
        self.assertEqual(q.shape, (2, 16, 1, 256))
        self.assertEqual(key.shape, (2, 2, 1, 256))
        ctx = torch.randn(2, 4096).half()
        self.assertEqual(ops.qsa_gate(x, ctx, native).shape, ctx.shape)
        self.assertEqual(calls[-1][:2], ("gate2", 32))
        self.assertEqual(ops.swiglu(k, native).shape, (2, 256))
        _, rows, (gate, up, out), dims = calls[-1]
        self.assertEqual((rows, dims), (2, (256, 512)))
        self.assertEqual(up.data_ptr() - gate.data_ptr(), 512)
        self.assertTrue(torch.equal(up, k[:, 256:]))
        self.assertTrue(out.is_contiguous())
        self.assertEqual(native.mix(x, x).shape, (2, 2048))
        act, control = native.low(k[:, :256].contiguous(), torch.zeros(2, 4).half())
        self.assertEqual((act.shape, control.shape), ((2, 256), (2, 4)))
        for bad in (x[:, :4096], x.float(), x.t(), x.repeat(17, 1)):
            with self.assertRaises(ValueError):
                native.rotate(bad, k, gains, angles, angles)
        with self.assertRaises(ValueError):
            native.swiglu(x)
        with self.assertRaises(ValueError):
            native.rotate(x, k, gains, angles.flatten(), angles)
        self.assertEqual(len(calls), 5)

    def test_vector_fallbacks_match_original_math(self):
        qg = torch.randn(1, 4096).half()
        ctx = torch.randn(1, 2048).half()
        gate = qg.view(1, 8, 512)[:, :, 256:].flatten(1)
        self.assertTrue(torch.equal(ops.qsa_gate(qg, ctx, object()), ctx * gate.sigmoid()))
        x = torch.randn(1, 512).half()
        self.assertTrue(torch.equal(ops.swiglu(x, object()), torch.nn.functional.silu(x[:, :256]) * x[:, 256:]))
        down, up = torch.randn(1, 4), torch.randn(8, 4)
        y, proj = torch.randn(1, 8), torch.randn(4, 8)
        for inject in (None, proj):
            mix, gate = ops.mix_streams(y, down, up, inject, None)
            expected = (y * (torch.nn.functional.silu(down/4) @ up.T).sigmoid()).view(1, 4, 2).mean(1)
            self.assertTrue(torch.equal(mix, expected))
            if inject is not None:
                self.assertTrue(torch.equal(gate, 2 * (y @ proj.T / 4).sigmoid()))
            else:
                self.assertIsNone(gate)

    def test_packed_hc_keeps_request_shape_only_for_injection(self):
        x, down = torch.randn(10, 32), torch.randn(10, 4)
        up, inject = torch.randn(32, 4), torch.randn(4, 32)
        slices = (slice(0, 3), slice(3, 4), slice(4, 10))
        linear = torch.nn.functional.linear
        calls = []

        def shape_sensitive(rows, bank):
            calls.append((len(rows), len(bank)))
            result = linear(rows, bank)
            return result + len(rows) if bank is inject else result

        with patch.object(ops.F, "linear", shape_sensitive):
            mixed, gate = ops.mix_streams(x, down, up, inject, None, gate_slices=slices)
            self.assertEqual(calls, [(10, 32), (3, 4), (1, 4), (6, 4)])
            raw = torch.cat([linear(x[s], inject) + len(x[s]) for s in slices])
            expected = 2 * (raw / 4).sigmoid()
            combined, wrong = ops.mix_streams(x, down, up, inject, None)
            self.assertTrue(torch.equal(mixed, combined))
            self.assertTrue(torch.equal(gate, expected))
            self.assertFalse(torch.equal(gate, wrong))

    def test_gdn_gate_projection_views_and_types(self):
        native = object.__new__(GdnGate)
        calls = []
        native.submit = lambda n, key, args, *dims: calls.append((n, key, dims))
        for n, h, s in ((1, 16, 6176), (4, 16, 6176), (32, 32, 32), (2, 16, 16)):
            b, a = (torch.empty(n, s).half()[:, -h:] for _ in range(2))
            bias, rate = torch.ones(h).half(), -torch.ones(h)
            beta, g = native(b, a, bias, rate)
            self.assertTrue(beta.is_contiguous() and g.is_contiguous())
            self.assertEqual((beta.shape, g.shape, beta.dtype, g.dtype), (a.shape, b.shape, b.dtype, rate.dtype))
            self.assertEqual(calls[-1], (n, f"decay{n}x{s}", (h, s)))
        for args in ((b.float(), a, bias, rate), (b, a, bias.float(), rate), (b, a, bias, rate.half()),
                     (b, a, bias[1:], rate), (b, a, bias, rate[::2]), (b, a[:1], bias, rate),
                     (b, a.repeat(1, 2)[:, ::2], bias, rate), (b[:0], a[:0], bias, rate),
                     (b.repeat(17, 1), a.repeat(17, 1), bias, rate), (b, a, bias, rate._neg_view())):
            with self.assertRaises(ValueError):
                native(*args)
        self.assertEqual(len(calls), 4)

    def test_gdn_vector_layout_and_reference_dispatch(self):
        native = object.__new__(GdnVector)
        native.output = object()
        calls = []
        native.submit = lambda n, key, args, *dims, **kw: calls.append((key, dims, kw.get("launch")))
        packed = torch.randn(4, 4096).half()
        q, k, v = ops.gdn_prepare(packed, 8, native)
        self.assertEqual([tuple(t.shape) for t in (q, k, v)], [(4, 8, 128)]*2 + [(4, 16, 128)])
        gamma = torch.randn(128).half()
        z = torch.randn(4, 6144).half()[:, 4096:]
        for x in (z, z.contiguous()):
            self.assertEqual(ops.gdn_finish(v, x, gamma, 8, native).shape, z.shape)
        self.assertEqual(calls, [("split4", (8,), None), ("finish4", (8, 6144), native.output),
                                 ("finish4", (8, 2048), native.output)])
        for rows in (2, 3):
            with self.assertRaises(ValueError):
                native.prepare(packed[:rows], 8)
            ref = ops.gdn_prepare(packed[:rows], 8, None)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(
                ref, ops.gdn_prepare(packed[:rows], 8, native), strict=True)))
        big = torch.randn(32, 4096).half()
        ref = ops.gdn_finish(big, big, gamma, 16, None)
        self.assertTrue(torch.equal(ref, ops.gdn_finish(big, big, gamma, 16, native)))
        for x in (z[:, ::2], z.float(), z[:, :128], torch.zeros(4, 2064).half()[:, :2048]):
            with self.assertRaises(ValueError):
                native.finish(v, x, gamma, 8)
        self.assertEqual(len(calls), 3)

    def test_hc_contract_and_ple_barrier(self):
        native = object.__new__(HcNorm)
        calls = []
        native.submit = lambda *v: calls.append(v)
        x = torch.randn(2, 8192).half()
        gamma = torch.randn(4, 2048).half()
        u = torch.randn(2, 2048).half()
        gate = torch.randn(2, 4).half()
        saved, norm = native(x, gamma)
        self.assertIs(saved, x)
        self.assertIs(calls[0][2][-1], norm)
        self.assertEqual(calls[0][2][2:5], (None, None, None))
        saved, norm = ops.inject_streams(x, gate, u, native, gamma)
        self.assertIs(calls[1][2][-2], saved)
        self.assertIs(calls[1][2][-1], norm)
        self.assertIsNot(saved, x)
        for binding, gain in ((native, None), (None, gamma)):
            saved, norm = ops.inject_streams(x, gate, u, binding, gain)
            self.assertIsNone(norm)
            self.assertTrue(torch.equal(saved, x + (gate[:, :, None] * u[:, None]).flatten(1)))
        for args in ((x, gamma, u), (x, gamma, None, gate), (x, gamma[:3]), (x.float(), gamma),
                     (x, gamma, u[:, :1], gate), (x, gamma, u, gate.t()), (x.repeat(17, 1), gamma),
                     (x, gamma.t()), (x[:0], gamma)):
            with self.assertRaises(ValueError):
                native(*args)
        self.assertEqual([c[1] for c in calls], ["norm2", "inject2"])

    def test_top8_merge_contract_preserves_rank_order_and_fp32(self):
        n = 3
        routed = torch.arange(24).half()[:, None].expand(-1, 2048).contiguous()
        order = torch.arange(23, -1, -1, dtype=torch.int32)
        scores = torch.arange(1, 9).float().repeat(n, 1) / 36
        shared = torch.full((n, 2048), 2., dtype=torch.half)
        gate = torch.full((n, 1), .25, dtype=torch.half)
        for ids in (None, order):
            args = (routed, ids, scores, shared, gate)
            self.assertEqual(validate_rows(*args), n)
            out = ops.combine(*args)
            values = routed if ids is None else routed[ids]
            reference = sum(values[j::8].float() * scores[:, j:j+1] for j in range(8)) + .5
            self.assertEqual(out.dtype, torch.float32)
            torch.testing.assert_close(out, reference)
            calls = []
            self.assertIs(ops.combine(*args, lambda *v: calls.append(v) or reference), reference)
            self.assertTrue(all(a is b for a, b in zip(calls[0], args, strict=True)))
        for index, bad in ((0, routed.float()), (1, order.long()), (1, order.view(n, 8)),
                           (2, scores.half()), (2, scores[:, :7]), (3, shared[::2]),
                           (4, gate.view(-1)), (4, gate.float()), (4, gate.clone().requires_grad_())):
            changed = list(args)
            changed[index] = bad
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate_rows(*changed)

    def test_grouped_w4_restores_token_and_route_slots(self):
        n = 512 + 129
        x = torch.arange(n).half().view(-1, 1)
        ids = (torch.arange(n * 8).view(n, 8).int() * 31 % 17) * 15
        ids[:, 7] = ids[:, 0]
        scores = torch.arange(1, 9).float().expand(n, -1) / 36.
        w = SimpleNamespace(routed=[(1,), (2,)], shared=torch.zeros(3, 1, 1).half(),
                            shared_gate=torch.zeros(1, 1).half())
        packed, products = [], []

        def pack(t):
            packed.append(len(t))
            return (t,) * 4

        def swiglu(t):
            self.assertLessEqual(len(t), 128)
            return (t,) * 4

        def project(t, _h, _s, _sum, stage, ends):
            self.assertEqual(ends.dtype, torch.int64)
            self.assertEqual(ends[-1], len(t))
            lengths = torch.diff(ends, prepend=ends.new_zeros(1))
            experts = torch.arange(256).repeat_interleave(lengths)
            products.append((stage, len(t)))
            return t + experts[:, None]

        stub = SimpleNamespace(pack=pack, swiglu_pack=swiglu, matmul=project)
        with patch.object(torch.ops, "qwen36_int4", stub):
            result = ops.w4_local(x, w, scores, ids, experts=torch.arange(256).int())
        self.assertEqual(packed, [512, 129])
        self.assertEqual(products, [(1, 4096), (2, 4096), (1, 1032), (2, 1032)])
        expected = ((x + 2 * ids).float() * scores).sum(-1, keepdim=True).half()
        torch.testing.assert_close(result, expected, atol=0, rtol=0)

    def test_prefill_scales_follow_routed_and_shared_inputs_only(self):
        seen = []
        layer = LayerOps()
        layer.npu = SimpleNamespace(npu_quant_grouped_matmul_dequant=lambda **kw: kw["x_scale"])
        weights = torch.zeros(256, 1)
        w = SimpleNamespace(routed=(weights, 1, weights, 2), shared=((0, 1), (0, 2)),
                            shared_gate=torch.ones(1, 2).half())

        def project(x, bank, ends, *, scale=None):
            seen.append((len(x), scale is not None))
            expected = x.float().abs().amax(-1) / 127.
            actual = layer._w8(x, bank, ends, scale=scale)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            return torch.cat([x, x], 1) if bank[1] == 1 else x

        x = torch.tensor([[0., 0.], [-.05, .125], [1., -4.], [-2., .3]]).half()
        ids = torch.tensor([[9, 0, 7, 4, 6, 8, 5, 255], [2, 9, 0, 3, 1, 4, 255, 8]]).int().repeat(2, 1)
        args = (x, w, torch.full((4, 8), .125), ids, torch.arange(256).int(), torch.tensor([4, 4]), project)
        ref = ops.w8_local(*args)
        self.assertFalse(any(flag for _, flag in seen))
        seen.clear()
        result = ops.w8_local(*args, reuse_scale=True)
        self.assertEqual(seen, [(32, True), (32, False), (4, True), (4, False)])
        torch.testing.assert_close(result, ref, atol=0, rtol=0)

    def test_w8_joint_group_keeps_shared_rows_outside_top8(self):
        # Repeated expert IDs across tokens and an active final routed expert.
        bank = torch.arange(257).float() / 256
        single = torch.tensor([1., 0.])  # The old two-group projection has a trailing empty group.
        w = SimpleNamespace(routed=(bank, 1, bank, 2), shared=((single, 1), (single, 2)),
                            shared_gate=torch.tensor([[.5, -.25]]))
        calls = []

        def project(x, params, ends):
            weights, stage = params
            calls.append((stage, len(ends), ends[-2:].tolist()))
            bias = weights.repeat_interleave(torch.diff(ends, prepend=ends.new_zeros(1)))[:, None]
            return torch.cat((x, x+bias), 1) if stage == 1 else x-bias

        planner = object.__new__(ExpertRoute)

        def submit(n, key, args):
            ids, ends, rows, order = args
            flat = ids.flatten()
            sorted_ids = flat.argsort(stable=True)
            ends.copy_(flat.bincount(minlength=256).cumsum(0))
            rows.copy_(sorted_ids // 8)
            order.copy_(sorted_ids.argsort())

        planner.submit = submit
        for n in (1, 4, 24):
            x = torch.arange(n*2).view(n, 2).float() / 16
            ids = torch.tensor([255, 1, 2, 127, 3, 91, 61, 6]).int().repeat(n, 1)
            scores = torch.rand(n, 8).softmax(-1)
            args = (x, w, scores, ids, torch.arange(256).int(), torch.tensor([n, n]), project)
            calls.clear()
            separate = ops.w8_local(*args)
            self.assertEqual(calls[0], (1, 257, [8*n, 8*n]))
            self.assertEqual(len(calls), 4)
            calls.clear()
            plan = planner.with_shared(n, "cpu", active=True)
            fused = ops.w8_local(*args, planner=plan, fuse_shared=True)
            self.assertEqual(calls, [(stage, 257, [8*n, 9*n]) for stage in (1, 2)])
            torch.testing.assert_close(fused, separate, rtol=0, atol=0)
            empty = planner.with_shared(n, "cpu", active=False)
            torch.testing.assert_close(ops.w8_local(*args, planner=empty), separate, rtol=0, atol=0)
            a, b, _ = plan(ids.flip(1))
            self.assertEqual(a[-1].item(), 9*n)
            self.assertEqual(b[8*n:].tolist(), list(range(n)))
            self.assertNotEqual(a.data_ptr(), empty(ids)[0].data_ptr())
            with self.assertRaises(ValueError):
                plan(ids.repeat(2, 1))
        w.routed = (bank[:-1], 1, bank[:-1], 2)
        with self.assertRaises(ValueError):
            ops.w8_local(*args, planner=plan, fuse_shared=True)
        with self.assertRaises(ValueError):
            planner.with_shared(32, "cpu", active=True)
        fallback = planner.with_shared(32, "cpu", active=False)
        self.assertEqual(fallback(ids[:1].repeat(32, 1))[0][-1], 256)

    def test_eco_shared_decode_packs_gate_before_up_and_preserves_experts(self):
        g = torch.Generator().manual_seed(310)
        gate, up = (torch.randn(512, 2048, generator=g).half() * .01 for _ in range(2))
        down = torch.randn(2048, 512, generator=g).half() * .01
        layer = SimpleNamespace(shared=(gate, up, down), shared_gate=torch.zeros(1, 2048).half())
        casts = []

        def cast(w, fmt):
            casts.append((w.shape, fmt))
            return w

        npu = SimpleNamespace(npu_format_cast=cast)
        packed = ops.pack_shared(layer.shared, npu)
        self.assertEqual(casts, [((1024, 2048), 29), ((2048, 512), 29)])
        self.assertTrue(torch.equal(packed[0][:512], gate) and torch.equal(packed[0][512:], up))
        for bad in ((gate.float(), up, down), (gate, up[:511], down), (gate, up, gate)):
            with self.assertRaises(ValueError):
                ops.pack_shared(bad, npu)
        x = torch.randn(2, 2048, generator=g).half()
        ids = torch.arange(16).view(2, 8)
        scores = torch.full((2, 8), .125)
        calls = []

        def vector(y):
            calls.append(y.shape)
            return ops.swiglu(y)

        with patch.object(ops, "_w4_routed", return_value=x.new_zeros(16, 2048)) as routed:
            ref = ops.w4_local(x, layer, scores, ids)
            actual = ops.w4_local(x, layer, scores, ids, packed=packed, vector=SimpleNamespace(swiglu=vector))
            self.assertEqual(routed.call_count, 2)
            with self.assertRaises(ValueError):
                ops.w4_local(x.repeat(17, 1), layer, scores, ids, packed=packed)
        self.assertEqual(calls, [(2, 1024)])
        torch.testing.assert_close(actual, ref, atol=0, rtol=0)

    def test_eco_shared_prefill_preserves_route_order_and_int4_limit(self):
        rng = torch.Generator().manual_seed(310)
        n = 273
        x = torch.randn(n, 8, generator=rng).half()
        w = SimpleNamespace(shared=torch.randn(3, 8, 8, generator=rng).half(),
                            shared_gate=torch.randn(1, 8, generator=rng).half())
        ids = torch.randint(256, (n, 8), generator=rng)
        scores = torch.rand(n, 8, generator=rng).softmax(1)

        def experts(tokens, layer, indices):
            self.assertLessEqual(indices.numel(), 128)
            return (tokens[:, None, :] + indices[:, :, None]).flatten(0, 1)

        with patch.object(ops, "_w4_routed", experts):
            actual = ops.w4_local(x, w, scores, ids)
            old = torch.cat([ops.w4_local(t, w, s, i) for t, s, i in
                             zip(x.split(16), scores.split(16), ids.split(16), strict=True)])
        torch.testing.assert_close(actual, old, rtol=0, atol=0)

    def test_stop_and_reject_never_advance_an_extra_slot(self):
        for stop, remaining, expected in (([3], 5, [3]), ([], 1, [3]), ([], 6, [3, 1])):
            committed = []
            ref = torch.eye(5)[[3, 1, 2, 0]]
            target = SimpleNamespace(width=4, tp=1, capacity=24, cfg=SimpleNamespace(ngram_size=3),
                                     seed=lambda c: None, replay=lambda *args: ref, length=9)
            draft = SimpleNamespace(target=target, seed=lambda *args: None,
                                    propose=lambda *args: torch.tensor([3, 4, 2]),
                                    commit=lambda inputs, count, rotary: committed.append(count))
            session = GreedySession(target, None, lambda *args: None, draft=draft)
            session.seed(SimpleNamespace(ids=torch.arange(9)), torch.arange(5), torch.zeros(9, 4))
            self.assertEqual(session.advance(remaining, stop_ids=stop), expected)
            self.assertEqual(committed, [len(expected)])
            self.assertEqual(session.context.tolist(), [8, 4] if len(expected) == 1 else [4, 3])
            if len(expected) == 1:
                with self.assertRaises(ValueError):
                    session.advance(1)

    def test_request_order_and_preempted_slot(self):
        batch = SimpleNamespace(has_prefill=False, num_reqs=2, num_tokens=4,
                                req_ids=["second", "first"], input_ids_cpu=torch.tensor([9, 3, 5, 1]),
                                query_start_loc_np=[0, 2, 4], num_computed_tokens_np=[14, 36])
        owners = ("first", "second")
        self.assertEqual(batch_tokens(batch, owners, [36, 14], 2).tolist(), [[5, 1], [9, 3]])
        self.assertIsNone(batch_tokens(batch, owners, [36, 13], 2))
        self.assertIsNone(batch_tokens(batch, ("first", "other"), [36, 14], 2))
        # The 310P runner only fills anchors on device; host values can be stale.
        batch.input_ids = torch.tensor([7, 3, 8, 1, -1, -1])
        batch.input_ids_cpu.zero_()
        batch.num_draft_tokens = 2
        batch.num_draft_tokens_per_req = [1, 1]
        self.assertEqual(batch_tokens(batch, owners, [36, 14], 2).tolist(), [[8, 1], [7, 3]])
        batch.num_draft_tokens_per_req = [0, 2]
        self.assertIsNone(batch_tokens(batch, owners, [36, 14], 2))
        batch.num_draft_tokens_per_req = [1, 1]
        batch.req_ids.append("first")
        self.assertIsNone(batch_tokens(batch, owners, [36, 14], 2))
        batch.req_ids.pop()
        batch.has_prefill = True
        self.assertIsNone(batch_tokens(batch, owners, [36, 14], 2))

    def test_ple_reset_and_int64(self):
        meta = Qwen4PleHashMetadata(3, 1, (11, 13, (1 << 59) + 17), (211, 223), (0, 211), 434)
        a = host_rows([4, 5], [8, 0, 9], meta, 0)
        b = host_rows([1, 5], [8, 0, 9], meta, 0)
        self.assertNotEqual(a[0][1], b[0][1])
        self.assertEqual(a[2], b[2])
        self.assertEqual(a[2], host_rows([], [9], meta, 0)[0])

    def test_prompt_hash_matches_incremental_including_overflow_and_eos(self):
        meta = Qwen4PleHashMetadata(4, 2, (11, 13, (1 << 59) + 17, (1 << 62) + 19),
                                    (211, 223, 227, 229, 233, 239), (0, 211, 434, 661, 890, 1123), 1362)
        ids = torch.randint(1, 248320, (4096,), generator=torch.Generator().manual_seed(91))
        ids[::53] = 7
        ids[1:3] = 7
        for n in (1, 256, 4096):
            ref = torch.tensor(host_rows([], ids[:n].tolist(), meta, 7))
            self.assertTrue(torch.equal(prompt_rows(ids[:n].int(), meta, 7), ref))

    def test_bucket_masks_slots_independently(self):
        bucket = object.__new__(DecodeBucket)
        rng = torch.Generator().manual_seed(142)
        for h in (1, 2):
            for width in (1, 2, 3, 4):
                bucket.width = width
                x = torch.randn(8 * width, h * 8, 1, 32, generator=rng)
                bank = torch.randn(8, 17, 2, h, 32, generator=rng)
                future = torch.arange(17) > (torch.arange(8)[:, None, None] + torch.arange(width)[:, None])
                result = bucket._attend(x, bank, future)
                ref = torch.cat([ops.attend(x[i*width:i*width+width], *bank[i].permute(1, 2, 0, 3).unbind(0),
                                            future[i]) for i in range(8)])
                torch.testing.assert_close(result, ref)

    def test_accept_requires_contiguous_prefix_and_bonus(self):
        for count, verified in enumerate(([0, 2, 3, 9], [1, 0, 3, 9], [1, 2, 0, 9], [1, 2, 3, 9]), 1):
            self.assertEqual(accept_prefix([1, 2, 3], verified), count)
        with self.assertRaises(ValueError):
            accept_prefix([1, 2], [1, 2])

    def test_commit_once_per_replay(self):
        step = object.__new__(DecodeStep)
        step.width, step.pending, step.length = 4, True, 512
        step.accepted = torch.ones(1, dtype=torch.int32)
        for invalid in (0, 5, True):
            with self.assertRaises(ValueError):
                step.commit(invalid)
        step.commit(2)
        self.assertEqual(step.length, 514)
        self.assertEqual(step.accepted.item(), 2)
        with self.assertRaises(ValueError):
            step.commit(2)

    def test_dense_w8_and_shortlist(self):
        vocab = torch.tensor([[0., 0.], [3., -1.], [2., 0.], [-1., 1.]]).half()
        q, scale = dense.symmetric_rows(vocab)
        self.assertEqual(q.dtype, torch.int8)
        self.assertTrue((scale > 0).all())
        self.assertTrue(((q.float() * scale[:, None] - vocab).abs() <= scale[:, None] / 2).all())
        ids, vals = dense.candidate_ids(torch.eye(2).half(), torch.tensor([[0., 3., 4., 1.],
                                                                         [3., 0., 1., 2.]]), vocab, 2)
        self.assertEqual(ids.tolist(), [1, 3])
        self.assertEqual(vals.tolist(), [3., 1.])

    def test_tp_greedy_exact_global_argmax_and_invalid_remote_shard(self):
        scores = torch.tensor([[1., 2., 3., 3., 1., 2., 3., 3.],
                               [1., 0., 2., 1., 2., 6., 6., 1.]])

        def check(rank):
            def gather(pair):
                other = 1 - rank
                maximum, ids = scores.chunk(2, -1)[other].max(-1)
                remote = torch.stack(((ids + 4 * other).float(), maximum), -1)
                return torch.cat((pair, remote) if not rank else (remote, pair))

            shard = dense.VocabShard(rank, 8, "cpu", gather)
            return dense.greedy_tokens(shard.greedy(scores.chunk(2, -1)[rank]))

        for rank in (0, 1):
            torch.testing.assert_close(check(rank), scores.argmax(-1))
        scores[0, 5] = float("nan")
        for rank in (0, 1):
            with self.assertRaises(ValueError):
                check(rank)
        with self.assertRaises(ValueError):
            dense.VocabShard(0, 2**24 + 2, "cpu", None)
        winner, _ = dense.local_best(torch.tensor([[1., 1., 0.]]), torch.tensor([[10, 5, 3]]))
        self.assertEqual(winner.tolist(), [5])

    def test_greedy_transport_rejects_ties_and_nonfinite(self):
        summary = dense.greedy_top2(torch.tensor([[0., 4., 1.], [4., 4., 0.], [1., -float("inf"), 0.]]))
        self.assertEqual(summary[0].tolist(), [1, 2, 1])
        self.assertEqual(summary[:, -1].tolist(), [1, 0, 0])
        logits = torch.tensor([[6., 6., 0.], [1., 3., 2.]])
        self.assertEqual(dense.greedy_tokens((logits, dense.greedy_top2(logits))).tolist(), [0, 1])
        logits[1, 0] = float("nan")
        with self.assertRaises(ValueError):
            dense.greedy_tokens((logits, dense.greedy_top2(logits)))

    def test_rotary_rounding(self):
        x = torch.randn(1, 64, generator=torch.Generator().manual_seed(17)).half()
        cos, sin = torch.tensor([.337] * 64).half(), torch.tensor([.941] * 64).half()
        y = x * cos + torch.cat((-x[:, 32:], x[:, :32]), -1) * sin
        self.assertTrue(torch.equal(ops.rotate_half(x, cos, sin), y))
        self.assertFalse(torch.equal(ops.rotate_half(x.float(), cos, sin).half(), y))

    def test_group_order_and_empty_experts(self):
        ids = torch.tensor([[255, 0, 7, 9, 8, 41, 254, 31]], dtype=torch.int32)
        probs = torch.arange(1, 9).float().view(1, 8) / 36
        ends, tokens, order = ops.grouped_routes(probs, ids, torch.arange(256))
        self.assertTrue(torch.equal(ends, ids.flatten().bincount(minlength=256).cumsum(0)))
        self.assertTrue(torch.equal(ids.flatten().sort().values[order], ids.flatten()))
        self.assertIsNone(tokens)
        with self.assertRaises(ValueError):
            ops.grouped_routes(probs, ids.expand(2, 8), torch.arange(256))

    def test_shared_experts_across_verify_rows(self):
        ids = torch.tensor([[0, 2, 4, 6, 8, 10, 11, 12], [0, 3, 4, 8, 13, 15, 9, 19]]).int()
        ends, tokens, inverse = ops.grouped_routes(ids.float(), ids, torch.arange(256))
        expected = ids.flatten().argsort(stable=True)
        self.assertTrue(torch.equal(tokens, expected // 8))
        self.assertTrue(torch.equal(expected[inverse], torch.arange(16)))
        self.assertTrue(torch.equal(ends, ids.flatten().bincount(minlength=256).cumsum(0)))

    def test_router_projection_layout_and_fp32_selection(self):
        projection = object.__new__(RouterProjection)
        w = torch.randn(256, 2048).half()
        packed = projection.pack(w)
        calls = []

        def submit(n, key, args):
            x, bank, logits = args
            self.assertTrue(bank.is_contiguous())
            self.assertEqual(logits.dtype, torch.float32)
            self.assertEqual(logits.shape, (n, 256))
            dense = bank.permute(0, 2, 1, 3).reshape(256, 2048)
            self.assertTrue(torch.equal(dense, w))
            logits.copy_(torch.nn.functional.linear(x.float(), dense.float()))
            calls.append(key)

        projection.submit = submit
        for n in (1, 2, 4, 32):
            x = torch.randn(n, 2048).half()
            expected = ops.route(x, w.float())
            for got, ref in zip(ops.route(x, packed, projection), expected, strict=True):
                self.assertTrue(torch.equal(got, ref))
        for bad in (x[:0], x.repeat(2, 1), x.float(), x[:, :2047], x.t().contiguous().t(),
                    x.clone().requires_grad_()):
            with self.assertRaises(ValueError):
                projection(bad, packed)
        for bad in (w, packed.float(), packed.transpose(2, 3)):
            with self.assertRaises(ValueError):
                projection(x, bad)
        for bad in (w.float(), w.t(), w[:128], w.clone().requires_grad_()):
            with self.assertRaises(ValueError):
                projection.pack(bad)
        self.assertEqual(calls, ["project1", "project2", "project4", "project32"])

    def test_route_planner_matches_gmm_and_merge_contracts(self):
        planner = object.__new__(ExpertRoute)
        experts = torch.arange(256)
        calls = []

        def submit(n, key, args):
            ids, ends, rows, inverse = args
            self.assertEqual((ends.dtype, rows.dtype, inverse.dtype), (torch.int64, torch.int32, torch.int32))
            self.assertEqual((len(ends), len(rows), len(inverse)), (256, 8*n, 8*n))
            calls.append(key)
            order = ids.flatten().argsort(stable=True)
            ends.copy_(ids.flatten().bincount(minlength=256).cumsum(0))
            rows.copy_(order//8)
            inverse.copy_(order.argsort())

        planner.submit = submit
        for n in (1, 4, 32):
            ids = torch.rand(n, 256).topk(8).indices.int()
            scores = torch.rand_like(ids, dtype=torch.float32)
            expected = ops.grouped_routes(scores, ids, experts)
            actual = ops.grouped_routes(scores, ids, experts, planner)
            for got, ref in zip(actual, expected, strict=True):
                self.assertTrue(got is None if ref is None else torch.equal(got, ref))
        for bad in (ids.long(), ids[:0], ids[:, :7], ids.repeat(2, 1), ids.repeat(1, 2)[:, ::2]):
            with self.assertRaises(ValueError):
                planner(bad)
        self.assertEqual(calls, ["plan1", "plan4", "plan32"])

    def test_verify_ignores_rejected_slots(self):
        rng = torch.Generator().manual_seed(2)
        q = torch.randn(4, 16, 1, 16, generator=rng)
        k, v = torch.randn(2, 2, 17, 16, generator=rng)
        future = torch.arange(17) > (torch.arange(4)[:, None] + 5)
        out = ops.attend(q, k, v, future)
        for i in range(4):
            end = 6 + i
            rows = ops.attend(q[i:i+1], k[:, :end], v[:, :end], future[i, :end])
            torch.testing.assert_close(out[i:i+1], rows)
        v[:, 7:] = 900
        torch.testing.assert_close(ops.attend(q, k, v, future)[:2], out[:2])

    def test_grouped_attention_masks_future(self):
        rng = torch.Generator().manual_seed(151)
        for h in (1, 2):
            q = torch.randn(1, h * 8, 1, 32, generator=rng)
            k, v = torch.randn(13, 2, h, 32, generator=rng).permute(1, 2, 0, 3)
            for n in (1, 7, 13):
                y = ops.attend(q, k, v, torch.arange(13) >= n)
                keys, values = (u[:, :n].repeat_interleave(8, dim=0) for u in (k, v))
                logits = q @ keys.transpose(-1, -2) / 32 ** .5
                ref = (logits.softmax(-1) @ values).reshape(1, -1)
                torch.testing.assert_close(y, ref)

    def test_ple_step_uses_current_residue(self):
        rows = torch.arange(65).view(-1, 1)
        tail = rows[:9]
        for t in range(9, len(rows)):
            window, tail = ops.ple_window(tail, rows[t:t+1], 3)
            self.assertTrue(torch.equal(window, rows[t - 9:t + 1:3]))
            self.assertTrue(torch.equal(tail, rows[t - 8:t + 1]))

    def test_rotary_leaves_tail_intact(self):
        x = torch.arange(8).view(1, 8).half()
        expected = torch.tensor([[-2, -3, 0, 1, 4, 5, 6, 7]]).half()
        torch.testing.assert_close(ops.rotate_half(x, torch.zeros(4), torch.ones(4)), expected)
        with self.assertRaises(ValueError):
            ops.rotate_half(x, torch.zeros(3), torch.ones(3))
