# SPDX-License-Identifier: Apache-2.0
"""Scalar selection oracle and speculative paged QSA cache contracts."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from vllm_ascend._310p.models.qwen4.decode_native import GdnGate, QsaPages
from vllm_ascend._310p.models.qwen4.decode_pages import (
    PagedIndex, PrefillMasks, expand_groups, gather_pages, group_mask, select_rows,
)


class PagedQsa(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(310)
        self.norm = torch.zeros(128).half()
        self.phase = torch.rand(32, 32).repeat(1, 2)
        self.rope = (self.phase.cos().half(), self.phase.sin().half())
        self.query = torch.randn(4, 8, 1, 256).half()
        self.kv = torch.randn(32, 2, 1, 256).half()
        self.raw = torch.randn(32, 128).half()
        self.proj = torch.randn(4, 640).half()

    def make(self, int8=False):
        return PagedIndex(32, 8, 1, 256, 8, self.norm, self.norm, self.rope, 1e-6, int8=int8)

    def test_top_groups_stable_tie_and_tail(self):
        q = torch.randn(32, 4, 16)
        q[18].zero_()
        keys = torch.randn(8, 16)
        ids, valid = select_rows(q, keys, torch.arange(32), 8)
        for pos in range(32):
            groups = (pos + 1) // 4
            scores = (q[pos] @ keys.T).relu().sum(0)
            top = sorted(range(groups), key=lambda i: -scores[i])[:2]
            rows = [4 * g + i for g in sorted(top) for i in range(4)]
            rows.extend(range(groups * 4, pos + 1))
            self.assertEqual(ids[pos][valid[pos]].tolist(), rows)

    def test_nonidentity_table_and_causal_denominator(self):
        page = self.make()
        page.assign(torch.tensor([1, 0, 3, 2]))
        page.seed(self.raw[:6], self.kv[:6])
        actual = page.update(self.query, self.kv[6:10], self.proj, torch.arange(6, 10))
        for i in range(4):
            k, v = self.kv[:7 + i, :, 0].unbind(1)
            scores = self.query[i, :, 0] @ k.T / 16
            expected = scores.float().softmax(-1).half() @ v
            torch.testing.assert_close(actual[i], expected.flatten(), rtol=0, atol=0)
        ids = torch.tensor([[5, 6, 7, 8, 999]])
        gathered = gather_pages(page.pages, page.table, ids, ids < 32)
        torch.testing.assert_close(gathered[0, :-1], self.kv[5:9])
        self.assertEqual(gathered[0, -1].count_nonzero(), 0)

    def test_group_mask_all_tail_lengths_and_partial_last_tile(self):
        columns = torch.arange(4093, dtype=torch.int32)
        positions = columns[-9:]
        groups = torch.stack([torch.randperm((int(p)+1)//4)[:512].sort().values for p in positions])
        mask = group_mask(groups, positions, columns)
        rows, valid = expand_groups(groups, positions)
        for i in range(len(positions)):
            self.assertEqual(columns[~mask[i]].tolist(), rows[i, valid[i]].tolist())

    def test_fused_page_route_keeps_causal_tail_and_attention(self):
        seen = []

        def lookup(cache, scales, table, picks, positions):
            seen.append((picks.shape, scales is not None))
            rows, valid = expand_groups(picks, positions)
            padded = torch.nn.functional.pad(valid, (0, 29))
            return gather_pages(cache, table, rows, valid, scales), padded[:, :valid.size(1)]

        for int8 in (False, True):
            page = self.make(int8)
            page.assign(torch.tensor([3, 2, 0, 1]))
            page.seed(self.raw[:25], self.kv[:25])
            args = (self.query, self.kv[25:29], self.proj, torch.arange(25, 29))
            expected = page.update(*args)
            page.seed(self.raw[:25], self.kv[:25])
            page.gather = lookup
            self.assertTrue(torch.equal(page.update(*args), expected))
        self.assertEqual(seen, [((4, 2), False), ((4, 2), True)])

    def test_page_lookup_binding_rejects_unsupported_layouts(self):
        native = object.__new__(QsaPages)
        calls = []
        native.submit = lambda n, key, args, *dims: calls.append((n, key, dims, args[-1].shape))
        for h in (1, 2):
            table = torch.arange(257, dtype=torch.int32)
            groups = torch.ones(2, 512, dtype=torch.int32)
            pos = torch.tensor([4094, 4095], dtype=torch.int32)
            fp = torch.empty(257, 16, 2, h, 256, dtype=torch.float16)
            self.assertTrue(native._dense_format(fp, 30))
            self.assertFalse(native._dense_format(fp, 32))
            self.assertFalse(native._dense_format(fp.flatten(0, 1), 30))
            self.assertFalse(native._dense_format(fp.transpose(0, 1), 30))
            self.assertFalse(GdnGate._dense_format(fp, 30))
            q = torch.empty_like(fp, dtype=torch.int8)
            s = torch.empty(257, 16, 2, h, 1)
            for cache, scale, name in ((fp, None, "fp16"), (q, s, "int8")):
                kv, mask = native(cache, scale, table, groups, pos)
                self.assertEqual(calls[-1], (2, f"{name}_2x{h}", (h, 257), (2, 2080)))
                self.assertEqual((kv.shape, kv.dtype), ((2, 2051, 2, h, 256), torch.float16))
                self.assertEqual((mask.shape, mask.dtype), ((2, 2051), torch.bool))
            valid = (q, s, table, groups, pos)
            for i, x in ((0, fp), (0, q[:, :, :, :, :128]), (1, None), (1, s.half()),
                         (1, s[:-1]), (2, table.long()), (2, table[1:]), (3, groups[:, 1:]),
                         (3, groups.repeat(1, 2)[:, ::2]), (4, pos[:1]), (4, pos.long())):
                with self.assertRaises(ValueError):
                    native(*valid[:i], x, *valid[i+1:])
        self.assertEqual(len(calls), 4)

    def test_shared_kv_matches_selected_rows_across_heads(self):
        for n in (17, 23, 31, 32):
            page = PagedIndex(32, 8, 2, 256, 16, self.norm, self.norm, self.rope, 1e-6)
            page.assign(torch.tensor([2, 3, 1, 0]))
            proj = torch.randn(n, 640).half()
            query = torch.randn(n, 8, 256).half()
            kv = torch.randn(n, 2, 2, 256).half()
            ref = page.prefill(query, kv, proj)
            actual = page.prefill(query, kv, proj, shared_kv=True)
            torch.testing.assert_close(actual, ref, atol=1e-3, rtol=1e-3)

    def test_prefill_reuses_only_position_masks_not_layer_picks(self):
        masks = PrefillMasks(32, "cpu")
        page = PagedIndex(32, 8, 1, 256, 16, self.norm, self.norm, self.rope, 1e-6)
        for n in (31, 31, 28, 32):
            q = torch.randn(n, 8, 256).half()
            p = torch.randn(n, 640).half()
            kv = torch.randn(n, 2, 1, 256).half()
            ref = page.prefill(q, kv, p, shared_kv=True)
            observed = page.prefill(q, kv, p, shared_kv=True, masks=masks)
            self.assertTrue(torch.equal(observed, ref))
            self.assertIs(masks.sparse(16, n)[0], masks.causal(16, n))
        self.assertEqual(set(masks.future), {(0, 16), (16, 28), (16, 31), (16, 32)})
        self.assertEqual(len(masks.index), 3)
        self.assertIs(masks.selection(16, 31, 8), masks.selection(16, 31, 8))
        self.assertIsNot(masks.selection(16, 31, 8), masks.selection(16, 31, 9))
        with self.assertRaisesRegex(ValueError, "incompatible QSA"):
            page.prefill(q, kv, p, masks=PrefillMasks(31, "cpu"))

    def test_rejected_suffix_is_overwritten(self):
        output = {}
        for int8 in (False, True):
            page = self.make(int8)
            page.assign(torch.tensor([2, 0, 3, 1]))
            for poison in (False, True):
                page.seed(self.raw[:22], self.kv[:22])
                proj, kv = self.proj.clone(), self.kv[22:26].clone()
                if poison:
                    proj[1:].mul_(-10)
                    kv[1:].mul_(-10)
                anchor = page.update(self.query, kv, proj, torch.arange(22, 26))[0]
                after = page.update(self.query, self.kv[23:27], self.proj, torch.arange(23, 27))
                out = torch.cat((anchor[None], after))
                if poison:
                    torch.testing.assert_close(out, output[int8], rtol=0, atol=0)
                else:
                    output[int8] = out
        diff = (output[True] - output[False]).float().norm()
        self.assertLess(diff / output[False].float().norm(), 0.04)

    def test_invalid_metadata_rejected(self):
        page = self.make()
        for table in ([0, 2, 2, 3], [0, 1, 2, 4], [0, 2, 3]):
            with self.assertRaises(ValueError):
                page.assign(torch.tensor(table))
        with self.assertRaises(ValueError):
            page.seed(self.raw, self.kv[:-1])
        with self.assertRaises(ValueError):
            page.update(self.query, self.kv[:4], self.proj, torch.arange(2))

    def test_prefill_matches_incremental_dense_and_sparse(self):
        page = self.make()
        page.assign(torch.tensor([2, 3, 1, 0]))
        proj = self.proj.repeat(8, 1)
        query = self.query.repeat(8, 1, 1, 1)
        expected = page.prefill(query, self.kv, proj)
        page.seed(proj[:4, -128:], self.kv[:4])
        for i in range(4, 32, 4):
            actual = page.update(self.query, self.kv[i:i + 4], self.proj, torch.arange(i, i + 4))
            # Dense prefill uses different BMM and softmax extents than padded
            # verification. Bound their FP16 rounding; sparse paths must be exact.
            torch.testing.assert_close(actual, expected[i:i + 4], atol=0,
                                       rtol=torch.finfo(actual.dtype).eps if i < 8 else 0)

    def test_tp_shares_only_logical_ids_and_keeps_uneven_tail(self):
        n = 277
        rope = [t.repeat(9, 1) for t in self.rope]
        page = PagedIndex(288, 16, 1, 256, 8, self.norm, self.norm, rope, 1e-6)
        query = self.query.repeat(70, 1, 1, 1)[:n]
        kv = torch.randn(n, 2, 1, 256).half()
        index = torch.randn(n, 640).half()
        ref = page.prefill(query, kv, index)
        local = []

        def gather(x):
            local.append(x)
            return torch.cat(local) if len(local) == 2 else torch.cat([x, x])

        masks = PrefillMasks(n, "cpu")
        page.prefill(query, kv, index, rank=0, gather=gather, masks=masks)
        page.assign(torch.arange(18).roll(5))
        actual = page.prefill(query, kv, index, rank=1, gather=gather, masks=masks)
        self.assertEqual(set(masks.index), {(8, 136, 72), (136, 264, 72), (264, 277, 72)})
        self.assertEqual([v.shape for v in local], [(128, 2)] * 2)
        torch.testing.assert_close(actual, ref, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
