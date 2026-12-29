# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from resident import packet, parse
from tiles import spans, project_w8


class TileTest(unittest.TestCase):
    def test_range(self):
        for n in (1, 16384):
            self.assertEqual(list(spans(n)), [slice(0, n)])
        for n in (0, 81921):
            with self.assertRaises(ValueError):
                list(spans(n))
        for n in range(16385, 81921):
            offset = 0
            for part in spans(n):
                self.assertEqual(offset, part.start)
                self.assertTrue(4096 <= part.stop - offset <= 8192)
                offset = part.stop
            self.assertEqual(offset, n)

    def test_routed_rows(self):
        for n in (4096, 16384, 16385, 32769, 81920):
            x = torch.arange(n).view(n, 1)
            ids, scores = x % 8, x * 2
            ends = torch.tensor([n, n])

            def reference(rows, layer, weights, index, experts, offsets, linear, *, marker):
                self.assertEqual(offsets.tolist(), [len(rows), len(rows)])
                self.assertEqual((layer, experts, linear, marker), (1, 2, 3, 4))
                return rows + weights - index

            y = project_w8(reference, x, 1, scores, ids, 2, ends, 3, marker=4)
            self.assertTrue(torch.equal(y, x + scores - ids))
            self.assertEqual(ends.tolist(), [n, n])
            with self.assertRaises(ValueError):
                project_w8(reference, x, 1, scores[1:], ids, 2, ends, 3, marker=4)


class ContractTest(unittest.TestCase):
    def test_limits(self):
        good = dict(input="example", model="qwen4", max_output_tokens=2048, temperature=0)
        self.assertEqual(parse(good, True), ([dict(role="user", content="example")], 2048, False))
        for value in (None, 0, -1, 2049, 2.5, True):
            with self.assertRaises(ValueError):
                parse(dict(good, max_output_tokens=value), True)
        for override in (dict(temperature=1), dict(temperature=False), dict(model="qwen3"),
                         dict(stream=1), dict(tools=[]), dict(input=[]), dict(input=" "),
                         dict(input=[dict(role="assistant", content="text")])):
            with self.assertRaises(ValueError):
                parse(dict(good, **override), True)

    def test_agent_items(self):
        def item(role, kind):
            return dict(type="message", role=role, content=[dict(type=kind, text=role)])
        items = [item("system", "input_text"), item("user", "input_text"),
                 item("assistant", "output_text"), item("user", "input_text")]
        request = dict(model="qwen4", input=items, store=False, stream=True)
        messages, _, stream = parse(request, True)
        self.assertTrue(stream)
        self.assertEqual(messages, [dict(role=i["role"], content=i["role"]) for i in items])
        for override in (dict(store=True), dict(input=[item("user", "input_image")]),
                         dict(input=[item("user", "output_text")]), dict(tools=[])):
            with self.assertRaises(ValueError):
                parse(dict(request, **override), True)

    def test_truncation(self):
        reply = packet("id", True, False, "a", "length", 1, 2)
        self.assertEqual(reply["status"], "incomplete")
        self.assertEqual(reply["incomplete_details"]["reason"], "max_output_tokens")
        self.assertEqual(reply["usage"]["total_tokens"], 3)
        chat = packet("id", False, True, "a", "length", 1, 2)
        self.assertEqual(chat["choices"][0]["finish_reason"], "length")
