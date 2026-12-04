# SPDX-License-Identifier: Apache-2.0
"""Synthetic Qwen4 eager reference checks. No accelerator packages or weights."""

import unittest

import torch
import torch.nn.functional as F

from vllm_ascend._310p.models.qwen4.adapter_interface import TextStep
from vllm_ascend._310p.models.qwen4.text_blocks import BF16, GatedResidual, Gdn, Moe, _gdn_update
from vllm_ascend._310p.models.qwen4.text_qsa import Qsa


def config():
    return {
        "hidden_size": 8,
        "rms_norm_eps": 1e-6,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 3,
        "linear_value_head_dim": 2,
        "linear_conv_kernel_dim": 4,
        "head_dim": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
        "indexer_head_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "num_experts": 10,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 4,
        "shared_expert_intermediate_size": 5,
        "hc_count": 4,
        "hc_lowrank": 3,
    }


def example(shape, seed=19):
    return (torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * 0.4).to(BF16)


@torch.no_grad()
def fill_parameters(module):
    for seed, parameter in enumerate(module.parameters()):
        parameter.copy_(example(parameter.shape, seed))


def exact(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    if a.dtype in (BF16, torch.float16, torch.float32):
        bits = torch.int32 if a.dtype == torch.float32 else torch.int16
        torch.testing.assert_close(a.contiguous().view(bits), b.contiguous().view(bits), rtol=0, atol=0)


@torch.no_grad()
def naive_qsa(module, hidden, rope, positions_for_row):
    def norm(x, weight):
        x = x.float()
        return (x / (x.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
                * (1 + weight.float())).to(BF16)

    def rotate(x):
        c, s = (angle[:, None, 0].float() for angle in rope)
        a, b = x[..., 0].float(), x[..., 1].float()
        return torch.cat((torch.stack((a * c - b * s, b * c + a * s), -1).to(BF16), x[..., 2:]), -1)

    q, gate = F.linear(hidden, module.q_proj.weight).reshape(-1, 4, 16).split(8, -1)
    q = rotate(norm(q, module.q_norm.weight)).half().float().transpose(0, 1)
    k = F.linear(hidden, module.k_proj.weight).reshape(-1, 2, 8)
    k = rotate(norm(k, module.k_norm.weight)).half().float().transpose(0, 1)
    v = F.linear(hidden, module.v_proj.weight).reshape(-1, 2, 8).half().float().transpose(0, 1)
    out = []
    for row, positions in positions_for_row:
        heads = []
        for head in range(4):
            logits = k[head // 2, positions] @ q[head, row] / 8**0.5
            heads.append(logits.softmax(0) @ v[head // 2, positions])
        out.append(torch.stack(heads).to(BF16) * gate[row].sigmoid())
    return F.linear(torch.stack(out).flatten(1), module.o_proj.weight), k, v


class TextBlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, cls.threads)

    @torch.no_grad()
    def test_gdn_chunking_and_fp32_recurrence(self):
        module = Gdn(config())
        fill_parameters(module)
        hidden = example((6, 8))
        state = module.new_state()
        result = torch.cat([module.forward(hidden[i:i+3], TextStep("prefill", i, (1, 2, 3)), state)
                            for i in (0, 3)])
        steps = module.new_state()
        single = torch.cat([module.forward(x[None], TextStep("prefill" if i == 0 else "decode", i, (1,)), steps)
                            for i, x in enumerate(hidden)])
        exact(result, single)
        exact(state.conv, steps.conv)
        exact(state.recurrent, steps.recurrent)

        # Independent depthwise convolution followed by a Dk x Dv matrix reference.
        mixed = module.in_proj_qkv(hidden)
        qkv = F.conv1d(mixed.T.float()[None], module.conv1d.weight.float(), padding=3, groups=20)
        q, k, v = F.silu(qkv[0, :, :6].T.to(BF16)).split((6, 6, 8), -1)
        decay = -module.A_log.float().exp() * F.softplus(module.in_proj_a(hidden).float() + module.dt_bias)
        beta = module.in_proj_b(hidden).sigmoid().float()
        fp32_outputs = []
        reference = [torch.zeros(3, 2) for _ in range(4)]
        actual = torch.zeros(4, 2, 3)
        for i in range(6):
            query = q[i].reshape(2, 3).float()
            key = k[i].reshape(2, 3).float()
            query = (query / (query.square().sum(-1, keepdim=True) + 1e-6).sqrt()).repeat_interleave(2, 0) / 3**0.5
            key = (key / (key.square().sum(-1, keepdim=True) + 1e-6).sqrt()).repeat_interleave(2, 0)
            value = v[i].reshape(4, 2).float()
            expected = []
            for h in range(4):
                matrix = decay[i, h].exp() * reference[h]
                innovation = value[h] - key[h] @ matrix
                reference[h] = matrix + beta[i, h] * torch.outer(key[h], innovation)
                expected.append(query[h] @ reference[h])
            output, actual = _gdn_update(query, key, value, decay[i], beta[i], actual)
            # A few FP32 ulps for different reduction/operation orders; BF16 inputs are identical.
            torch.testing.assert_close(output, torch.stack(expected), rtol=2e-6, atol=2e-7)
            fp32_outputs.append(torch.stack(expected))
        torch.testing.assert_close(state.recurrent[0], torch.stack(reference).transpose(1, 2), rtol=2e-6, atol=2e-7)
        z = module.in_proj_z(hidden).reshape(6, 4, 2)
        core = torch.stack(fp32_outputs).to(BF16).float()
        norm = (core / (core.square().mean(-1, keepdim=True) + 1e-6).sqrt()).to(BF16)
        expected = module.out_proj(((norm * module.norm.weight) * F.silu(z.float())).to(BF16).flatten(1))
        exact(result, expected)

    @torch.no_grad()
    def test_qsa_below_budget_matches_causal_full_attention(self):
        module = Qsa(config())
        fill_parameters(module)
        hidden = example((19, 8))
        angles = (torch.arange(len(hidden)) * 0.21)[:, None].expand(-1, 2)
        rope = (angles.cos().to(BF16), angles.sin().to(BF16))
        state = module.new_state(len(hidden))
        state.kv.block_table[0] = torch.tensor([1, 0], dtype=torch.int32)
        actual = []
        for a, b in ((0, 3), (3, 4), (4, 19)):
            actual.append(module.forward(hidden[a:b], tuple(t[a:b] for t in rope),
                                         TextStep("prefill", a, (1,) * (b-a)), state))
        expected, keys, values = naive_qsa(module, hidden, rope, [(i, list(range(i+1))) for i in range(19)])
        torch.testing.assert_close(torch.cat(actual).float(), expected.float(), rtol=0.008, atol=3e-5)
        for pages, dense in ((state.kv.key_pages, keys), (state.kv.value_pages, values)):
            exact(torch.cat((pages[1], pages[0, :3])), dense.transpose(0, 1).half())
        self.assertEqual(state.index.compressed_keys.shape, (4, 4))

    @torch.no_grad()
    def test_qsa_above_budget_retains_main_kv_and_applies_group_selection(self):
        module = Qsa(config())
        fill_parameters(module)
        # All Q heads use feature 0; K has a fixed orthogonal component.
        index = module.indexer
        index.index_qk_proj.weight.zero_()
        index.index_qk_proj.weight[:16:4, 0] = 1
        index.index_qk_proj.weight[16, 1] = 1
        index.index_qk_proj.weight[17, 2] = 1
        index.q_layernorm.weight.zero_()
        index.k_layernorm.weight.zero_()
        hidden = example((2052, 8))
        hidden[:, [0, 1, 2]] = 1
        hidden[:4, 1] = -1  # Group 0 is the unique lowest score after compression.
        rope = (torch.ones(2052, 2, dtype=BF16), torch.zeros(2052, 2, dtype=BF16))
        state = module.new_state(len(hidden))
        state.kv.block_table[0] = state.kv.block_table[0].flip(0)
        module.forward(hidden[:2048], tuple(t[:2048] for t in rope), TextStep("prefill", 0, (1,) * 2048), state)
        tail_step = TextStep("prefill", 2048, (1, 2, 3))
        tail = module.forward(hidden[2048:2051], tuple(t[2048:2051] for t in rope), tail_step, state)
        self.assertEqual(state.index.compressed_keys.shape, (512, 4))
        last = module.forward(hidden[2051:], tuple(t[2051:] for t in rope), TextStep("decode", 2051, (4,)), state)
        expected, keys, values = naive_qsa(module, hidden, rope, [
            *((i, list(range(i+1))) for i in range(2048, 2051)), (2051, list(range(4, 2052))),
        ])
        torch.testing.assert_close(torch.cat((tail, last)).float(), expected.float(), rtol=0.008, atol=3e-5)
        for pages, dense in ((state.kv.key_pages, keys), (state.kv.value_pages, values)):
            exact(pages[state.kv.block_table[0].long()].flatten(0, 1)[:2052], dense.transpose(0, 1).half())
        self.assertEqual(state.index.compressed_keys.shape, (513, 4))
        self.assertEqual(state.index.tail.count_nonzero().item(), 0)
        with self.assertRaisesRegex(ValueError, "append starts"):
            module.append_kv(state.kv, 0, hidden.new_zeros((1, 2, 8)), hidden.new_zeros((1, 2, 8)))

    @torch.no_grad()
    def test_moe_top8_group_combine_ties_and_empty(self):
        module = Moe(config())
        fill_parameters(module)
        module.gate.weight[:2].zero_()
        hidden = torch.cat((example((3, 8)), torch.zeros(1, 8, dtype=BF16)))
        routes = module.route(hidden)
        group = module.group(hidden, routes, 0)
        output = module.combine(group, module.experts_forward(group), routes, module.shared_forward(hidden))
        expected = []
        for row, x in enumerate(hidden.split(1)):
            probs = F.linear(x, module.gate.weight)[0].float().softmax(0)
            ids = sorted(range(10), key=lambda i: (-probs[i].item(), i))[:8]
            self.assertEqual(routes.expert_ids[row].tolist(), ids)
            weights = (probs[ids] / probs[ids].sum()).to(BF16)
            exact(routes.weights[row], weights)
            accum = torch.zeros(1, 8)
            for expert, weight in sorted(zip(ids, weights), key=lambda pair: pair[0]):
                gw, uw = module.experts.gate_up_proj[expert].chunk(2)
                y = F.linear(F.silu(F.linear(x, gw)) * F.linear(x, uw), module.experts.down_proj[expert])
                accum += y.float() * weight.float()
            shared = module.shared_expert
            y = F.linear(F.silu(F.linear(x, shared.gate_proj.weight)) * F.linear(x, shared.up_proj.weight),
                         shared.down_proj.weight)
            expected.append((accum + (y * F.linear(x, module.shared_expert_gate.weight).sigmoid()).float()).to(BF16))
        exact(output, torch.cat(expected))
        all_tied = module.route(hidden[-1:])
        self.assertEqual(all_tied.expert_ids.tolist(), [list(range(8))])
        self.assertEqual(module.group(hidden[-1:], all_tied, 0).offsets.tolist(), [*range(9), 8, 8])
        self.assertEqual(module.forward(hidden[:0]).shape, (0, 8))

    @torch.no_grad()
    def test_hc_four_branch_formula(self):
        module = GatedResidual(config())
        fill_parameters(module)
        streams, block = example((2, 32)), example((2, 8), 16)
        mixed, weights = module.mix(streams)
        normalized = []
        for i, branch in enumerate(streams.split(8, -1)):
            f = branch.float()
            normalized.append((f / (f.square().mean(-1, keepdim=True) + 1e-6).sqrt()
                               * (1 + module.hc_norm.weight[i*8:(i+1)*8].float())).to(BF16))
        flat = torch.cat(normalized, -1)
        low = F.silu(F.linear(flat, module.input_mix_weight_down.weight) / 4)
        gates = F.linear(low, module.input_mix_weight_up.weight).sigmoid().split(8, -1)
        exact(mixed, (sum((x * g).float() for x, g in zip(normalized, gates)) / 4).to(BF16))
        exact(weights, 2 * (F.linear(flat, module.block_inject_weight.weight) / 4).sigmoid())
        exact(module.inject(streams, block, weights),
              torch.cat([x + block * w for x, w in zip(streams.split(8, -1), weights.split(1, -1))], -1))


if __name__ == "__main__":
    unittest.main()
