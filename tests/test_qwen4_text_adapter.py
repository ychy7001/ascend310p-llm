# SPDX-License-Identifier: Apache-2.0
"""Synthetic Qwen4 eager reference checks. No accelerator packages or weights."""

import unittest

import torch
import torch.nn.functional as F

from vllm_ascend._310p.models.qwen4.adapter_interface import TextStep
from vllm_ascend._310p.models.qwen4.adapter_interface import PleState
from vllm_ascend._310p.models.qwen4.text_blocks import BF16, GatedResidual, Gdn, Moe, _gdn_update
from vllm_ascend._310p.models.qwen4.text_adapter import Ple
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
        "partial_rotary_factor": 0.5,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rope_parameters": {"partial_rotary_factor": 0.5, "rope_theta": 10000000, "rope_type": "default"},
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


class FakePleTable:
    def __init__(self):
        self.rows = []

    def lookup_row(self, row):
        self.rows.append(row)
        return torch.tensor([row % 127 / 127, (row + 1) % 127 / 127], dtype=BF16).view(torch.uint8).numpy().tobytes()


class ConstantPle(torch.nn.Module):
    def __init__(self, delta):
        super().__init__()
        self.delta = delta

    def forward(self, streams, step, state):
        return self.delta


class CaptureHC(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def mix(self, streams):
        self.inputs.append(streams.clone())
        return streams[:, :8], torch.zeros(len(streams), 4, dtype=BF16)

    def inject(self, streams, output, weights):
        return streams


def ple_config():
    result = config()
    result.update({
        "vocab_size": 32,
        "eos_token_id": 2,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 100,
        "make_ngram_vocab_size_divisible_by": 16,
        "split_ngram_parts": 2,
        "ple_embed_dim": 32,
        "ple_conv_kernel_size": 4,
        "ple_layer_ids": [2],
    })
    return result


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
        cos, sin = (angle[:, None].float() for angle in rope)
        prefix, rest = x[..., :4], x[..., 4:]
        a, b = prefix[..., :2].float(), prefix[..., 2:].float()
        rotated = torch.cat((-b, a), -1)
        return torch.cat(((prefix.float() * cos + rotated * sin).to(BF16), rest), -1)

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
        angles = (torch.arange(len(hidden)) * 0.21)[:, None].expand(-1, 4)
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
    def test_qsa_rejects_negative_and_malformed_page_tables(self):
        module = Qsa(config())
        state = module.new_state(32)
        key = torch.zeros(1, 2, 8, dtype=BF16)
        with self.assertRaisesRegex(ValueError, "invalid block table"):
            state.kv.block_table[0, 0] = -1
            module.append_kv(state.kv, 0, key, key)
        state = module.new_state(32)
        state.kv.block_table = torch.zeros((1, 2), dtype=torch.int64)
        with self.assertRaisesRegex(TypeError, "CPU int32"):
            module.append_kv(state.kv, 0, key, key)
        state = module.new_state(32)
        state.kv.block_table = torch.tensor([0, 1], dtype=torch.int32)
        with self.assertRaisesRegex(TypeError, "CPU int32"):
            module.append_kv(state.kv, 0, key, key)

    @torch.no_grad()
    def test_ple_layer1_eos_history_and_atomic_state_validation(self):
        cfg = ple_config()
        table = FakePleTable()
        module = Ple(cfg, table)
        parameter_name = "model.language_model.layers.1.ple.key_proj.weight"
        replacement = torch.full_like(module.key_proj.weight, 0.125)
        module.bind_checkpoint_tensor(parameter_name, replacement)
        exact(module.key_proj.weight, replacement)
        multipliers = torch.tensor(module.metadata.multipliers, dtype=torch.int64)
        module.bind_checkpoint_tensor("model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
                                     multipliers)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            module.bind_checkpoint_tensor("model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
                                         multipliers + 1)
        with self.assertRaisesRegex(ValueError, "not a dense parameter"):
            module.bind_checkpoint_tensor(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                torch.zeros(1, 2, dtype=BF16))
        with self.assertRaisesRegex(ValueError, "not configured for PLE"):
            module.bind_checkpoint_tensor("model.language_model.layers.0.ple.key_proj.weight", replacement)
        state = PleState((2, 2), torch.zeros(32, 9, dtype=BF16))
        streams = example((2, 32))
        delta = module(streams, TextStep("prefill", 0, (5, 2)), state)
        self.assertEqual(delta.shape, streams.shape)
        self.assertEqual(state.previous_ids, (2, 2))
        self.assertEqual(tuple(name for name in module.state_dict() if name.startswith("key_proj")),
                         ("key_proj.weight",))
        expected_table = FakePleTable()
        expected = module.lookup((5, 2), (2, 2), module.metadata, expected_table)
        self.assertEqual(tuple(table.rows), tuple(expected_table.rows))
        first = module.lookup((5,), (2, 2), module.metadata, FakePleTable())
        eos = module.lookup((2,), (2, 2), module.metadata, FakePleTable())
        exact(expected[0], first[0])
        exact(expected[1], eos[0])
        self.assertEqual(len(table.rows), 32)
        self.assertEqual(module.lookup((7,), (2, 2), module.metadata, table).shape, (1, 32))
        with self.assertRaisesRegex(ValueError, "at least one"):
            module.lookup((), (2, 2), module.metadata, table)
        with self.assertRaisesRegex(ValueError, "outside vocabulary"):
            module.lookup((32,), (2, 2), module.metadata, table)
        with self.assertRaisesRegex(ValueError, "outside vocabulary"):
            module.lookup((4,), (2, 32), module.metadata, table)

        invalid = PleState((5, 6), torch.zeros(32, 8, dtype=BF16))
        before_ids, before_conv = invalid.previous_ids, invalid.conv.clone()
        with self.assertRaisesRegex(ValueError, "PLE conv shape"):
            module(streams[:1], TextStep("prefill", 0, (7,)), invalid)
        self.assertEqual(invalid.previous_ids, before_ids)
        exact(invalid.conv, before_conv)

    def test_ple_rejects_non_layer1_and_model_requires_ple_table(self):
        cfg = ple_config()
        ple = Ple(cfg, FakePleTable())
        from vllm_ascend._310p.models.qwen4.text_adapter import DecoderLayer, Qwen4Moe
        cfg.update({"layer_types": ["linear_attention", "linear_attention"], "num_hidden_layers": 2})
        layer0 = DecoderLayer(cfg, 0, None)
        state = layer0.new_state(16)
        with self.assertRaisesRegex(ValueError, "only valid"):
            layer0(example((1, 32)), None, TextStep("prefill", 0, (1,)), state, PleState((2, 2), torch.zeros(32, 9, dtype=BF16)))
        with self.assertRaisesRegex(RuntimeError, "PLE table is required"):
            Qwen4Moe(cfg)
        self.assertIsNotNone(ple)

    @torch.no_grad()
    def test_ple_delta_precedes_attention_hc_mix(self):
        from vllm_ascend._310p.models.qwen4.text_adapter import DecoderLayer
        cfg = config()
        cfg.update({"layer_types": ["linear_attention", "linear_attention"], "num_hidden_layers": 2})
        layer = DecoderLayer(cfg, 1, ConstantPle(torch.full((1, 32), 0.25, dtype=BF16)))
        capture = CaptureHC()
        layer.attn_hyper_connection = capture
        layer.mlp_hyper_connection = CaptureHC()
        layer.mlp = torch.nn.Identity()
        streams = example((1, 32))
        state = layer.new_state(8)
        ple_state = PleState((2, 2), torch.zeros(32, 9, dtype=BF16))
        layer(streams, None, TextStep("prefill", 0, (4,)), state, ple_state)
        exact(capture.inputs[0], streams + 0.25)

    @torch.no_grad()
    def test_request_state_chunk_decode_determinism_and_failures(self):
        from vllm_ascend._310p.models.qwen4.text_adapter import DecoderLayer, Qwen4Moe, _rope
        cfg = config()
        cfg.update({"vocab_size": 32, "eos_token_id": 2, "num_hidden_layers": 2,
                    "layer_types": ["linear_attention", "linear_attention"], "ple_layer_ids": []})
        torch.manual_seed(203)
        model = Qwen4Moe(cfg)
        rope_cos, rope_sin = _rope(cfg, 2, 1)
        angle = torch.tensor(2.0)
        inv = torch.tensor([1.0, 10_000_000.0 ** (-2 / 4)])
        expected_angles = angle * inv
        expected_cos = torch.cat((expected_angles.cos(), expected_angles.cos())).to(BF16)
        expected_sin = torch.cat((expected_angles.sin(), expected_angles.sin())).to(BF16)
        exact(rope_cos[0], expected_cos)
        exact(rope_sin[0], expected_sin)
        ids = (4, 5, 6, 7)
        whole_state, split_state, repeat_state = (model.new_request_state(8) for _ in range(3))
        whole = model(TextStep("prefill", 0, ids), whole_state)
        first = model(TextStep("prefill", 0, ids[:3]), split_state)
        last = model(TextStep("decode", 3, ids[3:]), split_state)
        repeated = model(TextStep("prefill", 0, ids), repeat_state)
        torch.testing.assert_close(torch.cat((first, last)).float(), whole.float(), rtol=0, atol=0)
        exact(whole, repeated)
        self.assertEqual(whole_state.length, len(ids))
        self.assertEqual(split_state.length, len(ids))
        exact(whole_state.layers[0].recurrent, repeat_state.layers[0].recurrent)
        self.assertEqual(model.compute_logits(whole).shape, (len(ids), 32))

        with self.assertRaisesRegex(TypeError, "CPU torch.bfloat16"):
            model.compute_logits(whole.float())
        with self.assertRaisesRegex(ValueError, "TP=1 and EP=1"):
            Qwen4Moe(cfg, tp_world_size=2)
        with self.assertRaisesRegex(ValueError, "TP=1 and EP=1"):
            Qwen4Moe(cfg, ep_world_size=2)
        with self.assertRaisesRegex(ValueError, "outside configured"):
            DecoderLayer(cfg, 2, None)
        with self.assertRaisesRegex(ValueError, "starts at"):
            model(TextStep("decode", 1, (8,)), model.new_request_state(8))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            model(TextStep("decode", 4, (8, 9)), whole_state)

        ple_cfg = ple_config()
        ple_cfg.update({"num_hidden_layers": 2, "layer_types": ["linear_attention", "linear_attention"]})
        ple_model = Qwen4Moe(ple_cfg, FakePleTable())
        self.assertFalse(any(name.startswith("ple.") for name in ple_model.state_dict()))
        self.assertTrue(any(name.startswith("layers.1.ple.key_proj") for name in ple_model.state_dict()))
        whole_ple = ple_model.new_request_state(8)
        chunk_ple = ple_model.new_request_state(8)
        expected = ple_model(TextStep("prefill", 0, (4, 5, 2)), whole_ple)
        part_a = ple_model(TextStep("prefill", 0, (4, 5)), chunk_ple)
        part_b = ple_model(TextStep("decode", 2, (2,)), chunk_ple)
        torch.testing.assert_close(torch.cat((part_a, part_b)).float(), expected.float(), rtol=0, atol=0)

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
        rope = (torch.ones(2052, 4, dtype=BF16), torch.zeros(2052, 4, dtype=BF16))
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
