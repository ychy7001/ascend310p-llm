# SPDX-License-Identifier: Apache-2.0
"""CPU eager math for the Qwen4 text adapter."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .adapter_interface import ExpertGroup, GdnState, Routes, TextStep

BF16 = torch.bfloat16


def check_tensor(name: str, x: Tensor, dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    if x.device.type != "cpu" or x.dtype != dtype:
        raise TypeError(f"{name} must be CPU {dtype}, got {x.device} {x.dtype}")
    if x.shape != shape:
        raise ValueError(f"{name} shape {tuple(x.shape)} != {shape}")


def linear(in_features: int, out_features: int) -> nn.Linear:
    return nn.Linear(in_features, out_features, bias=False, dtype=BF16)


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float, group_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width, dtype=BF16))
        self.eps = eps
        self.group_size = group_size

    @torch.no_grad()
    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        grouped = x.float().unflatten(-1, (-1, self.group_size))
        normalized = grouped * (grouped.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        return (normalized.flatten(-2) * (1 + self.weight.float())).to(x.dtype)


@torch.no_grad()
def causal_depthwise(x: Tensor, history: Tensor, conv: nn.Conv1d) -> tuple[Tensor, Tensor]:
    size = history.size(1)
    joined = torch.cat((history, x.T), dim=1)
    windows = joined.unfold(1, size + 1, 1)[..., ::conv.dilation[0]]
    out = (windows.float() * conv.weight.float()).sum(-1).T.to(BF16)
    return F.silu(out), joined[:, joined.size(1) - size:].clone()


@torch.no_grad()
def _gdn_update(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor,
                recurrent: Tensor) -> tuple[Tensor, Tensor]:
    # State is [Hv, Dv, Dk], transposed relative to the upstream CPU reference.
    decayed = recurrent * g.exp()[:, None, None]
    read = (decayed * k[:, None, :]).sum(-1)
    delta = (v - read) * beta[:, None]
    recurrent = decayed + delta[:, :, None] * k[:, None, :]
    return (recurrent * q[:, None, :]).sum(-1), recurrent


class _GatedNorm(nn.Module):
    def __init__(self, width: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=BF16))
        self.eps = eps

    @torch.no_grad()
    def forward(self, x: Tensor, gate: Tensor) -> Tensor:
        x_float = x.float()
        normed = x_float * (x_float.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        return ((normed.to(BF16) * self.weight) * F.silu(gate.float())).to(BF16)


class Gdn(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config["hidden_size"]
        self.hk = config["linear_num_key_heads"]
        self.hv = config["linear_num_value_heads"]
        self.dk = config["linear_key_head_dim"]
        self.dv = config["linear_value_head_dim"]
        if self.hv % self.hk:
            raise ValueError("GDN value heads must be divisible by key heads")
        self.key_width = self.hk * self.dk
        self.value_width = self.hv * self.dv
        channels = self.key_width * 2 + self.value_width
        kernel = config["linear_conv_kernel_dim"]
        self.in_proj_qkv = linear(self.hidden_size, channels)
        self.in_proj_z = linear(self.hidden_size, self.value_width)
        self.in_proj_b = linear(self.hidden_size, self.hv)
        self.in_proj_a = linear(self.hidden_size, self.hv)
        self.conv1d = nn.Conv1d(channels, channels, kernel, groups=channels, bias=False, dtype=BF16)
        self.A_log = nn.Parameter(torch.zeros(self.hv, dtype=BF16))
        self.dt_bias = nn.Parameter(torch.ones(self.hv, dtype=BF16))
        self.norm = _GatedNorm(self.dv, config["rms_norm_eps"])
        self.out_proj = linear(self.value_width, self.hidden_size)

    def new_state(self) -> GdnState:
        return GdnState(
            torch.zeros(self.conv1d.in_channels, self.conv1d.kernel_size[0] - 1, dtype=BF16),
            torch.zeros(1, self.hv, self.dv, self.dk, dtype=torch.float32),
        )

    @torch.no_grad()
    def forward(self, hidden: Tensor, step: TextStep, state: GdnState) -> Tensor:
        check_tensor("GDN hidden", hidden, BF16, (len(step.token_ids), self.hidden_size))
        check_tensor("GDN conv", state.conv, BF16,
                     (self.conv1d.in_channels, self.conv1d.kernel_size[0] - 1))
        check_tensor("GDN recurrent", state.recurrent, torch.float32, (1, self.hv, self.dv, self.dk))
        history, recurrent = state.conv, state.recurrent[0]
        out = []
        repeat = self.hv // self.hk
        for x in hidden.split(1):
            qkv, history = causal_depthwise(self.in_proj_qkv(x), history, self.conv1d)
            q, k, v = qkv[0].split((self.key_width, self.key_width, self.value_width))
            qk = torch.stack((q.reshape(self.hk, self.dk), k.reshape(self.hk, self.dk))).half().float()
            qk = qk * (qk.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
            q, k = qk.repeat_interleave(repeat, dim=1).unbind()
            g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x)[0].float() + self.dt_bias)
            beta = self.in_proj_b(x)[0].sigmoid().half().float()
            value, recurrent = _gdn_update(q / self.dk**0.5, k, v.reshape(self.hv, self.dv).half().float(),
                                           g, beta, recurrent)
            z = self.in_proj_z(x).reshape(self.hv, self.dv)
            out.append(self.out_proj(self.norm(value.to(BF16), z).reshape(1, -1)))
        state.conv, state.recurrent = history, recurrent.unsqueeze(0)
        return torch.cat(out)


class _Experts(nn.Module):
    def __init__(self, count: int, hidden: int, width: int):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.zeros(count, 2 * width, hidden, dtype=BF16))
        self.down_proj = nn.Parameter(torch.zeros(count, hidden, width, dtype=BF16))


class _SharedExpert(nn.Module):
    def __init__(self, hidden: int, width: int):
        super().__init__()
        self.gate_proj = linear(hidden, width)
        self.up_proj = linear(hidden, width)
        self.down_proj = linear(width, hidden)

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Moe(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config["hidden_size"]
        self.num_experts = config["num_experts"]
        self.top_k = config["num_experts_per_tok"]
        self.norm_topk_prob = config.get("norm_topk_prob", True)  # Qwen4 config class default.
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError("MoE top-k must be in [1, num_experts]")
        self.gate = linear(self.hidden_size, self.num_experts)
        self.experts = _Experts(self.num_experts, self.hidden_size, config["moe_intermediate_size"])
        self.shared_expert = _SharedExpert(self.hidden_size, config["shared_expert_intermediate_size"])
        self.shared_expert_gate = linear(self.hidden_size, 1)

    @torch.no_grad()
    def route(self, hidden: Tensor) -> Routes:
        check_tensor("MoE hidden", hidden, BF16, (len(hidden), self.hidden_size))
        probs = self.gate(hidden).softmax(-1, dtype=torch.float32)
        ids = probs.argsort(dim=-1, descending=True, stable=True)[:, :self.top_k]
        weights = probs.gather(-1, ids)
        if self.norm_topk_prob:
            weights /= weights.sum(-1, keepdim=True)
        return Routes(ids.to(torch.int32), weights.to(BF16))

    @torch.no_grad()
    def group(self, hidden: Tensor, routes: Routes, ep_rank: int) -> ExpertGroup:
        if ep_rank != 0:
            raise ValueError("CPU MoE requires ep_rank=0 (EP=1)")
        check_tensor("MoE hidden", hidden, BF16, (len(hidden), self.hidden_size))
        shape = (len(hidden), self.top_k)
        check_tensor("expert IDs", routes.expert_ids, torch.int32, shape)
        check_tensor("route weights", routes.weights, BF16, shape)
        ids = routes.expert_ids.flatten().long()
        if ((ids < 0) | (ids >= self.num_experts)).any():
            raise ValueError("expert ID outside configured range")
        order = ids.argsort(stable=True)
        offsets = F.pad(ids.bincount(minlength=self.num_experts).cumsum(0, dtype=torch.int32), (1, 0))
        token, slot = order // self.top_k, order % self.top_k
        return ExpertGroup(hidden[token], offsets, token.int(), slot.int())

    @torch.no_grad()
    def experts_forward(self, group: ExpertGroup) -> Tensor:
        offsets = group.offsets.tolist()
        output = torch.empty_like(group.hidden)
        for expert, (start, stop) in enumerate(zip(offsets, offsets[1:])):
            if start != stop:
                gate, up = F.linear(group.hidden[start:stop], self.experts.gate_up_proj[expert]).chunk(2, -1)
                output[start:stop] = F.linear(F.silu(gate) * up, self.experts.down_proj[expert])
        return output

    @torch.no_grad()
    def shared_forward(self, hidden: Tensor) -> Tensor:
        return self.shared_expert_gate(hidden).sigmoid() * self.shared_expert(hidden)

    @torch.no_grad()
    def combine(self, group: ExpertGroup, expert_output: Tensor, routes: Routes, gated_shared: Tensor) -> Tensor:
        token, slot = group.token.long(), group.slot.long()
        weighted = expert_output.float() * routes.weights[token, slot].float().unsqueeze(-1)
        summed = torch.zeros_like(gated_shared, dtype=torch.float32)
        summed.index_add_(0, token, weighted)
        return (summed + gated_shared.float()).to(BF16)

    @torch.no_grad()
    def forward(self, hidden: Tensor) -> Tensor:
        routes = self.route(hidden)
        group = self.group(hidden, routes, ep_rank=0)
        return self.combine(group, self.experts_forward(group), routes, self.shared_forward(hidden))


class FinalMixer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.count = config["hc_count"]
        self.hidden_size = config["hidden_size"]
        width = self.count * self.hidden_size
        self.hc_norm = RMSNorm(width, config["rms_norm_eps"], self.hidden_size)
        self.input_mix_weight_down = linear(width, config["hc_lowrank"])
        self.input_mix_weight_up = linear(config["hc_lowrank"], width)

    @torch.no_grad()
    def _mix(self, streams: Tensor) -> Tensor:
        low = F.silu(self.input_mix_weight_down(streams) / self.count)
        weighted = self.input_mix_weight_up(low).sigmoid() * streams
        return weighted.unflatten(-1, (self.count, self.hidden_size)).mean(-2)

    @torch.no_grad()
    def mix(self, streams: Tensor) -> Tensor:
        check_tensor("HC streams", streams, BF16, (len(streams), self.count * self.hidden_size))
        return self._mix(self.hc_norm(streams))


class GatedResidual(FinalMixer):
    def __init__(self, config):
        super().__init__(config)
        self.block_inject_weight = linear(self.count * self.hidden_size, self.count)

    @torch.no_grad()
    def mix(self, streams: Tensor) -> tuple[Tensor, Tensor]:
        check_tensor("HC streams", streams, BF16, (len(streams), self.count * self.hidden_size))
        normed = self.hc_norm(streams)
        return self._mix(normed), 2 * (self.block_inject_weight(normed) / self.count).sigmoid()

    @torch.no_grad()
    def inject(self, streams: Tensor, block_output: Tensor, weights: Tensor) -> Tensor:
        return streams + (block_output[:, None, :] * weights[:, :, None]).flatten(1)
