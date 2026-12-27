# SPDX-License-Identifier: Apache-2.0
"""Optional current-stream decode bindings to ascend-310p-kernels."""
import ctypes
import os
from pathlib import Path

import torch


def validate_rows(routed, order, scores, shared, gate, *, limit=32):
    n = len(scores)
    if not 1 <= n <= limit or scores.shape != (n, 8):
        raise ValueError(f"expected 1..{limit} Top8 rows")
    specs = [(routed, torch.float16, (n * 8, 2048)), (scores, torch.float32, (n, 8)),
             (shared, torch.float16, (n, 2048)), (gate, torch.float16, (n, 1))]
    if order is not None:
        specs.append((order, torch.int32, (n * 8,)))
    for x, dtype, shape in specs:
        if (x.dtype != dtype or x.device != scores.device or x.shape != shape or x.is_neg()
                or not x.is_contiguous() or x.requires_grad):
            raise ValueError(f"expected contiguous {dtype} {shape}, got {x.dtype} {tuple(x.shape)}")
    return n


class _Binding:
    """Submit on the current stream during prefill or capture, never during replay."""

    def __init__(self, directory, library, device_lib, symbol, pointers=6, scalars=1):
        if os.environ.get("TASK_QUEUE_ENABLE") != "0":
            raise ValueError("set TASK_QUEUE_ENABLE=0 before enabling native decode kernels")
        root = Path(directory).resolve(strict=True)
        for filename in (library, device_lib):
            if not (root / filename).is_file():
                raise FileNotFoundError(root / filename)
        self.library = ctypes.CDLL(str(root / library))
        self.launch = self._symbol(symbol, pointers, scalars)
        self.calls = {}

    def _symbol(self, name, pointers, scalars):
        fn = getattr(self.library, name)
        fn.argtypes = [ctypes.c_void_p] * (1 + pointers) + [ctypes.c_int64] * scalars
        fn.restype = ctypes.c_int32
        return fn

    @staticmethod
    def _dense_format(t, fmt):
        return fmt in (0, 2)

    def submit(self, n, key, args, *dims, launch=None):
        import torch_npu

        device = args[0].device
        if device.type != "npu" or torch.npu.current_device() != device.index:
            raise ValueError("native inputs must be on the worker's current NPU")
        for t in args:
            if t is not None:
                fmt = torch_npu.get_npu_format(t)
                if not self._dense_format(t, fmt):
                    raise ValueError(f"{key}: unsupported physical format {fmt} for {tuple(t.shape)}")
        stream = torch.npu.current_stream(device)
        fn = self.launch if launch is None else launch
        rc = fn(stream.npu_stream, *(t.data_ptr() if t is not None else None for t in args), n, *dims)
        if rc:
            raise RuntimeError(f"{fn.__name__} returned {rc}")
        self.calls[key] = self.calls.get(key, 0) + 1


class W4Expand(_Binding):
    """Reuse two NZ workspaces across successive layers on the prefill stream."""

    def __init__(self, directory, layers, *, cache_layers=0):
        import torch_npu

        if type(cache_layers) is not int or not 0 <= cache_layers <= min(12, len(layers)):
            raise ValueError("cache at most 12 W4 layers")
        super().__init__(directory, "libw4_expand.so", "libexpand_device.so", "w4_expand_n16_v1", 2, 3)
        self.banks = {}
        self.scales = {}
        self.cached = {}
        self.stream = None
        for layer in layers:
            for bank, (n, k) in zip(layer.routed, ((1024, 2048), (2048, 512)), strict=True):
                weight, scale, offset, _ = bank
                if (weight.shape != (256, n, k//2) or weight.dtype != torch.int8 or not weight.is_contiguous()
                        or weight.is_neg() or weight.device.type != "npu" or weight.device.index != torch.npu.current_device()
                        or torch_npu.get_npu_format(weight) not in (0, 2)):
                    raise ValueError("expected a dense N16_G128 bank on the worker NPU")
                self.scales[weight] = self.channel_scale(scale, offset, n, k).to(weight.device)
                if n not in self.banks:
                    self.banks[n] = torch_npu.npu_format_cast(weight.new_empty(256, n, k), 29)
        if cache_layers:
            # Keep the original INT4 banks for decode. Only the immutable NZ
            # prefixes may outlive one prefill, never the rolling workspaces.
            for layer in layers[:cache_layers]:
                for weight, *_ in layer.routed:
                    e, n, half_k = weight.shape
                    dst = torch_npu.npu_format_cast(weight.new_empty(e, n, half_k*2), 29)
                    self.cached[weight] = dst
                    self.submit(e, f"init{n}", (weight, dst), n, half_k*2)
            torch.npu.current_stream().synchronize()

    @staticmethod
    def channel_scale(scale, offset, n, k):
        if any(t.dtype != torch.float16 or t.shape != (256, n, k//128) or not t.is_contiguous()
               for t in (scale, offset)):
            raise ValueError("expected N16_G128 FP16 metadata")
        s = scale.cpu().view(256, n//16, k//128, 16)
        if (offset.cpu().count_nonzero() or not (torch.isfinite(s) & (s > 0)).all()
                or not torch.equal(s, s[:, :, :1].expand_as(s))):
            raise ValueError("expanded W4 requires symmetric per-channel Eco weights")
        return s[:, :, 0].reshape(256, n).float().contiguous()

    def _dense_format(self, t, fmt):
        return fmt in (0, 2) if t in self.scales else fmt == 29

    def __call__(self, weight):
        scale = self.scales[weight]
        e, n, half_k = weight.shape
        stream = torch.npu.current_stream(weight.device).npu_stream
        if self.stream is not None and stream != self.stream:
            raise RuntimeError("W4 prefill workspaces must stay on one stream")
        self.stream = stream
        if weight in self.cached:
            key = f"cached{n}"
            self.calls[key] = self.calls.get(key, 0) + 1
            return self.cached[weight], scale
        dst = self.banks[n]
        self.submit(e, str(n), (weight, dst), n, 2*half_k)
        return dst, scale


class CausalFour(_Binding):
    """Four FP32 taps with SiLU, for GDN prefill and dilated PLE."""

    def __init__(self, directory):
        super().__init__(directory, "libcausal_four.so", "libcausal_device.so", "causal_four_v1", 5, 4)

    def __call__(self, x, taps, *, dilation, history=None):
        if (x.ndim != 2 or x.size(1) not in (4096, 8192) or taps.shape != (4, x.size(1))
                or dilation not in (1, 3) or (dilation == 3 and x.size(1) != 8192)):
            raise ValueError("expected GDN or PLE four-tap convolution")
        for t in (x, taps, history):
            if t is not None and (t.dtype != torch.float16 or t.device != x.device or t.is_neg()
                                  or not t.is_contiguous() or t.requires_grad):
                raise ValueError("expected contiguous FP16 convolution inputs on the same device")
        n, c = x.shape
        if history is None:
            if not 1 <= n <= 4096:
                raise ValueError("expected a single prefill sequence of 1..4096 tokens")
            b = 1
            state = x.new_empty(1, 4, c) if dilation == 1 else None
            key = f"gdn{c}" if dilation == 1 else "ple"
        else:
            if (dilation != 3 or history.ndim != 3 or history.shape[1:] != (9, c)
                    or len(history) not in (1, 2, 4, 8) or n % len(history) or not 1 <= n//len(history) <= 4):
                raise ValueError("expected nine PLE history rows per slot, 1..4 tokens per slot")
            b = len(history)
            state = x.new_empty(n, 9, c)
            key = f"step{b}x{n//b}"
        y = torch.empty_like(x)
        self.submit(n//b, key, (x, taps, history, y, state), c, dilation, b)
        return y, state


class PrefillScale(_Binding):
    """Long prefill scale; the last DMA writes a whole block of eight FP32 lanes."""

    def __init__(self, directory):
        super().__init__(directory, "libprefill_scale.so", "libprefill_scale_device.so", "prefill_scale_v1", 2, 2)

    def __call__(self, x):
        if (x.ndim != 2 or not 4096 <= len(x) <= 16384 or x.shape[1] not in (256, 2048, 4096)
                or x.dtype != torch.float16 or not x.is_contiguous() or x.is_neg() or x.requires_grad):
            raise ValueError("expected FP16 long projection rows")
        n, d = x.shape
        out = x.new_empty((n+7)//8*8, dtype=torch.float32)
        self.submit(n, f"scale{n}x{d}", (x, out), d)
        return out[:n]


class PrefillSwiglu(_Binding):
    """Top8 routed projection: preserve both FP16 rounding points before FP32 scaling."""

    def __init__(self, directory):
        super().__init__(directory, "libswiglu_scale.so", "libswiglu_scale_device.so", "swiglu_scale_v1", 3, 2)

    def __call__(self, x):
        if (x.ndim != 2 or x.shape[1] not in (512, 1024) or not 8 <= len(x) <= 131072 or len(x) % 8
                or x.dtype != torch.float16 or not x.is_contiguous() or x.is_neg() or x.requires_grad):
            raise ValueError("expected contiguous FP16 Top8 rows and 256/512 gate-up pairs")
        n, d = len(x), x.shape[1] // 2
        out, scale = x.new_empty(n, d), x.new_empty(n, dtype=torch.float32)
        self.submit(n, f"swiglu{n}x{d}", (x, out, scale), d)
        return out, scale


class W8Scale(_Binding):
    """Explicit per-token scale for the FP16 inputs of the 310P INT8 GMM."""

    def __init__(self, directory):
        super().__init__(directory, "libw8_scale.so", "libscale_device.so", "w8_scale_v1", 2, 2)

    def __call__(self, x):
        if (x.ndim != 2 or not 1 <= len(x) <= 256 or x.size(1) not in (256, 512, 2048, 4096)
                or x.dtype != torch.float16 or not x.is_contiguous() or x.is_neg() or x.requires_grad):
            raise ValueError("expected a dense FP16 decode projection input")
        rows, width = x.shape
        padded = x.new_empty(((rows+7)//8*8,), dtype=torch.float32)
        self.submit(rows, f"scale{rows}x{width}", (x, padded), width)
        return padded[:rows]


class RouterProjection(_Binding):
    """Prepack once per target layer; keep FP32 logits through Top8."""

    def __init__(self, directory):
        super().__init__(directory, "libmoe_router.so", "librouter_device.so", "moe_router_256_v1", 3)

    @staticmethod
    def pack(weight):
        if (weight.device.type != "cpu" or weight.dtype != torch.float16 or weight.requires_grad
                or weight.shape != (256, 2048) or weight.is_neg()):
            raise ValueError("expected CPU FP16 router [256,2048]")
        return weight.reshape(16, 16, 128, 16).transpose(1, 2).contiguous()

    def __call__(self, x, packed):
        if (x.ndim != 2 or not 1 <= len(x) <= 32 or x.shape[1] != 2048
                or packed.shape != (16, 128, 16, 16) or x.device != packed.device):
            raise ValueError("expected 1..32 rows and a packed router on the same device")
        for t in (x, packed):
            if t.dtype != torch.float16 or not t.is_contiguous() or t.is_neg() or t.requires_grad:
                raise ValueError("expected contiguous inference-only FP16 router operands")
        logits = x.new_empty((len(x), 256), dtype=torch.float32)
        self.submit(len(x), f"project{len(x)}", (x, packed, logits))
        return logits


class ExpertRoute(_Binding):
    def __init__(self, directory):
        super().__init__(directory, "libmoe_route.so", "libroute_device.so", "moe_route_256_v1", 4)

    @staticmethod
    def _validate(ids):
        if (ids.ndim != 2 or ids.shape[1] != 8 or not 1 <= len(ids) <= 32
                or ids.dtype != torch.int32 or not ids.is_contiguous() or ids.is_neg()):
            raise ValueError("expected 1..32 dense INT32 Top8 rows")

    def __call__(self, ids):
        self._validate(ids)
        n = len(ids)
        ends = ids.new_empty(256, dtype=torch.int64)
        rows, order = ids.new_empty(n*8), ids.new_empty(n*8)
        self.submit(n, f"plan{n}", (ids, ends, rows, order))
        return ends, None if n == 1 else rows, order

    def with_shared(self, n, device, *, active):
        """Private scratch for one same-stream graph. Only the Top8 prefix changes."""
        if not 1 <= n <= (24 if active else 32):
            raise ValueError("unsupported shared route shape")
        count = (9 if active else 8)*n
        ends = torch.full((257,), count, dtype=torch.int64, device=device)
        rows = torch.empty(count, dtype=torch.int32, device=device)
        if active:
            rows[8*n:].copy_(torch.arange(n, device=device, dtype=torch.int32))
        inverse = torch.empty(8*n, dtype=torch.int32, device=device)
        outputs = ends[:256], rows[:8*n], inverse

        def plan(ids):
            self._validate(ids)
            if len(ids) != n:
                raise ValueError("shared route graph size mismatch")
            self.submit(n, f"plan{count//n}x{n}", (ids, *outputs))
            return ends, rows, inverse

        return plan


class ExpertMerge(_Binding):
    symbol = "moe_merge_2048_v1"
    limit = 32

    def __init__(self, directory):
        super().__init__(directory, "libmoe_merge.so", "libmerge_device.so", self.symbol)

    def __call__(self, routed, order, scores, shared, gate):
        args = (routed, order, scores, shared, gate)
        n = validate_rows(*args, limit=self.limit)
        dst = torch.empty((n, 2048), device=scores.device, dtype=torch.float32)
        self.submit(n, ("indexed" if order is not None else "direct") + str(n), (*args, dst))
        return dst


class PrefillMerge(ExpertMerge):
    symbol = "moe_merge_prefill_2048_v1"
    limit = 16384


class HcNorm(_Binding):
    limits = (1, 32)

    def __init__(self, directory):
        super().__init__(directory, "libhc_norm.so", "libhc_device.so", "hc_norm_2048_v1")

    def __call__(self, x, gamma, update=None, gate=None):
        n = len(x)
        if (not self.limits[0] <= n <= self.limits[1] or x.shape != (n, 8192) or gamma.numel() != 8192
                or (update is None) != (gate is None)
                or (update is not None and (update.shape != (n, 2048) or gate.shape != (n, 4)))):
            raise ValueError("expected four 2048-channel HC streams")
        for v in (x, gamma, update, gate):
            if v is not None and (v.dtype != torch.float16 or v.device != x.device or not v.is_contiguous()
                                  or v.is_neg() or v.requires_grad):
                raise ValueError("expected contiguous inference-only FP16 HC operands")
        normalized = torch.empty_like(x)
        saved = torch.empty_like(x) if update is not None else None
        self.submit(n, ("inject" if saved is not None else "norm") + str(n),
                    (x, gamma, update, gate, saved, normalized))
        return x if saved is None else saved, normalized


class PrefillHC(HcNorm):
    """Row-parallel HC for the full prefill, not the final per-request head."""
    limits = (8, 4096)

    def __init__(self, directory):
        _Binding.__init__(self, directory, "libprefill_hc.so", "libhcrow_device.so", "prefill_hc_norm_v1")
        self.mixer = self._symbol("prefill_hc_mix_v1", 3, 1)

    def mix(self, x, logits):
        n = len(x)
        if (not self.limits[0] <= n <= self.limits[1] or x.shape != (n, 8192) or logits.shape != x.shape
                or any(t.device != x.device or t.dtype != torch.float16 or t.requires_grad
                       or t.is_neg() or not t.is_contiguous() for t in (x, logits))):
            raise ValueError("expected matching contiguous FP16 HC streams and logits")
        out = x.new_empty(n, 2048)
        self.submit(n, f"mix{n}", (x, logits, out), launch=self.mixer)
        return out


class SegmentedPrefillHC(PrefillHC):
    """Split long prompts without padding or changing the HC reduction order."""
    limits = (8, 81920)

    def submit(self, n, key, args, *, launch=None):
        if not self.limits[0] <= n <= self.limits[1]:
            raise ValueError("invalid HC row count")
        lo = 0
        while lo < n:
            hi = min(n, lo + PrefillHC.limits[1])
            # Borrow an aligned block so the final launch has at least eight rows.
            if 0 < n - hi < PrefillHC.limits[0]:
                hi -= 16
            # Norm's gain is shared; mix has only row-wise operands.
            part = tuple(t if t is None or (launch is None and i == 1) else t[lo:hi]
                         for i, t in enumerate(args))
            super().submit(hi - lo, key, part, launch=launch)
            lo = hi


class GdnVector(_Binding):
    """Only the vectors immediately before and after the existing recurrent op."""

    def __init__(self, directory):
        super().__init__(directory, "libgdn_vector.so", "libgdn_device.so", "gdn_prepare_128_v1", 4, 2)
        self.output = self._symbol("gdn_finish_128_v1", 4, 3)

    @staticmethod
    def _check(x, heads, channels):
        if (not 1 <= len(x) <= 32 or heads not in (8, 16) or x.numel() != len(x)*heads*channels
                or not x.is_contiguous() or x.is_neg() or x.requires_grad or x.dtype != torch.float16):
            raise ValueError("expected contiguous FP16 GDN rows")
        return len(x)

    def prepare(self, x, heads):
        n = self._check(x, heads, 512)
        if n*heads in (16, 24):
            raise ValueError("use the original small-row reduction")
        outputs = tuple(x.new_empty((n, h, 128)) for h in (heads, heads, 2*heads))
        self.submit(n, f"split{n}", (x, *outputs), heads)
        return outputs

    def finish(self, core, z, gamma, heads):
        n = self._check(core, heads, 256)
        for x in (z, gamma):
            if x.device != core.device or x.dtype != torch.float16 or x.is_neg() or x.requires_grad:
                raise ValueError("expected FP16 GDN output operands")
        if (gamma.numel() != 128 or not gamma.is_contiguous() or z.shape != (n, heads*256)
                or z.stride(1) != 1 or z.stride(0) not in (heads*256, heads*768)):
            raise ValueError("invalid GDN gain or Z layout")
        dst = core.new_empty(z.shape)
        self.submit(n, f"finish{n}", (core, z, gamma, dst), heads, z.stride(0), launch=self.output)
        return dst


class PrefillGdn(_Binding):
    """Dense, single-request vectors only. No WY or recurrent state operands."""

    def __init__(self, directory):
        super().__init__(directory, "libgdn_prefill.so", "libgdn_prefill_device.so", "gdn_prefill_128_v1", 4, 3)

    @staticmethod
    def _check(n, heads, first, *rest):
        if not 128 <= n <= 16384 or heads not in (8, 16):
            raise ValueError("expected 128..16384 rows and 8 or 16 local key heads")
        for x in (first, *rest):
            if (x.device != first.device or x.dtype != torch.float16 or not x.is_contiguous()
                    or x.is_neg() or x.requires_grad):
                raise ValueError("expected contiguous FP16 GDN prefill operands")

    def prepare(self, x, heads):
        n = len(x)
        self._check(n, heads, x)
        if x.shape != (n, heads*512):
            raise ValueError("expected packed GDN prefill QKV")
        outputs = tuple(x.new_empty(n, h, 128) for h in (heads, heads, 2*heads))
        self.submit(n, f"split{n}", (x, *outputs), heads, 0)
        return outputs

    def finish(self, core, z, gamma, heads):
        n = len(z)
        self._check(n, heads, core, z, gamma)
        if core.shape != (n*2*heads, 128) or z.shape != (n, heads*256) or gamma.shape != (128,):
            raise ValueError("invalid GDN prefill core, Z or gain")
        dst = torch.empty_like(z)
        self.submit(n, f"finish{n}", (core, z, gamma, dst), heads, 1)
        return dst


class GdnGate(_Binding):
    def __init__(self, directory):
        super().__init__(directory, "libgdn_gate.so", "libgate_device.so", "gdn_gate_v1", 6, 3)

    def __call__(self, b, a, bias, rate):
        if b.ndim != 2:
            raise ValueError("expected a GDN projection matrix")
        n, h = b.shape
        stride = b.stride(0)
        if (not 1 <= n <= 32 or h not in (16, 32) or a.shape != b.shape
                or b.stride(1) != 1 or a.stride() != b.stride()
                or (stride != h and (h, stride) != (16, 6176))):
            raise ValueError("invalid GDN gate projection layout")
        if (bias.shape != (h,) or rate.shape != (h,) or not bias.is_contiguous()
                or not rate.is_contiguous() or rate.dtype != torch.float32
                or any(x.dtype != torch.float16 for x in (b, a, bias))
                or any(x.device != b.device or x.is_neg() or x.requires_grad for x in (b, a, bias, rate))):
            raise ValueError("expected FP16 gate inputs and FP32 decay rates")
        beta, g = b.new_empty(n, h), rate.new_empty(n, h)
        self.submit(n, f"decay{n}x{stride}", (b, a, bias, rate, beta, g), h, stride)
        return beta, g


class QsaPages(_Binding):
    def __init__(self, directory):
        super().__init__(directory, "libqsa_pages.so", "libpages_device.so", "qsa_pages_256_v1", 7, 3)

    @staticmethod
    def _dense_format(t, fmt):
        # torch_npu allocates dense rank-five KV tensors as ACL_FORMAT_NCDHW.
        return _Binding._dense_format(t, fmt) or (fmt == 30 and t.ndim == 5 and t.is_contiguous())

    def __call__(self, cache, scales, table, groups, positions):
        if groups.ndim != 2 or cache.ndim != 5:
            raise ValueError("invalid QSA ranks")
        blocks, _, _, h, _ = cache.shape
        n = len(groups)
        if (not 1 <= n <= 4 or h not in (1, 2) or not 129 <= blocks <= 257
                or cache.shape != (blocks, 16, 2, h, 256)
                or groups.shape != (n, 512) or positions.shape != (n,) or table.shape != (blocks,)):
            raise ValueError("invalid QSA page layout")
        if (any(t.dtype != torch.int32 for t in (table, groups, positions))
                or cache.dtype != (torch.float16 if scales is None else torch.int8)
                or (scales is not None and (scales.shape != (*cache.shape[:-1], 1)
                                            or scales.dtype != torch.float32))):
            raise ValueError("invalid QSA cache or index type")
        src = (cache, scales, table, groups, positions)
        if any(t.device != cache.device or t.is_neg() or t.requires_grad or not t.is_contiguous()
               for t in src if t is not None):
            raise ValueError("expected dense QSA inputs on one device")
        kv = cache.new_empty((n, 2051, 2, h, 256), dtype=torch.float16)
        mask = cache.new_empty((n, 2080), dtype=torch.bool)
        kind = "fp16" if scales is None else "int8"
        self.submit(n, f"{kind}_{n}x{h}", (*src, kv, mask), h, blocks)
        return kv, mask[:, :2051]


class QsaPrefill(_Binding):
    """Bound sparse QK/PV submissions to eight 32-row tiles."""

    max_rows = 256

    def __init__(self, directory):
        super().__init__(directory, "libqsa_prefill.so", "libqsa_prefill_device.so",
                         "qsa_prefill_qk_256_v1", 4, 3)
        self.pv_launch = self._symbol("qsa_prefill_pv_256_v1", 4, 3)

    @staticmethod
    def _check(query, bank, groups, first, *, pv):
        rows = len(query)
        width = 2064 if pv else 256
        if (not 32 <= rows <= QsaPrefill.max_rows or rows % 32
                or query.shape != (rows, 8, width) or bank.ndim != 4
                or bank.shape[1:] != (16, 4, 16) or not 520 <= len(bank) <= 24576
                or groups.shape != (rows, 512) or first < 2048
                or first > len(bank) * 4 - rows):
            raise ValueError("invalid QSA prefill tile")
        if (query.dtype != torch.float16 or bank.dtype != torch.float16 or groups.dtype != torch.int32
                or any(x.device != query.device or x.is_neg() or x.requires_grad or not x.is_contiguous()
                       for x in (query, bank, groups))):
            raise ValueError("expected contiguous FP16 QSA inputs and INT32 group IDs")
        return rows, len(bank)

    def qk(self, query, keys, groups, first):
        rows, count = self._check(query, keys, groups, first, pv=False)
        scores = query.new_empty(rows, 8, 2064)
        self.submit(rows, f"qk{rows}", (query, keys, groups, scores), count, first)
        return scores

    def pv(self, probs, values, groups, first):
        rows, count = self._check(probs, values, groups, first, pv=True)
        output = probs.new_empty(rows, 8, 256)
        self.submit(rows, f"pv{rows}", (probs, values, groups, output), count, first,
                    launch=self.pv_launch)
        return output


class DecodeVector(_Binding):
    """Small, dense Qwen4 vector operations with no retained device buffers."""

    def __init__(self, directory):
        super().__init__(directory, "libdecode_vector.so", "libvector_device.so", "hc_mix_2048_v1", 3)
        self._low = self._symbol("hc_low_256_v1", 4, 1)
        self._rotate = self._symbol("qsa_rotate_256_v1", 8, 2)
        self._gate = self._symbol("qsa_gate_256_v1", 3, 1)
        self._swiglu = self._symbol("silu_mul_310p_v1", 3, 3)

    @staticmethod
    def _check(first, *rest, limit=32):
        n = len(first)
        if not 1 <= n <= limit:
            raise ValueError("unsupported decode row count")
        for x in (first, *rest):
            if (x.dtype != torch.float16 or x.device != first.device or x.requires_grad
                    or x.is_neg() or not x.is_contiguous()):
                raise ValueError("expected dense FP16 decode operands")
        return n

    def low(self, down, inject):
        n = self._check(down, inject)
        if down.shape != (n, 256) or inject.shape != (n, 4):
            raise ValueError("invalid HC projections")
        act, gate = torch.empty_like(down), torch.empty_like(inject)
        self.submit(n, f"low{n}", (down, inject, act, gate), launch=self._low)
        return act, gate

    def mix(self, x, pre):
        n = self._check(x, pre)
        if x.shape != (n, 8192) or pre.shape != x.shape:
            raise ValueError("invalid HC streams")
        out = x.new_empty(n, 2048)
        self.submit(n, f"mix{n}", (x, pre, out))
        return out

    def rotate(self, qg, k, gains, cos, sin):
        q_gain, k_gain = gains
        n = self._check(qg, k, q_gain, k_gain, cos, sin)
        h = k.size(-1) // 256
        if (h not in (1, 2) or qg.shape != (n, h*4096) or k.shape != (n, h*256)
                or q_gain.numel() != 256 or k_gain.numel() != 256
                or cos.shape != (n, 1, 1, 64) or sin.shape != cos.shape):
            raise ValueError("invalid QSA head or rotary layout")
        q_out = qg.new_empty(n, 8*h, 1, 256)
        k_out = k.new_empty(n, h, 1, 256)
        args = (qg, k, q_gain, k_gain, cos, sin, q_out, k_out)
        self.submit(n, f"rotate{n}", args, h, launch=self._rotate)
        return q_out, k_out

    def gate(self, qg, ctx):
        n = self._check(qg, ctx)
        d = ctx.size(-1)
        if d not in (2048, 4096) or ctx.shape != (n, d) or qg.shape != (n, 2*d):
            raise ValueError("invalid QSA gate layout")
        out = torch.empty_like(ctx)
        self.submit(n*d//256, f"gate{n}", (qg, ctx, out), launch=self._gate)
        return out

    def swiglu(self, x):
        n = self._check(x, limit=256)
        d = x.size(-1) // 2
        if d not in (256, 512) or x.shape != (n, 2*d):
            raise ValueError("invalid paired expert projection")
        out = x.new_empty(n, d)
        self.submit(n, f"swiglu{n}x{d}", (*x.chunk(2, -1), out), d, 2*d, launch=self._swiglu)
        return out
