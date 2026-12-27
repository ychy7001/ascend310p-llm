# SPDX-License-Identifier: Apache-2.0
"""Optional current-stream decode bindings to ascend-310p-kernels."""
import ctypes
import os
from pathlib import Path

import torch


def validate_rows(routed, order, scores, shared, gate):
    n = len(scores)
    if not 1 <= n <= 32 or scores.shape != (n, 8):
        raise ValueError("expected 1..32 Top8 rows")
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
    """Only called inside the same-stream graph builder, never during replay."""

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
    def __init__(self, directory):
        super().__init__(directory, "libmoe_merge.so", "libmerge_device.so", "moe_merge_2048_v1")

    def __call__(self, routed, order, scores, shared, gate):
        args = (routed, order, scores, shared, gate)
        n = validate_rows(*args)
        dst = torch.empty((n, 2048), device=scores.device, dtype=torch.float32)
        self.submit(n, ("indexed" if order is not None else "direct") + str(n), (*args, dst))
        return dst


class HcNorm(_Binding):
    def __init__(self, directory):
        super().__init__(directory, "libhc_norm.so", "libhc_device.so", "hc_norm_2048_v1")

    def __call__(self, x, gamma, update=None, gate=None):
        n = len(x)
        if (not 1 <= n <= 32 or x.shape != (n, 8192) or gamma.numel() != 8192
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
