# SPDX-License-Identifier: Apache-2.0
import ctypes
from hashlib import sha256
from pathlib import Path
import resource
import torch
from qwen4.engine_worker import Qwen4Worker310

STRIPE = "408851c2b026556e2511b188e59e107ed6819436be281a2295d66b8c81993835"


def binding(kernel):
    host = kernel.library
    addr = ctypes.cast(host.aclrtlaunch_qsa_prefill_device, ctypes.c_void_p).value
    device = Path(host._name).with_name("libqsa_prefill_device.so")
    for line in Path("/proc/self/maps").read_text().splitlines():
        region, perms, _, _, inode, *path = line.split()
        lo, hi = (int(p, 16) for p in region.split("-"))
        if (lo <= addr < hi and "x" in perms and path == [str(device)]
                and int(inode) == device.stat().st_ino):
            return sha256(device.read_bytes()).hexdigest()
    raise ValueError("unresolved QSA binding")


class WindowWorker(Qwen4Worker310):
    def prepare_window(self):
        from qwen4 import decode_pages as pages
        kernel = self.model_runner.backend.qsa_prefill
        if binding(kernel) != STRIPE:
            raise ValueError("wrong QSA device library")
        kernel.calls.clear()
        pages.fast = pages.use_mask = pages.pool = True
        pages.width, pages.audit = 256, False
        pages.stats = dict(guarded=0, fallback=0, periodic=0, layers=[])
        if pages.periodic is None:
            pages.periodic = pages.tail_mask(256, "npu")

    def snapshot(self):
        torch.npu.synchronize()
        backend = self.model_runner.backend
        decode = self.model_runner.decode
        session = decode.session
        if not decode.private or not decode.paged or backend.kv_int8 or not backend.prefill.whole_wy:
            raise RuntimeError("wrong worker profile")
        page_bytes = index_bytes = 0
        if session is not None:
            step = session.step
            if step.graph is None or step.width != 1 or len(step.pages) != 10:
                raise RuntimeError("expected captured K0")
            for page in step.pages.values():
                page_bytes += page.pages.nbytes
                index_bytes += page.raw.nbytes + page.keys.nbytes
        io = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
        stats = dict(rank=backend.model.rank, allocated=torch.npu.memory_allocated(),
                     reserved=torch.npu.memory_reserved(), peak=torch.npu.max_memory_allocated(),
                     peak_reserved=torch.npu.max_memory_reserved(), kv=page_bytes, index=index_bytes,
                     rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     read_bytes=int(io["read_bytes"]), graph=session is not None,
                     prefill=decode.stats["prefill"], waves=decode.stats["waves"].get(1, 0))
        torch.npu.reset_peak_memory_stats()
        if session is not None:
            stats.update(slot=int(step.slot.item()), length=step.length)
        return stats
