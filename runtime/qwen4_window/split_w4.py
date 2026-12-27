"""Single-slot W4 prefill lab. Only switch modes between completed requests."""
import torch

reuse = True


def tiles(n):
    if not 4096 <= n <= 81920:
        raise ValueError("unexpected routed rows")
    start = 0
    while n - start > 8192:
        end = start + min(8192, (n - start - 4096) // 64 * 64)
        yield slice(start, end)
        start = end
    yield slice(start, n)


def split_w4(project, hidden, layer, scores, ids, experts, expand, *args, **kwargs):
    n = len(hidden)
    if len(scores) != n or len(ids) != n:
        raise ValueError("inconsistent routing")
    if 4096 <= n <= 8192:
        return project(hidden, layer, scores, ids, experts, expand, *args, **kwargs)

    # W4Expand owns distinct rolling NZ buffers for gate/up and down. Their
    # contents are valid only until the next layer uses the same stream.
    banks = {}

    def once(weight):
        if weight not in banks:
            if len(banks) == 2 or all(weight is not bank[0] for bank in layer.routed):
                raise ValueError("unexpected W4 bank")
            banks[weight] = expand(weight)
        return banks[weight]

    unpack = once if reuse else expand
    return torch.cat([project(hidden[s], layer, scores[s], ids[s], experts, unpack, *args, **kwargs)
                      for s in tiles(n)], dim=0)


"""Single-slot K0 helpers. Staged alongside the W4 tiler."""
import torch



def conv_tiles(conv, x, kernel):
    # Each stream is already undilated. Replay exactly the three preceding
    # inputs so a fresh causal launch gives the same output and final state.
    if len(x) <= 16384:
        return conv(x, kernel)
    chunks = []
    for s in tiles(len(x)):
        skip = 3 if s.start else 0
        y, state = conv(x[s.start-skip:s.stop], kernel)
        chunks.append(y[skip:])
    return torch.cat(chunks), state


def ple_tiles(ops, x, rows, w, cfg):
    if len(x) <= 16384:
        return ops.ple_inputs(x, rows, w, cfg)
    parts = [ops.ple_inputs(x[s], rows[s], w, cfg) for s in tiles(len(x))]
    return tuple(torch.cat(items) for items in zip(*parts))


def prepare_vectors(native, x, heads):
    if len(x) <= 16384:
        return native.prepare(x, heads)
    parts = [native.prepare(x[s], heads) for s in tiles(len(x))]
    return tuple(torch.cat(items) for items in zip(*parts))


def finish_vectors(native, core, z, norm, heads):
    if len(z) <= 16384:
        return native.finish(core, z, norm, heads)
    return torch.cat([native.finish(core[s.start*2*heads:s.stop*2*heads], z[s], norm, heads)
                      for s in tiles(len(z))])
