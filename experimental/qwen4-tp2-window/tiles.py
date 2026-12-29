# SPDX-License-Identifier: Apache-2.0
"""Keep W8 Top8 expansion and expert merge inside the 310P3 row limits."""


def spans(n):
    if not 1 <= n <= 81920:
        raise ValueError("input outside 80K profile")
    if n <= 16384:
        yield slice(0, n)
        return
    # Keep the tail above PrefillScale's minimum of 4096. A tile is at
    # most 8192*8 routed rows, leaving workspace for the TP2 residuals.
    start = 0
    while n - start > 8192:
        stop = start + min(8192, (n - start - 4096) // 64 * 64)
        yield slice(start, stop)
        start = stop
    yield slice(start, n)


def project_w8(project, x, layer, scores, ids, experts, shared_ends, linear, **kwargs):
    if len(x) != len(ids) or len(x) != len(scores):
        raise ValueError("inconsistent expert rows")
    if len(x) <= 16384:
        return project(x, layer, scores, ids, experts, shared_ends, linear, **kwargs)
    out = x.new_empty(x.shape)
    for part in spans(len(x)):
        ends = shared_ends.new_full(shared_ends.shape, part.stop - part.start)
        out[part] = project(x[part], layer, scores[part], ids[part], experts, ends, linear, **kwargs)
    return out
