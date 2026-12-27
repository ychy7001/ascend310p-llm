# SPDX-License-Identifier: Apache-2.0
"""Greedy decode session for a prefilled model. No scheduler/server side effects."""
from __future__ import annotations

import torch

from .decode_dense import greedy_tokens
from .decode_mtp import accept_prefix


class GreedySession:
    """Use a resident K0 or verify graph, never accept unverified draft logits."""

    def __init__(self, step, rotary, lookup, *, draft=None, broadcast=None):
        if (step.width > 1) != (draft is not None) or (draft is not None and draft.target is not step):
            raise ValueError("draft and verification bucket must match")
        if (step.tp == 2) != (broadcast is not None):
            raise ValueError("TP2 requires an in-place rank-zero broadcast")
        self.step, self.rotary, self.lookup = step, rotary, lookup
        self.draft, self.broadcast = draft, broadcast
        self.anchor = None
        self.finished = True

    def seed(self, cache, first, hidden=None):
        self.finished = True
        self.step.seed(cache)
        if self.draft is not None:
            if hidden is None:
                raise ValueError("MTP requires pre-final mixer hidden states")
            self.draft.seed(hidden, cache.ids, self.rotary)
        self.context = cache.ids[-self.step.cfg.ngram_size+1:].clone()
        self.anchor = self._agree(greedy_tokens(first.reshape(1, -1)))
        self.offered = None
        self.finished = False
        return self.anchor.clone()

    def _agree(self, ids):
        if self.broadcast is None:
            return ids
        shared = ids.to(self.step.device)
        self.broadcast(shared)
        return shared.cpu()

    def propose(self):
        """Expose the next draft to the scheduler without advancing the target."""
        if self.draft is None or self.finished:
            raise ValueError("no active draft")
        if self.offered is None:
            self.offered = self._agree(self.draft.propose(self.anchor, self.step.length - 1, self.rotary))
        return self.offered.tolist()

    def advance(self, remaining, *, stop_ids=(), scheduled=None):
        """Emit up to K+1 tokens and retain only the consumed input prefix."""
        if self.finished or remaining < 1:
            raise ValueError("empty or finished request")
        step = self.step
        pos = step.length
        if pos + step.width > step.capacity:
            raise ValueError("insufficient room for the verification bucket")
        tokens = self.anchor
        if self.draft is not None:
            guess = self.propose()
            if scheduled is not None and list(scheduled) != guess[:len(scheduled)]:
                raise ValueError("scheduled tokens do not match the offered prefix")
            tokens = torch.cat((self.anchor, self.offered))
            self.offered = None
        elif scheduled:
            raise ValueError("draft tokens without a proposer")
        rows = self.lookup(self.context, tokens)
        self.finished = True  # A failed replay invalidates the current request.
        result = self._agree(greedy_tokens(step.replay(tokens, pos, self.rotary, rows)))
        count = step.width if self.draft is None else accept_prefix(guess, result.tolist())
        if scheduled is not None:
            count = min(count, len(scheduled) + 1)
        count = min(count, remaining)
        stop = next((j + 1 for j, token in enumerate(result[:count].tolist()) if token in stop_ids), None)
        if stop is not None:
            count = stop
        if self.draft is not None:
            self.draft.commit(tokens, count, self.rotary)
        self.context = torch.cat((self.context, tokens[:count]))[-step.cfg.ngram_size+1:]
        self.anchor = result[count-1:count]
        self.finished = count == remaining or stop is not None
        return result[:count].tolist()
