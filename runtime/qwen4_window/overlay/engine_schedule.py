# SPDX-License-Identifier: Apache-2.0
"""Synchronous, text-only worker state for vLLM V1 SchedulerOutput."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .decode_dense import greedy_tokens, greedy_top2
from .decode_mtp import accept_prefix
from .engine_prefill import PACK_LIMIT


@dataclass
class Request:
    # Includes the last sampled token. The cache excludes that pending anchor.
    tokens: list[int]
    prefix: object = None
    graph: object = None
    slot: int = 0
    offered: tuple = ()

    def detach(self):
        if self.graph is None:
            return
        self.prefix = self.graph.snapshot(self.slot, self.tokens[:-1])
        self.graph = None


def validate_sampling(params):
    """Do not silently reinterpret an unsupported sampler as greedy."""
    if (params is None or params.temperature != 0 or params.n != 1
            or params.logprobs is not None or params.prompt_logprobs is not None
            or params.frequency_penalty or params.presence_penalty
            or params.repetition_penalty != 1 or params.min_tokens
            or any(getattr(params, k, None) for k in (
                "logit_bias", "allowed_token_ids", "bad_words", "structured_outputs",
                "thinking_token_budget", "extra_args"))):
        raise ValueError("Qwen4 310P worker supports unmodified greedy text sampling only")


def wave_sizes(n):
    if not 0 <= n <= 8:
        raise ValueError("at most eight active requests")
    return [size for size in (8, 4, 2, 1) if n & size]


def prompt_packs(new):
    keys, used = [], 0
    for key, tokens in new.items():
        if keys and used + len(tokens) > PACK_LIMIT:
            yield keys
            keys, used = [], 0
        keys.append(key)
        used += len(tokens)
    if keys:
        yield keys


def graph_layout(capacity, max_seqs, depth, *, kv_int8=False):
    """Return the physical capacity and whether to allocate private QSA pages."""
    if (depth not in (0, 1, 2, 3) or not 1 <= max_seqs <= 8
            or capacity != 83968 or max_seqs != 1 or depth or kv_int8):
        raise ValueError("invalid Qwen4 worker dimensions")
    # Verification may speculatively write K rows beyond the last logical slot.
    size = capacity + depth
    paged = size > 2048
    if paged and max_seqs != 1:
        raise ValueError("paged QSA requires one active request")
    if kv_int8 and not paged:
        raise ValueError("INT8 KV requires paged QSA")
    return ((size + 15) // 16 * 16 if paged else size), paged


class ScheduledDecode:
    """Map the scheduler's logical requests to private graph slots.

    The scheduler owns token accounting, cancellation and preemption. The
    runner owns physical recurrent state, so external prefix reuse is disabled.
    """

    def __init__(self, backend, capacity, max_seqs, depth=0, *, packed_prefill=False):
        _, self.paged = graph_layout(capacity, max_seqs, depth)
        if packed_prefill and max_seqs == 1:
            raise ValueError("packed prefill needs multiple slots")
        self.packed_prefill = packed_prefill
        self.backend, self.capacity, self.max_seqs = backend, capacity, max_seqs
        self.depth = depth
        self.private = self.paged or (depth > 0 and max_seqs == 1)
        self.session = None
        self.offered_to = None
        self.limits = {}
        self.requests = {}
        self.graphs = {}
        self.stats = dict(prefill=0, released=0, preempted=0, moved=0, waves={})
        if self.packed_prefill:
            self.stats["packs"] = {}
        if depth:
            self.stats.update(depth=depth, proposed=0, accepted=0)
            if not self.private:
                self.stats.update(draft_waves={}, committed={})
        if self.paged:
            self.stats.update(paged=True, kv_int8=backend.kv_int8)

    def take_drafts(self):
        if not self.offered_to:
            return None
        rooms = {}
        for key in self.offered_to:
            tokens = self.requests[key].tokens
            limit, stops = self.limits[key]
            if len(tokens) < limit and tokens[-1] not in stops:
                rooms[key] = limit - len(tokens) - 1
        self.offered_to = None
        if not any(rooms.values()):
            return None
        if self.private:
            key, = rooms
            return {key: self.session.propose()[:rooms[key]]}
        draft = {}
        for graph in self._waves(list(rooms)):
            anchors = torch.tensor([self.requests[k].tokens[-1] for k in graph.owners])
            tokens = self._wave_ids(graph, graph.propose(anchors, self.backend.rotary))
            waves = self.stats["draft_waves"]
            waves[len(anchors)] = waves.get(len(anchors), 0) + 1
            for key, guess in zip(graph.owners, tokens.tolist(), strict=True):
                if rooms[key]:
                    draft[key] = guess[:rooms[key]]
                    self.requests[key].offered = tuple(draft[key])
        return draft

    def _wave_ids(self, graph, tokens):
        # VocabShard.merge has already gathered the same two candidate sets
        # on both ranks. Do not upload and broadcast this result a second time.
        if graph.shard is not None:
            return tokens.cpu()
        return self.backend.agree(tokens)

    def _prefill(self, key, tokens):
        prefix, first = self.backend.prefill(tokens)
        if self.private:
            if self.session is None:
                self.session = self.backend.new_session(prefix, self.depth)
            chosen = self.session.seed(prefix, first, prefix.hidden if self.depth else None).item()
            prefix = None
        else:
            chosen = self.backend.agree(greedy_tokens(first.reshape(1, -1))).item()
        self.requests[key] = Request([*tokens, chosen], prefix)
        self.stats["prefill"] += 1
        return [chosen]

    def _prefills(self, new, counts):
        for key, tokens in new.items():
            if (not tokens or len(tokens) != counts[key] or len(tokens) > 81920
                    or any(t < 0 or t >= self.backend.vocab_size for t in tokens)):
                raise ValueError("need a complete, unshared text prefix inside the graph capacity")
        if not self.packed_prefill:
            return {key: self._prefill(key, tokens) for key, tokens in new.items()}
        outputs = {}
        for keys in prompt_packs(new):
            if len(keys) == 1:
                key, = keys
                outputs[key] = self._prefill(key, new[key])
                continue
            caches, logits = self.backend.prefill.packed([new[k] for k in keys])
            ids = self.backend.agree(greedy_tokens((logits, greedy_top2(logits))))
            for key, cache, token in zip(keys, caches, ids.tolist(), strict=True):
                self.requests[key] = Request([*new[key], token], cache)
                outputs[key] = [token]
            packs = self.stats["packs"]
            packs[len(keys)] = packs.get(len(keys), 0) + 1
            self.stats["prefill"] += len(keys)
        return outputs

    def _bind(self, keys):
        size = len(keys)
        graph = self.graphs.get(size)
        if graph is not None and set(keys) == set(graph.owners) and all(
                self.requests[key].graph is graph for key in keys):
            return graph
        # Save every live slot in a graph before overwriting it. A survivor
        # may run later in this wave, or be paused by the scheduler.
        for key, request in self.requests.items():
            if request.graph is not None and (request.graph is graph or key in keys):
                request.detach()
                self.stats["moved"] += 1
        prefixes = {key: self.requests[key].prefix for key in keys}
        if graph is None:
            graph = self.backend.new_bucket(size, next(iter(prefixes.values())))
            self.graphs[size] = graph
        graph.seed(prefixes)
        for i, key in enumerate(keys):
            state = self.requests[key]
            state.prefix, state.graph, state.slot = None, graph, i
        return graph

    def _waves(self, keys):
        offset = 0
        for size in wave_sizes(len(keys)):
            yield self._bind(keys[offset:offset + size])
            offset += size

    def _decode(self, graph, spec):
        states = [self.requests[key] for key in graph.owners]
        lengths = [len(s.tokens) - 1 for s in states]
        if lengths != graph.length:
            raise RuntimeError("scheduler and Qwen4 cache lengths disagree")
        inputs = []
        for key, state in zip(graph.owners, states, strict=True):
            guess = spec.get(key, [])
            anchor = state.tokens[-1]
            inputs.append([anchor, *guess, *([anchor] * (self.depth - len(guess)))])
        tokens = torch.tensor(inputs, dtype=torch.long)
        rows = self.backend.lookup(graph.contexts, tokens)
        result = graph.replay(tokens, self.backend.rotary, rows)
        ids = self._wave_ids(graph, greedy_tokens(result)).reshape(len(states), self.depth + 1).tolist()
        outputs = {}
        for key, state, row in zip(graph.owners, states, ids, strict=True):
            guess = spec.get(key, [])
            count = accept_prefix(guess, row[:len(guess)+1]) if guess else 1
            if self.depth:
                limit, stops = self.limits[key]
                count = min(count, limit - len(state.tokens))
                count = next((i+1 for i, t in enumerate(row[:count]) if t in stops), count)
            outputs[key] = row[:count]
        graph.commit([len(row) for row in outputs.values()])
        waves = self.stats["waves"]
        waves[len(states)] = waves.get(len(states), 0) + 1
        for key, row in outputs.items():
            state = self.requests[key]
            state.tokens.extend(row)
            state.offered = ()
            if self.depth:
                committed = self.stats["committed"]
                committed[len(row)] = committed.get(len(row), 0) + 1
                self.stats["proposed"] += len(spec.get(key, []))
                self.stats["accepted"] += len(row) - 1
        return outputs

    def run(self, scheduled):
        spec = scheduled.scheduled_spec_decode_tokens
        self.offered_to = None
        if ((spec and not self.depth) or scheduled.scheduled_encoder_inputs
                or scheduled.has_structured_output_requests or scheduled.kv_connector_metadata
                or scheduled.kv_cache_block_copies):
            raise ValueError("unsupported Qwen4 scheduling mode")
        counts = scheduled.num_scheduled_tokens
        if len(counts) > self.max_seqs or sum(counts.values()) != scheduled.total_num_scheduled_tokens:
            raise ValueError("invalid scheduler token accounting")
        for key in scheduled.finished_req_ids:
            self.limits.pop(key, None)
            if self.requests.pop(key, None) is not None:
                self.stats["released"] += 1
        for key in scheduled.preempted_req_ids or ():
            if key in self.requests:
                # The scheduler will resend the prompt plus emitted tokens.
                self.requests.pop(key)
                self.stats["preempted"] += 1
        cached = scheduled.scheduled_cached_reqs
        new = {}
        for req in scheduled.scheduled_new_reqs:
            validate_sampling(req.sampling_params)
            if (req.num_computed_tokens or req.mm_features or req.prompt_embeds is not None
                    or req.lora_request or req.req_id in new):
                raise ValueError("expected an unshared text request")
            new[req.req_id] = req.prefill_token_ids or req.prompt_token_ids
            if self.depth or self.paged:
                params = req.sampling_params
                limit = min(self.capacity, len(req.prompt_token_ids) + (params.max_tokens or self.capacity))
                stops = params.stop_token_ids if params.ignore_eos else params.all_stop_token_ids
                self.limits[req.req_id] = limit, frozenset(stops or ())
        decode = []
        resumed_req_ids = getattr(cached, "resumed_req_ids", ())
        all_token_ids = getattr(cached, "all_token_ids", {})
        for key, pos in zip(cached.req_ids, cached.num_computed_tokens, strict=True):
            if key in resumed_req_ids:
                if pos or key not in all_token_ids:
                    raise ValueError("resume requires a complete, uncached prefix")
                new[key] = all_token_ids[key]
                continue
            state = self.requests.get(key)
            width = 1 + len(spec.get(key, []))
            if (state is None or counts.get(key) != width or pos != len(state.tokens) - 1
                    or width > self.depth + 1 or pos + width > self.capacity):
                raise ValueError("unknown, partial or stale decode request")
            if self.depth and not self.private:
                if tuple(spec.get(key, [])) != state.offered[:width-1]:
                    raise ValueError("scheduled tokens do not match the offered prefix")
                limit, stops = self.limits[key]
                if len(state.tokens) >= limit or state.tokens[-1] in stops:
                    raise ValueError("cannot decode a finished request")
            decode.append(key)
        if (not set(spec).issubset(decode) or set(counts) != set(new).union(decode)
                or len(counts) != len(new) + len(decode)
                or len(set(self.requests).union(new)) > self.max_seqs):
            raise ValueError("inconsistent request membership")
        outputs = self._prefills(new, counts)
        if self.private and decode:
            key, = decode
            state = self.requests[key]
            proposals = spec.get(key, [])
            if self.session.step.length != len(state.tokens) - 1:
                raise RuntimeError("scheduler and private session position disagree")
            limit, stops = self.limits[key]
            generated = self.session.advance(limit - len(state.tokens), stop_ids=stops, scheduled=proposals)
            state.tokens.extend(generated)
            if self.depth:
                self.stats["proposed"] += len(proposals)
                self.stats["accepted"] += len(generated) - 1
            waves = self.stats["waves"]
            waves[1] = waves.get(1, 0) + 1
            outputs[key] = generated
        else:
            for graph in self._waves(decode):
                outputs.update(self._decode(graph, spec))
        if self.depth:
            self.offered_to = tuple(outputs)
        return outputs
