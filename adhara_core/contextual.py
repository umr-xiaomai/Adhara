"""Continuous, context-conditioned transitions shared across recurrent reads."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import SRGConfig


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-6).to(x.dtype)


def pool_content(x, width):
    """Adaptive averages with a deterministic backward for CUDA training."""
    if not x.is_cuda or not torch.are_deterministic_algorithms_enabled():
        return F.adaptive_avg_pool1d(x, width)
    length = x.shape[-1]
    if length % width == 0:
        return x.unflatten(-1, (width, length // width)).mean(-1)
    # Window boundaries follow floor(i*L/W) and ceil((i+1)*L/W).
    return torch.stack([x[..., i*length//width:((i+1)*length+width-1)//width].mean(-1)
                        for i in range(width)], -1)


def prefix_pool(scores, features, docs, previous=None):
    """Segmented softmax scan. A summary is (log partition, mean, last document).

    Pair reduction followed by interleaving prefixes takes T(n)=T(n/2)+O(n).
    The first and last document of a block determine whether it has a reset.
    Document ids are monotone as in AdharaSRG.infer_doc_ids.
    """
    log_z, mean = scores.float(), features.float()
    if previous is not None:
        log_z, mean, docs = (torch.cat((p, v), 1) for p, v in zip(previous, (log_z, mean, docs)))

    def merge(left, right):
        a, x, i = left
        b, y, j = right
        same = (i == j).unsqueeze(-1)
        z = torch.where(same, torch.logaddexp(a, b), b)
        mixed = torch.lerp(y, x, torch.where(same, torch.sigmoid(a - b), 0.0))
        return z, mixed, j

    def scan(z, v, d):
        n = z.size(1)
        if n == 1:
            return z, v, d
        pairs = merge(tuple(t[:, :n-1:2] for t in (z, v, d)), tuple(t[:, 1::2] for t in (z, v, d)))
        odd = scan(*pairs)
        even = merge(tuple(t[:, :(n-1)//2] for t in odd), tuple(t[:, 2::2] for t in (z, v, d)))
        def weave(start, middle, tail):
            prefix = torch.cat((start[:, :1], tail), 1)
            out = torch.stack((prefix[:, :n//2], middle), 2).flatten(1, 2)
            return torch.cat((out, prefix[:, n//2:]), 1) if n % 2 else out
        return weave(z, odd[0], even[0]), weave(v, odd[1], even[1]), d

    log_z, mean, _ = scan(log_z, mean, docs)
    cache = tuple(t[:, -1:].clone() for t in (log_z, mean, docs))
    return unit(mean[:, -features.size(1):]).to(features.dtype), cache


class SpanTransition(nn.Module):
    """Factor a contextual address into content and role, predicting a span of latent vectors.

    Paged checkpoints dispatch addresses into UnitPage. Only legacy dense
    checkpoints allocate a transition in this module.
    """

    def __init__(self, cfg: SRGConfig):
        super().__init__()
        d, r = cfg.d_model, cfg.d_routing
        self.scale = math.sqrt(d)
        self.width = cfg.span_width
        self.content_dim = cfg.span_dim - cfg.role_rank
        self.gain = cfg.span_interaction
        # Independently learn residual mixing in the dispatch and readout paths.
        self.mix = nn.Parameter(torch.zeros(3)) if cfg.gated_context else None
        self.route = nn.Linear(d, r, bias=False)
        self.context = nn.Linear(r, d, bias=False)
        self.focus = nn.Linear(d, 1, bias=False)
        self.cue = nn.Linear(d, cfg.max_steps, bias=False)
        self.role = nn.Linear(d, cfg.role_rank, bias=False)
        self.energy = nn.Linear(d, cfg.max_steps)
        self.anchor = nn.Linear(d, 1)
        self.strength = nn.Linear(d, 1)
        self.transition = None
        if not cfg.span_top_k:
            self.transition = nn.Linear(d * cfg.role_rank, d * self.width, bias=False)
            nn.init.normal_(self.transition.weight, std=0.035)
        nn.init.zeros_(self.focus.weight)
        nn.init.zeros_(self.energy.weight)
        nn.init.zeros_(self.energy.bias)
        nn.init.zeros_(self.strength.weight)
        nn.init.constant_(self.strength.bias, -2.0)

    def fuse(self, state, x, seq_delta):
        fused = unit(state + 0.35 * unit(self.route(unit(x))) + seq_delta)
        if self.mix is not None:
            return state + self.mix[0].tanh() * (fused - state)
        return fused

    def advance(self, state, feedback):
        next_state = unit(state + self.route(unit(feedback.mean(-2))))
        if self.mix is not None:
            return state + self.mix[1].tanh() * (next_state - state)
        return next_state

    def step(self, tokens, x, route, docs, index, history, feedback, dispatch=None):
        # Both attention channels see the contextualized sequence. The content
        # channel can also encode a continuous span produced by the preceding read.
        hidden = unit(x) + 0.25 * unit(self.context(route))
        features = unit(unit(tokens) + 0.25 * hidden)
        cue, cue_state = prefix_pool(self.cue(features * self.scale)[..., index:index + 1],
                                     features, docs, history[0] if history else None)
        focus_state = None
        if feedback is None:
            source, focus_state = prefix_pool(self.focus(features * self.scale), features, docs,
                                              history[1] if history else None)
        else:
            scores = self.focus(unit(feedback) * self.scale).float().softmax(-2)
            source = unit((scores.to(feedback.dtype) * unit(feedback)).sum(-2))
        role = unit(self.role(cue + 0.12 * hidden))
        energy = self.energy((cue + hidden) * self.scale)[..., index]
        if dispatch is not None:
            if source.size(-1) > self.content_dim:
                source = unit(pool_content(source, self.content_dim))
            address = unit(torch.cat((source, 0.8 * role), -1))
            if feedback is not None:
                address = address * feedback.abs().sum((-1, -2)).gt(0).unsqueeze(-1)
            return dispatch(address), energy, address, (cue_state, focus_state)
        binding = role.unsqueeze(-1) * source.unsqueeze(-2)
        if self.gain:
            # Distinguish phrases sharing constituents with a bounded set of
            # pairwise products, keeping the address and transition sizes fixed.
            shifts = torch.arange(role.size(-1), device=x.device)[:, None] + 1
            cols = torch.arange(x.size(-1), device=x.device)
            factors = source[..., (cols + shifts) % x.size(-1)]
            binding = binding * (1.0 + self.gain * self.scale * factors)
            address = unit(binding.flatten(-2))
        else:
            address = binding.flatten(-2)
        span = self.transition(address).unflatten(-1, (self.width, x.size(-1)))
        return span, energy, address, (cue_state, focus_state)

    def read(self, spans, energies, x, docs, history):
        """Learn a soft exit distribution and overlap causal span predictions.

        At t a prediction for offset k can only come from position t-k
        in the current document. Keep at most width-1 prior forecasts.
        """
        depth = torch.stack(energies, -1).float().softmax(-1)
        span = (torch.stack(spans, 2) * depth[..., None, None].to(x.dtype)).sum(2)
        h = unit(x) * self.scale
        reliability = self.anchor(h).squeeze(-1)
        full, keys, all_docs = span, reliability, docs
        if history is not None:
            full = torch.cat((history[0], span), 1)
            keys = torch.cat((history[1], reliability), 1)
            all_docs = torch.cat((history[2], docs), 1)
        offsets = torch.arange(self.width, device=x.device)
        time = torch.arange(full.size(1) - x.size(1), full.size(1), device=x.device)
        idx = time[:, None] - offsets
        valid = (idx >= 0) & (all_docs[:, idx.clamp_min(0)] == docs[:, :, None])
        idx = idx.clamp_min(0)
        weights = keys[:, idx].float().masked_fill(~valid, -torch.inf).softmax(-1)
        terms = unit(full[:, idx, offsets])
        mixed = (terms * weights.to(x.dtype).unsqueeze(-1)).sum(-2)
        strength = self.strength(h).sigmoid()
        start = max(0, full.size(1) - self.width + 1)
        cache = (full[:, start:], keys[:, start:], all_docs[:, start:])
        readout = 18.0 * strength * mixed
        if self.mix is not None:
            readout = self.mix[2].tanh() * readout
        return readout, depth, span, weights, cache
