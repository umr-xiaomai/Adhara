"""Continuous, context-conditioned transitions shared across recurrent reads."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import SRGConfig


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-6).to(x.dtype)


class SpanTransition(nn.Module):
    """Factor a contextual address into content and role, predicting a span of latent vectors.

    There is no vocabulary dimension in the transition. A single weight matrix
    serves every position and every depth, including recurrent inputs.
    """

    def __init__(self, cfg: SRGConfig):
        super().__init__()
        d, r = cfg.d_model, cfg.d_routing
        self.scale = math.sqrt(d)
        self.width = cfg.span_width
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

    def step(self, tokens, x, route, docs, index, history, feedback):
        # Both attention channels see the contextualized sequence. The content
        # channel can also encode a continuous span produced by the preceding read.
        hidden = unit(x) + 0.25 * unit(self.context(route))
        features = unit(unit(tokens) + 0.25 * hidden)
        all_docs = docs
        if history is not None:
            features = torch.cat((history[0], features), 1)
            all_docs = torch.cat((history[1], docs), 1)
        length = features.size(1)
        mask = torch.ones(x.size(1), length, dtype=torch.bool, device=x.device).tril(length - x.size(1))
        valid = mask & (docs[:, :, None] == all_docs[:, None, :])

        def pool(scores):
            weights = scores.transpose(1, 2).float().masked_fill(~valid, -torch.inf).softmax(-1)
            return unit(weights.to(features.dtype) @ features)

        cue = pool(self.cue(features * self.scale)[..., index:index + 1])
        if feedback is None:
            source = pool(self.focus(features * self.scale))
        else:
            scores = self.focus(unit(feedback) * self.scale).float().softmax(-2)
            source = unit((scores.to(feedback.dtype) * unit(feedback)).sum(-2))
        role = unit(self.role(cue + 0.12 * hidden))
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
        energy = self.energy((cue + hidden) * self.scale)[..., index]
        return span, energy, address, (features, all_docs)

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
