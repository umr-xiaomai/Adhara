"""Unified Paged Unit Pool for Adhara-SRG (Self-Routing Graph).

Implements:
- Zero rigid layer stack (no layers.*.mlp, no closed-set Linear(d, E) router).
- Contiguous paged compute units (UnitPage) supporting O(1) page append scaling.
- Active state-transition routing: each unit computes both residual output (V_i h_i)
  and routing transition projection (E_i h_i), with revisit damping and lock-gated
  auxiliary-free load-balance bias.
- Subspace Split Expansion (SSE): expands base capacity by cloning full trained
  non-zero parent weights (never 0-initialized experts), bisecting routing cones
  along each parent's orthogonal principal variance axis with Paired Exclusion
  (and coupled revisit damping) so active compute stays constant and split shift ~0.
- Dual-State Pool: locked foundation units (lock_factor -> 1) and online writable
  slots (writable_mask=True) share one pool with in-place Delta writes, in-place
  slot promotion, dead-unit recycling, and per-page INT8 freezing.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SRGConfig
from .bifurcation import BifurcationChildren, reference_dispatch
from .kernels import (
    can_use_fast_grouped_unit_kernel,
    fused_norm_swiglu_gate,
    grouped_linear_gather,
    grouped_linear_packed,
    grouped_linear_pages,
    grouped_linear_scatter_add,
)


class SpanRows(nn.Module):
    """Local nonlinear rank features and their continuous multi-offset emissions."""

    def __init__(self, cfg):
        super().__init__()
        n, k = cfg.page_size, cfg.unit_rank
        self.keys = nn.Parameter(F.normalize(torch.randn(n, k, cfg.span_dim), dim=-1))
        self.values = nn.Parameter(torch.randn(n, k, cfg.span_width * cfg.d_model) * 0.02)
        self.register_buffer("quantized", torch.empty(0, dtype=torch.int8))
        self.register_buffer("scales", torch.empty(0))

    def _apply(self, fn, recurse=True):
        scales = self.scales
        super()._apply(fn, recurse=recurse)
        self.scales = scales.to(self.scales.device)
        return self

    def freeze(self):
        self.quantized, self.scales = UnitPage._quantize_per_unit(self.values)
        self.values = None
        self.keys.requires_grad_(False)

    def unfreeze(self, dtype):
        self.values = nn.Parameter((self.quantized.float() * self.scales).to(dtype))
        self.keys.requires_grad_(True)
        self.quantized = self.quantized.new_empty(0)
        self.scales = self.scales.new_empty(0)

    def emit(self, ids, h, *, compact=False):
        if compact and self.values is not None and len(ids):
            # Fuse rank-weighted gather and reduction without materializing
            # one [rank, width * d] tensor per assignment.
            rank = h.size(-1)
            rows = ids[:, None] * rank + torch.arange(rank, device=h.device)
            return F.embedding_bag(rows, self.values.flatten(0, 1), mode="sum",
                                   per_sample_weights=h.to(self.values.dtype))
        # Cap temporary gathers even when one direction emits a long span.
        width = self.quantized.size(-1) if self.values is None else self.values.size(-1)
        batch = max(1, (8 << 20) // (width * h.size(-1)))
        if len(ids) > batch:
            return torch.cat([self.emit(i, w) for i, w in zip(ids.split(batch), h.split(batch))])
        if self.values is not None:
            rows = self.values.index_select(0, ids)
        else:
            rows = self.quantized.index_select(0, ids).float() * self.scales.index_select(0, ids)
        return torch.bmm(h.to(rows.dtype).unsqueeze(1), rows).squeeze(1)


class UnitPage(nn.Module):
    """Contiguous tensor page holding ``page_size`` fine-grained compute units."""

    def __init__(
        self,
        page_size: int,
        d_model: int,
        d_routing: int,
        unit_rank: int,
        n_steps: int,
        *,
        active_count: int | None = None,
        writable_count: int = 0,
        config: SRGConfig | None = None,
    ) -> None:
        super().__init__()
        self.page_size = int(page_size)
        self.d_model = int(d_model)
        self.d_routing = int(d_routing)
        self.unit_rank = int(unit_rank)
        self.n_steps = int(n_steps)
        self.is_int8_frozen: bool = False

        # Spherical routing keys and core unit parameter tensors
        k_init = F.normalize(torch.randn(self.page_size, self.d_routing), p=2.0, dim=-1)
        self.k_in = nn.Parameter(k_init)
        self.U: nn.Parameter | None = nn.Parameter(torch.empty(self.page_size, self.unit_rank, self.d_model))
        self.G: nn.Parameter | None = nn.Parameter(torch.empty(self.page_size, self.unit_rank, self.d_model))
        self.V: nn.Parameter | None = nn.Parameter(torch.empty(self.page_size, self.d_model, self.unit_rank))
        self.E: nn.Parameter | None = nn.Parameter(torch.empty(self.page_size, self.d_routing, self.unit_rank))

        # Frozen INT8 storage buffers (populated by freeze_page_int8)
        self.register_buffer("U_q", torch.empty(0, dtype=torch.int8))
        self.register_buffer("U_scale", torch.empty(0, dtype=torch.float32))
        self.register_buffer("G_q", torch.empty(0, dtype=torch.int8))
        self.register_buffer("G_scale", torch.empty(0, dtype=torch.float32))
        self.register_buffer("V_q", torch.empty(0, dtype=torch.int8))
        self.register_buffer("V_scale", torch.empty(0, dtype=torch.float32))
        self.register_buffer("E_q", torch.empty(0, dtype=torch.int8))
        self.register_buffer("E_scale", torch.empty(0, dtype=torch.float32))

        # FP32 routing/expansion control buffers (protected from BF16/FP16 downcasting)
        self.register_buffer("lock_factor", torch.zeros(self.page_size, dtype=torch.float32))
        self.register_buffer("balance_bias", torch.zeros(self.page_size, dtype=torch.float32))
        self.register_buffer("usage_ema", torch.full((self.page_size,), 0.05, dtype=torch.float32))
        axis_init = torch.randn(self.page_size, self.d_routing, dtype=torch.float32)
        axis_init = axis_init - (axis_init * k_init).sum(dim=-1, keepdim=True) * k_init
        axis_init = F.normalize(axis_init, p=2.0, dim=-1, eps=1e-6)
        self.register_buffer("variance_axis", axis_init)
        self.register_buffer("variance_ema", torch.zeros(self.page_size, dtype=torch.float32))

        act = self.page_size if active_count is None else max(0, min(self.page_size, int(active_count)))
        active_mask = torch.zeros(self.page_size, dtype=torch.bool)
        if act > 0:
            active_mask[:act] = True
        self.register_buffer("active_mask", active_mask)

        writable_mask = torch.zeros(self.page_size, dtype=torch.bool)
        if writable_count > 0:
            w_cnt = min(act, int(writable_count))
            writable_mask[act - w_cnt : act] = True
        self.register_buffer("writable_mask", writable_mask)
        self.register_buffer("paired_global_id", torch.full((self.page_size,), -1, dtype=torch.long))
        self.register_buffer("pair_ttl", torch.zeros(self.page_size, dtype=torch.int32))
        self.register_buffer("pair_max_ttl", torch.zeros(self.page_size, dtype=torch.int32))

        self._reset_weights()
        self.span = SpanRows(config) if config and config.span_top_k else None
        if self.span is not None:
            with torch.no_grad():
                self.span.keys[self.writable_mask] = 0
                self.span.values[self.writable_mask] = 0

    def _reset_weights(self) -> None:
        assert self.U is not None and self.G is not None and self.V is not None and self.E is not None
        in_std = 1.0 / math.sqrt(self.d_model)
        out_std = 0.04 / math.sqrt(max(1.0, float(self.n_steps) * self.unit_rank))
        trans_std = 0.06 / math.sqrt(max(1.0, float(self.unit_rank)))
        nn.init.normal_(self.U, std=in_std)
        nn.init.normal_(self.G, std=in_std)
        nn.init.normal_(self.V, std=out_std)
        nn.init.normal_(self.E, std=trans_std)

    def _apply(self, fn: Any, recurse: bool = True) -> UnitPage:
        fp32_names = (
            "lock_factor",
            "balance_bias",
            "usage_ema",
            "variance_axis",
            "variance_ema",
            "U_scale",
            "G_scale",
            "V_scale",
            "E_scale",
        )
        saved = {name: getattr(self, name) for name in fp32_names}
        super()._apply(fn, recurse=recurse)
        for name, old in saved.items():
            cur = getattr(self, name)
            if cur.dtype in (torch.float16, torch.bfloat16):
                setattr(self, name, old.to(device=cur.device, dtype=torch.float32))
        return self

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        # Backward compatibility: legacy checkpoints without pair_ttl / pair_max_ttl default to 0 (cosine-only unbinding).
        for buf_name in ("pair_ttl", "pair_max_ttl"):
            key = f"{prefix}{buf_name}"
            if key in missing_keys:
                missing_keys.remove(key)
                getattr(self, buf_name).zero_()

    @staticmethod
    def _quantize_per_unit(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w_f = weight.detach().float()
        max_abs = w_f.abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        scale = max_abs / 127.0
        q = torch.round(w_f / scale).clamp(-127.0, 127.0).to(torch.int8)
        return q, scale

    def freeze_page_int8(self) -> dict[str, int]:
        """Freeze and quantize page weights to INT8, releasing full float tensors & optimizer state."""
        if self.is_int8_frozen:
            return {"before_bytes": self.storage_bytes(), "after_bytes": self.storage_bytes()}
        if self.span is not None and self.span.keys[self.writable_mask].count_nonzero():
            raise ValueError("clear or consolidate writable spans before freezing")
        before = self.storage_bytes()
        assert self.U is not None and self.G is not None and self.V is not None and self.E is not None
        self.U_q, self.U_scale = self._quantize_per_unit(self.U)
        self.G_q, self.G_scale = self._quantize_per_unit(self.G)
        self.V_q, self.V_scale = self._quantize_per_unit(self.V)
        self.E_q, self.E_scale = self._quantize_per_unit(self.E)

        self.U = None
        self.G = None
        self.V = None
        self.E = None
        self.k_in.requires_grad_(False)
        self.lock_factor.fill_(1.0)
        self.writable_mask.zero_()
        if self.span is not None:
            self.span.freeze()
        self.is_int8_frozen = True
        return {"before_bytes": before, "after_bytes": self.storage_bytes()}

    def unfreeze_page(self, dtype: torch.dtype = torch.float32) -> None:
        """Dequantize an INT8-frozen page back into trainable float parameters."""
        if not self.is_int8_frozen:
            return
        self.U = nn.Parameter((self.U_q.float() * self.U_scale).to(dtype))
        self.G = nn.Parameter((self.G_q.float() * self.G_scale).to(dtype))
        self.V = nn.Parameter((self.V_q.float() * self.V_scale).to(dtype))
        self.E = nn.Parameter((self.E_q.float() * self.E_scale).to(dtype))
        dev = self.k_in.device
        self.U_q = torch.empty(0, device=dev, dtype=torch.int8)
        self.U_scale = torch.empty(0, device=dev, dtype=torch.float32)
        self.G_q = torch.empty(0, device=dev, dtype=torch.int8)
        self.G_scale = torch.empty(0, device=dev, dtype=torch.float32)
        self.V_q = torch.empty(0, device=dev, dtype=torch.int8)
        self.V_scale = torch.empty(0, device=dev, dtype=torch.float32)
        self.E_q = torch.empty(0, device=dev, dtype=torch.int8)
        self.E_scale = torch.empty(0, device=dev, dtype=torch.float32)
        if self.span is not None:
            self.span.unfreeze(dtype)
        self.k_in.requires_grad_(True)
        self.is_int8_frozen = False

    def fetch_weights(
        self,
        local_ids: torch.Tensor,
        dtype: torch.dtype,
        *,
        need_e: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Gather (U, G, V, E) for selected local unit indices, dequantizing on demand if INT8-frozen."""
        if not self.is_int8_frozen:
            assert self.U is not None and self.G is not None and self.V is not None and self.E is not None
            e_out = self.E.index_select(0, local_ids).to(dtype) if need_e else None
            return (
                self.U.index_select(0, local_ids).to(dtype),
                self.G.index_select(0, local_ids).to(dtype),
                self.V.index_select(0, local_ids).to(dtype),
                e_out,
            )
        if dtype in (torch.bfloat16, torch.float16):
            u = self.U_q.index_select(0, local_ids).to(dtype) * self.U_scale.index_select(0, local_ids).to(dtype)
            g = self.G_q.index_select(0, local_ids).to(dtype) * self.G_scale.index_select(0, local_ids).to(dtype)
            v = self.V_q.index_select(0, local_ids).to(dtype) * self.V_scale.index_select(0, local_ids).to(dtype)
            e = (
                self.E_q.index_select(0, local_ids).to(dtype) * self.E_scale.index_select(0, local_ids).to(dtype)
                if need_e
                else None
            )
            return u, g, v, e
        u = (self.U_q.index_select(0, local_ids).float() * self.U_scale.index_select(0, local_ids)).to(dtype)
        g = (self.G_q.index_select(0, local_ids).float() * self.G_scale.index_select(0, local_ids)).to(dtype)
        v = (self.V_q.index_select(0, local_ids).float() * self.V_scale.index_select(0, local_ids)).to(dtype)
        e = (
            (self.E_q.index_select(0, local_ids).float() * self.E_scale.index_select(0, local_ids)).to(dtype)
            if need_e
            else None
        )
        return u, g, v, e

    def fetch_single_unit_float(self, local_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.tensor([local_idx], device=self.k_in.device, dtype=torch.long)
        u, g, v, e = self.fetch_weights(idx, torch.float32)
        return u[0], g[0], v[0], e[0]

    def logical_param_count(self) -> int:
        per_unit = (3 * self.unit_rank * self.d_model) + (self.d_routing * self.unit_rank) + self.d_routing
        extra = 0 if self.span is None else self.span.keys.numel() + (
            self.span.quantized.numel() if self.is_int8_frozen else self.span.values.numel())
        return self.page_size * per_unit + extra

    def storage_bytes(self) -> int:
        total = self.k_in.numel() * self.k_in.element_size()
        if self.span is not None:
            total += sum(t.numel() * t.element_size() for t in self.span.state_dict().values())
        if not self.is_int8_frozen:
            for p in (self.U, self.G, self.V, self.E):
                if p is not None:
                    total += p.numel() * p.element_size()
        else:
            for buf in (self.U_q, self.U_scale, self.G_q, self.G_scale, self.V_q, self.V_scale, self.E_q, self.E_scale):
                total += buf.numel() * buf.element_size()
        return total


class PagedUnitPool(nn.Module):
    """Unified layerless pool of paged dual-state compute units."""

    def __init__(self, config: SRGConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = int(config.d_model)
        self.d_routing = int(config.d_routing)
        self.unit_rank = int(config.unit_rank)
        self.page_size = int(config.page_size)
        self.max_pages = int(config.max_pages)
        self.top_k_writable = max(0, int(config.top_k_writable))
        self.routing_temp = float(config.routing_temp)
        self.revisit_decay = float(config.revisit_decay)
        self.revisit_damping = float(config.revisit_damping)
        self.balance_lr = float(config.balance_lr)
        self.pair_cos_threshold = float(config.pair_cos_threshold)
        self.pair_weight_cos_threshold = float(config.pair_weight_cos_threshold)
        self.pair_unbind_steps = int(config.pair_unbind_steps)
        self.pair_balance_weight = float(config.pair_balance_weight)
        self.split_epsilon = float(config.split_epsilon)
        self.axis_lr = float(config.axis_lr)
        self.n_steps = int(config.n_steps)
        self.register_buffer("pair_flush_step", torch.zeros(1, dtype=torch.int64))

        pages: list[UnitPage] = []
        remaining_writable = int(config.writable_slots)
        for p_idx in range(config.init_pages):
            if p_idx == config.init_pages - 1:
                w_cnt = min(self.page_size, remaining_writable)
                remaining_writable -= w_cnt
            else:
                w_cnt = 0
            pages.append(
                UnitPage(
                    self.page_size,
                    self.d_model,
                    self.d_routing,
                    self.unit_rank,
                    self.n_steps,
                    active_count=self.page_size,
                    writable_count=w_cnt, config=config,
                )
            )
        if remaining_writable > 0:
            for page in reversed(pages[:-1]):
                take = min(self.page_size, remaining_writable)
                if take > 0:
                    page.writable_mask[self.page_size - take :] = True
                    if page.span is not None:
                        with torch.no_grad():
                            page.span.keys[-take:] = 0
                            page.span.values[-take:] = 0
                    remaining_writable -= take
                if remaining_writable <= 0:
                    break

        self.pages = nn.ModuleList(pages)
        self.bifurcation_children = BifurcationChildren(config, pages[0].k_in)
        self._span_index = {}
        self._meta_cache: tuple[Any, ...] | None = None

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        key = f"{prefix}pair_flush_step"
        if key in missing_keys:
            missing_keys.remove(key)
            self.pair_flush_step.zero_()

    def split_bifurcation(self, source_member_id, direction, threshold):
        """Return the negative ID of a new local member. Root IDs are nonnegative."""
        self.bifurcation_children = self.bifurcation_children.append(
            self, int(source_member_id), direction, float(threshold))
        return -len(self.bifurcation_children)

    @torch.no_grad()
    def revert_bifurcation_children(self, start=0):
        """Disable a suffix without modifying the source weights or earlier cuts."""
        bank = self.bifurcation_children
        if not 0 <= start <= len(bank):
            raise ValueError("invalid rollback offset")
        bank.active_mask[start:] = False

    @torch.no_grad()
    def shuffle_bifurcation_directions(self, seed=0, start=0):
        bank = self.bifurcation_children
        if not 0 <= start <= len(bank):
            raise ValueError("invalid shuffle offset")
        gen = torch.Generator().manual_seed(seed)
        groups = {}
        for i in range(start, len(bank)):
            if bank.active_mask[i]:
                groups.setdefault(int(bank.root_group_id[i]), []).append(i)
        for root, rows in groups.items():
            if len(rows) > 1:
                order = [rows[i] for i in torch.randperm(len(rows), generator=gen).tolist()]
                bank.direction[order] = bank.direction[order[1:]+order[:1]]
                continue
            # A single plane has no sibling. Permute coordinates in this group.
            i, = rows
            p, j = divmod(root, self.page_size)
            key = self.pages[p].k_in[j]
            vec = bank.direction[i]
            order = torch.randperm(self.d_routing, generator=gen)
            try:
                shuffled = bank.tangent(vec[order], key)
            except ValueError:
                shuffled = -vec
            vec.copy_(-vec if torch.allclose(vec, shuffled) else shuffled)

    def prepare_children(self, count):
        if len(self.bifurcation_children) != count:
            self.bifurcation_children = BifurcationChildren(
                self.config, self.pages[0].k_in, count).train(self.training)
        self.bifurcation_children._table = None

    @property
    def num_pages(self) -> int:
        return len(self.pages)

    @property
    def top_k(self) -> int:
        return self.config.seats_for_pages(self.num_pages)

    @property
    def total_slots(self) -> int:
        return len(self.pages) * self.page_size

    def active_unit_count(self) -> int:
        if any(p.active_mask.is_meta for p in self.pages):
            return self.total_slots
        return int(sum(int(p.active_mask.sum().item()) for p in self.pages))

    def writable_slot_ids(self) -> torch.Tensor:
        device = self.pages[0].k_in.device
        masks = [p.active_mask & p.writable_mask for p in self.pages]
        full = torch.cat(masks, dim=0)
        return torch.nonzero(full, as_tuple=False).squeeze(-1).to(device)

    @torch.no_grad()
    def span_candidate(self, key, value):
        slots = self.writable_slot_ids()
        if not len(slots) or not torch.isfinite(key).all() or not torch.isfinite(value).all():
            return {}
        current = self._span_keys(slots * self.unit_rank)
        scores = F.cosine_similarity(current.float(), key.float()[None], dim=-1)
        empty = (current.abs().sum(-1) == 0).nonzero().flatten()
        best = int(scores.argmax())
        if scores[best] < 0.94:
            best = int(empty[0]) if len(empty) else int(scores.argmin())
        return {int(slots[best]): {"span_key": key.detach(), "span_value": value.flatten().detach()}}

    @property
    def span_probe_count(self):
        # Floating point probes for reranking. The compact index is scanned separately.
        return min(self.total_slots * self.unit_rank,
                   (max(self.config.span_top_k, 128 * self.config.span_search_bands // self.unit_rank)
                    + self.config.span_top_k) * self.unit_rank)

    @torch.no_grad()
    def _span_order(self, locked_only):
        """Cache a symmetric int8 cosine index, invalidated on key or mask mutation."""
        tensors = [t for p in self.pages for t in (p.span.keys, p.active_mask, p.writable_mask)]
        stamp = tuple((t.device, t.data_ptr(), t._version) for t in tensors if not t.is_inference())
        cached = self._span_index.get(locked_only)
        if len(stamp) == len(tensors) and cached and stamp == cached[0]:
            return cached[1]
        codes, scales, masks = [], [], []
        for page in self.pages:
            keys = page.span.keys.float()
            active = page.active_mask & ~page.writable_mask if locked_only else page.active_mask
            masks.append(active[:, None] & keys.ne(0).any(-1))
            unit = F.normalize(keys.flatten(0, 1), dim=-1)
            scale = unit.abs().amax(-1).clamp_min(1e-12) / 127
            codes.append((unit / scale[:, None]).round().to(torch.int8))
            scales.append(scale)
        result = torch.cat(codes), torch.cat(scales), torch.cat(masks)
        self._span_index[locked_only] = (stamp, result)
        return result

    def _span_keys(self, indices):
        # Gather directions from their owning pages without stacking the pool.
        width = self.page_size * self.unit_rank
        if len(self.pages) == 1:
            return self.pages[0].span.keys.flatten(0, 1)[indices]
        flat = indices.flatten()
        keys = self.pages[0].span.keys.new_empty(len(flat), self.config.span_dim)
        for i, page in enumerate(self.pages):
            which = torch.where((flat >= i * width) & (flat < (i + 1) * width))[0]
            keys[which] = page.span.keys.flatten(0, 1)[flat[which] - i * width]
        return keys.view(*indices.shape, -1)

    @torch.no_grad()
    def _span_shortlist(self, flat, writable, locked_only, bank=None):
        codes, scales, valid = self._span_order(locked_only)
        k = self.config.span_top_k
        # Linear scan of compact directions. Only the shortlist touches
        # floating point keys. Bound the scratch space for dequantization.
        width = self.unit_rank
        limit = min(self.total_slots, max(k, 128 * self.config.span_search_bands // width))
        dtype = torch.float16 if flat.is_cuda else torch.float32
        query = flat.to(dtype)
        parts = [F.linear(query, chunk.to(dtype)).float() for chunk in codes.split(32768)]
        approx = (torch.cat(parts, 1) * scales).view(len(flat), -1, width)
        scores = approx.masked_fill(~valid, -torch.inf).amax(-1) + 0.18 * writable.T
        candidates = scores.topk(limit, -1).indices
        ids = candidates[..., None] * width + torch.arange(width, device=flat.device)
        raw = self._span_keys(ids) if bank is None else bank[ids]
        keys = F.normalize(raw.float(), dim=-1)
        exact = (keys * flat[:, None, None]).sum(-1).masked_fill(~valid[candidates], -torch.inf)
        best = (exact.amax(-1) + 0.18 * writable[candidates, 0]).topk(k, -1)
        return candidates.gather(1, best.indices)

    def span_features(self, address, *, locked_only=False):
        """Exact on small banks. Bound the number of key probes on larger pools."""
        flat = address.reshape(-1, self.config.span_dim).float()
        use_exact_gpu = (
            self.config.fast_dispatch
            and flat.is_cuda
            and self.total_slots * self.unit_rank <= 131072
        )
        if not use_exact_gpu and self.span_probe_count < self.total_slots * self.unit_rank:
            writable = torch.cat([p.writable_mask for p in self.pages])[:, None]
            active = torch.cat([p.active_mask for p in self.pages])[:, None]
            if locked_only:
                active = active & ~writable
            indices, weights = [], []
            bank = None
            chunk = 64
            if self.config.fast_dispatch and len(flat) >= 64:
                # One bank view per step avoids a host synchronization per page
                # and query block. Limit both score and reranking scratch space.
                bank = torch.cat([p.span.keys.flatten(0, 1) for p in self.pages])
                width = max(self.total_slots * self.unit_rank, self.span_probe_count * self.config.span_dim)
                chunk = max(1, min(1024, (16 << 20) // width))
            offsets = torch.arange(self.unit_rank, device=flat.device)
            for batch in flat.split(chunk):
                ids = self._span_shortlist(batch, writable, locked_only, bank)
                coords = ids[..., None] * self.unit_rank + offsets
                keys = self._span_keys(coords) if bank is None else bank[coords]
                valid = active[ids] & keys.ne(0).any(-1)
                scores = (F.normalize(keys.float(), dim=-1) * batch[:, None, None]).sum(-1)
                selected = (scores + 0.18 * writable[ids]).masked_fill(~valid, -torch.inf)
                indices.append(ids)
                weights.append(self._span_weights(selected, batch))
            return torch.cat(indices), torch.cat(weights)
        keys = torch.cat([page.span.keys for page in self.pages], 0)
        valid = torch.cat([p.active_mask for p in self.pages])[:, None] & (keys.abs().sum(-1) > 0)
        writable = torch.cat([p.writable_mask for p in self.pages])[:, None]
        if locked_only:
            valid = valid & ~writable
        norm_keys = F.normalize(keys.float().flatten(0, 1), dim=-1)
        if flat.is_cuda and self.config.fast_dispatch and torch.is_autocast_enabled():
            mm_dtype = torch.get_autocast_dtype("cuda")
            score = F.linear(flat.to(mm_dtype), norm_keys.to(mm_dtype)).float()
        else:
            score = F.linear(flat, norm_keys)
        score = score.view(-1, self.total_slots, self.unit_rank)
        # A nearby temporary correction has precedence over a stale locked read.
        score = (score + 0.18 * writable).masked_fill(~valid, -torch.inf)
        ids = score.amax(-1).topk(self.config.span_top_k, -1).indices
        selected = score.gather(1, ids.unsqueeze(-1).expand(-1, -1, self.unit_rank))
        return ids, self._span_weights(selected, flat)

    @staticmethod
    def _span_weights(selected, flat):
        logits = (selected * 32).flatten(1)
        h = logits.masked_fill(~logits.isfinite().any(1, keepdim=True), 0).softmax(-1)
        h = h.masked_fill(~logits.isfinite(), 0) * flat.abs().sum(-1, keepdim=True).gt(0)
        return h.view_as(selected)

    def read_spans(self, address, *, trace=None, locked_only=False):
        ids, h = self.span_features(address, locked_only=locked_only)
        if trace is not None:
            trace.append(ids.view(*address.shape[:-1], -1).detach())
        if len(self.pages) == 1:
            emission = self.pages[0].span.emit(ids.flatten(), h.flatten(0, 1), compact=self.config.fast_dispatch)
            return emission.view(*ids.shape, -1).sum(1).to(address.dtype).view(
                *address.shape[:-1], self.config.span_width, self.d_model)
        if self.config.fast_dispatch and all(not p.is_int8_frozen and p.span.values is not None for p in self.pages):
            all_vals = torch.cat([p.span.values.flatten(0, 1) for p in self.pages], dim=0)
            rank = h.size(-1)
            rows = ids.flatten()[:, None] * rank + torch.arange(rank, device=h.device)
            emission = F.embedding_bag(
                rows,
                all_vals,
                mode="sum",
                per_sample_weights=h.flatten(0, 1).to(all_vals.dtype),
            )
            return emission.view(*ids.shape, -1).sum(1).to(address.dtype).view(
                *address.shape[:-1], self.config.span_width, self.d_model)
        out = address.new_zeros((ids.size(0), self.config.span_width * self.d_model))
        for i, page in enumerate(self.pages):
            local = ids - i * self.page_size
            rows, cols = torch.where((local >= 0) & (local < self.page_size))
            emission = page.span.emit(local[rows, cols], h[rows, cols], compact=self.config.fast_dispatch)
            out.index_add_(0, rows, emission.to(out.dtype))
        return out.view(*address.shape[:-1], self.config.span_width, self.d_model)

    @torch.no_grad()
    def clear_span_slots(self):
        for page in self.pages:
            if page.span is not None and not page.is_int8_frozen:
                page.span.keys[page.writable_mask] = 0
                page.span.values[page.writable_mask] = 0

    def _collect_routing_tensors(
        self,
        *,
        precomputed_keys: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int, bool]]:
        all_keys = (
            precomputed_keys
            if precomputed_keys is not None
            else torch.cat([F.normalize(p.k_in.float(), p=2.0, dim=-1, eps=1e-6) for p in self.pages], dim=0)
        )
        all_bias = torch.cat([p.balance_bias.float() for p in self.pages], dim=0)
        # Cache static mask tensors, writable indices, and active/pair counts separately from
        # balance_bias so per-step balance updates never force a GPU->CPU .tolist() sync.
        bufs = [
            t
            for p in self.pages
            for t in (p.active_mask, p.paired_global_id, p.writable_mask)
        ]
        stamp = tuple((t.device, t.data_ptr(), t._version) for t in bufs if not t.is_inference())
        if len(stamp) == len(bufs) and self._meta_cache is not None and self._meta_cache[0] == stamp:
            all_active, all_pairs, all_writable, writable_indices, counts_meta = self._meta_cache[1]
            return all_keys, all_bias, all_active, all_pairs, all_writable, writable_indices, counts_meta

        all_active = torch.cat([p.active_mask for p in self.pages], dim=0)
        all_pairs = torch.cat([p.paired_global_id for p in self.pages], dim=0)
        all_writable = torch.cat([p.writable_mask for p in self.pages], dim=0)
        writable_indices = torch.nonzero(all_active & all_writable, as_tuple=False).squeeze(-1)
        total_slots = all_keys.shape[0]
        has_pair = (all_pairs >= 0) & (all_pairs < total_slots)
        n_writable_act, n_locked_act, paired = torch.stack(
            ((all_active & all_writable).sum(), (all_active & (~all_writable)).sum(), has_pair.any())
        ).tolist()
        counts_meta = (int(n_writable_act), int(n_locked_act), bool(paired))
        if len(stamp) == len(bufs):
            self._meta_cache = (stamp, (all_active, all_pairs, all_writable, writable_indices, counts_meta))
        return all_keys, all_bias, all_active, all_pairs, all_writable, writable_indices, counts_meta

    @torch.no_grad()
    def flush_diverged_pairs(self, *, all_keys: torch.Tensor | None = None) -> int:
        """Unbind paired twins whose keys or output weights specialized, or whose TTL expired.

        Safe to call outside autograd (including under FSDP when unsharded ``all_keys`` are
        provided or local parameter shards are 1D/empty), preventing long-term pair lock-in
        and parent starvation across consecutive SSE expansions.
        """
        all_pairs = torch.cat([p.paired_global_id for p in self.pages], dim=0)
        total = int(all_pairs.shape[0])
        valid = torch.nonzero((all_pairs >= 0) & (all_pairs < total), as_tuple=False).flatten()
        if valid.numel() == 0:
            return 0
        keys_ok = all(
            p.k_in.ndim == 2 and p.k_in.shape == (self.page_size, self.d_routing) for p in self.pages
        )
        if keys_ok:
            # Always prefer fresh post-optimizer-step keys when unsharded so divergence is detected immediately.
            all_keys = torch.cat(
                [F.normalize(p.k_in.float(), p=2.0, dim=-1, eps=1e-6) for p in self.pages], dim=0
            )
        elif all_keys is not None and all_keys.ndim == 2 and all_keys.shape == (total, self.d_routing):
            keys_ok = True
        else:
            all_keys = None
        all_ttl = torch.cat([p.pair_ttl for p in self.pages], dim=0)
        all_max_ttl = torch.cat([p.pair_max_ttl for p in self.pages], dim=0)

        unbound = 0
        for a in valid.tolist():
            b = int(all_pairs[a].item())
            if b < 0 or b >= total or int(all_pairs[b].item()) != a:
                p_a, l_a = divmod(a, self.page_size)
                self.pages[p_a].paired_global_id[l_a] = -1
                self.pages[p_a].pair_ttl[l_a] = 0
                self.pages[p_a].pair_max_ttl[l_a] = 0
                unbound += 1
                continue
            if b <= a:
                continue
            max_t = max(int(all_max_ttl[a].item()), int(all_max_ttl[b].item()))
            cur_t = min(int(all_ttl[a].item()), int(all_ttl[b].item()))
            cos_k = float((all_keys[a] * all_keys[b]).sum().item()) if (keys_ok and all_keys is not None) else 1.0
            should_unbind = (keys_ok and cos_k <= self.pair_cos_threshold) or (max_t > 0 and cur_t <= 0)
            if not should_unbind and max_t > 0 and self.pair_weight_cos_threshold < 1.0:
                p_a, l_a = divmod(a, self.page_size)
                p_b, l_b = divmod(b, self.page_size)
                pg_a, pg_b = self.pages[p_a], self.pages[p_b]
                v_ready = (
                    not pg_a.is_int8_frozen
                    and not pg_b.is_int8_frozen
                    and pg_a.V is not None
                    and pg_b.V is not None
                    and pg_a.V.ndim == 3
                    and pg_b.V.ndim == 3
                    and pg_a.V.shape[0] == self.page_size
                    and pg_b.V.shape[0] == self.page_size
                )
                if v_ready:
                    va = pg_a.V.data[l_a].float().reshape(-1)
                    vb = pg_b.V.data[l_b].float().reshape(-1)
                    cos_v = float(F.cosine_similarity(va, vb, dim=0, eps=1e-6).item())
                    if cos_v <= self.pair_weight_cos_threshold:
                        should_unbind = True
            if should_unbind:
                p_a, l_a = divmod(a, self.page_size)
                p_b, l_b = divmod(b, self.page_size)
                self.pages[p_a].paired_global_id[l_a] = -1
                self.pages[p_a].pair_ttl[l_a] = 0
                self.pages[p_a].pair_max_ttl[l_a] = 0
                self.pages[p_b].paired_global_id[l_b] = -1
                self.pages[p_b].pair_ttl[l_b] = 0
                self.pages[p_b].pair_max_ttl[l_b] = 0
                unbound += 1
        if unbound > 0:
            self._meta_cache = None
        return unbound

    def _resolve_exclusion_pairs(
        self,
        all_keys: torch.Tensor,
        all_pairs: torch.Tensor,
    ) -> list[tuple[int, int]]:
        """Return active paired-exclusion twins above cosine threshold; unbind specialized pairs."""
        pairs: list[tuple[int, int]] = []
        valid_ids = torch.nonzero(all_pairs >= 0, as_tuple=False).squeeze(-1)
        if valid_ids.numel() == 0:
            return pairs
        total = all_keys.shape[0]
        for a_t in valid_ids.tolist():
            b = int(all_pairs[a_t].item())
            if b <= a_t or b >= total:
                continue
            if int(all_pairs[b].item()) != a_t:
                continue
            cos_ab = float((all_keys[a_t] * all_keys[b]).sum().item())
            if cos_ab > self.pair_cos_threshold:
                pairs.append((a_t, b))
            else:
                p_a, l_a = divmod(a_t, self.page_size)
                p_b, l_b = divmod(b, self.page_size)
                self.pages[p_a].paired_global_id[l_a] = -1
                self.pages[p_a].pair_ttl[l_a] = 0
                self.pages[p_a].pair_max_ttl[l_a] = 0
                self.pages[p_b].paired_global_id[l_b] = -1
                self.pages[p_b].pair_ttl[l_b] = 0
                self.pages[p_b].pair_max_ttl[l_b] = 0
        return pairs

    def _selected_weights(self, gid, dtype, *, need_e: bool = True):
        """Gather sorted, distinct hits without concatenating the full base."""
        bank = self.bifurcation_children
        has_bank = len(bank) > 0
        sources = [*self.pages, bank] if has_bank else self.pages

        def _fetch(src: Any, local_ids: torch.Tensor):
            if isinstance(src, UnitPage):
                return src.fetch_weights(local_ids, dtype, need_e=need_e)
            return src.fetch_weights(local_ids, dtype)

        if len(sources) == 1:
            return _fetch(sources[0], gid)
        boundaries = torch.arange(1, len(sources), device=gid.device) * self.page_size
        ends = torch.searchsorted(gid, boundaries).tolist() + [len(gid)]
        pieces = []
        start = 0
        for index, end in enumerate(ends):
            if end > start:
                pieces.append(_fetch(sources[index], gid[start:end] - index * self.page_size))
                start = end
        if len(pieces) == 1:
            return pieces[0]
        return tuple(None if part[0] is None else torch.cat(part) for part in zip(*pieces))

    def prepare_packed_step_cache(
        self,
        x_sample: torch.Tensor,
        *,
        ablate_transitions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor] | None:
        """Build once-per-forward routing keys and (when within memory budget) packed UG/VE banks.

        Reusing ``(all_keys, ug_all, ve_all, keys_lowp)`` across all ``n_steps`` recurrent routing
        steps eliminates repeated FP32->BF16 weight casting and enables fused gather/scatter-add
        Triton launches. For multi-GB pools (e.g., ``srg_v4_8b_a1b``) or low-batch autoregressive
        inference on large pools, skips copying ``ug_all``/``ve_all`` (returning ``None`` for the
        weight banks while retaining cached routing keys) so dispatch runs zero-copy over pages or
        selectively gathers only active units.
        """
        if not self.config.fast_dispatch or len(self.bifurcation_children) > 0:
            return None
        matmul_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x_sample.is_cuda and torch.is_autocast_enabled())
            else x_sample.dtype
        )
        can_kernel = can_use_fast_grouped_unit_kernel(
            x_sample,
            self.pages,
            backend=self.config.kernel_backend,
            d_model=self.d_model,
            d_routing=self.d_routing,
            unit_rank=self.unit_rank,
        )
        if not can_kernel:
            if not self.training and self.total_slots >= 256:
                all_keys = torch.cat([F.normalize(p.k_in.float(), p=2.0, dim=-1, eps=1e-6) for p in self.pages], dim=0)
                return all_keys, None, None, all_keys.to(matmul_dtype)
            return None

        all_keys = torch.cat([F.normalize(p.k_in.float(), p=2.0, dim=-1, eps=1e-6) for p in self.pages], dim=0)
        keys_lowp = all_keys.to(matmul_dtype)

        elem_bytes = 2 if matmul_dtype in (torch.bfloat16, torch.float16) else 4
        ve_dim = self.d_model if ablate_transitions else (self.d_model + self.d_routing)
        est_packed_bytes = (
            self.total_slots * ((2 * self.unit_rank * self.d_model) + (ve_dim * self.unit_rank)) * elem_bytes
        )
        max_bytes = int(self.config.packed_step_cache_max_mb) * (1 << 20)
        n_tokens = int(x_sample.shape[0] * x_sample.shape[1]) if x_sample.ndim >= 2 else int(x_sample.shape[0])
        low_batch_infer_large_pool = (
            (not self.training) and (n_tokens <= 16) and (est_packed_bytes > (256 << 20))
        )
        if max_bytes == 0 or est_packed_bytes > max_bytes or low_batch_infer_large_pool:
            return all_keys, None, None, keys_lowp

        ug_all = torch.cat([torch.cat((p.U.to(matmul_dtype), p.G.to(matmul_dtype)), dim=1) for p in self.pages], dim=0)
        if ablate_transitions:
            ve_all = torch.cat([p.V.to(matmul_dtype) for p in self.pages], dim=0)
        else:
            ve_all = torch.cat([torch.cat((p.V.to(matmul_dtype), p.E.to(matmul_dtype)), dim=1) for p in self.pages], dim=0)
        return all_keys, ug_all, ve_all, keys_lowp

    def _sparse_low_batch_dispatch(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        gates: torch.Tensor,
        ablate: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Selective active-unit gather dispatch for low-batch inference on large/INT8 pools.

        Reads only the ``<= n*k`` unique active units (e.g. 16 / 4,608 units in 8B-A1B) rather
        than scanning or copying inactive pages, and transparently dequantizes INT8-frozen units.
        Uses a streamlined single-token fast path (``n == 1``) for robot full-duplex decode that
        eliminates ``unique()``, ``return_inverse``, and ``index_add_`` overhead.
        """
        n, k = ids.shape
        acc_dtype = torch.float32 if (x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)) else x.dtype
        matmul_dtype = x.dtype
        if x.is_cuda and torch.is_autocast_enabled():
            matmul_dtype = torch.get_autocast_dtype("cuda")
        x_mm = x if x.dtype == matmul_dtype else x.to(matmul_dtype)

        if n == 1:
            # Top-K routing yields K distinct unit IDs for one token: sort once and contract directly.
            sorted_ids, perm = ids[0].sort()
            g_sorted = gates[0].index_select(0, perm).float()
            u_sel, g_sel, v_sel, e_sel = self._selected_weights(sorted_ids, matmul_dtype, need_e=not ablate)
            x0 = x_mm[0]  # (d_model,)
            a1 = torch.einsum("krd,d->kr", u_sel, x0)
            a2 = torch.einsum("krd,d->kr", g_sel, x0)
            h = (
                F.normalize(F.silu(a2.float()) * a1.float(), p=2.0, dim=-1, eps=1e-6)
                * g_sorted.unsqueeze(-1)
            ).to(matmul_dtype)
            dx0 = torch.einsum("kdr,kr->d", v_sel, h).to(acc_dtype).unsqueeze(0)
            if not ablate and e_sel is not None:
                dr0 = torch.einsum("kdr,kr->d", e_sel, h).to(acc_dtype).unsqueeze(0)
            else:
                dr0 = torch.zeros((1, self.d_routing), device=x.device, dtype=acc_dtype)
            return dx0.to(x.dtype), dr0.to(x.dtype)

        flat_ids = ids.reshape(-1)
        uniq_ids, inv = flat_ids.unique(sorted=True, return_inverse=True)
        u_sel, g_sel, v_sel, e_sel = self._selected_weights(uniq_ids, matmul_dtype, need_e=not ablate)

        tok_ids = torch.arange(n, device=x.device, dtype=torch.long).repeat_interleave(k)
        x_assign = x_mm.index_select(0, tok_ids).unsqueeze(-1)

        a1 = torch.bmm(u_sel.index_select(0, inv), x_assign).squeeze(-1)
        a2 = torch.bmm(g_sel.index_select(0, inv), x_assign).squeeze(-1)
        h = (
            F.normalize(F.silu(a2.float()) * a1.float(), p=2.0, dim=-1, eps=1e-6)
            * gates.reshape(-1, 1).float()
        ).to(matmul_dtype)
        h_col = h.unsqueeze(-1)

        dx_assign = torch.bmm(v_sel.index_select(0, inv), h_col).squeeze(-1)
        dx = torch.zeros((n, self.d_model), device=x.device, dtype=acc_dtype)
        dx.index_add_(0, tok_ids, dx_assign.to(acc_dtype))

        dr = torch.zeros((n, self.d_routing), device=x.device, dtype=acc_dtype)
        if not ablate and e_sel is not None:
            dr_assign = torch.bmm(e_sel.index_select(0, inv), h_col).squeeze(-1)
            dr.index_add_(0, tok_ids, dr_assign.to(acc_dtype))
        return dx.to(x.dtype), dr.to(x.dtype)

    def _zero_sync_kernel_dispatch(self, x, ids, gates, ablate, *, packed_weights=None):
        """Zero-CPU-sync fused gather-UG + norm-SwiGLU-gate + scatter-add VE dispatch."""
        n, k = ids.shape
        flat = ids.flatten()
        if x.is_cuda:
            order = flat.to(torch.int16).argsort() if self.total_slots <= 32767 else flat.to(torch.int32).argsort()
        else:
            order = flat.argsort()
        counts = torch.bincount(flat, minlength=self.total_slots)
        offs = counts.cumsum(0).to(torch.int32)
        tokens = (order // k).to(torch.int32)

        acc_dtype = torch.float32 if (x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)) else x.dtype
        matmul_dtype = x.dtype
        if x.is_cuda and torch.is_autocast_enabled():
            matmul_dtype = torch.get_autocast_dtype("cuda")

        g_sorted = gates.flatten().to(matmul_dtype).index_select(0, order)
        backend = self.config.kernel_backend

        if packed_weights is not None:
            ug_all, ve_all = packed_weights
            x_mm = x if x.dtype == matmul_dtype else x.to(matmul_dtype)
            # Gather-in-kernel UG eliminates [M, d_model] x_sorted allocation & HBM traffic.
            ug_out = grouped_linear_gather(x_mm, tokens, offs, ug_all, backend=backend)
            # Single-kernel fused SwiGLU + L2-Normalize + scalar gate in FP32 registers.
            h = fused_norm_swiglu_gate(ug_out, g_sorted, eps=1e-6, backend=backend)
            # Fused VE scatter-add-in-kernel eliminates [M, d_model] values & FP32 cast buffers.
            ve_acc = grouped_linear_scatter_add(h, tokens, offs, ve_all, n, backend=backend)
            if ablate or ve_all.shape[1] == self.d_model:
                dr = torch.zeros((n, self.d_routing), device=x.device, dtype=x.dtype)
                return ve_acc.to(x.dtype), dr
            dx_acc, dr_acc = ve_acc.split((self.d_model, self.d_routing), dim=-1)
            return dx_acc.to(x.dtype), dr_acc.to(x.dtype)

        x_sorted = x.to(matmul_dtype).index_select(0, tokens.long())
        u_pages = tuple(p.U for p in self.pages)
        g_pages = tuple(p.G for p in self.pages)
        v_pages = tuple(p.V for p in self.pages)

        a1 = grouped_linear_pages(x_sorted, offs, u_pages, backend=backend)
        a2 = grouped_linear_pages(x_sorted, offs, g_pages, backend=backend)
        h = (F.normalize(F.silu(a2.float()) * a1.float(), p=2.0, dim=-1, eps=1e-6) * g_sorted.unsqueeze(-1).float()).to(matmul_dtype)

        values = grouped_linear_pages(h, offs, v_pages, backend=backend)
        dx = torch.zeros((n, self.d_model), device=x.device, dtype=acc_dtype)
        dx.index_add_(0, tokens.long(), values.to(acc_dtype))

        dr = torch.zeros((n, self.d_routing), device=x.device, dtype=acc_dtype)
        if not ablate:
            e_pages = tuple(p.E for p in self.pages)
            change = grouped_linear_pages(h, offs, e_pages, backend=backend)
            dr.index_add_(0, tokens.long(), change.to(acc_dtype))
        return dx.to(x.dtype), dr.to(x.dtype)

    def _grouped_dispatch(self, x, ids, gates, ablate, *, packed_weights=None):
        """One global sort and memory-bounded per-page grouped BMM dispatch.

        Avoids concatenating all pages into full-base FP32 scratch copies so large
        multi-page pools (e.g., 14-32 pages at 1.5B+) keep temporary VRAM O(1 page)
        while preserving zero-copy full-page BMM whenever a page is densely populated.
        """
        bank = self.bifurcation_children
        has_children = len(bank) > 0
        if (
            not self.training
            and not has_children
            and packed_weights is None
            and ids.numel() <= 64
            and (self.total_slots >= 256 or any(p.is_int8_frozen for p in self.pages))
        ):
            return self._sparse_low_batch_dispatch(x, ids, gates, ablate)
        if not has_children and (
            packed_weights is not None
            or can_use_fast_grouped_unit_kernel(
                x,
                self.pages,
                backend=self.config.kernel_backend,
                d_model=self.d_model,
                d_routing=self.d_routing,
                unit_rank=self.unit_rank,
            )
        ):
            return self._zero_sync_kernel_dispatch(x, ids, gates, ablate, packed_weights=packed_weights)

        n, k = ids.shape
        flat = ids.flatten()
        if has_children:
            flat = torch.where(flat < 0, self.total_slots - 1 - flat, flat)
        order = flat.argsort()
        counts = flat.new_zeros(self.total_slots + len(bank)).scatter_add_(0, flat, torch.ones_like(flat))
        starts = counts.cumsum(0) - counts
        cuts = [0, 32, 96, 192, 384, n] if n * k >= 65536 and n > 384 else [0, 32, max(n, 33)]
        bounds = counts.new_tensor(cuts)
        acc_dtype = torch.float32 if (x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)) else x.dtype
        dx = torch.zeros((n, self.d_model), device=x.device, dtype=acc_dtype)
        dr = torch.zeros((n, self.d_routing), device=x.device, dtype=acc_dtype)
        matmul_dtype = x.dtype
        if x.is_cuda and torch.is_autocast_enabled():
            matmul_dtype = torch.get_autocast_dtype("cuda")
        compact = x.to(matmul_dtype)
        flat_gates = gates.flatten().to(matmul_dtype)

        if has_children:
            masks = (counts[None, :] > bounds[:-1, None]) & (counts[None, :] <= bounds[1:, None])
            sizes = torch.stack((masks.sum(1), (counts[None, :] * masks).amax(1)), -1).tolist()
            ranking = counts.argsort(descending=True)
            start = 0
            for count, width in reversed(sizes):
                if not width:
                    continue
                gid = ranking[start : start + count].sort().values
                start += count
                u, g, v, e = self._selected_weights(gid, matmul_dtype)
                pos = torch.arange(width, device=x.device)
                valid = pos < counts[gid, None]
                at = (starts[gid, None] + pos).clamp_max(flat.numel() - 1)
                slots = order[at]
                tokens = slots // k
                scale = flat_gates[slots] * valid.to(matmul_dtype)
                inputs = compact.index_select(0, tokens.flatten()).view(-1, width, self.d_model)
                a1 = torch.bmm(inputs, u.transpose(1, 2))
                a2 = torch.bmm(inputs, g.transpose(1, 2))
                h = F.normalize(F.silu(a2) * a1, dim=-1, eps=1e-6) * scale[..., None]
                flat_tok = tokens.flatten()
                values = torch.bmm(h, v.transpose(1, 2))
                dx.index_add_(0, flat_tok, values.flatten(0, 1).to(acc_dtype))
                if not ablate:
                    change = torch.bmm(h, e.transpose(1, 2))
                    dr.index_add_(0, flat_tok, change.flatten(0, 1).to(acc_dtype))
            return dx.to(x.dtype), dr.to(x.dtype)

        populations = counts.view(self.num_pages, self.page_size)
        masks = (populations[:, None] > bounds[:-1, None]) & (populations[:, None] <= bounds[1:, None])
        page_summary = torch.stack(
            ((populations > 0).sum(1), populations.amax(1), populations.sum(1)),
            dim=-1,
        )
        bucket_sizes = torch.stack((masks.sum(2), (populations[:, None] * masks).amax(2)), dim=-1)
        meta_list = torch.cat((page_summary, bucket_sizes.flatten(1)), dim=-1).tolist()
        ranking = populations.argsort(1, descending=True)

        for i, row_meta in enumerate(meta_list):
            p_active, p_max, p_total = row_meta[0], row_meta[1], row_meta[2]
            if not p_active:
                continue
            page = self.pages[i]
            base_gid = i * self.page_size

            # Zero-copy full-page BMM when every unit in the page is hit and load is well-balanced.
            if (
                not page.is_int8_frozen
                and p_active == self.page_size
                and p_max > 0
                and (p_max <= 64 or p_total * 20 >= 11 * self.page_size * p_max)
            ):
                assert page.U is not None and page.G is not None and page.V is not None and page.E is not None
                gid = torch.arange(base_gid, base_gid + self.page_size, device=x.device)
                pos = torch.arange(p_max, device=x.device)
                valid = pos < populations[i][:, None]
                at = (starts[gid, None] + pos).clamp_max(flat.numel() - 1)
                slots = order[at]
                tokens = slots // k
                scale = flat_gates[slots] * valid.to(matmul_dtype)
                inputs = compact.index_select(0, tokens.flatten()).view(self.page_size, p_max, self.d_model)
                u_w = page.U if page.U.dtype == matmul_dtype else page.U.to(matmul_dtype)
                g_w = page.G if page.G.dtype == matmul_dtype else page.G.to(matmul_dtype)
                v_w = page.V if page.V.dtype == matmul_dtype else page.V.to(matmul_dtype)
                a1 = torch.bmm(inputs, u_w.transpose(1, 2))
                a2 = torch.bmm(inputs, g_w.transpose(1, 2))
                h = F.normalize(F.silu(a2) * a1, dim=-1, eps=1e-6) * scale[..., None]
                flat_tok = tokens.flatten()
                values = torch.bmm(h, v_w.transpose(1, 2))
                dx.index_add_(0, flat_tok, values.flatten(0, 1).to(acc_dtype))
                if not ablate:
                    e_w = page.E if page.E.dtype == matmul_dtype else page.E.to(matmul_dtype)
                    change = torch.bmm(h, e_w.transpose(1, 2))
                    dr.index_add_(0, flat_tok, change.flatten(0, 1).to(acc_dtype))
                continue

            groups = [(row_meta[3 + 2 * b], row_meta[4 + 2 * b]) for b in range(len(cuts) - 1)]
            nonempty_buckets = sum(1 for _, w in groups if w)
            precast = (
                not page.is_int8_frozen
                and page.U is not None
                and page.U.dtype != matmul_dtype
                and nonempty_buckets > 1
                and p_active > self.page_size // 2
            )
            if precast:
                assert page.U is not None and page.G is not None and page.V is not None and page.E is not None
                u_page = page.U.to(matmul_dtype)
                g_page = page.G.to(matmul_dtype)
                v_page = page.V.to(matmul_dtype)
                e_page = page.E.to(matmul_dtype) if not ablate else None
            else:
                u_page = g_page = v_page = e_page = None

            start = 0
            for count, width in reversed(groups):
                if not width:
                    continue
                rows = ranking[i, start : start + count]
                start += count
                gid = base_gid + rows
                pos = torch.arange(width, device=x.device)
                valid = pos < counts[gid, None]
                at = (starts[gid, None] + pos).clamp_max(flat.numel() - 1)
                slots = order[at]
                tokens = slots // k
                scale = flat_gates[slots] * valid.to(matmul_dtype)
                inputs = compact.index_select(0, tokens.flatten()).view(count, width, self.d_model)
                if precast:
                    assert u_page is not None and g_page is not None and v_page is not None
                    u = u_page.index_select(0, rows)
                    g = g_page.index_select(0, rows)
                    v = v_page.index_select(0, rows)
                    e = e_page.index_select(0, rows) if e_page is not None else None
                else:
                    u, g, v, e = page.fetch_weights(rows, matmul_dtype, need_e=not ablate)
                a1 = torch.bmm(inputs, u.transpose(1, 2))
                a2 = torch.bmm(inputs, g.transpose(1, 2))
                h = F.normalize(F.silu(a2) * a1, dim=-1, eps=1e-6) * scale[..., None]
                flat_tok = tokens.flatten()
                values = torch.bmm(h, v.transpose(1, 2))
                dx.index_add_(0, flat_tok, values.flatten(0, 1).to(acc_dtype))
                if not ablate:
                    assert e is not None
                    change = torch.bmm(h, e.transpose(1, 2))
                    dr.index_add_(0, flat_tok, change.flatten(0, 1).to(acc_dtype))
        return dx.to(x.dtype), dr.to(x.dtype)

    def forward_step(
        self,
        x_norm: torch.Tensor,
        routing_state: torch.Tensor,
        unit_damping: torch.Tensor,
        *,
        ablate_transitions: bool = False,
        update_stats: bool = False,
        slot_overrides: dict[int, dict[str, torch.Tensor]] | None = None,
        fixed_top_idx: torch.Tensor | None = None,
        fixed_gates: torch.Tensor | None = None,
        fixed_valid_mask: torch.Tensor | None = None,
        exact_quota_split: bool = False,
        fixed_members: torch.Tensor | None = None,
        member_trace: list | None = None,
        key_cache: list[torch.Tensor] | None = None,
        valid_mask_out: list[torch.Tensor] | None = None,
        active_token_mask: torch.Tensor | None = None,
        precomputed_keys: torch.Tensor | None = None,
        precomputed_keys_lowp: torch.Tensor | None = None,
        packed_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute one routing step across the unified paged unit pool."""
        bsz, seq_len, _ = x_norm.shape
        device = x_norm.device
        dtype = x_norm.dtype

        all_keys, all_bias, all_active, all_pairs, all_writable, writable_indices, counts_meta = (
            self._collect_routing_tensors(precomputed_keys=precomputed_keys)
        )
        if key_cache is not None and not key_cache:
            key_cache.append(all_keys.detach())
        total_slots = all_keys.shape[0]
        if unit_damping.shape[-1] < total_slots:
            unit_damping = F.pad(unit_damping, (0, total_slots - unit_damping.shape[-1]), value=0.0)

        if (
            x_norm.is_cuda
            and self.config.fast_dispatch
            and precomputed_keys_lowp is not None
            and not slot_overrides
            and not torch.are_deterministic_algorithms_enabled()
        ):
            raw_cos = torch.matmul(
                routing_state.to(precomputed_keys_lowp.dtype),
                precomputed_keys_lowp.transpose(0, 1),
            ).float()
        else:
            raw_cos = torch.matmul(routing_state.float(), all_keys.transpose(0, 1))

        if slot_overrides:
            raw_cos = raw_cos.clone()
            for gid, ov in slot_overrides.items():
                if "k" in ov and 0 <= gid < total_slots:
                    k_ov = F.normalize(ov["k"].float(), p=2.0, dim=-1, eps=1e-6)
                    raw_cos[:, :, gid] = torch.einsum("btd,bd->bt", routing_state.float(), k_ov)

        # 100% Vectorized Paired Exclusion with continuous TTL gate annealing & read-only forward semantics
        has_pair = (all_pairs >= 0) & (all_pairs < total_slots)
        active_pair: torch.Tensor | None = None
        pair_idx: torch.Tensor | None = None
        pair_progress: torch.Tensor | None = None
        loses_pair: torch.Tensor | None = None
        eff_damping = unit_damping.float()
        n_writable_act, n_locked_act, paired = counts_meta
        with torch.no_grad():
            if paired:
                pair_idx = all_pairs.clamp(0, total_slots - 1)
                cos_pairs = (all_keys * all_keys.index_select(0, pair_idx)).sum(dim=-1)
                all_ttl = torch.cat([p.pair_ttl for p in self.pages], dim=0)
                all_max_ttl = torch.cat([p.pair_max_ttl for p in self.pages], dim=0)
                ttl_sym = torch.minimum(all_ttl, all_ttl.index_select(0, pair_idx))
                max_ttl_sym = torch.maximum(all_max_ttl, all_max_ttl.index_select(0, pair_idx))
                ttl_alive = (max_ttl_sym <= 0) | (ttl_sym > 0)
                active_pair = has_pair & (cos_pairs > self.pair_cos_threshold) & ttl_alive
                if bool(active_pair.any()):
                    pair_progress = torch.where(
                        max_ttl_sym > 0,
                        (1.0 - ttl_sym.float() / max_ttl_sym.clamp(min=1).float()).clamp(0.0, 1.0),
                        torch.zeros_like(cos_pairs),
                    )
                    paired_damp = eff_damping.index_select(-1, pair_idx)
                    max_damp = torch.maximum(eff_damping, paired_damp)
                    # Full damping coupling at progress=0 (exact Step-0 zero-shock), relaxing smoothly to 0.
                    coupled_damp = eff_damping + (1.0 - pair_progress.view(1, 1, total_slots)) * (max_damp - eff_damping)
                    eff_damping = torch.where(
                        active_pair.view(1, 1, total_slots),
                        coupled_damp,
                        eff_damping,
                    )
                    # Pure raw_cos Voronoi tie-breaking (independent of pair_progress!) so advancing
                    # TTL progress across [0.0, 1.0] NEVER triggers clock-induced winner flips at
                    # 0.25 or 0.50: exact Step-0 zero shock, piecewise-constant on [0, 0.5], and C^0
                    # continuous loser gate ramp on [0.5, 1.0] (P1-R3-01).
                    twin_score = raw_cos
                    paired_twin_score = twin_score.index_select(-1, pair_idx)
                    idx_arange = torch.arange(total_slots, device=device)
                    loses_pair = active_pair.view(1, 1, total_slots) & (
                        (twin_score < paired_twin_score)
                        | ((twin_score == paired_twin_score) & (idx_arange > pair_idx).view(1, 1, total_slots))
                    )
                else:
                    active_pair = None

        if fixed_top_idx is not None:
            top_idx = fixed_top_idx
            valid_sel = (
                fixed_valid_mask.to(device=device, dtype=torch.bool)
                if fixed_valid_mask is not None
                else torch.ones_like(top_idx, dtype=torch.bool)
            )
            n_active = n_writable_act + n_locked_act if update_stats else total_slots
        else:
            with torch.no_grad():
                scores = (
                    raw_cos / self.routing_temp
                    + all_bias.view(1, 1, total_slots)
                    - self.revisit_damping * eff_damping
                )
                scores = scores.masked_fill(~all_active.view(1, 1, total_slots), float("-inf"))

                soft_mask: torch.Tensor | None = None
                if active_pair is not None and loses_pair is not None and pair_progress is not None:
                    # Hard -inf exclusion through progress <= 0.5 (exact Step-0 zero-shock and zero
                    # dead-candidate displacement at the midpoint), then smooth barrier penalty
                    # (2*(1-ramp)/ramp -> +inf as progress -> 0.5+ and 0 at progress=1.0) paired with
                    # a continuous 0 -> 1 gate ramp.
                    hard_phase = (pair_progress <= 0.5).view(1, 1, total_slots)
                    scores = scores.masked_fill(loses_pair & hard_phase, float("-inf"))
                    soft_mask = loses_pair & (~hard_phase)
                    if bool(soft_mask.any()):
                        ramp = ((pair_progress - 0.5) * 2.0).clamp(0.0, 1.0)
                        soft_pen = (2.0 * (1.0 - ramp) / ramp.clamp(min=1e-4)).clamp(max=1e4).view(1, 1, total_slots)
                        scores = torch.where(soft_mask, scores - soft_pen, scores)

                # Strictly Per-Token Dual-State Quota (ZERO cross-token/batch reductions):
                # Each token independently reserves up to k_w unpenalized finite writable seats as a
                # floor, then fills all remaining seats (up to k_eff) strictly by score across BOTH
                # locked and writable pools combined. Eliminates cross-token causal leakage (P0-E),
                # pre-split seat deficits, and 0.50->0.51 loser forced-seat jumps (P1-05/06).
                n_active = n_writable_act + n_locked_act
                k_eff = min(self.top_k, max(1, n_active))
                k_l_q, k_w_q = self.solve_dual_pool_quota(n_locked_act, n_writable_act, self.top_k, self.top_k_writable)

                if exact_quota_split:
                    # Unified exact dual-pool quota solver shared with fixed routing & apply_raw_stats (P1-R3-05).
                    sel_ids: list[torch.Tensor] = []
                    sel_vals: list[torch.Tensor] = []
                    if k_l_q > 0:
                        locked_indices = torch.nonzero(all_active & (~all_writable), as_tuple=False).squeeze(-1)
                        l_vals, rel_l = torch.topk(scores.index_select(-1, locked_indices), k=k_l_q, dim=-1)
                        sel_ids.append(locked_indices[rel_l])
                        sel_vals.append(l_vals)
                    if k_w_q > 0:
                        w_vals, rel_w = torch.topk(scores.index_select(-1, writable_indices), k=k_w_q, dim=-1)
                        sel_ids.append(writable_indices[rel_w])
                        sel_vals.append(w_vals)
                    top_idx = torch.cat(sel_ids, dim=-1)
                    top_rank = torch.cat(sel_vals, dim=-1)
                    valid_sel = torch.isfinite(top_rank)
                elif k_w_q > 0 and n_locked_act > 0:
                    w_scores = scores.index_select(-1, writable_indices)
                    w_floor_scores = (
                        w_scores.masked_fill(soft_mask.index_select(-1, writable_indices), float("-inf"))
                        if soft_mask is not None
                        else w_scores
                    )
                    k_w_floor = min(self.top_k_writable, n_writable_act, max(0, k_eff - 1))
                    w_vals, rel_w = torch.topk(w_floor_scores, k=k_w_floor, dim=-1)
                    w_valid = torch.isfinite(w_vals)
                    top_w = writable_indices[rel_w]
                    row_max = torch.where(
                        torch.isfinite(scores), scores, torch.full_like(scores, -1e9)
                    ).max(dim=-1, keepdim=True).values
                    rank_scores = scores.clone()
                    boosted = row_max + 1e5 + w_vals.clamp(-1e4, 1e4)
                    orig_w = scores.gather(-1, top_w)
                    rank_scores.scatter_(-1, top_w, torch.where(w_valid, boosted, orig_w))
                    top_rank, top_idx = torch.topk(rank_scores, k=k_eff, dim=-1)
                    valid_sel = torch.isfinite(top_rank)
                else:
                    top_rank, top_idx = torch.topk(scores, k=k_eff, dim=-1)
                    valid_sel = torch.isfinite(top_rank)

        # Decoupled local sigmoid gates with globally C^0([0, 1]^K)-continuous SSE normalization
        # across arbitrary staggered twin pairs, mixed rows, and K=1 loser-only rows (P1-R8-01):
        # Let s_j = 1 for normal valid units and s_j = clamp(2*(progress-0.5), 0, 1) for active twin
        # losers; row_scale = max_{j: pre_ramp_j > 0} s_j in [0, 1], and
        #   g_i = row_scale * (pre_ramp_i * s_i) / sum_j (pre_ramp_j * s_j).
        # Guarantees exact zero regime-switch jump at progress=0.50->0.51, at K=1 single-loser unlock,
        # AND when staggered twin pairs finish unbinding (TTL 1->0) with zero change in Top-K IDs!
        if fixed_gates is not None:
            pre_ramp = torch.where(
                valid_sel,
                fixed_gates.to(device=device, dtype=torch.float32),
                torch.zeros_like(fixed_gates, dtype=torch.float32),
            )
            top_loses: torch.Tensor | None = None
            if active_pair is not None and loses_pair is not None and pair_progress is not None:
                top_loses = valid_sel & torch.gather(loses_pair, dim=-1, index=top_idx)
                if bool(top_loses.any()):
                    top_prog = pair_progress.index_select(0, top_idx.reshape(-1)).view_as(top_idx)
                    loser_scale = ((top_prog - 0.5) * 2.0).clamp(0.0, 1.0)
                    slot_scale = torch.where(top_loses, loser_scale, torch.ones_like(pre_ramp))
                    slot_scale = torch.where(pre_ramp > 0.0, slot_scale, torch.zeros_like(pre_ramp))
                    scaled = pre_ramp * slot_scale
                    row_scale = slot_scale.max(dim=-1, keepdim=True).values
                    scaled_sum = scaled.sum(dim=-1, keepdim=True)
                    norm_gates = torch.where(
                        scaled_sum > 0.0,
                        (row_scale * scaled) / scaled_sum.clamp(min=1e-6),
                        torch.zeros_like(scaled),
                    )
                else:
                    top_loses = None
            if top_loses is None:
                denom = pre_ramp.sum(dim=-1, keepdim=True)
                norm_gates = torch.where(denom > 0.0, pre_ramp / denom.clamp(min=1e-6), torch.zeros_like(pre_ramp))
        else:
            top_raw = torch.gather(raw_cos, dim=-1, index=top_idx)
            pre_ramp = torch.where(valid_sel, torch.sigmoid(top_raw / self.routing_temp), torch.zeros_like(top_raw))
            top_loses = None
            if active_pair is not None and loses_pair is not None and pair_progress is not None:
                top_loses = valid_sel & torch.gather(loses_pair, dim=-1, index=top_idx)
                if bool(top_loses.any()):
                    top_prog = pair_progress.index_select(0, top_idx.reshape(-1)).view_as(top_idx)
                    loser_scale = ((top_prog - 0.5) * 2.0).clamp(0.0, 1.0)
                    slot_scale = torch.where(top_loses, loser_scale, torch.ones_like(pre_ramp))
                    slot_scale = torch.where(pre_ramp > 0.0, slot_scale, torch.zeros_like(pre_ramp))
                    scaled = pre_ramp * slot_scale
                    row_scale = slot_scale.max(dim=-1, keepdim=True).values
                    scaled_sum = scaled.sum(dim=-1, keepdim=True)
                    norm_gates = torch.where(
                        scaled_sum > 0.0,
                        (row_scale * scaled) / (scaled_sum + 1e-6),
                        torch.zeros_like(scaled),
                    )
                else:
                    top_loses = None
            if top_loses is None:
                norm_gates = pre_ramp / (pre_ramp.sum(dim=-1, keepdim=True) + 1e-6)

        if valid_mask_out is not None:
            valid_mask_out.append(valid_sel.detach())
        eff_usage_mask = (valid_sel & (norm_gates.detach() > 0.0)).detach()

        next_damping = self.revisit_decay * eff_damping
        next_damping = next_damping.scatter_add(dim=-1, index=top_idx, src=norm_gates.detach())

        n_tok = bsz * seq_len
        x_flat = x_norm.reshape(n_tok, self.d_model)
        top_idx_flat = top_idx.reshape(n_tok, top_idx.shape[-1])
        gates_flat = norm_gates.reshape(n_tok, top_idx.shape[-1]).to(dtype)

        bank = self.bifurcation_children
        members, probes = top_idx, None
        if len(bank):
            if fixed_members is not None:
                members = fixed_members
            else:
                members, probes = bank.select(top_idx, routing_state, total_slots, self.config.max_bifurcation_depth)
        if member_trace is not None:
            member_trace.append((members, probes))
        if self.config.max_bifurcation_children and (not self.config.fast_dispatch or slot_overrides is not None):
            dx, dr = reference_dispatch(
                self, x_flat, members.reshape_as(top_idx_flat), gates_flat, ablate_transitions, slot_overrides, seq_len)
            if update_stats:
                self._update_balance_and_variance_axes(
                    routing_state.detach(), top_idx.detach(), all_keys.detach(), n_active,
                    valid_mask=eff_usage_mask, exact_quota_split=exact_quota_split,
                )
            return dx.view(bsz, seq_len, -1), dr.view(bsz, seq_len, -1), next_damping, top_idx, norm_gates
        if self.config.fast_dispatch and slot_overrides is None:
            if active_token_mask is not None:
                act_idx = torch.nonzero(active_token_mask.reshape(-1), as_tuple=False).squeeze(-1)
                if act_idx.numel() == 0:
                    dx = torch.zeros((n_tok, self.d_model), device=device, dtype=dtype)
                    dr = torch.zeros((n_tok, self.d_routing), device=device, dtype=dtype)
                elif act_idx.numel() < n_tok:
                    dx_act, dr_act = self._grouped_dispatch(
                        x_flat.index_select(0, act_idx),
                        members.reshape_as(top_idx_flat).index_select(0, act_idx),
                        gates_flat.index_select(0, act_idx),
                        ablate_transitions,
                        packed_weights=packed_weights,
                    )
                    dx = torch.zeros((n_tok, self.d_model), device=device, dtype=dtype)
                    dr = torch.zeros((n_tok, self.d_routing), device=device, dtype=dtype)
                    dx.index_copy_(0, act_idx, dx_act)
                    dr.index_copy_(0, act_idx, dr_act)
                else:
                    dx, dr = self._grouped_dispatch(
                        x_flat, members.reshape_as(top_idx_flat), gates_flat, ablate_transitions, packed_weights=packed_weights
                    )
            else:
                dx, dr = self._grouped_dispatch(
                    x_flat, members.reshape_as(top_idx_flat), gates_flat, ablate_transitions, packed_weights=packed_weights
                )
            if update_stats:
                self._update_balance_and_variance_axes(
                    routing_state.detach(), top_idx.detach(), all_keys.detach(), n_active,
                    valid_mask=eff_usage_mask, exact_quota_split=exact_quota_split,
                )
            return (dx.view(bsz, seq_len, -1), dr.view(bsz, seq_len, -1), next_damping, top_idx, norm_gates)

        k_sel = top_idx_flat.shape[-1]
        tok_ids_all = torch.arange(n_tok, device=device).unsqueeze(1).expand(n_tok, k_sel).reshape(-1)
        batch_ids_all = tok_ids_all // seq_len
        unit_ids_all = top_idx_flat.reshape(-1)
        gate_vals_all = gates_flat.reshape(-1)

        dx_flat = torch.zeros((n_tok, self.d_model), device=device, dtype=dtype)
        dr_flat = torch.zeros((n_tok, self.d_routing), device=device, dtype=dtype)

        # Bucketed Token-Sorted Grouped-BMM: fetches each unique active unit weight at most ONCE
        # per page (cuts autograd saved-tensor VRAM by ~40-60x and boosts arithmetic intensity).
        bucket_bounds = ((1, 16), (17, 64), (65, 256), (257, 10**9))

        for page_idx, page in enumerate(self.pages):
            lo = page_idx * self.page_size
            hi = lo + self.page_size
            in_page = (unit_ids_all >= lo) & (unit_ids_all < hi)
            if not bool(in_page.any()):
                continue
            p_tok = tok_ids_all[in_page]
            p_batch = batch_ids_all[in_page]
            p_gid = unit_ids_all[in_page]
            p_local = p_gid - lo
            p_gate = gate_vals_all[in_page]

            page_ov_ids = {gid for gid in slot_overrides if lo <= gid < hi} if slot_overrides else set()

            # Split out per-batch differentiable override hits (only present during episodic meta-training)
            if page_ov_ids:
                ov_mask = torch.zeros_like(p_gid, dtype=torch.bool)
                for ov_gid in page_ov_ids:
                    ov_mask = ov_mask | (p_gid == ov_gid)
                if bool(ov_mask.any()):
                    o_tok = p_tok[ov_mask]
                    o_batch = p_batch[ov_mask]
                    o_gid = p_gid[ov_mask]
                    o_local = p_local[ov_mask]
                    o_gate = p_gate[ov_mask].unsqueeze(-1)
                    o_x = x_flat.index_select(0, o_tok)
                    u_sel, g_sel, v_sel, e_sel = page.fetch_weights(o_local, dtype)
                    v_clone = v_sel.clone()
                    e_clone = e_sel.clone()
                    for ov_gid in page_ov_ids:
                        hit = o_gid == ov_gid
                        if not bool(hit.any()):
                            continue
                        ov = slot_overrides[ov_gid]  # type: ignore[index]
                        if "V" in ov:
                            v_clone[hit] = ov["V"].index_select(0, o_batch[hit]).to(dtype)
                        if "E" in ov:
                            e_clone[hit] = ov["E"].index_select(0, o_batch[hit]).to(dtype)
                    u_out = torch.bmm(u_sel, o_x.unsqueeze(-1)).squeeze(-1)
                    g_out = torch.bmm(g_sel, o_x.unsqueeze(-1)).squeeze(-1)
                    h_ov = F.normalize(F.silu(g_out) * u_out, p=2.0, dim=-1, eps=1e-6)
                    y_ov_x = (torch.bmm(v_clone, h_ov.unsqueeze(-1)).squeeze(-1) * o_gate).to(dtype)
                    dx_flat.index_add_(0, o_tok, y_ov_x)
                    if not ablate_transitions:
                        y_ov_r = (torch.bmm(e_clone, h_ov.unsqueeze(-1)).squeeze(-1) * o_gate).to(dtype)
                        dr_flat.index_add_(0, o_tok, y_ov_r)

                keep = ~ov_mask
                if not bool(keep.any()):
                    continue
                p_tok = p_tok[keep]
                p_local = p_local[keep]
                p_gate = p_gate[keep]

            # High-throughput 1-or-2-bucket Token-Sorted Grouped-BMM (minimal GPU-CPU syncs)
            m_total = p_local.shape[0]
            counts = torch.bincount(p_local, minlength=self.page_size)
            order = torch.argsort(p_local)
            s_tok = p_tok.index_select(0, order)
            s_gate = p_gate.index_select(0, order)
            starts = torch.cumsum(counts, dim=0) - counts

            max_cnt = int(counts.max().item())
            if max_cnt <= 48:
                active_buckets = ((1, max_cnt),)
            else:
                active_buckets = ((1, 32), (33, max_cnt))

            for b_lo, b_hi in active_buckets:
                u_ids = torch.nonzero((counts >= b_lo) & (counts <= b_hi), as_tuple=False).squeeze(-1)
                if u_ids.numel() == 0:
                    continue
                u_cnts = counts.index_select(0, u_ids)
                max_c = int(u_cnts.max().item())
                pos = torch.arange(max_c, device=device).unsqueeze(0)
                valid = pos < u_cnts.unsqueeze(1)
                src_idx = (starts.index_select(0, u_ids).unsqueeze(1) + pos).clamp(max=m_total - 1)

                tok_mat = s_tok.index_select(0, src_idx.reshape(-1)).view(-1, max_c)
                gate_mat = s_gate.index_select(0, src_idx.reshape(-1)).view(-1, max_c) * valid.to(dtype)
                x_pad = x_flat.index_select(0, tok_mat.reshape(-1)).view(-1, max_c, self.d_model)

                u_w, g_w, v_w, e_w = page.fetch_weights(u_ids, dtype)
                u_out = torch.bmm(x_pad, u_w.transpose(1, 2))
                g_out = torch.bmm(x_pad, g_w.transpose(1, 2))
                h = F.normalize(F.silu(g_out) * u_out, p=2.0, dim=-1, eps=1e-6) * gate_mat.unsqueeze(-1)

                y_x = torch.bmm(h, v_w.transpose(1, 2))
                valid_tok = tok_mat[valid]
                dx_flat.index_add_(0, valid_tok, y_x[valid].to(dtype))

                if not ablate_transitions:
                    y_r = torch.bmm(h, e_w.transpose(1, 2))
                    dr_flat.index_add_(0, valid_tok, y_r[valid].to(dtype))

        if update_stats:
            self._update_balance_and_variance_axes(
                routing_state.detach(), top_idx.detach(), all_keys.detach(), n_active,
                valid_mask=eff_usage_mask, exact_quota_split=exact_quota_split,
            )

        return (
            dx_flat.view(bsz, seq_len, self.d_model),
            dr_flat.view(bsz, seq_len, self.d_routing),
            next_damping,
            top_idx,
            norm_gates,
        )

    @torch.no_grad()
    def _collect_step_raw_stats(
        self,
        routing_state: torch.Tensor,
        top_idx: torch.Tensor,
        all_keys: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Collect raw additive hit counts, perpendicular variance sums, and Oja increments (excluding padded -inf slots)."""
        bsz, seq_len, k_eff = top_idx.shape
        n_tok = max(1, bsz * seq_len)
        total_slots = all_keys.shape[0]
        device = routing_state.device

        flat_idx = top_idx.reshape(-1)
        flat_w = (
            valid_mask.reshape(-1).to(device=device, dtype=torch.float32)
            if valid_mask is not None
            else torch.ones_like(flat_idx, dtype=torch.float32)
        )
        counts = torch.zeros(total_slots, device=device, dtype=torch.float32)
        counts.scatter_add_(0, flat_idx, flat_w)

        r_rep = (
            routing_state.float()
            .reshape(bsz * seq_len, 1, self.d_routing)
            .expand(bsz * seq_len, k_eff, self.d_routing)
            .reshape(-1, self.d_routing)
        )
        k_hit = all_keys.index_select(0, flat_idx)
        r_perp = r_rep - (r_rep * k_hit).sum(dim=-1, keepdim=True) * k_hit
        perp_sq = r_perp.pow(2).sum(dim=-1) * flat_w

        var_sum = torch.zeros(total_slots, device=device, dtype=torch.float32)
        var_sum.index_add_(0, flat_idx, perp_sq)

        all_axes = torch.cat([p.variance_axis.float() for p in self.pages], dim=0)
        d_hit = all_axes.index_select(0, flat_idx)
        proj = (r_perp * d_hit).sum(dim=-1, keepdim=True)
        oja_step = torch.zeros((total_slots, self.d_routing), device=device, dtype=torch.float32)
        oja_step.index_add_(0, flat_idx, (proj * r_perp) * flat_w.unsqueeze(-1))
        return {
            "counts": counts,
            "n_tok": float(n_tok),
            "var_sum": var_sum,
            "oja_step": oja_step,
            "k_eff": int(k_eff),
        }

    @staticmethod
    def solve_dual_pool_quota(
        n_locked: int, n_writable: int, top_k: int, top_k_writable: int
    ) -> tuple[int, int]:
        """Single authoritative dual-pool seat solver shared by fixed routing, exact-quota dynamic routing, and stats."""
        n_l = max(0, int(n_locked))
        n_w = max(0, int(n_writable))
        k_eff = min(int(top_k), max(1, n_l + n_w))
        if n_l + n_w == 0:
            return 0, 0
        k_w = min(max(0, int(top_k_writable)), n_w, max(0, k_eff - (1 if n_l > 0 else 0)))
        k_l = min(k_eff - k_w, n_l)
        rem = max(0, k_eff - k_l - k_w)
        if rem > 0 and n_w > k_w:
            k_w = min(n_w, k_w + rem)
        return k_l, k_w

    @torch.no_grad()
    def apply_raw_stats(
        self,
        counts: torch.Tensor,
        n_tok: float,
        var_sum: torch.Tensor,
        oja_step: torch.Tensor,
        all_keys: torch.Tensor,
        k_eff: int,
        *,
        exact_quota_split: bool = False,
    ) -> None:
        """Apply one exact EMA, split-quota sign balance update, and Oja axis normalization."""
        total_slots = all_keys.shape[0]
        rates = counts / float(max(1.0, n_tok))
        hit_mask = counts > 0
        mean_var = torch.where(hit_mask, var_sum / counts.clamp(min=1.0), torch.zeros_like(var_sum))
        all_axes = torch.cat([p.variance_axis.float() for p in self.pages], dim=0)

        active = torch.cat([p.active_mask for p in self.pages], dim=0)
        writable = torch.cat([p.writable_mask for p in self.pages], dim=0)
        n_writable_act = int((active & writable).sum().item())
        n_locked_act = int((active & (~writable)).sum().item())
        k_l, k_w = self.solve_dual_pool_quota(n_locked_act, n_writable_act, int(k_eff), self.top_k_writable)
        if exact_quota_split or (k_w > 0 and k_l > 0):
            # P1-R6-02: Preserve exact per-pool targets even when one pool has 0 quota (e.g. Kw=0 -> t_w=0.0).
            t_w = float(k_w) / float(max(1, n_writable_act)) if n_writable_act > 0 else 0.0
            t_l = float(k_l) / float(max(1, n_locked_act)) if n_locked_act > 0 else 0.0
            target_rates = torch.where(
                writable,
                torch.full((total_slots,), t_w, device=counts.device, dtype=torch.float32),
                torch.full((total_slots,), t_l, device=counts.device, dtype=torch.float32),
            )
        else:
            t_all = float(k_eff) / float(max(1, n_writable_act + n_locked_act))
            target_rates = torch.full((total_slots,), t_all, device=counts.device, dtype=torch.float32)

        if self.config.fast_dispatch:
            def collect(name):
                return torch.cat([getattr(page, name) for page in self.pages])

            def publish(name, result):
                for page, chunk in zip(self.pages, result.split(self.page_size)):
                    getattr(page, name).copy_(chunk)

            occupied = active.view(-1, self.page_size).any(1).repeat_interleave(self.page_size)
            old_usage = collect("usage_ema")
            usage = torch.where(occupied, old_usage * 0.98 + 0.02 * rates, old_usage)
            publish("usage_ema", usage)
            unlock = (1.0 - collect("lock_factor")).clamp(0.0, 1.0)
            offset = self.balance_lr * unlock * torch.sign(target_rates - usage)
            bias = collect("balance_bias")
            publish("balance_bias", torch.where(occupied, (bias + offset.masked_fill(~active, 0)).clamp(-2.5, 2.5), bias))
            hit = hit_mask & active
            var = collect("variance_ema")
            publish("variance_ema", torch.where(hit, 0.95 * var + 0.05 * mean_var, var))
            axis = all_axes + self.axis_lr * (oja_step / counts.clamp_min(1.0)[:, None])
            axis = axis - (axis * all_keys).sum(-1, keepdim=True) * all_keys
            publish("variance_axis", torch.where(hit[:, None], F.normalize(axis, dim=-1, eps=1e-6), all_axes))
            return

        for page_idx, page in enumerate(self.pages):
            lo = page_idx * self.page_size
            hi = lo + self.page_size
            act = page.active_mask
            if not bool(act.any()):
                continue
            p_rates = rates[lo:hi]
            page.usage_ema.mul_(0.98).add_(0.02 * p_rates)
            unlock = (1.0 - page.lock_factor).clamp(0.0, 1.0)
            delta_b = self.balance_lr * unlock * torch.sign(target_rates[lo:hi] - page.usage_ema)
            page.balance_bias.add_(torch.where(act, delta_b, torch.zeros_like(delta_b)))
            page.balance_bias.clamp_(-2.5, 2.5)

            p_hit = hit_mask[lo:hi] & act
            if bool(p_hit.any()):
                page.variance_ema.copy_(
                    torch.where(p_hit, 0.95 * page.variance_ema + 0.05 * mean_var[lo:hi], page.variance_ema)
                )
                p_cnt = counts[lo:hi].clamp(min=1.0).unsqueeze(-1)
                new_axis = page.variance_axis + self.axis_lr * (oja_step[lo:hi] / p_cnt)
                p_k = all_keys[lo:hi]
                new_axis = new_axis - (new_axis * p_k).sum(dim=-1, keepdim=True) * p_k
                new_axis = F.normalize(new_axis, p=2.0, dim=-1, eps=1e-6)
                page.variance_axis.copy_(torch.where(p_hit.unsqueeze(-1), new_axis, page.variance_axis))

    @torch.no_grad()
    def _update_balance_and_variance_axes(
        self,
        routing_state: torch.Tensor,
        top_idx: torch.Tensor,
        all_keys: torch.Tensor,
        n_active: int,
        valid_mask: torch.Tensor | None = None,
        exact_quota_split: bool = False,
    ) -> None:
        """Vectorized lock-gated load-balance bias and 1-step Oja orthogonal variance axis update."""
        del n_active
        raw = self._collect_step_raw_stats(routing_state, top_idx, all_keys, valid_mask=valid_mask)
        self.apply_raw_stats(
            raw["counts"],
            raw["n_tok"],
            raw["var_sum"],
            raw["oja_step"],
            all_keys,
            raw["k_eff"],
            exact_quota_split=exact_quota_split,
        )

    @torch.no_grad()
    def step_pair_unbinding(
        self,
        *,
        all_keys: torch.Tensor | None = None,
        flush_period: int = 4,
    ) -> int:
        """Advance SSE pair TTLs by exactly one successful optimizer step and flush diverged pairs.

        Decoupling TTL countdown from routing depth and gradient accumulation ensures identical
        twin specialization lifetimes across 1/2/3/4 GPUs, elastic resumes, and variable depths.
        """
        any_paired = False
        any_expired = False
        for page in self.pages:
            paired = page.paired_global_id >= 0
            if not bool(paired.any()):
                continue
            any_paired = True
            has_ttl = paired & (page.pair_ttl > 0)
            if bool(has_ttl.any()):
                page.pair_ttl.sub_(has_ttl.to(torch.int32))
                if bool((has_ttl & (page.pair_ttl <= 0)).any()):
                    any_expired = True
        if not any_paired:
            return 0
        self.pair_flush_step.add_(1)
        period = max(1, int(flush_period))
        if any_expired or (int(self.pair_flush_step.item()) % period == 0):
            return self.flush_diverged_pairs(all_keys=all_keys)
        return 0

    def _allocate_empty_slots(self, count: int, *, protected: set[int]) -> list[int]:
        """Allocate a bounded prefix. Never recycle a source of this operation."""
        if count <= 0:
            return []
        free_ids: list[int] = []
        for p_idx, page in enumerate(self.pages):
            if page.is_int8_frozen:
                continue
            inactive = torch.nonzero(~page.active_mask, as_tuple=False).squeeze(-1).tolist()
            for l_idx in inactive:
                free_ids.append(p_idx * self.page_size + int(l_idx))
                if len(free_ids) >= count:
                    return free_ids

        device = self.pages[0].k_in.device
        dtype = self.pages[0].k_in.dtype
        while len(free_ids) < count and self.num_pages < self.max_pages:
            new_page = UnitPage(
                self.page_size,
                self.d_model,
                self.d_routing,
                self.unit_rank,
                self.n_steps,
                active_count=0,
                writable_count=0, config=self.config,
            ).to(device=device, dtype=dtype)
            new_page_idx = len(self.pages)
            self.pages.append(new_page)
            for l_idx in range(self.page_size):
                free_ids.append(new_page_idx * self.page_size + l_idx)
                if len(free_ids) >= count:
                    break
        if len(free_ids) < count:
            self.recycle_unused_units(
                keep_min_active=self.top_k, protected=protected, limit=count - len(free_ids)
            )
            free_ids = [
                p * self.page_size + i
                for p, page in enumerate(self.pages) if not page.is_int8_frozen
                for i in torch.nonzero(~page.active_mask, as_tuple=False).flatten().tolist()
            ][:count]
            if len(free_ids) < count:
                warnings.warn(
                    f"max_pages={self.max_pages} reached, allocated {len(free_ids)} of {count} slots",
                    RuntimeWarning, stacklevel=2,
                )
        return free_ids

    @torch.no_grad()
    def split_expand(
        self,
        parent_global_ids: list[int],
        *,
        epsilon: float | None = None,
        target_writable: bool = False,
        increment_parent_lock: float = 0.0,
        max_parent_lock: float = 1.0,
        steer_direction: torch.Tensor | dict[int, torch.Tensor] | None = None,
        protected_ids: set[int] | None = None,
    ) -> list[tuple[int, int]]:
        """Execute Subspace Split Expansion (SSE) on selected parent units.

        New child units inherit 100% trained non-zero weights (U, G, V, E) on Step 0,
        bisect the parent routing cone along its orthogonal variance axis, and register
        Paired Exclusion so active Top-K compute remains invariant and split shift ~0.
        When ``steer_direction`` is provided, the child cone is oriented deterministically
        toward that routing direction so targeted corrections always capture the target subspace.
        """
        if not parent_global_ids:
            return []
        self.flush_diverged_pairs()
        eps = self.split_epsilon if epsilon is None else float(epsilon)
        valid_parents: list[int] = []
        seen: set[int] = set()
        for gid in parent_global_ids:
            if gid in seen or gid < 0 or gid >= self.total_slots:
                continue
            p_idx, l_idx = divmod(gid, self.page_size)
            page = self.pages[p_idx]
            if not bool(page.active_mask[l_idx].item()):
                continue
            if int(page.paired_global_id[l_idx].item()) >= 0:
                continue
            valid_parents.append(gid)
            seen.add(gid)

        if not valid_parents:
            return []

        child_ids = self._allocate_empty_slots(len(valid_parents), protected=seen | (protected_ids or set()))
        pairs: list[tuple[int, int]] = []
        for parent_gid, child_gid in zip(valid_parents, child_ids):
            pp_idx, pl_idx = divmod(parent_gid, self.page_size)
            cp_idx, cl_idx = divmod(child_gid, self.page_size)
            p_page = self.pages[pp_idx]
            c_page = self.pages[cp_idx]
            assert not c_page.is_int8_frozen
            assert c_page.U is not None and c_page.G is not None and c_page.V is not None and c_page.E is not None

            u_p, g_p, v_p, e_p = p_page.fetch_single_unit_float(pl_idx)
            c_dtype = c_page.U.dtype
            c_page.U.data[cl_idx].copy_(u_p.to(c_dtype))
            c_page.G.data[cl_idx].copy_(g_p.to(c_dtype))
            c_page.V.data[cl_idx].copy_(v_p.to(c_dtype))
            c_page.E.data[cl_idx].copy_(e_p.to(c_dtype))

            k_p = F.normalize(p_page.k_in.data[pl_idx].float(), p=2.0, dim=-1, eps=1e-6)
            steer_vec = steer_direction.get(parent_gid) if isinstance(steer_direction, dict) else steer_direction
            if steer_vec is not None:
                d_raw = steer_vec.to(device=k_p.device, dtype=torch.float32)
                d_p = d_raw - (d_raw * k_p).sum() * k_p
                if float(d_p.norm().item()) < 1e-5:
                    raise ValueError(
                        f"steer_direction for parent_gid={parent_gid} is degenerate or collinear with parent key (orthogonal norm < 1e-5)"
                    )
            else:
                d_p = p_page.variance_axis[pl_idx].float()
                d_p = d_p - (d_p * k_p).sum() * k_p
                if float(d_p.norm().item()) < 1e-5:
                    d_p = torch.randn_like(k_p)
                    d_p = d_p - (d_p * k_p).sum() * k_p
            d_p = F.normalize(d_p, p=2.0, dim=-1, eps=1e-6)

            if steer_vec is not None:
                # Child explicitly takes +d_p (toward correction target), parent takes -d_p (keeps prior)
                k_parent = F.normalize(k_p - eps * d_p, p=2.0, dim=-1, eps=1e-6)
                k_child = F.normalize(k_p + eps * d_p, p=2.0, dim=-1, eps=1e-6)
            else:
                k_parent = F.normalize(k_p + eps * d_p, p=2.0, dim=-1, eps=1e-6)
                k_child = F.normalize(k_p - eps * d_p, p=2.0, dim=-1, eps=1e-6)
            p_page.k_in.data[pl_idx].copy_(k_parent.to(p_page.k_in.dtype))
            c_page.k_in.data[cl_idx].copy_(k_child.to(c_page.k_in.dtype))

            if p_page.span is not None and target_writable:
                c_page.span.keys[cl_idx].zero_()
                c_page.span.values[cl_idx].zero_()
            elif p_page.span is not None:
                c_page.span.keys[cl_idx].copy_(p_page.span.keys[pl_idx])
                values = (p_page.span.quantized[pl_idx].float() * p_page.span.scales[pl_idx]
                          if p_page.is_int8_frozen else p_page.span.values[pl_idx])
                c_page.span.values[cl_idx].copy_(values)
            c_page.balance_bias[cl_idx] = p_page.balance_bias[pl_idx]
            c_page.usage_ema[cl_idx] = p_page.usage_ema[pl_idx] * 0.5
            p_page.usage_ema[pl_idx] = p_page.usage_ema[pl_idx] * 0.5
            c_page.variance_ema[cl_idx] = 0.0
            p_page.variance_ema[pl_idx] = p_page.variance_ema[pl_idx] * 0.5
            c_page.variance_axis[cl_idx].copy_(d_p)
            c_page.active_mask[cl_idx] = True
            c_page.writable_mask[cl_idx] = bool(target_writable)
            c_page.lock_factor[cl_idx] = 0.0
            if increment_parent_lock > 0.0:
                p_page.lock_factor[pl_idx] = min(
                    float(max_parent_lock),
                    float(p_page.lock_factor[pl_idx].item()) + increment_parent_lock,
                )

            p_page.paired_global_id[pl_idx] = child_gid
            c_page.paired_global_id[cl_idx] = parent_gid
            # Directed surgical overrides (steer_direction != None) retain cosine-gated mutual exclusion
            # (ttl=0) so old/new facts never co-activate; capacity-growth SSE uses exact optimizer-step TTL.
            init_ttl = int(self.pair_unbind_steps) if (self.pair_unbind_steps > 0 and steer_vec is None) else 0
            p_page.pair_ttl[pl_idx] = init_ttl
            c_page.pair_ttl[cl_idx] = init_ttl
            p_page.pair_max_ttl[pl_idx] = init_ttl
            c_page.pair_max_ttl[cl_idx] = init_ttl
            pairs.append((parent_gid, child_gid))
        if pairs:
            self._meta_cache = None
        return pairs

    @torch.no_grad()
    def grow_page(
        self,
        *,
        n_split: int | None = None,
        epsilon: float | None = None,
        increment_parent_lock: float = 0.25,
        max_parent_lock: float = 0.85,
        exclude_writable: bool = True,
        exclude_frozen: bool = True,
    ) -> dict[str, Any]:
        """Expand capacity by splitting the highest-variance parent units via SSE."""
        self.flush_diverged_pairs()
        target = self.page_size if n_split is None else max(1, int(n_split))
        candidates: list[tuple[float, int]] = []
        for p_idx, page in enumerate(self.pages):
            if exclude_frozen and page.is_int8_frozen:
                continue
            for l_idx in range(self.page_size):
                if not bool(page.active_mask[l_idx].item()):
                    continue
                if exclude_writable and bool(page.writable_mask[l_idx].item()):
                    continue
                if int(page.paired_global_id[l_idx].item()) >= 0:
                    continue
                score = float(page.variance_ema[l_idx].item()) * 10.0 + float(page.usage_ema[l_idx].item())
                candidates.append((score, p_idx * self.page_size + l_idx))
        candidates.sort(key=lambda item: item[0], reverse=True)
        chosen = [gid for _, gid in candidates[:target]]
        pairs = self.split_expand(
            chosen,
            epsilon=epsilon,
            target_writable=False,
            increment_parent_lock=increment_parent_lock,
            max_parent_lock=max_parent_lock,
        )
        return {
            "split_count": len(pairs),
            "requested_count": target,
            "unfilled_count": target - len(pairs),
            "num_pages": self.num_pages,
            "active_units": self.active_unit_count(),
            "pairs": pairs,
        }

    @torch.no_grad()
    def compute_slot_delta_candidate(
        self,
        slot_routes: torch.Tensor,
        slot_x: torch.Tensor,
        slot_v_targets: torch.Tensor,
        slot_e_targets: torch.Tensor,
        slot_betas: torch.Tensor,
        *,
        top_k: int,
        norm_cap: float,
        key_shift: float,
        gate_threshold: float,
    ) -> dict[int, dict[str, torch.Tensor]]:
        """Compute non-destructive single-step Delta candidates for online writable slots."""
        slot_ids = self.writable_slot_ids()
        if slot_ids.numel() == 0:
            return {}
        bsz, n_slots, _ = slot_routes.shape
        if bsz != 1:
            raise ValueError("online inference candidate requires batch_size == 1")

        active_betas = slot_betas[0]
        if float(active_betas.max().item()) <= gate_threshold:
            return {}

        s_keys = torch.stack(
            [F.normalize(self.pages[g // self.page_size].k_in.data[g % self.page_size].float(), p=2.0, dim=-1) for g in slot_ids.tolist()],
            dim=0,
        )
        k_pick = min(int(top_k), s_keys.shape[0])

        updates: dict[int, dict[str, torch.Tensor]] = {}
        for m in range(n_slots):
            beta_m = float(active_betas[m].item())
            if beta_m <= gate_threshold:
                continue
            r_m = F.normalize(slot_routes[0, m].float(), p=2.0, dim=-1, eps=1e-6)
            x_m = slot_x[0, m].float()
            v_tgt = slot_v_targets[0, m].float()
            e_tgt = slot_e_targets[0, m].float()

            sims = torch.matmul(s_keys, r_m)
            top_s, top_local = torch.topk(sims, k=k_pick, dim=0)
            slot_weights = F.softmax(top_s / max(0.05, self.routing_temp), dim=0)

            for w_s, idx_in_writable in zip(slot_weights.tolist(), top_local.tolist()):
                gid = int(slot_ids[idx_in_writable].item())
                p_idx, l_idx = divmod(gid, self.page_size)
                page = self.pages[p_idx]
                if page.is_int8_frozen:
                    continue
                if gid not in updates:
                    u_n, g_n, v_n, e_n = page.fetch_single_unit_float(l_idx)
                    k_n = F.normalize(page.k_in.data[l_idx].float(), p=2.0, dim=-1, eps=1e-6)
                    updates[gid] = {"k": k_n, "V": v_n, "E": e_n, "U": u_n, "G": g_n}

                cur = updates[gid]
                h_n = F.normalize(F.silu(cur["G"] @ x_m) * (cur["U"] @ x_m), p=2.0, dim=-1, eps=1e-6)
                eff_beta = min(1.0, beta_m * float(w_s) * k_pick)

                v_err = v_tgt - (cur["V"] @ h_n)
                v_next = cur["V"] + eff_beta * torch.outer(v_err, h_n)
                v_norm = float(v_next.norm().item())
                if v_norm > norm_cap:
                    v_next = v_next * (norm_cap / (v_norm + 1e-8))

                e_err = e_tgt - (cur["E"] @ h_n)
                e_next = cur["E"] + eff_beta * torch.outer(e_err, h_n)
                e_norm = float(e_next.norm().item())
                if e_norm > norm_cap:
                    e_next = e_next * (norm_cap / (e_norm + 1e-8))

                k_next = F.normalize(cur["k"] + (key_shift * eff_beta) * r_m, p=2.0, dim=-1, eps=1e-6)
                cur["V"] = v_next
                cur["E"] = e_next
                cur["k"] = k_next
                s_keys[idx_in_writable] = k_next

        return {gid: {"k": d["k"], "V": d["V"], "E": d["E"]} for gid, d in updates.items()}

    def compute_slot_delta_differentiable(
        self,
        slot_routes: torch.Tensor,
        slot_x: torch.Tensor,
        slot_v_targets: torch.Tensor,
        slot_e_targets: torch.Tensor,
        slot_betas: torch.Tensor,
        *,
        top_k: int,
        norm_cap: float,
        key_shift: float,
    ) -> dict[int, dict[str, torch.Tensor]]:
        """Differentiable per-batch Delta overlay over writable slots for end-to-end meta-training."""
        slot_ids = self.writable_slot_ids()
        if slot_ids.numel() == 0:
            return {}
        bsz, n_slots, _ = slot_routes.shape
        device = slot_routes.device

        gid_list = slot_ids.tolist()
        k_list: list[torch.Tensor] = []
        u_list: list[torch.Tensor] = []
        g_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        e_list: list[torch.Tensor] = []
        for gid in gid_list:
            p_idx, l_idx = divmod(gid, self.page_size)
            page = self.pages[p_idx]
            assert not page.is_int8_frozen
            assert page.U is not None and page.G is not None and page.V is not None and page.E is not None
            k_list.append(F.normalize(page.k_in[l_idx].float(), p=2.0, dim=-1, eps=1e-6))
            u_list.append(page.U[l_idx].float())
            g_list.append(page.G[l_idx].float())
            v_list.append(page.V[l_idx].float())
            e_list.append(page.E[l_idx].float())

        p_k = torch.stack(k_list, dim=0).unsqueeze(0).expand(bsz, -1, -1).clone()
        p_u = torch.stack(u_list, dim=0)
        p_g = torch.stack(g_list, dim=0)
        p_v = torch.stack(v_list, dim=0).unsqueeze(0).expand(bsz, -1, -1, -1).clone()
        p_e = torch.stack(e_list, dim=0).unsqueeze(0).expand(bsz, -1, -1, -1).clone()

        n_writable = len(gid_list)
        k_pick = min(int(top_k), n_writable)
        touched = torch.zeros(n_writable, device=device, dtype=torch.bool)

        for m in range(n_slots):
            r_m = F.normalize(slot_routes[:, m, :].float(), p=2.0, dim=-1, eps=1e-6)
            x_m = slot_x[:, m, :].float()
            v_tgt = slot_v_targets[:, m, :].float()
            e_tgt = slot_e_targets[:, m, :].float()
            beta_m = slot_betas[:, m].float()

            sims = torch.einsum("bpd,bd->bp", p_k, r_m)
            top_s, top_idx = torch.topk(sims, k=k_pick, dim=-1)
            slot_w = F.softmax(top_s / max(0.05, self.routing_temp), dim=-1)
            mask = torch.zeros((bsz, n_writable), device=device, dtype=torch.float32)
            mask.scatter_(dim=-1, index=top_idx, src=slot_w)
            touched = touched | (mask.sum(dim=0) > 0)

            eff_beta = (beta_m.unsqueeze(-1) * mask * float(k_pick)).clamp(0.0, 1.0)

            u_x = torch.einsum("prd,bd->bpr", p_u, x_m)
            g_x = torch.einsum("prd,bd->bpr", p_g, x_m)
            h = F.normalize(F.silu(g_x) * u_x, p=2.0, dim=-1, eps=1e-6)

            v_pred = torch.einsum("bpdr,bpr->bpd", p_v, h)
            v_err = v_tgt.unsqueeze(1) - v_pred
            v_next = p_v + eff_beta.unsqueeze(-1).unsqueeze(-1) * torch.einsum("bpd,bpr->bpdr", v_err, h)
            v_norm = v_next.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            p_v = v_next * torch.clamp(norm_cap / v_norm, max=1.0)

            e_pred = torch.einsum("bpdr,bpr->bpd", p_e, h)
            e_err = e_tgt.unsqueeze(1) - e_pred
            e_next = p_e + eff_beta.unsqueeze(-1).unsqueeze(-1) * torch.einsum("bpd,bpr->bpdr", e_err, h)
            e_norm = e_next.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            p_e = e_next * torch.clamp(norm_cap / e_norm, max=1.0)

            p_k = F.normalize(p_k + (key_shift * eff_beta).unsqueeze(-1) * r_m.unsqueeze(1), p=2.0, dim=-1, eps=1e-6)

        overrides: dict[int, dict[str, torch.Tensor]] = {}
        for pos, gid in enumerate(gid_list):
            if bool(touched[pos].item()):
                overrides[gid] = {"k": p_k[:, pos, :], "V": p_v[:, pos, :, :], "E": p_e[:, pos, :, :]}
        return overrides

    @torch.no_grad()
    def commit_slot_candidate(self, candidate: dict[int, dict[str, torch.Tensor]]) -> int:
        """Atomically commit a validated online update into writable slots."""
        committed = 0
        for gid, upd in candidate.items():
            p_idx, l_idx = divmod(gid, self.page_size)
            page = self.pages[p_idx]
            if page.is_int8_frozen or not bool(page.writable_mask[l_idx].item()):
                continue
            assert page.V is not None and page.E is not None
            if "span_key" in upd:
                page.span.keys[l_idx, 0].copy_(upd["span_key"])
                page.span.values[l_idx, 0].copy_(upd["span_value"])
                committed += 1
                continue
            page.k_in.data[l_idx].copy_(upd["k"].to(device=page.k_in.device, dtype=page.k_in.dtype))
            page.V.data[l_idx].copy_(upd["V"].to(device=page.V.device, dtype=page.V.dtype))
            page.E.data[l_idx].copy_(upd["E"].to(device=page.E.device, dtype=page.E.dtype))
            committed += 1
        return committed

    @torch.no_grad()
    def snapshot_writable_slots(self) -> dict[int, dict[str, torch.Tensor]]:
        """Capture exact FP32 snapshot of all current writable slots."""
        snap: dict[int, dict[str, torch.Tensor]] = {}
        for gid in self.writable_slot_ids().tolist():
            p_idx, l_idx = divmod(gid, self.page_size)
            page = self.pages[p_idx]
            if page.is_int8_frozen:
                continue
            assert page.V is not None and page.E is not None
            snap[gid] = {
                "k": page.k_in.data[l_idx].detach().float().clone(),
                "V": page.V.data[l_idx].detach().float().clone(),
                "E": page.E.data[l_idx].detach().float().clone(),
            }
            if page.span is not None:
                snap[gid].update(span_keys=page.span.keys[l_idx].float().clone(),
                                 span_values=page.span.values[l_idx].float().clone())
        return snap

    @torch.no_grad()
    def restore_writable_slots(self, snap: dict[int, dict[str, torch.Tensor]]) -> None:
        for gid, vals in snap.items():
            p_idx, l_idx = divmod(gid, self.page_size)
            page = self.pages[p_idx]
            if page.is_int8_frozen or page.V is None or page.E is None:
                continue
            if "span_keys" in vals:
                page.span.keys[l_idx].copy_(vals["span_keys"])
                page.span.values[l_idx].copy_(vals["span_values"])
            page.k_in.data[l_idx].copy_(vals["k"].to(device=page.k_in.device, dtype=page.k_in.dtype))
            page.V.data[l_idx].copy_(vals["V"].to(device=page.V.device, dtype=page.V.dtype))
            page.E.data[l_idx].copy_(vals["E"].to(device=page.E.device, dtype=page.E.dtype))

    @torch.no_grad()
    def promote_slots(self, global_ids: list[int], *, replenish: bool = True) -> dict[str, Any]:
        """Lock validated writable slots in place as permanent foundation units and replenish fresh slots."""
        eligible: list[int] = []
        for gid in dict.fromkeys(global_ids):
            if gid < 0 or gid >= self.total_slots:
                continue
            p_idx, l_idx = divmod(gid, self.page_size)
            page = self.pages[p_idx]
            if not bool(page.active_mask[l_idx].item()) or not bool(page.writable_mask[l_idx].item()):
                continue
            eligible.append(gid)

        # Reserve replacements before changing any masks. A full pool must
        # preserve the write quota even when only some requests can be served.
        new_slots = self._allocate_empty_slots(len(eligible), protected=set(eligible)) if replenish else []
        promoted = eligible[:len(new_slots)] if replenish else eligible
        for gid in promoted:
            p_idx, l_idx = divmod(gid, self.page_size)
            self.pages[p_idx].writable_mask[l_idx] = False
            self.pages[p_idx].lock_factor[l_idx] = 1.0

        replenished: list[int] = []
        if replenish and promoted:
            for src_gid, dst_gid in zip(promoted, new_slots):
                sp_idx, sl_idx = divmod(src_gid, self.page_size)
                dp_idx, dl_idx = divmod(dst_gid, self.page_size)
                s_page = self.pages[sp_idx]
                d_page = self.pages[dp_idx]
                assert not d_page.is_int8_frozen
                assert d_page.U is not None and d_page.G is not None and d_page.V is not None and d_page.E is not None
                u_s, g_s, v_s, e_s = s_page.fetch_single_unit_float(sl_idx)
                dtype = d_page.U.dtype
                d_page.U.data[dl_idx].copy_(u_s.to(dtype))
                d_page.G.data[dl_idx].copy_(g_s.to(dtype))
                d_page.V.data[dl_idx].copy_((v_s * 0.02).to(dtype))
                d_page.E.data[dl_idx].copy_((e_s * 0.02).to(dtype))
                new_k = F.normalize(torch.randn(self.d_routing, device=d_page.k_in.device), p=2.0, dim=-1)
                d_page.k_in.data[dl_idx].copy_(new_k.to(d_page.k_in.dtype))
                d_page.active_mask[dl_idx] = True
                d_page.writable_mask[dl_idx] = True
                if d_page.span is not None:
                    d_page.span.keys[dl_idx].zero_()
                    d_page.span.values[dl_idx].zero_()
                d_page.lock_factor[dl_idx] = 0.0
                d_page.balance_bias[dl_idx] = 0.0
                d_page.usage_ema[dl_idx] = 0.05
                d_page.variance_ema[dl_idx] = 0.0
                axis = torch.randn_like(new_k)
                axis = axis - (axis * new_k).sum() * new_k
                d_page.variance_axis[dl_idx].copy_(F.normalize(axis, dim=-1))
                d_page.paired_global_id[dl_idx] = -1
                d_page.pair_ttl[dl_idx] = 0
                d_page.pair_max_ttl[dl_idx] = 0
                replenished.append(dst_gid)

        return {
            "promoted": promoted, "replenished": replenished,
            "unfilled_count": len(eligible) - len(promoted), "num_pages": self.num_pages,
        }

    @torch.no_grad()
    def recycle_unused_units(
        self, *, usage_threshold: float = 1e-4, keep_min_active: int = 16,
        protected: set[int] | None = None, limit: int | None = None,
    ) -> int:
        """Recycle long-unused locked units to reclaim page slots."""
        if self.config.max_bifurcation_children:
            return 0
        total_active = self.active_unit_count()
        keep_min_active = max(keep_min_active, self.top_k)
        recycled = 0
        for p_idx, page in enumerate(self.pages):
            if page.is_int8_frozen:
                continue
            for l_idx in range(self.page_size):
                if total_active - recycled <= keep_min_active or (limit is not None and recycled >= limit):
                    return recycled
                if protected and p_idx * self.page_size + l_idx in protected:
                    continue
                if not bool(page.active_mask[l_idx].item()) or bool(page.writable_mask[l_idx].item()):
                    continue
                if float(page.usage_ema[l_idx].item()) < usage_threshold and float(page.lock_factor[l_idx].item()) >= 0.8:
                    pair = int(page.paired_global_id[l_idx].item())
                    if pair >= 0:
                        sp, sl = divmod(pair, self.page_size)
                        self.pages[sp].paired_global_id[sl] = -1
                        self.pages[sp].pair_ttl[sl] = 0
                        self.pages[sp].pair_max_ttl[sl] = 0
                    page.paired_global_id[l_idx] = -1
                    page.pair_ttl[l_idx] = 0
                    page.pair_max_ttl[l_idx] = 0
                    page.active_mask[l_idx] = False
                    recycled += 1
        return recycled

    def parameter_report(self) -> dict[str, int]:
        per_unit = (3 * self.unit_rank * self.d_model) + (self.d_routing * self.unit_rank) + self.d_routing
        bank = self.bifurcation_children
        child_params = sum(p.numel() for p in bank.parameters())
        total_pool = sum(p.logical_param_count() for p in self.pages) + child_params
        active_units = self.active_unit_count()
        active_per_step = min(self.top_k, max(1, active_units)) * per_unit
        if self.config.span_top_k:
            active_per_step += self.config.span_top_k * self.unit_rank * self.d_model * self.config.span_width
            active_per_step += self.span_probe_count * self.config.span_dim
        active_all_steps = active_per_step * self.n_steps
        frozen_pages = sum(1 for p in self.pages if p.is_int8_frozen)
        storage_bytes = sum(p.storage_bytes() for p in self.pages) + sum(
            t.numel()*t.element_size() for t in bank.state_dict().values())
        writable_count = (
            min(int(self.config.writable_slots), self.total_slots)
            if self.pages[0].writable_mask.is_meta
            else int(self.writable_slot_ids().numel())
        )
        return {
            "bifurcation_children": len(bank),
            "child_parameters": child_params,
            "num_pages": self.num_pages,
            "total_slots": self.total_slots,
            "active_units": active_units,
            "writable_slots": writable_count,
            "int8_frozen_pages": frozen_pages,
            "params_per_unit": per_unit,
            "pool_total_params": total_pool,
            "pool_active_per_step": active_per_step,
            "pool_active_all_steps": active_all_steps,
            "pool_storage_bytes": storage_bytes,
        }
