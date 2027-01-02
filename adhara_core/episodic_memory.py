"""Native EM-style dual-gate lossless episodic memory for Adhara-SRG.

Brings the verified V3.5-ACL / V4.3 Adhara-EM episodic memory mechanism directly
into native Adhara-SRG without polluting language-model pretraining:
- Exact step-0 identity (zero interference when the bank is empty).
- Dual write_beta / update_beta gates with asymmetric overwrite thresholds
  (0.80 for corrections vs 0.97 for new facts) eliminating cross-entity clobbering.
- Symmetric bi-encoder with learnable null-sink abstention.
- Coarse-to-fine neural-gated IDF token/bigram hybrid reranking for 1K+ slots.
- Lossless writable->locked consolidation and pure-weight portable serialization.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import random
import threading
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SRGConfig
from .sequence_ops import RMSNorm

_EPISODIC_LOGIT_SCALE = 12.0


class SRGEpisodicMemoryBank(nn.Module):
    """Dual-gate verbatim-span episodic memory bank attached to native Adhara-SRG."""

    def __init__(self, config: SRGConfig) -> None:
        super().__init__()
        self.d_model = int(config.d_model)
        self.n_slots = int(config.episodic_slots)
        self.n_writable = int(config.episodic_writable_slots)
        self.key_dim = int(config.episodic_key_dim)
        self.top_k = int(config.episodic_top_k)
        self.candidate_top_k = max(self.top_k, int(config.episodic_candidate_top_k))
        self.hybrid_lexical_weight = float(config.episodic_hybrid_lexical_weight)
        self.min_weight = float(config.episodic_min_weight)
        self.min_cosine = float(config.episodic_min_cosine)
        self.overwrite_cos_new = float(config.episodic_overwrite_cos_new)
        self.overwrite_cos_update = float(config.episodic_overwrite_cos_update)
        self.write_threshold = float(config.episodic_write_threshold)
        self.update_threshold = float(config.episodic_update_threshold)
        self.max_span_tokens = int(config.episodic_max_span_tokens)

        # Symmetric bi-encoder query & write heads over final hidden states
        self.in_norm = RMSNorm(self.d_model, eps=config.norm_eps)
        self.query_attn = nn.Linear(self.d_model, 1, bias=True)
        nn.init.zeros_(self.query_attn.weight)
        nn.init.zeros_(self.query_attn.bias)
        self.q_proj = nn.Linear(self.d_model, self.key_dim, bias=False)
        nn.init.normal_(self.q_proj.weight, std=0.02)

        self.write_attn = nn.Linear(self.d_model, 1, bias=True)
        nn.init.zeros_(self.write_attn.weight)
        nn.init.zeros_(self.write_attn.bias)
        self.k_proj = nn.Linear(self.d_model, self.key_dim, bias=False)
        nn.init.normal_(self.k_proj.weight, std=0.02)

        gate_hidden = max(64, self.d_model // 4)
        self.gate_trunk = nn.Sequential(
            nn.Linear(self.d_model * 2, gate_hidden, bias=True),
            nn.SiLU(),
        )
        self.write_gate = nn.Linear(gate_hidden, 1, bias=True)
        self.update_gate = nn.Linear(gate_hidden, 1, bias=True)
        nn.init.constant_(self.write_gate.bias, -1.0)
        nn.init.constant_(self.update_gate.bias, -1.5)

        self.keys = nn.Parameter(F.normalize(torch.randn(self.n_slots, self.key_dim), dim=-1))
        # Use 1-D shape (1,) instead of 0-D scalar so FSDP wrapping succeeds natively.
        self.null_logit = nn.Parameter(torch.tensor([2.0], dtype=torch.float32))

        writable = torch.zeros(self.n_slots, dtype=torch.bool)
        writable[: self.n_writable] = True
        active = writable.clone()
        occupied = torch.zeros(self.n_slots, dtype=torch.bool)
        betas = torch.ones(self.n_slots, dtype=torch.float32)
        self.register_buffer("writable_mask", writable)
        self.register_buffer("active_mask", active)
        self.register_buffer("slot_occupied", occupied)
        self.register_buffer("slot_betas", betas)

        # Verbatim token-ID spans keyed by integer slot ID
        self.slot_spans: dict[int, list[int]] = {}
        # Deterministic physical-entity index (track_id -> slot_id) preventing same-template collisions
        self.entity_slot_map: dict[str, int] = {}
        # Normalized shallow-feature visual prototypes keyed by slot_id for O(K) OOD object registration
        self.visual_prototypes: dict[int, torch.Tensor] = {}
        # Reentrant lock serializing concurrent chat vs vision-entity memory slot allocations
        self._mem_lock = threading.RLock()
        self._mutation_version: int = 0
        self._freeze_depth: int = 0
        self._retired: bool = False

    @property
    def _write_frozen(self) -> bool:
        return self._retired or self._freeze_depth > 0

    @property
    def mutation_version(self) -> int:
        with self._mem_lock:
            return int(self._mutation_version)

    def _assert_writable(self) -> None:
        if self._retired:
            raise RuntimeError(
                "episodic_memory instance was permanently retired after FSDP ownership swap; "
                "re-acquire model.episodic_memory"
            )
        if self._freeze_depth > 0:
            raise RuntimeError("episodic_memory writes are frozen during FSDP ownership swap")

    def retire_forever(self) -> None:
        """Permanently retire this instance upon successful FSDP ownership transfer (P1-R6-04C)."""
        with self._mem_lock:
            self._retired = True

    @contextmanager
    def freeze_writes(self) -> Iterator[None]:
        """Reentrant write-freeze guard; nested scopes stay frozen until outermost exit and retired instances stay retired."""
        with self._mem_lock:
            self._freeze_depth += 1
        try:
            yield
        finally:
            with self._mem_lock:
                self._freeze_depth = max(0, self._freeze_depth - 1)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_mem_lock", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._mem_lock = threading.RLock()
        if "_freeze_depth" not in self.__dict__:
            self._freeze_depth = 0
        if "_retired" not in self.__dict__:
            self._retired = False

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
        null_key = f"{prefix}null_logit"
        if null_key in state_dict and isinstance(state_dict[null_key], torch.Tensor) and state_dict[null_key].ndim == 0:
            state_dict = dict(state_dict)
            state_dict[null_key] = state_dict[null_key].reshape(1)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def occupied_count(self) -> int:
        return len(self.slot_spans)

    def clear_writable(self) -> None:
        with self._mem_lock:
            self._assert_writable()
            with torch.no_grad():
                self.slot_occupied[self.writable_mask] = False
                self.slot_betas[self.writable_mask] = 1.0
            for sid in list(self.slot_spans):
                if sid < self.n_writable:
                    del self.slot_spans[sid]
            for eid, sid in list(self.entity_slot_map.items()):
                if sid < self.n_writable:
                    del self.entity_slot_map[eid]
            for sid in list(self.visual_prototypes):
                if sid < self.n_writable:
                    del self.visual_prototypes[sid]
            self._mutation_version += 1

    def export_spans(self) -> dict[int, list[int]]:
        with self._mem_lock:
            return {int(k): [int(t) for t in v] for k, v in self.slot_spans.items()}

    def load_spans(self, spans: dict[int, list[int]] | None) -> None:
        # P1-R6-04A: Validate & materialize all entries into a fresh dict BEFORE mutating state.
        new_spans: dict[int, list[int]] = {}
        if spans is not None:
            if not isinstance(spans, dict):
                raise TypeError(f"spans must be a dict or None, got {type(spans).__name__}")
            for k, v in spans.items():
                sid = int(k)
                if 0 <= sid < self.n_slots:
                    new_spans[sid] = [int(t) for t in list(v)[: self.max_span_tokens]]
        with self._mem_lock:
            self._assert_writable()
            self.slot_spans = new_spans
            self._mutation_version += 1

    def export_metadata(self) -> dict[str, Any]:
        """Export dual-track deterministic entity index and normalized visual prototypes."""
        with self._mem_lock:
            return {
                "entity_slot_map": {str(eid): int(sid) for eid, sid in self.entity_slot_map.items()},
                "visual_prototypes": {
                    int(sid): vec.detach().cpu().float().clone() for sid, vec in self.visual_prototypes.items()
                },
            }

    def export_atomic_snapshot(self) -> dict[str, Any]:
        """Capture state_dict, spans, entity/prototype metadata, and mutation_version under one lock transaction (P1-R4-04)."""
        with self._mem_lock:
            return {
                "mutation_version": int(self._mutation_version),
                "state_dict": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
                "spans": {int(k): [int(t) for t in v] for k, v in self.slot_spans.items()},
                "meta": {
                    "entity_slot_map": {str(eid): int(sid) for eid, sid in self.entity_slot_map.items()},
                    "visual_prototypes": {
                        int(sid): vec.detach().cpu().float().clone() for sid, vec in self.visual_prototypes.items()
                    },
                },
            }

    def load_metadata(self, meta: dict[str, Any] | None) -> None:
        """Restore dual-track entity index and visual prototypes transactionally (backward-compatible)."""
        # P1-R6-04A: Build and validate temporary dicts completely BEFORE swapping under lock.
        new_entity_map: dict[str, int] = {}
        new_protos: dict[int, torch.Tensor] = {}
        if meta is not None:
            if not isinstance(meta, dict):
                raise TypeError(f"meta must be a dict or None, got {type(meta).__name__}")
            for eid, sid in (meta.get("entity_slot_map") or {}).items():
                sid_i = int(sid)
                if 0 <= sid_i < self.n_slots:
                    new_entity_map[str(eid)] = sid_i
            for sid, vec in (meta.get("visual_prototypes") or {}).items():
                sid_i = int(sid)
                if 0 <= sid_i < self.n_slots and isinstance(vec, torch.Tensor) and vec.numel() > 0:
                    normed = self._validate_and_norm_proto(vec)
                    new_protos[sid_i] = normed if vec.ndim == 2 else normed[0]
        with self._mem_lock:
            self._assert_writable()
            self.entity_slot_map = new_entity_map
            self.visual_prototypes = new_protos
            self._mutation_version += 1

    def _prune_slot_bindings(self, sid: int, *, keep_entity_id: str | None = None) -> list[str]:
        evicted: list[str] = []
        for eid, mapped in list(self.entity_slot_map.items()):
            if mapped == sid and eid != keep_entity_id:
                del self.entity_slot_map[eid]
                evicted.append(eid)
        if keep_entity_id is None or evicted:
            self.visual_prototypes.pop(sid, None)
        return evicted

    @staticmethod
    def _proto_views_2d(proto: torch.Tensor) -> torch.Tensor:
        return proto.unsqueeze(0) if proto.ndim == 1 else proto

    @staticmethod
    def _validate_and_norm_proto(feature: torch.Tensor) -> torch.Tensor:
        raw = feature.detach().cpu().float()
        if raw.numel() == 0:
            raise ValueError("visual prototype feature must be non-empty")
        if not torch.isfinite(raw).all():
            raise ValueError("visual prototype feature must contain only finite values")
        new_views = raw if raw.ndim == 2 else raw.reshape(1, -1)
        # Overflow-safe scaled L2 normalization in float64 (P2-R9-02): handles extreme finite FP32
        # vectors such as [3e38, 3e38] cleanly without L2 norm overflowing to inf -> 0.
        views64 = new_views.to(dtype=torch.float64)
        row_max = views64.abs().amax(dim=-1, keepdim=True)
        if float(row_max.min().item()) <= 0.0:
            raise ValueError("visual prototype feature has zero-norm (must have non-zero norm)")
        scaled = views64 / row_max
        scaled_norms = scaled.norm(dim=-1, keepdim=True)
        if (not torch.isfinite(scaled_norms).all()) or float(scaled_norms.min().item()) <= 1e-8:
            raise ValueError("visual prototype feature must have finite non-zero norm")
        if bool(((row_max <= 1.0) & ((row_max * scaled_norms) <= 1e-8)).any().item()):
            raise ValueError("visual prototype feature has zero-norm (must have non-zero norm)")
        normed = (scaled / scaled_norms).to(dtype=torch.float32)
        if (not torch.isfinite(normed).all()) or float((normed.norm(dim=-1) - 1.0).abs().max().item()) > 1e-4:
            raise ValueError("visual prototype normalization produced non-unit vector")
        return normed

    @torch.no_grad()
    def register_visual_prototype(
        self,
        slot_id: int,
        feature: torch.Tensor,
        *,
        append: bool = False,
        max_views: int = 8,
    ) -> int:
        """Attach one or more unit-normalized visual prototype views to a memory slot.

        Returns the total number of views stored on ``slot_id``. Supports both single-view
        (1D ``[D]``) and multi-view (2D ``[V, D]``) storage while remaining 100% backward-compatible.
        """
        sid = int(slot_id)
        if not (0 <= sid < self.n_slots):
            raise ValueError(f"slot_id {sid} out of range [0, {self.n_slots})")
        new_views = self._validate_and_norm_proto(feature)
        cap = max(1, int(max_views))

        with self._mem_lock:
            self._assert_writable()
            if append and sid in self.visual_prototypes:
                old_views = self._proto_views_2d(self.visual_prototypes[sid])
                if old_views.shape[-1] != new_views.shape[-1]:
                    raise ValueError(
                        f"visual prototype dimension mismatch on slot {sid}: "
                        f"existing={old_views.shape[-1]} vs new={new_views.shape[-1]}"
                    )
                combined = torch.cat([old_views, new_views], dim=0)[-cap:]
                self.visual_prototypes[sid] = combined[0] if combined.shape[0] == 1 else combined
                self._mutation_version += 1
                return int(combined.shape[0])

            trimmed = new_views[-cap:]
            self.visual_prototypes[sid] = trimmed[0] if trimmed.shape[0] == 1 else trimmed
            self._mutation_version += 1
            return int(trimmed.shape[0])

    @torch.no_grad()
    def add_entity_visual_view(
        self,
        entity_id: str,
        feature: torch.Tensor,
        *,
        max_views: int = 8,
    ) -> int:
        """Atomically look up ``entity_id`` and append a visual prototype view under one lock."""
        eid = str(entity_id).strip()
        new_views = self._validate_and_norm_proto(feature)
        cap = max(1, int(max_views))
        with self._mem_lock:
            self._assert_writable()
            sid = self.entity_slot_map.get(eid)
            if sid is None:
                raise KeyError(f"unknown track_id {eid!r}; call register_unknown_object first")
            if sid in self.visual_prototypes:
                old_views = self._proto_views_2d(self.visual_prototypes[sid])
                if old_views.shape[-1] != new_views.shape[-1]:
                    raise ValueError(
                        f"visual prototype dimension mismatch on entity {eid!r} (slot {sid}): "
                        f"existing={old_views.shape[-1]} vs new={new_views.shape[-1]}"
                    )
                combined = torch.cat([old_views, new_views], dim=0)[-cap:]
                self.visual_prototypes[sid] = combined[0] if combined.shape[0] == 1 else combined
                self._mutation_version += 1
                return int(combined.shape[0])
            trimmed = new_views[-cap:]
            self.visual_prototypes[sid] = trimmed[0] if trimmed.shape[0] == 1 else trimmed
            self._mutation_version += 1
            return int(trimmed.shape[0])

    @torch.no_grad()
    def lookup_entity_span(self, entity_id: str) -> list[int] | None:
        """Atomically look up the token span bound to ``entity_id`` under the memory lock."""
        with self._mem_lock:
            sid = self.entity_slot_map.get(str(entity_id))
            if sid is None or sid not in self.slot_spans:
                return None
            return list(self.slot_spans[sid])

    @torch.no_grad()
    def commit_entity_state(
        self,
        entity_id: str,
        h_seq: torch.Tensor,
        span_token_ids: Sequence[int],
        *,
        token_mask: torch.Tensor | None = None,
        visual_prototype: torch.Tensor | None = None,
        append_visual_prototype: bool = False,
        max_visual_views: int = 8,
        beta: float = 1.0,
    ) -> dict[str, Any]:
        """Deterministic in-place physical-entity track avoiding same-template neural overwrite collisions.

        Same ``entity_id`` always updates its bound slot in place (0% cross-entity clobbering), while
        storing its neural key and verbatim span so natural-language queries still retrieve it via
        standard bi-encoder + IDF hybrid search.
        """
        eid = str(entity_id).strip()
        if not eid or not span_token_ids:
            return {
                "wrote": False,
                "slot_id": -1,
                "overwrote": False,
                "cross_entity_overwrite": False,
                "evicted_entity_id": None,
                "entity_id": eid,
            }
        # P1-R4-03: Validate & materialize ALL inputs (span ints, finite beta, max_views, prototype,
        # and finite neural key) BEFORE acquiring lock or executing any destructive slot retirement!
        span_ids = [int(t) for t in list(span_token_ids)[: self.max_span_tokens]]
        beta_f = float(beta)
        if not math.isfinite(beta_f):
            raise ValueError(f"beta must be finite, got {beta!r}")
        beta_clamped = max(1e-4, min(1.0, beta_f))
        cap = max(1, int(max_visual_views))
        normed_proto = self._validate_and_norm_proto(visual_prototype) if visual_prototype is not None else None

        prop = self.propose_write(h_seq, token_mask=token_mask)
        key = prop["key"][0].to(device=self.keys.device, dtype=torch.float32)
        if not torch.isfinite(key).all():
            raise ValueError("non-finite neural key generated in commit_entity_state")

        with self._mem_lock:
            self._assert_writable()
            prev_sid = self.entity_slot_map.get(eid, -1)
            existing_prev_proto = self.visual_prototypes.get(prev_sid) if prev_sid >= 0 else None
            # Pre-validate append dimension compatibility BEFORE retiring/mutating any locked slot (P1-R3-06).
            if (
                normed_proto is not None
                and append_visual_prototype
                and existing_prev_proto is not None
            ):
                old_v = self._proto_views_2d(existing_prev_proto)
                if old_v.shape[-1] != normed_proto.shape[-1]:
                    raise ValueError(
                        f"visual prototype dimension mismatch on entity {eid!r}: "
                        f"existing={old_v.shape[-1]} vs new={normed_proto.shape[-1]}"
                    )

            chosen_sid = prev_sid
            overwrote = False
            same_entity_update = False
            carried_proto: torch.Tensor | None = None
            if 0 <= chosen_sid < self.n_writable:
                overwrote = True
                same_entity_update = True
            else:
                chosen_sid = -1
                w_free = self.writable_mask & (~self.slot_occupied)
                free_ids = torch.nonzero(w_free, as_tuple=False).squeeze(-1)
                if free_ids.numel() > 0:
                    chosen_sid = int(free_ids[0].item())
                else:
                    # Prefer evicting a non-entity writable slot before touching another tracked entity.
                    w_occ = self.writable_mask & self.slot_occupied
                    occ_ids = torch.nonzero(w_occ, as_tuple=False).squeeze(-1)
                    if occ_ids.numel() == 0:
                        return {
                            "wrote": False,
                            "slot_id": -1,
                            "overwrote": False,
                            "cross_entity_overwrite": False,
                            "evicted_entity_id": None,
                            "entity_id": eid,
                        }
                    bound = set(self.entity_slot_map.values())
                    non_entity = [int(i) for i in occ_ids.tolist() if int(i) not in bound]
                    cand_ids = (
                        torch.tensor(non_entity, device=self.keys.device, dtype=torch.long)
                        if non_entity
                        else occ_ids
                    )
                    k_cand = F.normalize(self.keys.index_select(0, cand_ids).float(), dim=-1, eps=1e-6)
                    min_pos = int(torch.argmin(torch.matmul(k_cand, key)).item())
                    chosen_sid = int(cand_ids[min_pos].item())
                    overwrote = True
                # Only retire the prior locked slot AFTER target slot allocation & validation succeed!
                if prev_sid >= self.n_writable:
                    carried_proto = self.visual_prototypes.pop(prev_sid, None)
                    self.slot_occupied[prev_sid] = False
                    self.slot_spans.pop(prev_sid, None)

            evicted_eids = self._prune_slot_bindings(chosen_sid, keep_entity_id=eid)
            self.keys.data[chosen_sid].copy_(key.to(self.keys.dtype))
            self.slot_occupied[chosen_sid] = True
            self.active_mask[chosen_sid] = True
            self.slot_betas[chosen_sid] = beta_clamped
            self.slot_spans[chosen_sid] = span_ids
            self.entity_slot_map[eid] = chosen_sid
            if carried_proto is not None:
                self.visual_prototypes[chosen_sid] = carried_proto
                same_entity_update = True
            num_views = 0
            if normed_proto is not None:
                if append_visual_prototype and same_entity_update and chosen_sid in self.visual_prototypes:
                    old_v = self._proto_views_2d(self.visual_prototypes[chosen_sid])
                    combined = torch.cat([old_v, normed_proto], dim=0)[-cap:]
                    self.visual_prototypes[chosen_sid] = combined[0] if combined.shape[0] == 1 else combined
                    num_views = int(combined.shape[0])
                else:
                    trimmed = normed_proto[-cap:]
                    self.visual_prototypes[chosen_sid] = trimmed[0] if trimmed.shape[0] == 1 else trimmed
                    num_views = int(trimmed.shape[0])
            elif chosen_sid in self.visual_prototypes:
                num_views = int(self._proto_views_2d(self.visual_prototypes[chosen_sid]).shape[0])
            has_proto = chosen_sid in self.visual_prototypes
            self._mutation_version += 1
        return {
            "wrote": True,
            "committed": 1,
            "slot_id": chosen_sid,
            "overwrote": overwrote,
            "cross_entity_overwrite": bool(evicted_eids),
            "evicted_entity_id": evicted_eids[0] if evicted_eids else None,
            "entity_id": eid,
            "has_visual_prototype": has_proto,
            "num_views": num_views,
        }

    @torch.no_grad()
    def match_visual_prototype(
        self,
        feature: torch.Tensor,
        *,
        top_k: int = 3,
        min_cosine: float = 0.65,
        min_margin: float = 0.05,
        centered: bool = True,
        min_raw_cosine: float = 0.0,
        view_agg: str = "max",
        view_count_penalty: float = 0.0,
    ) -> dict[str, Any]:
        """Match a shallow visual crop vector against registered prototypes with margin abstention.

        When ``centered=True`` and at least three prototypes are registered, subtracts the
        registered-bank centroid (strictly leak-free, computed only over stored prototypes)
        before L2 normalization to remove frozen ViT/V-JEPA 2 feature-cone anisotropy without
        collapsing 2-prototype banks onto a degenerate 1D antipodal axis. Supports optional
        ``min_raw_cosine`` dual-gating, multi-view aggregation (``max``, ``top2_mean``,
        ``hybrid``, ``mean``), and ``view_count_penalty`` (``beta * ln(m)``) to control
        unseen OOD false-accept inflation as registered view count grows.
        """
        raw_q = feature.detach().cpu().float().reshape(-1)
        if raw_q.numel() == 0 or not torch.isfinite(raw_q).all() or float(raw_q.norm().item()) <= 1e-8:
            return {
                "matched": False,
                "abstained": True,
                "reason": "invalid_query_feature",
                "slot_id": -1,
                "entity_id": None,
                "cosine": 0.0,
                "raw_cosine": 0.0,
                "margin": 0.0,
                "centered": False,
                "token_ids": [],
                "candidates": [],
            }
        q = F.normalize(raw_q, dim=-1, eps=1e-8)
        # P1-R5-03: Check empty visual_prototypes INSIDE _mem_lock so concurrent locked->writable
        # migration never exposes an intermediate empty state!
        with self._mem_lock:
            if not self.visual_prototypes:
                return {
                    "matched": False,
                    "abstained": True,
                    "reason": "empty_prototypes",
                    "slot_id": -1,
                    "entity_id": None,
                    "cosine": 0.0,
                    "raw_cosine": 0.0,
                    "margin": 0.0,
                    "centered": False,
                    "token_ids": [],
                    "candidates": [],
                }
            rev_entity = {sid: eid for eid, sid in self.entity_slot_map.items()}
            valid_items: list[tuple[int, torch.Tensor]] = []
            for sid, proto in self.visual_prototypes.items():
                views = self._proto_views_2d(proto)
                if views.shape[-1] == q.numel() and sid in self.slot_spans:
                    valid_items.append((sid, views.clone()))
            span_snap = {sid: list(self.slot_spans[sid]) for sid, _ in valid_items}
        if not valid_items:
            return {
                "matched": False,
                "abstained": True,
                "reason": "dimension_mismatch",
                "slot_id": -1,
                "entity_id": None,
                "cosine": 0.0,
                "raw_cosine": 0.0,
                "margin": 0.0,
                "centered": False,
                "token_ids": [],
                "candidates": [],
            }

        def _agg_scores(sims: torch.Tensor, *, apply_penalty: bool = True) -> tuple[float, int]:
            m = int(sims.numel())
            best_v_idx = int(torch.argmax(sims).item())
            if m <= 1:
                base = float(sims.max().item())
            elif view_agg == "mean":
                base = float(sims.mean().item())
            elif view_agg == "top2_mean":
                base = float(torch.topk(sims, k=min(2, m)).values.mean().item())
            elif view_agg == "hybrid":
                base = 0.65 * float(sims.max().item()) + 0.35 * float(sims.mean().item())
            elif view_agg == "max":
                base = float(sims.max().item())
            else:
                raise ValueError(f"unsupported view_agg={view_agg!r}")
            if apply_penalty and float(view_count_penalty) > 0.0 and m > 1:
                base -= float(view_count_penalty) * math.log(float(m))
            return base, best_v_idx

        raw_sims_by_sid: dict[int, torch.Tensor] = {sid: torch.matmul(views, q) for sid, views in valid_items}
        # Keep raw_cosine strictly unpenalized (P1-R3-07).
        raw_by_sid: dict[int, float] = {sid: _agg_scores(rs, apply_penalty=False)[0] for sid, rs in raw_sims_by_sid.items()}
        win_view_by_sid: dict[int, int] = {sid: int(torch.argmax(rs).item()) for sid, rs in raw_sims_by_sid.items()}
        use_centered = False
        scored: list[tuple[float, int]] = []
        if centered and len(valid_items) >= 3:
            # Compute one mean vector per registered object so multi-view objects do not bias the bank centroid.
            slot_means = torch.stack([F.normalize(views.mean(dim=0), dim=-1, eps=1e-8) for _, views in valid_items], dim=0)
            centroid = slot_means.mean(dim=0, keepdim=True)
            q_c = q.unsqueeze(0) - centroid
            if float(q_c.norm(dim=-1).item()) > 1e-5:
                q_n = F.normalize(q_c, dim=-1, eps=1e-8)[0]
                tmp_scored: list[tuple[float, int]] = []
                tmp_win: dict[int, int] = {}
                valid_center = True
                for sid, views in valid_items:
                    v_c = views - centroid
                    if float(v_c.norm(dim=-1).min().item()) <= 1e-5:
                        valid_center = False
                        break
                    v_n = F.normalize(v_c, dim=-1, eps=1e-8)
                    c_sims = torch.matmul(v_n, q_n)
                    # Same-view dual gating for view_agg="max" (P1-R3-07): winning centered view's
                    # OWN raw cosine is recorded so two separate views cannot stitch across thresholds.
                    sc_val, w_idx = _agg_scores(c_sims, apply_penalty=True)
                    tmp_scored.append((sc_val, sid))
                    tmp_win[sid] = w_idx
                if valid_center:
                    scored = tmp_scored
                    win_view_by_sid = tmp_win
                    use_centered = True
        if not scored:
            scored = [(_agg_scores(raw_sims_by_sid[sid], apply_penalty=True)[0], sid) for sid, _ in valid_items]

        scored.sort(key=lambda item: item[0], reverse=True)
        # Compute runner-up margin BEFORE slicing top_k so top_k=1 never disables low-margin abstention.
        best_cos, best_sid = scored[0]
        best_view_idx = win_view_by_sid[best_sid]
        # Under view_agg="max", enforce same-view raw cosine (the exact winning view's raw score);
        # under multi-view aggregations (mean/top2_mean/hybrid), use the unpenalized aggregated raw score.
        best_raw = (
            float(raw_sims_by_sid[best_sid][best_view_idx].item())
            if view_agg == "max"
            else float(raw_by_sid[best_sid])
        )
        has_runner_up = len(scored) > 1
        second_cos = scored[1][0] if has_runner_up else -1.0
        margin = (best_cos - second_cos) if has_runner_up else best_cos
        raw_fail = float(min_raw_cosine) > 0.0 and ((not math.isfinite(best_raw)) or best_raw < float(min_raw_cosine))
        cos_fail = (not math.isfinite(best_cos)) or (best_cos < float(min_cosine))
        margin_fail = has_runner_up and ((not math.isfinite(margin)) or margin < float(min_margin))
        abstained = cos_fail or raw_fail or margin_fail
        reason = None
        if abstained:
            if cos_fail:
                reason = "low_cosine"
            elif raw_fail:
                reason = "low_raw_cosine"
            else:
                reason = "low_margin"
        top_list = scored[: max(1, int(top_k))]
        candidates = []
        for cos, sid in top_list:
            w_idx = int(win_view_by_sid[sid])
            w_raw = float(raw_sims_by_sid[sid][w_idx].item())
            max_raw = float(raw_sims_by_sid[sid].max().item())
            eff_raw = w_raw if view_agg == "max" else float(raw_by_sid[sid])
            candidates.append(
                {
                    "slot_id": sid,
                    "entity_id": rev_entity.get(sid),
                    "cosine": float(cos),
                    "penalized_score": float(cos),
                    "raw_cosine": eff_raw,
                    "winning_view_idx": w_idx,
                    "winning_view_raw_cosine": w_raw,
                    "max_raw_cosine": max_raw,
                    "token_ids": list(span_snap.get(sid, ())),
                }
            )
        return {
            "matched": not abstained,
            "abstained": abstained,
            "reason": reason,
            "slot_id": -1 if abstained else best_sid,
            "entity_id": None if abstained else rev_entity.get(best_sid),
            "cosine": float(best_cos),
            "penalized_score": float(best_cos),
            "raw_cosine": best_raw,
            "winning_view_idx": int(best_view_idx),
            "winning_view_raw_cosine": float(raw_sims_by_sid[best_sid][best_view_idx].item()),
            "max_raw_cosine": float(raw_sims_by_sid[best_sid].max().item()),
            "margin": float(margin),
            "centered": use_centered,
            "token_ids": [] if abstained else list(span_snap.get(best_sid, ())),
            "candidates": candidates,
        }

    def _pool(self, h_seq: torch.Tensor, attn_proj: nn.Linear, token_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        h_n = self.in_norm(h_seq)
        logits = attn_proj(h_n).squeeze(-1).float()
        if token_mask is not None:
            valid = token_mask.to(device=logits.device, dtype=torch.bool)
            logits = logits.masked_fill(~valid, -1e9)
            lengths = valid.long().sum(dim=1).clamp(min=1) - 1
        else:
            lengths = torch.full((h_n.shape[0],), h_n.shape[1] - 1, device=h_n.device, dtype=torch.long)
        w = F.softmax(logits, dim=-1).unsqueeze(-1)
        pooled = (w * h_n.float()).sum(dim=1).to(h_n.dtype)
        end_idx = lengths.view(-1, 1, 1).expand(-1, 1, self.d_model)
        h_end = torch.gather(h_n, dim=1, index=end_idx).squeeze(1)
        return pooled, h_end

    def encode_query(self, h_seq: torch.Tensor, token_mask: torch.Tensor | None = None) -> torch.Tensor:
        pooled, _ = self._pool(h_seq, self.query_attn, token_mask)
        return F.normalize(self.q_proj(pooled).float(), dim=-1, eps=1e-6)

    def propose_write(self, h_seq: torch.Tensor, token_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        pooled, h_end = self._pool(h_seq, self.write_attn, token_mask)
        key = F.normalize(self.k_proj(pooled).float(), dim=-1, eps=1e-6)
        feat = self.gate_trunk(torch.cat([pooled, h_end], dim=-1))
        w_logit = self.write_gate(feat).squeeze(-1).float()
        u_logit = self.update_gate(feat).squeeze(-1).float()
        return {
            "key": key,
            "write_logit": w_logit,
            "write_beta": torch.sigmoid(w_logit),
            "update_logit": u_logit,
            "update_beta": torch.sigmoid(u_logit),
        }

    @torch.no_grad()
    def commit_turn(
        self,
        h_seq: torch.Tensor,
        span_token_ids: Sequence[int],
        *,
        token_mask: torch.Tensor | None = None,
        allow_write: bool = True,
        commit: bool = True,
        force_write_scale: float | None = None,
        commit_transaction: Any | None = None,
    ) -> dict[str, Any]:
        """Apply dual-gate write/overwrite routing to writable memory slots."""
        if not allow_write or not span_token_ids:
            return {"wrote": False, "slot_id": -1, "overwrote": False, "write_beta": 0.0, "update_beta": 0.0}

        # Pre-validate span_token_ids and finite neural key BEFORE acquiring lock or mutating slots (P1-R4-03).
        span_ids = [int(t) for t in list(span_token_ids)[: self.max_span_tokens]]
        prop = self.propose_write(h_seq, token_mask=token_mask)
        key = prop["key"][0].to(device=self.keys.device, dtype=torch.float32)
        if not torch.isfinite(key).all():
            raise ValueError("non-finite neural key generated in commit_turn")
        w_beta = float(prop["write_beta"][0].item())
        u_beta = float(prop["update_beta"][0].item())
        # P1-R6-05: Validate raw gate finiteness BEFORE force_write_scale / max(0.0, ...) clamping,
        # because max(0.0, float("nan")) == 0.0 in Python and would bypass write_threshold == 0.0!
        if (not math.isfinite(w_beta)) or (not math.isfinite(u_beta)):
            return {
                "wrote": False,
                "slot_id": -1,
                "overwrote": False,
                "reason": "nonfinite_gate",
                "write_beta": w_beta,
                "update_beta": u_beta,
            }
        if force_write_scale is not None:
            f_scale = float(force_write_scale)
            if not math.isfinite(f_scale) or f_scale < 0.0:
                raise ValueError(f"force_write_scale must be finite and nonnegative, got {force_write_scale!r}")
            w_beta = min(1.0, max(0.0, w_beta * f_scale))

        if w_beta < self.write_threshold:
            return {
                "wrote": False,
                "slot_id": -1,
                "overwrote": False,
                "write_beta": w_beta,
                "update_beta": u_beta,
            }

        is_update = u_beta >= self.update_threshold
        ov_thr = self.overwrite_cos_update if is_update else self.overwrite_cos_new

        def _apply_commit() -> dict[str, Any]:
            with self._mem_lock:
                if commit:
                    self._assert_writable()
                w_occ = self.writable_mask & self.slot_occupied
                occ_ids = torch.nonzero(w_occ, as_tuple=False).squeeze(-1)
                # Strictly isolate chat turns from deterministic physical-entity slots so dialogue never
                # overwrites or evicts tracked world-state entities under bank pressure.
                entity_bound = set(self.entity_slot_map.values())
                chat_occ_list = [int(i) for i in occ_ids.tolist() if int(i) not in entity_bound]
                chat_occ_ids = (
                    torch.tensor(chat_occ_list, device=self.keys.device, dtype=torch.long)
                    if chat_occ_list
                    else occ_ids.new_empty((0,))
                )
                chosen_sid = -1
                overwrote = False
                best_cos = -1.0

                if chat_occ_ids.numel() > 0:
                    k_occ = F.normalize(self.keys.index_select(0, chat_occ_ids).float(), dim=-1, eps=1e-6)
                    sims = torch.matmul(k_occ, key)
                    best_val, best_pos = torch.max(sims, dim=0)
                    best_cos = float(best_val.item())
                    if best_cos >= ov_thr:
                        chosen_sid = int(chat_occ_ids[int(best_pos.item())].item())
                        overwrote = True

                if chosen_sid < 0:
                    w_free = self.writable_mask & (~self.slot_occupied)
                    free_ids = torch.nonzero(w_free, as_tuple=False).squeeze(-1)
                    if free_ids.numel() > 0:
                        chosen_sid = int(free_ids[0].item())
                    elif chat_occ_ids.numel() > 0:
                        # Full writable bank: evict only among non-entity chat slots.
                        k_occ = F.normalize(self.keys.index_select(0, chat_occ_ids).float(), dim=-1, eps=1e-6)
                        sims = torch.matmul(k_occ, key)
                        min_pos = int(torch.argmin(sims).item())
                        chosen_sid = int(chat_occ_ids[min_pos].item())
                        overwrote = True
                    else:
                        return {
                            "wrote": False,
                            "slot_id": -1,
                            "overwrote": False,
                            "reason": "entity_slots_full",
                            "write_beta": w_beta,
                            "update_beta": u_beta,
                        }

                if commit:
                    self._prune_slot_bindings(chosen_sid, keep_entity_id=None)
                    self.keys.data[chosen_sid].copy_(key.to(self.keys.dtype))
                    self.slot_occupied[chosen_sid] = True
                    self.active_mask[chosen_sid] = True
                    self.slot_betas[chosen_sid] = max(1e-4, min(1.0, w_beta))
                    self.slot_spans[chosen_sid] = span_ids
                    self._mutation_version += 1

            return {
                "wrote": True,
                "committed": 1 if commit else 0,
                "slot_id": chosen_sid,
                "overwrote": overwrote,
                "best_cos": best_cos,
                "write_beta": w_beta,
                "update_beta": u_beta,
            }

        if commit and commit_transaction is not None:
            ok_tx, res_tx = commit_transaction(_apply_commit)
            if not ok_tx:
                return {
                    "wrote": False,
                    "committed": 0,
                    "slot_id": -1,
                    "overwrote": False,
                    "reason": "commit_transaction_rejected",
                    "write_beta": w_beta,
                    "update_beta": u_beta,
                }
            return res_tx
        return _apply_commit()

    @staticmethod
    def _token_features(token_ids: Sequence[int]) -> set[tuple[int, ...]]:
        feats: set[tuple[int, ...]] = {(int(t),) for t in token_ids}
        for i in range(len(token_ids) - 1):
            feats.add((int(token_ids[i]), int(token_ids[i + 1])))
        return feats

    def _lexical_overlap_scores(self, query_token_ids: Sequence[int], candidate_sids: Sequence[int]) -> dict[int, float]:
        if not query_token_ids or not candidate_sids or not self.slot_spans:
            return {}
        q_feats = self._token_features(query_token_ids)
        if not q_feats:
            return {}
        n_docs = len(self.slot_spans)
        df: dict[tuple[int, ...], int] = {f: 0 for f in q_feats}
        cand_feats: dict[int, set[tuple[int, ...]]] = {}
        cand_set = set(candidate_sids)
        for sid, span in self.slot_spans.items():
            s_feats = self._token_features(span)
            hit = q_feats & s_feats
            for f in hit:
                df[f] += 1
            if sid in cand_set:
                cand_feats[sid] = hit
        idf = {f: math.log(1.0 + (n_docs - c + 0.5) / (c + 0.5)) for f, c in df.items()}
        denom = sum(idf.values())
        if denom <= 1e-8:
            return {}
        return {sid: sum(idf[f] for f in cand_feats.get(sid, ())) / denom for sid in candidate_sids}

    @torch.no_grad()
    def retrieve_from_vector(
        self,
        q_vec: torch.Tensor,
        *,
        query_token_ids: Sequence[int] | None = None,
        top_k: int | None = None,
        min_weight: float | None = None,
        min_cosine: float | None = None,
    ) -> list[dict[str, Any]]:
        """Coarse-to-fine neural-gated IDF hybrid retrieval with null-sink abstention."""
        with self._mem_lock:
            valid_mask = (self.active_mask & self.slot_occupied).clone()
            if not self.slot_spans or not bool(valid_mask.any().item()):
                return []
            keys_snap = self.keys.detach().float().clone()
            betas_snap = self.slot_betas.detach().float().clone()
            spans_snap = {sid: list(sp) for sid, sp in self.slot_spans.items()}
            null_val = float(self.null_logit.detach().float().item())

        k_req = self.top_k if top_k is None else int(top_k)
        w_thr = self.min_weight if min_weight is None else float(min_weight)
        c_thr = self.min_cosine if min_cosine is None else float(min_cosine)
        lex_alpha = self.hybrid_lexical_weight
        k_cand = min(int(valid_mask.sum().item()), max(k_req, self.candidate_top_k))

        q_flat = F.normalize(q_vec.reshape(1, self.key_dim).to(keys_snap.device, dtype=torch.float32), dim=-1, eps=1e-6)
        k_norm = F.normalize(keys_snap, dim=-1, eps=1e-6)
        raw_cos = (q_flat @ k_norm.T).masked_fill(~valid_mask, -1e9)
        top_cos, top_idx = torch.topk(raw_cos, k=k_cand, dim=-1)

        raw_cands = [
            (int(sid), float(cos))
            for sid, cos in zip(top_idx[0].tolist(), top_cos[0].tolist())
            if int(sid) in spans_snap and float(cos) >= c_thr
        ]
        if not raw_cands:
            return []

        lex_map: dict[int, float] = {}
        if lex_alpha > 0.0 and query_token_ids:
            q_feats = self._token_features(query_token_ids)
            if q_feats:
                n_docs = len(spans_snap)
                df: dict[tuple[int, ...], int] = {f: 0 for f in q_feats}
                cand_feats: dict[int, set[tuple[int, ...]]] = {}
                cand_set = {sid for sid, _ in raw_cands}
                for sid, span in spans_snap.items():
                    s_feats = self._token_features(span)
                    hit = q_feats & s_feats
                    for f in hit:
                        df[f] += 1
                    if sid in cand_set:
                        cand_feats[sid] = hit
                idf = {f: math.log(1.0 + (n_docs - c + 0.5) / (c + 0.5)) for f, c in df.items()}
                denom = sum(idf.values())
                if denom > 1e-8:
                    lex_map = {sid: sum(idf[f] for f in cand_feats.get(sid, ())) / denom for sid, _ in raw_cands}

        scored = []
        for sid, cos in raw_cands:
            lex = float(lex_map.get(sid, 0.0))
            eff_cos = cos + lex_alpha * lex
            scored.append((eff_cos, cos, lex, sid))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top_scored = scored[: max(1, k_req)]

        logits_list = []
        for eff_cos, _cos, _lex, sid in top_scored:
            beta_s = max(1e-4, min(1.0, float(betas_snap[sid].item())))
            logits_list.append(eff_cos * _EPISODIC_LOGIT_SCALE + math.log(beta_s))
        weights = F.softmax(torch.tensor(logits_list + [null_val], dtype=torch.float32), dim=-1)[:-1].tolist()

        results: list[dict[str, Any]] = []
        for (eff_cos, cos, lex, sid), w in zip(top_scored, weights):
            if w >= w_thr:
                results.append(
                    {
                        "slot_id": sid,
                        "weight": float(w),
                        "cosine": float(cos),
                        "lexical": float(lex),
                        "hybrid_score": float(eff_cos),
                        "token_ids": list(spans_snap[sid]),
                    }
                )
        results.sort(key=lambda item: (float(item["weight"]), float(item["cosine"])), reverse=True)
        return results[: max(1, k_req)]

    @torch.no_grad()
    def retrieve(
        self,
        h_seq: torch.Tensor,
        *,
        query_token_ids: Sequence[int] | None = None,
        token_mask: torch.Tensor | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        q_vec = self.encode_query(h_seq, token_mask=token_mask)
        return self.retrieve_from_vector(q_vec, query_token_ids=query_token_ids, top_k=top_k)

    @torch.no_grad()
    def consolidate_to_locked(self) -> dict[str, int]:
        """Losslessly migrate occupied writable slots into locked bank slots."""
        with self._mem_lock:
            self._assert_writable()
            src_ids = torch.nonzero(self.writable_mask & self.slot_occupied, as_tuple=False).squeeze(-1).tolist()
            locked_free = torch.nonzero((~self.writable_mask) & (~self.slot_occupied), as_tuple=False).squeeze(-1).tolist()
            migrated = 0
            for src, dst in zip(src_ids, locked_free):
                self.keys.data[dst].copy_(self.keys.data[src])
                self.slot_occupied[dst] = True
                self.active_mask[dst] = True
                self.slot_betas[dst] = self.slot_betas[src]
                if src in self.slot_spans:
                    self.slot_spans[dst] = list(self.slot_spans.pop(src))
                for eid, sid in list(self.entity_slot_map.items()):
                    if sid == src:
                        self.entity_slot_map[eid] = dst
                if src in self.visual_prototypes:
                    self.visual_prototypes[dst] = self.visual_prototypes.pop(src)
                self.slot_occupied[src] = False
                self.slot_betas[src] = 1.0
                migrated += 1
            if migrated > 0:
                self._mutation_version += 1
            return {"migrated": migrated, "remaining_writable_occupied": len(src_ids) - migrated}


@dataclass
class EpisodicTrainSample:
    teach_ids: list[int]
    query_ids: list[int]
    should_write: bool = True
    is_update: bool = False


def train_srg_episodic_router(
    model: Any,
    samples: Sequence[EpisodicTrainSample],
    *,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 1e-3,
    write_weight: float = 1.0,
    update_weight: float = 0.6,
    seed: int = 42,
) -> dict[str, Any]:
    """Train native SRGEpisodicMemoryBank on frozen SRG hidden states (zero backbone drift).

    Extracts pure-base final hidden states once, then trains the symmetric bi-encoder
    (InfoNCE + null sink) and dual write_beta / update_beta gates in seconds.
    """
    if model.episodic_memory is None:
        raise ValueError("model does not have episodic_memory enabled")
    if not samples:
        raise ValueError("expected non-empty episodic training samples")

    bank: SRGEpisodicMemoryBank = model.episodic_memory
    device = model.tok_emb.weight.device
    was_training = model.training
    model.eval()

    # Extract frozen SRG hidden states once per sample (strictly read-only on backbone).
    cached: list[tuple[torch.Tensor, torch.Tensor, bool, bool]] = []
    with torch.no_grad():
        for s in samples:
            t_in = torch.tensor([s.teach_ids], device=device, dtype=torch.long)
            q_in = torch.tensor([s.query_ids], device=device, dtype=torch.long)
            h_t = model(t_in, return_hidden=True, update_stats=False, use_cache=False)["hidden"].detach()
            h_q = model(q_in, return_hidden=True, update_stats=False, use_cache=False)["hidden"].detach()
            cached.append((h_t, h_q, bool(s.should_write), bool(s.is_update)))

    # Freeze backbone, train only episodic_memory parameters
    bank.train()
    trainable = [p for n, p in bank.named_parameters() if n != "keys"]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    losses: list[float] = []

    for _ in range(max(1, int(epochs))):
        order = list(range(len(cached)))
        rng.shuffle(order)
        for start in range(0, len(order), max(1, int(batch_size))):
            chunk = [cached[i] for i in order[start : start + max(1, int(batch_size))]]
            opt.zero_grad(set_to_none=True)

            k_list, q_list, w_logits, u_logits, w_tgt, u_tgt = [], [], [], [], [], []
            for h_t, h_q, sw, iu in chunk:
                prop = bank.propose_write(h_t)
                k_list.append(prop["key"][0])
                q_list.append(bank.encode_query(h_q)[0])
                w_logits.append(prop["write_logit"][0])
                u_logits.append(prop["update_logit"][0])
                w_tgt.append(1.0 if sw else 0.0)
                u_tgt.append(1.0 if (sw and iu) else 0.0)

            keys_b = torch.stack(k_list, dim=0)
            queries_b = torch.stack(q_list, dim=0)
            w_log_b = torch.stack(w_logits, dim=0)
            u_log_b = torch.stack(u_logits, dim=0)
            w_tgt_b = torch.tensor(w_tgt, device=device, dtype=torch.float32)
            u_tgt_b = torch.tensor(u_tgt, device=device, dtype=torch.float32)

            loss_w = F.binary_cross_entropy_with_logits(w_log_b, w_tgt_b)
            pos_mask = w_tgt_b > 0.5
            loss = write_weight * loss_w

            if bool(pos_mask.any().item()):
                loss_u = F.binary_cross_entropy_with_logits(u_log_b[pos_mask], u_tgt_b[pos_mask])
                loss = loss + update_weight * loss_u

                k_pos = keys_b[pos_mask]
                q_pos = queries_b[pos_mask]
                sim = (q_pos @ k_pos.T) * _EPISODIC_LOGIT_SCALE
                null_col = bank.null_logit.float().expand(sim.shape[0], 1)
                logits_pos = torch.cat([sim, null_col], dim=-1)
                targets_pos = torch.arange(sim.shape[0], device=device, dtype=torch.long)
                loss = loss + F.cross_entropy(logits_pos, targets_pos)

                neg_mask = ~pos_mask
                if bool(neg_mask.any().item()):
                    q_neg = queries_b[neg_mask]
                    sim_neg = (q_neg @ k_pos.T) * _EPISODIC_LOGIT_SCALE
                    null_neg = bank.null_logit.float().expand(sim_neg.shape[0], 1)
                    logits_neg = torch.cat([sim_neg, null_neg], dim=-1)
                    targets_neg = torch.full((sim_neg.shape[0],), k_pos.shape[0], device=device, dtype=torch.long)
                    loss = loss + F.cross_entropy(logits_neg, targets_neg)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            losses.append(float(loss.detach().item()))

    model.online_write_trained = True
    model.train(was_training)
    return {
        "epochs": epochs,
        "num_samples": len(samples),
        "initial_loss": losses[0] if losses else 0.0,
        "final_loss": losses[-1] if losses else 0.0,
    }
