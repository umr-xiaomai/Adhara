"""Full-duplex dual-stream interface, TTS streaming bridge, and reserved audio codec hooks for Adhara-SRG.

Supports simultaneous user-input and assistant-output streaming at fixed tick intervals
(e.g. 80 ms / 12.5 Hz) over Adhara-SRG's O(1) recurrent session state and adaptive halting:
- Current stage: Text Full-Duplex (streaming ASR / keyboard input -> streaming text deltas +
  explicit LISTEN/SPEAK/BACKCHANNEL/YIELD floor control -> low-latency TTS sink with instant abort).
- Reserved voice stage: Optional parallel multi-codebook AudioCodebookBridge + DuplexModalityCodec
  protocol so future streaming RVQ audio codecs plug in without rewriting SRG or DuplexSession.
"""

from __future__ import annotations

from collections import deque
import codecs
from dataclasses import dataclass, field
from enum import IntEnum
import inspect
import math
import random
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Protocol, runtime_checkable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BOS_ID, EOS_ID, PAD_ID, SRGConfig
from .device_utils import resolve_device
from .sequence_ops import RMSNorm

if TYPE_CHECKING:
    from .model import AdharaSRG
    from .tokenizer import ByteBPETokenizer

# Reuse PAD_ID (0) as the duplex silence / no-token marker so BYTE_OFFSET (8) and all
# existing ByteBPETokenizer / AdharaSRG checkpoints remain 100% untouched.
DUPLEX_SILENCE_ID = PAD_ID


class DuplexAction(IntEnum):
    """Per-tick conversational floor-control action predicted by DuplexBridge."""

    LISTEN = 0       # Stay quiet (emit DUPLEX_SILENCE_ID) while listening or idle
    SPEAK = 1        # Emit assistant text token to downstream TTS stream
    BACKCHANNEL = 2  # Emit brief non-interrupting acknowledgment while user keeps floor
    YIELD = 3        # User interrupted mid-utterance: immediately abort TTS and yield floor


NUM_DUPLEX_ACTIONS = len(DuplexAction)
ACTION_NAMES: tuple[str, ...] = ("listen", "speak", "backchannel", "yield")

# Pure codepoint phrase delimiters for low-latency TTS chunking (zero CJK literals / zero regex).
_TTS_BREAK_CHARS: frozenset[str] = frozenset(
    {
        ".", "!", "?", ",", ";", ":", "\n",
        "\u3002", "\uff01", "\uff1f", "\uff0c", "\uff1b", "\uff1a", "\u3001",
    }
)


# ============================================================================
# 1. Reserved Voice / Multimodal Full-Duplex Extension Hooks
# ============================================================================


@runtime_checkable
class DuplexModalityCodec(Protocol):
    """Pluggable streaming codec contract reserved for future voice / audio-visual full-duplex.

    A future 12.5 Hz neural audio codec (e.g. RVQ / Mimi-style) only needs to implement
    these attributes and two chunk methods to bind directly into DuplexSession + AudioCodebookBridge.
    """

    @property
    def tick_ms(self) -> int: ...

    @property
    def num_codebooks(self) -> int: ...

    @property
    def vocab_size(self) -> int: ...

    def encode_chunk(self, raw_chunk: Any) -> list[int]: ...

    def decode_chunk(self, codes: list[int]) -> Any: ...


class AudioCodebookBridge(nn.Module):
    """Optional parallel multi-codebook audio I/O bridge (instantiated only when audio_codebooks > 0).

    Uses zero-initialized residual fusion so attaching audio codebooks to a text-pretrained
    Adhara-SRG checkpoint introduces zero step-0 text logit drift.
    """

    def __init__(self, d_model: int, num_codebooks: int, audio_vocab_size: int, norm_eps: float = 1e-6) -> None:
        super().__init__()
        if num_codebooks < 1 or audio_vocab_size < 2:
            raise ValueError("num_codebooks must be >= 1 and audio_vocab_size >= 2")
        self.d_model = int(d_model)
        self.num_codebooks = int(num_codebooks)
        self.audio_vocab_size = int(audio_vocab_size)

        self.user_codebook_embs = nn.ModuleList(
            [nn.Embedding(self.audio_vocab_size, self.d_model) for _ in range(self.num_codebooks)]
        )
        self.ai_codebook_embs = nn.ModuleList(
            [nn.Embedding(self.audio_vocab_size, self.d_model) for _ in range(self.num_codebooks)]
        )
        for emb in (*self.user_codebook_embs, *self.ai_codebook_embs):
            nn.init.normal_(emb.weight, std=0.02)

        self.in_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.in_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        nn.init.zeros_(self.in_proj.weight)

        self.out_codebook_heads = nn.ModuleList(
            [nn.Linear(self.d_model, self.audio_vocab_size, bias=False) for _ in range(self.num_codebooks)]
        )
        for head in self.out_codebook_heads:
            nn.init.normal_(head.weight, std=0.02)

    def embed(
        self,
        user_audio_codes: torch.Tensor | None = None,
        assistant_prev_audio_codes: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Sum multi-codebook discrete audio frames (B, T, C) into a single (B, T, d_model) delta."""
        acc: torch.Tensor | None = None
        if user_audio_codes is not None:
            if user_audio_codes.shape[-1] != self.num_codebooks:
                raise ValueError(f"expected {self.num_codebooks} user audio codebooks, got {user_audio_codes.shape[-1]}")
            for c, emb in enumerate(self.user_codebook_embs):
                cur = emb(user_audio_codes[..., c])
                acc = cur if acc is None else (acc + cur)
        if assistant_prev_audio_codes is not None:
            if assistant_prev_audio_codes.shape[-1] != self.num_codebooks:
                raise ValueError(
                    f"expected {self.num_codebooks} assistant audio codebooks, got {assistant_prev_audio_codes.shape[-1]}"
                )
            for c, emb in enumerate(self.ai_codebook_embs):
                cur = emb(assistant_prev_audio_codes[..., c])
                acc = cur if acc is None else (acc + cur)
        if acc is None:
            return None
        scale = 1.0 / math.sqrt(float(self.num_codebooks))
        return self.in_proj(self.in_norm(acc * scale))

    def project(self, norm_hidden: torch.Tensor) -> list[torch.Tensor]:
        """Predict parallel audio codebook logits [(B, T, audio_vocab_size), ...] from final_norm(hidden)."""
        return [head(norm_hidden) for head in self.out_codebook_heads]


class RawAudioFrameBridge(nn.Module):
    """Encoder-free raw audio waveform frame bridge (Gemma-4 Unified style) for low-latency voice duplex.

    Slices raw 16 kHz PCM waveforms into fixed temporal frames (e.g. 640 samples = 40 ms),
    projects directly into ``d_model`` via a single linear + RMSNorm + zero-initialized residual gate,
    preserving exact 0.0 step-0 text logit drift when attached to a text-pretrained SRG checkpoint.
    """

    def __init__(
        self,
        d_model: int,
        frame_samples: int,
        hop_samples: int | None = None,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if frame_samples < 1:
            raise ValueError("frame_samples must be positive")
        self.d_model = int(d_model)
        self.frame_samples = int(frame_samples)
        self.hop_samples = int(hop_samples) if (hop_samples is not None and hop_samples > 0) else self.frame_samples
        self.frame_proj = nn.Linear(self.frame_samples, self.d_model, bias=False)
        nn.init.normal_(self.frame_proj.weight, std=0.02)
        self.frame_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def embed_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        """Project raw PCM waveform ``(B, L)`` or ``(B, 1, L)`` to ``(B, num_frames, d_model)``."""
        if waveform.ndim == 3:
            waveform = waveform.squeeze(1)
        if waveform.ndim != 2:
            raise ValueError(f"expected 2D (B, L) or 3D (B, 1, L) waveform, got shape {tuple(waveform.shape)}")
        length = int(waveform.shape[-1])
        if length < self.frame_samples:
            waveform = F.pad(waveform, (0, self.frame_samples - length))
        else:
            rem = (length - self.frame_samples) % self.hop_samples
            if rem != 0:
                waveform = F.pad(waveform, (0, self.hop_samples - rem))
        frames = waveform.unfold(dimension=-1, size=self.frame_samples, step=self.hop_samples)
        return self.out_proj(self.frame_norm(self.frame_proj(frames.to(self.frame_proj.weight.dtype))))


class WorldStateFrameBridge(nn.Module):
    """Zero-shock explicit physical world-state frame bridge (StarLife-WSV -> Adhara-SRG).

    Projects compact per-tick explicit world-state summaries (e.g. active pose deltas,
    Horizon ``collapse_risk``, ``margin_mm``, discrete topology event flags, and abstention bits)
    into ``d_model`` via RMSNorm + SiLU + zero-initialized residual output projection,
    preserving exact 0.0 step-0 text logit drift when attached to any pretrained SRG checkpoint.
    """

    def __init__(self, d_model: int, state_dim: int, norm_eps: float = 1e-6) -> None:
        super().__init__()
        if state_dim < 1:
            raise ValueError("state_dim must be positive")
        self.d_model = int(d_model)
        self.state_dim = int(state_dim)
        self.state_norm = RMSNorm(self.state_dim, eps=norm_eps)
        self.in_proj = nn.Linear(self.state_dim, self.d_model, bias=False)
        nn.init.normal_(self.in_proj.weight, std=0.02)
        self.out_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def embed_state_frames(self, state_frames: torch.Tensor) -> torch.Tensor:
        """Project explicit world-state frames ``(B, T, state_dim)`` or ``(B, state_dim)`` to ``(B, T, d_model)``."""
        if state_frames.ndim == 2:
            state_frames = state_frames.unsqueeze(1)
        if state_frames.ndim != 3:
            raise ValueError(
                f"expected 2D (B, D) or 3D (B, T, D) world_state_frames, got shape {tuple(state_frames.shape)}"
            )
        if int(state_frames.shape[-1]) != self.state_dim:
            raise ValueError(f"expected state_dim={self.state_dim}, got {int(state_frames.shape[-1])}")
        h = F.silu(self.in_proj(self.state_norm(state_frames.to(self.in_proj.weight.dtype))))
        return self.out_proj(self.out_norm(h))


# ============================================================================
# 2. Low-Latency TTS Streaming Sink Interface
# ============================================================================


_SINK_ID_LOCK = threading.Lock()
_NEXT_SINK_ID = 1


def _alloc_sink_id() -> int:
    global _NEXT_SINK_ID
    with _SINK_ID_LOCK:
        sid = _NEXT_SINK_ID
        _NEXT_SINK_ID += 1
        return sid


@dataclass(frozen=True)
class VersionedTTSOutput:
    """Immutable software TTS delivery unit carrying all cancellation and ownership dimensions."""

    phrase: str
    safety_version: int
    session_id: int
    session_output_epoch: int
    item_id: int = 0
    safety_domain: int = 0
    sink_id: int = 0


class TTSStreamSink:
    """Base interface connecting text full-duplex output to any streaming TTS engine.

    Provides a lock-guarded cancelable software output queue and strict single-delivery
    in-flight state machine (``QUEUED -> IN_FLIGHT -> DELIVERING -> COMPLETED / CANCELLED``)
    across ``(safety_domain, bus_safety_version, session_id, session_output_epoch)``:
    - ``cancel_generation(min_valid_version, reason, *, safety_domain=0)`` advances the
      global (domain=0) or bus-scoped (domain>0) watermark and purges stale queued,
      buffered, in-flight, and delivering software outputs with zero slow audio IO under lock.
    - ``cancel_session_output(session_id, reason)`` advances only ``session_id``'s
      ``session_output_epoch`` and cancels queued/buffered/in-flight/delivering outputs for
      that session alone.
    - ``on_flush_output(item)`` preserves full ``VersionedTTSOutput`` metadata to the
      device handoff point so downstream software TTS adapters can verify
      ``is_output_valid(item)`` and cancel synthesis via ``on_cancel_in_flight(item, reason)``.
    - Contract boundary: guarantees software queue cancellation, single-delivery ownership,
      and in-flight cancel signaling; achieving hardware-only audio tail additionally requires
      the concrete audio adapter to bind final authorization to its irreversible driver write.
    """

    _software_queue_maxlen: int = 256
    _cancelled_ids_maxlen: int = 1024
    _completed_ids_maxlen: int = 1024

    def _get_sink_id(self) -> int:
        sid = getattr(self, "_sink_id", None)
        if sid is None:
            sid = _alloc_sink_id()
            self._sink_id = sid
        return int(sid)

    def _get_item_validators(self) -> dict[int, Callable[[], bool]]:
        vals = getattr(self, "_item_source_validators", None)
        if vals is None:
            vals = {}
            self._item_source_validators = vals
        return vals

    def _get_item_emit_guards(self) -> dict[int, Callable[..., bool]]:
        guards = getattr(self, "_item_emit_guards", None)
        if guards is None:
            guards = {}
            self._item_emit_guards = guards
        return guards

    @staticmethod
    def _combine_guards(
        g1: Callable[..., bool] | None,
        g2: Callable[..., bool] | None,
    ) -> Callable[..., bool] | None:
        if g1 is None:
            return g2
        if g2 is None or g2 is g1:
            return g1

        def _both(item: VersionedTTSOutput | None = None) -> bool:
            return TTSStreamSink._eval_valid_guard(g1, item) and TTSStreamSink._eval_valid_guard(g2, item)

        return _both

    @staticmethod
    def _eval_zero_arg_pred(pred: Callable[[], bool] | None) -> bool:
        if pred is None:
            return True
        try:
            return bool(pred())
        except Exception:
            return False

    def _get_sink_lock(self) -> threading.RLock:
        lock = getattr(self, "_sink_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._sink_lock = lock
        return lock

    def _get_software_queue(self) -> deque[VersionedTTSOutput]:
        q = getattr(self, "_software_queue", None)
        if q is None:
            q = deque()
            self._software_queue = q
        return q

    def _get_session_epochs(self) -> dict[int, int]:
        epochs = getattr(self, "_session_epochs", None)
        if epochs is None:
            epochs = {}
            self._session_epochs = epochs
        return epochs

    def _get_domain_min_versions(self) -> dict[int, int]:
        dom = getattr(self, "_min_valid_version_by_domain", None)
        if dom is None:
            dom = {}
            self._min_valid_version_by_domain = dom
        return dom

    def _get_in_flight(self) -> dict[int, VersionedTTSOutput]:
        inflight = getattr(self, "_in_flight_outputs", None)
        if inflight is None:
            inflight = {}
            self._in_flight_outputs = inflight
        return inflight

    def _get_delivering(self) -> dict[int, VersionedTTSOutput]:
        delivering = getattr(self, "_delivering_outputs", None)
        if delivering is None:
            delivering = {}
            self._delivering_outputs = delivering
        return delivering

    def _get_cancelled_ids(self) -> tuple[set[int], deque[int]]:
        cset = getattr(self, "_cancelled_item_ids", None)
        corder = getattr(self, "_cancelled_item_order", None)
        if cset is None or corder is None:
            cset = set()
            corder = deque()
            self._cancelled_item_ids = cset
            self._cancelled_item_order = corder
        return cset, corder

    def _get_completed_ids(self) -> tuple[set[int], deque[int]]:
        dset = getattr(self, "_completed_item_ids", None)
        dorder = getattr(self, "_completed_item_order", None)
        if dset is None or dorder is None:
            dset = set()
            dorder = deque()
            self._completed_item_ids = dset
            self._completed_item_order = dorder
        return dset, dorder

    def _record_cancelled_id_locked(self, item_id: int) -> None:
        if item_id <= 0:
            return
        self._get_item_validators().pop(item_id, None)
        self._get_item_emit_guards().pop(item_id, None)
        cset, corder = self._get_cancelled_ids()
        if item_id not in cset:
            cset.add(item_id)
            corder.append(item_id)
            cap = max(64, int(getattr(self, "_cancelled_ids_maxlen", 1024)))
            while len(corder) > cap:
                old = corder.popleft()
                cset.discard(old)

    def _record_completed_id_locked(self, item_id: int) -> None:
        if item_id <= 0:
            return
        self._get_item_validators().pop(item_id, None)
        self._get_item_emit_guards().pop(item_id, None)
        dset, dorder = self._get_completed_ids()
        if item_id not in dset:
            dset.add(item_id)
            dorder.append(item_id)
            cap = max(64, int(getattr(self, "_completed_ids_maxlen", 1024)))
            while len(dorder) > cap:
                old = dorder.popleft()
                dset.discard(old)

    def _next_output_item_id_locked(self) -> int:
        nxt = int(getattr(self, "_next_output_id", 1))
        self._next_output_id = nxt + 1
        return nxt

    def _bind_session(self, session_id: int) -> None:
        with self._get_sink_lock():
            bound = getattr(self, "_bound_session_ids", None)
            if bound is None:
                bound = set()
                self._bound_session_ids = bound
            bound.add(int(session_id))

    def _unbind_session(self, session_id: int) -> None:
        with self._get_sink_lock():
            bound = getattr(self, "_bound_session_ids", None)
            if bound is not None:
                bound.discard(int(session_id))

    def session_output_epoch(self, session_id: int) -> int:
        with self._get_sink_lock():
            return int(self._get_session_epochs().get(int(session_id), 0))

    def _effective_min_version_locked(self, safety_domain: int = 0) -> int:
        global_min = int(getattr(self, "_min_valid_version", 0))
        dom = int(safety_domain)
        if dom > 0:
            dom_min = int(self._get_domain_min_versions().get(dom, 0))
            return max(global_min, dom_min)
        return global_min

    def _is_output_valid_locked(self, item: VersionedTTSOutput) -> bool:
        """Pure internal state check under _sink_lock — NEVER invokes any external Callable (P1-R10-06)."""
        if item.sink_id > 0 and int(item.sink_id) != self._get_sink_id():
            return False
        min_v = self._effective_min_version_locked(item.safety_domain)
        if int(item.safety_version) < min_v:
            return False
        cur_ep = int(self._get_session_epochs().get(int(item.session_id), 0))
        if int(item.session_output_epoch) < cur_ep:
            return False
        cset, _ = self._get_cancelled_ids()
        if item.item_id > 0 and item.item_id in cset:
            return False
        dset, _ = self._get_completed_ids()
        if item.item_id > 0 and item.item_id in dset:
            return False
        return True

    def _eval_item_predicates_unlocked(
        self,
        item: VersionedTTSOutput,
        src_val: Callable[[], bool] | None,
        item_guard: Callable[..., bool] | None,
    ) -> bool:
        """Evaluate persisted source_validator & emit_guard strictly OUTSIDE _sink_lock (P0-R11-01B / P1-R10-06)."""
        if src_val is not None and not self._eval_zero_arg_pred(src_val):
            return False
        if item_guard is not None:
            try:
                if not self._eval_valid_guard(item_guard, item):
                    return False
            except Exception:
                return False
        return True

    def is_output_valid(self, item: VersionedTTSOutput) -> bool:
        """Thread-safe validity check: internal invariants under _sink_lock, callables strictly outside _sink_lock."""
        with self._get_sink_lock():
            if not self._is_output_valid_locked(item):
                return False
            src_val = self._get_item_validators().get(item.item_id)
            item_guard = self._get_item_emit_guards().get(item.item_id)
        return self._eval_item_predicates_unlocked(item, src_val, item_guard)

    def make_domain_cancel_hook(self, safety_domain: int) -> Callable[[int, str], None]:
        """Return a stable domain-scoped cancellation callback for one ``WorldStateBus``."""
        dom = int(safety_domain)
        hooks = getattr(self, "_domain_cancel_hooks", None)
        if hooks is None:
            hooks = {}
            self._domain_cancel_hooks = hooks
        cb = hooks.get(dom)
        if cb is None:
            def _cancel_for_domain(min_valid_version: int, reason: str = "horizon_safety_hold") -> None:
                self.cancel_generation(min_valid_version, reason, safety_domain=dom)
            _cancel_for_domain._cancel_target = self.cancel_generation  # type: ignore[attr-defined]
            cb = _cancel_for_domain
            hooks[dom] = cb
        return cb

    @staticmethod
    def _guard_accepts_item(is_valid: Callable[..., bool] | None) -> bool:
        if is_valid is None:
            return False
        try:
            sig = inspect.signature(is_valid)
            pos = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            return has_varargs or len(pos) >= 1
        except (TypeError, ValueError):
            return False

    @classmethod
    def _eval_valid_guard(cls, is_valid: Callable[..., bool] | None, item: VersionedTTSOutput | None = None) -> bool:
        if is_valid is None:
            return True
        if item is not None and cls._guard_accepts_item(is_valid):
            return bool(is_valid(item))
        return bool(is_valid())

    def on_cancel_in_flight(self, item: VersionedTTSOutput, reason: str) -> None:
        """Optional non-blocking hook invoked outside locks when an already-dequeued in-flight item is cancelled."""
        return

    def _notify_cancelled_in_flight(self, cancelled: list[VersionedTTSOutput], reason: str) -> None:
        for item in cancelled:
            try:
                self.on_cancel_in_flight(item, reason)
            except Exception:
                pass

    def cancel_generation(
        self, min_valid_version: int, reason: str = "horizon_safety_hold", *, safety_domain: int = 0
    ) -> None:
        cancelled_inflight: list[VersionedTTSOutput] = []
        dom = int(safety_domain)
        with self._get_sink_lock():
            if dom > 0:
                dom_map = self._get_domain_min_versions()
                dom_map[dom] = max(int(dom_map.get(dom, 0)), int(min_valid_version))
            else:
                cur = int(getattr(self, "_min_valid_version", 0))
                self._min_valid_version = max(cur, int(min_valid_version))
            q = self._get_software_queue()
            if q:
                kept: deque[VersionedTTSOutput] = deque()
                for item in q:
                    if self._is_output_valid_locked(item):
                        kept.append(item)
                    else:
                        self._record_cancelled_id_locked(item.item_id)
                self._software_queue = kept
            for active_map in (self._get_in_flight(), self._get_delivering()):
                for iid in list(active_map):
                    item = active_map[iid]
                    if not self._is_output_valid_locked(item):
                        cancelled_inflight.append(active_map.pop(iid))
                        self._record_cancelled_id_locked(item.item_id)
        if cancelled_inflight:
            self._notify_cancelled_in_flight(cancelled_inflight, reason)

    def cancel_session_output(self, session_id: int, reason: str = "user_barge_in") -> int:
        """Cancel queued, in-flight, and delivering outputs for ``session_id`` alone and advance its output epoch."""
        sid = int(session_id)
        cancelled_inflight: list[VersionedTTSOutput] = []
        with self._get_sink_lock():
            epochs = self._get_session_epochs()
            new_epoch = int(epochs.get(sid, 0)) + 1
            epochs[sid] = new_epoch
            q = self._get_software_queue()
            if q:
                kept: deque[VersionedTTSOutput] = deque()
                for item in q:
                    if item.session_id == sid:
                        self._record_cancelled_id_locked(item.item_id)
                    else:
                        kept.append(item)
                self._software_queue = kept
            for active_map in (self._get_in_flight(), self._get_delivering()):
                for iid in list(active_map):
                    item = active_map[iid]
                    if item.session_id == sid:
                        cancelled_inflight.append(active_map.pop(iid))
                        self._record_cancelled_id_locked(item.item_id)
        if cancelled_inflight:
            self._notify_cancelled_in_flight(cancelled_inflight, reason)
        return new_epoch

    def cancel_all_outputs(self, reason: str = "sink_reset") -> None:
        """Explicitly cancel every session's queued, in-flight, and delivering outputs."""
        cancelled_inflight: list[VersionedTTSOutput] = []
        with self._get_sink_lock():
            epochs = self._get_session_epochs()
            all_sids = set(epochs.keys()) | {0}
            bound = getattr(self, "_bound_session_ids", None)
            if bound:
                all_sids.update(bound)
            q = self._get_software_queue()
            for item in q:
                all_sids.add(item.session_id)
                self._record_cancelled_id_locked(item.item_id)
            q.clear()
            for active_map in (self._get_in_flight(), self._get_delivering()):
                for iid in list(active_map):
                    item = active_map.pop(iid)
                    all_sids.add(item.session_id)
                    self._record_cancelled_id_locked(item.item_id)
                    cancelled_inflight.append(item)
            for sid in all_sids:
                epochs[sid] = int(epochs.get(sid, 0)) + 1
            self._cancel_all_epoch = int(getattr(self, "_cancel_all_epoch", 0)) + 1
            self._get_item_validators().clear()
            self._get_item_emit_guards().clear()
        if cancelled_inflight:
            self._notify_cancelled_in_flight(cancelled_inflight, reason)

    def _enqueue_item(
        self,
        phrase: str,
        *,
        safety_version: int | None = None,
        session_id: int = 0,
        session_output_epoch: int | None = None,
        safety_domain: int = 0,
        is_valid: Callable[..., bool] | None = None,
        source_validator: Callable[[], bool] | None = None,
    ) -> VersionedTTSOutput | None:
        dom = int(safety_domain)
        # P0-R10-01: Never auto-upgrade a domain-scoped output with missing safety_version to current min_v!
        if dom > 0 and safety_version is None:
            return None
        eff_src_val = (
            source_validator
            if source_validator is not None
            else getattr(_SINK_EMIT_TLS, "source_validator", None)
        )
        # Phase 1 (short _sink_lock, ZERO callables invoked): validate internal invariants & mint item handle.
        with self._get_sink_lock():
            start_cancel_all_ep = int(getattr(self, "_cancel_all_epoch", 0))
            min_v = self._effective_min_version_locked(dom)
            ver = min_v if safety_version is None else int(safety_version)
            sid = int(session_id)
            cur_ep = int(self._get_session_epochs().get(sid, 0))
            ep = cur_ep if session_output_epoch is None else int(session_output_epoch)
            if safety_version is not None and ver < min_v:
                return None
            if ep < cur_ep:
                return None
            q = self._get_software_queue()
            cap = max(1, int(getattr(self, "_software_queue_maxlen", 256)))
            if len(q) >= cap:
                # Reject cleanly when queue is full rather than silently dropping the oldest live item.
                return None
            item = VersionedTTSOutput(
                phrase=str(phrase),
                safety_version=ver,
                session_id=sid,
                session_output_epoch=ep,
                item_id=self._next_output_item_id_locked(),
                safety_domain=dom,
                sink_id=self._get_sink_id(),
            )
        # Phase 2 (OUTSIDE _sink_lock; P1-R10-06): evaluate BOTH source_validator AND is_valid with zero lock-order inversion!
        if eff_src_val is not None and not self._eval_zero_arg_pred(eff_src_val):
            return None
        if is_valid is not None and not self._eval_valid_guard(is_valid, item):
            return None
        # Phase 3 (short _sink_lock, ZERO callables invoked): atomically re-verify internal invariants & enqueue.
        with self._get_sink_lock():
            if int(getattr(self, "_cancel_all_epoch", 0)) != start_cancel_all_ep:
                return None
            min_v2 = self._effective_min_version_locked(dom)
            if int(item.safety_version) < min_v2:
                return None
            cur_ep2 = int(self._get_session_epochs().get(int(item.session_id), 0))
            if int(item.session_output_epoch) < cur_ep2:
                return None
            q2 = self._get_software_queue()
            cap2 = max(1, int(getattr(self, "_software_queue_maxlen", 256)))
            if len(q2) >= cap2:
                return None
            if eff_src_val is not None:
                self._get_item_validators()[item.item_id] = eff_src_val
            if is_valid is not None:
                self._get_item_emit_guards()[item.item_id] = is_valid
            q2.append(item)
        # Phase 4 (OUTSIDE _sink_lock): post-enqueue predicate re-check so a non-listener predicate
        # flipping concurrently during Phase 3 immediately rolls back the queued item!
        if (eff_src_val is not None or is_valid is not None) and (
            not self._eval_item_predicates_unlocked(item, eff_src_val, is_valid)
        ):
            with self._get_sink_lock():
                q3 = self._get_software_queue()
                for idx, cand in enumerate(q3):
                    if cand is item:
                        del q3[idx]
                        break
                self._get_in_flight().pop(item.item_id, None)
                self._record_cancelled_id_locked(item.item_id)
            return None
        return item

    def enqueue_versioned_output(
        self,
        phrase: str,
        *,
        safety_version: int | None = None,
        session_id: int = 0,
        session_output_epoch: int | None = None,
        safety_domain: int = 0,
        is_valid: Callable[..., bool] | None = None,
        source_validator: Callable[[], bool] | None = None,
    ) -> bool:
        """Atomically authorize & enqueue ``phrase`` in the cancelable software playback queue."""
        return (
            self._enqueue_item(
                phrase,
                safety_version=safety_version,
                session_id=session_id,
                session_output_epoch=session_output_epoch,
                safety_domain=safety_domain,
                is_valid=is_valid,
                source_validator=source_validator,
            )
            is not None
        )

    def consume_versioned_output(
        self,
        *,
        is_valid: Callable[..., bool] | None = None,
        session_id: int | None = None,
    ) -> tuple[bool, VersionedTTSOutput | None]:
        """Atomically pop the next non-cancelled item into in-flight tracking with ZERO callables inside _sink_lock (P1-R10-06)."""
        target_sid = None if session_id is None else int(session_id)
        item_aware = self._guard_accepts_item(is_valid)
        while True:
            # Phase 1: purge internally-invalid head items and snapshot valid candidates + predicates under _sink_lock.
            with self._get_sink_lock():
                q = self._get_software_queue()
                while q and not self._is_output_valid_locked(q[0]):
                    stale = q.popleft()
                    self._record_cancelled_id_locked(stale.item_id)
                if not q:
                    return False, None
                validators = self._get_item_validators()
                emit_guards = self._get_item_emit_guards()
                cands: list[tuple[VersionedTTSOutput, Callable[[], bool] | None, Callable[..., bool] | None]] = []
                for cand in q:
                    if not self._is_output_valid_locked(cand):
                        continue
                    if target_sid is not None and cand.session_id != target_sid:
                        continue
                    cands.append((cand, validators.get(cand.item_id), emit_guards.get(cand.item_id)))
                if not cands:
                    return False, None
                # Fast path when no caller guard AND no persisted predicates exist on the chosen head item.
                if is_valid is None and cands[0][1] is None and cands[0][2] is None:
                    chosen_fast = cands[0][0]
                    for idx, cand in enumerate(q):
                        if cand is chosen_fast:
                            del q[idx]
                            self._get_in_flight()[chosen_fast.item_id] = chosen_fast
                            return True, chosen_fast
            # Phase 2 (OUTSIDE _sink_lock): evaluate persisted predicates AND caller is_valid cleanly.
            chosen: VersionedTTSOutput | None = None
            dead_items: list[VersionedTTSOutput] = []
            if is_valid is not None and not item_aware:
                if not self._eval_valid_guard(is_valid, cands[0][0]):
                    return False, None
            for cand, src_val, item_guard in cands:
                if not self._eval_item_predicates_unlocked(cand, src_val, item_guard):
                    dead_items.append(cand)
                    continue
                if is_valid is not None and item_aware and not self._eval_valid_guard(is_valid, cand):
                    continue
                chosen = cand
                break
            if dead_items:
                with self._get_sink_lock():
                    q = self._get_software_queue()
                    for dead in dead_items:
                        for idx, cand in enumerate(q):
                            if cand is dead:
                                del q[idx]
                                break
                        self._record_cancelled_id_locked(dead.item_id)
            if chosen is None:
                return False, None
            # Phase 3: re-acquire _sink_lock, verify chosen is still in queue & internally valid, move to in-flight.
            with self._get_sink_lock():
                q = self._get_software_queue()
                found_idx = -1
                for idx, cand in enumerate(q):
                    if cand is chosen:
                        found_idx = idx
                        break
                if found_idx < 0:
                    continue
                if not self._is_output_valid_locked(chosen):
                    del q[found_idx]
                    self._record_cancelled_id_locked(chosen.item_id)
                    continue
                del q[found_idx]
                self._get_in_flight()[chosen.item_id] = chosen
                return True, chosen

    def _consume_specific_item(
        self,
        item_id: int,
        *,
        is_valid: Callable[..., bool] | None = None,
    ) -> tuple[bool, VersionedTTSOutput | None]:
        with self._get_sink_lock():
            q = self._get_software_queue()
            cand_ref: VersionedTTSOutput | None = None
            src_val: Callable[[], bool] | None = None
            item_guard: Callable[..., bool] | None = None
            for idx, cand in enumerate(q):
                if cand.item_id != item_id:
                    continue
                if not self._is_output_valid_locked(cand):
                    del q[idx]
                    self._record_cancelled_id_locked(cand.item_id)
                    return False, None
                cand_ref = cand
                src_val = self._get_item_validators().get(cand.item_id)
                item_guard = self._get_item_emit_guards().get(cand.item_id)
                if is_valid is None and src_val is None and item_guard is None:
                    del q[idx]
                    self._get_in_flight()[cand.item_id] = cand
                    return True, cand
                break
        if cand_ref is None:
            return False, None
        # Evaluate persisted predicates and caller-provided guard strictly OUTSIDE _sink_lock (P1-R10-06).
        pred_ok = self._eval_item_predicates_unlocked(cand_ref, src_val, item_guard)
        guard_ok = pred_ok and (is_valid is None or self._eval_valid_guard(is_valid, cand_ref))
        with self._get_sink_lock():
            q = self._get_software_queue()
            for idx, cand in enumerate(q):
                if cand is not cand_ref:
                    continue
                if (not guard_ok) or (not self._is_output_valid_locked(cand)):
                    del q[idx]
                    self._record_cancelled_id_locked(cand.item_id)
                    return False, None
                del q[idx]
                self._get_in_flight()[cand.item_id] = cand
                return True, cand
            return False, None

    def complete_in_flight(self, item: VersionedTTSOutput) -> bool:
        """Complete an in-flight/delivering item; strictly requires THIS sink's exact VersionedTTSOutput handle (P1-R9-01 / P1-R10-01)."""
        if not isinstance(item, VersionedTTSOutput):
            return False
        with self._get_sink_lock():
            if item.sink_id > 0 and int(item.sink_id) != self._get_sink_id():
                return False
            iid = int(item.item_id)
            inflight = self._get_in_flight()
            delivering = self._get_delivering()
            matched = False
            if inflight.get(iid) is item:
                inflight.pop(iid, None)
                matched = True
            if delivering.get(iid) is item:
                delivering.pop(iid, None)
                matched = True
            if not matched:
                return False
            self._record_completed_id_locked(iid)
            return True

    def on_token(self, text_delta: str) -> list[str]:
        return []

    def on_flush(self, phrase: str) -> None:
        return

    def on_flush_output(self, item: VersionedTTSOutput) -> bool:
        """Device handoff receiving full ``VersionedTTSOutput`` metadata (re-verifies validity)."""
        if not self.is_output_valid(item):
            return False
        self.on_flush(item.phrase)
        return True

    def deliver_in_flight(
        self,
        item: VersionedTTSOutput,
        *,
        is_valid: Callable[..., bool] | None = None,
    ) -> bool:
        """Atomically claim exclusive single-delivery ownership of THIS sink's exact item object with ZERO callables under _sink_lock (P1-R8-03 / P1-R9-01 / P1-R10-06)."""
        if not isinstance(item, VersionedTTSOutput):
            return False
        # Phase 1 (short _sink_lock, ZERO callables): verify ownership & internal validity, read predicates.
        with self._get_sink_lock():
            if item.sink_id > 0 and int(item.sink_id) != self._get_sink_id():
                return False
            inflight = self._get_in_flight()
            owned = inflight.get(item.item_id)
            if owned is not item:
                return False
            if not self._is_output_valid_locked(owned):
                inflight.pop(owned.item_id, None)
                self._record_cancelled_id_locked(owned.item_id)
                return False
            src_val = self._get_item_validators().get(owned.item_id)
            item_guard = self._get_item_emit_guards().get(owned.item_id)
            need_unlocked = is_valid is not None or src_val is not None or item_guard is not None
            if not need_unlocked:
                inflight.pop(owned.item_id)
                self._get_delivering()[owned.item_id] = owned
        # Phase 2 (OUTSIDE _sink_lock): evaluate persisted predicates AND caller is_valid cleanly.
        if need_unlocked:
            pred_ok = self._eval_item_predicates_unlocked(owned, src_val, item_guard)
            guard_ok = pred_ok and (is_valid is None or self._eval_valid_guard(is_valid, owned))
            with self._get_sink_lock():
                inflight = self._get_in_flight()
                if inflight.get(owned.item_id) is not owned:
                    return False
                if (not guard_ok) or (not self._is_output_valid_locked(owned)):
                    inflight.pop(owned.item_id, None)
                    self._record_cancelled_id_locked(owned.item_id)
                    return False
                inflight.pop(owned.item_id)
                self._get_delivering()[owned.item_id] = owned
        try:
            return bool(self.on_flush_output(owned))
        finally:
            self.complete_in_flight(owned)

    def is_generation_active(self, safety_version: int | None, *, safety_domain: int = 0) -> bool:
        """Thread-safe check whether ``safety_version`` has not been superseded by ``cancel_generation``."""
        if safety_version is None:
            return True
        with self._get_sink_lock():
            return int(safety_version) >= self._effective_min_version_locked(safety_domain)

    def drain_to_device(
        self,
        *,
        is_valid: Callable[..., bool] | None = None,
        session_id: int | None = None,
    ) -> list[str]:
        """Consumer-side device handoff: pop non-cancelled items and deliver once via ``on_flush_output``."""
        delivered: list[str] = []
        while True:
            ok, item = self.consume_versioned_output(is_valid=is_valid, session_id=session_id)
            if not ok or item is None:
                break
            if self.deliver_in_flight(item, is_valid=is_valid):
                delivered.append(item.phrase)
        return delivered

    def on_flush_versioned(
        self,
        phrase: str,
        *,
        safety_version: int | None = None,
        session_id: int = 0,
        session_output_epoch: int | None = None,
        safety_domain: int = 0,
        is_valid: Callable[..., bool] | None = None,
        source_validator: Callable[[], bool] | None = None,
    ) -> bool:
        """Authorize & enqueue into the cancelable software queue; dispatch immediately unless ``deferred_dispatch=True``."""
        item = self._enqueue_item(
            phrase,
            safety_version=safety_version,
            session_id=session_id,
            session_output_epoch=session_output_epoch,
            safety_domain=safety_domain,
            is_valid=is_valid,
            source_validator=source_validator,
        )
        if item is None:
            return False
        if bool(getattr(self, "deferred_dispatch", False)):
            return True
        ok, popped = self._consume_specific_item(item.item_id, is_valid=is_valid)
        if not ok or popped is None:
            return False
        return self.deliver_in_flight(popped, is_valid=is_valid)

    def on_abort(self, reason: str = "user_barge_in", *, session_id: int | None = None) -> None:
        sid = int(session_id) if session_id is not None else getattr(_SINK_EMIT_TLS, "session_id", None)
        already = getattr(_SINK_EMIT_TLS, "already_cancelled_session", None)
        if sid is not None:
            if already != int(sid):
                self.cancel_session_output(int(sid), reason)
        else:
            bound = getattr(self, "_bound_session_ids", None)
            if bound and len(bound) == 1:
                only_sid = next(iter(bound))
                if already != only_sid:
                    self.cancel_session_output(only_sid, reason)
            else:
                self.cancel_all_outputs(reason)


_SINK_EMIT_TLS = threading.local()
_SESSION_ID_LOCK = threading.Lock()
_NEXT_SESSION_ID = 1


def _alloc_session_id() -> int:
    global _NEXT_SESSION_ID
    with _SESSION_ID_LOCK:
        sid = _NEXT_SESSION_ID
        _NEXT_SESSION_ID += 1
        return sid


class SentenceChunkedTextSink(TTSStreamSink):
    """Low-latency phrase buffer isolated per ``(session_id, safety_version)`` with atomic cancellation."""

    def __init__(
        self,
        *,
        min_flush_chars: int = 4,
        max_chunk_chars: int = 48,
        max_history: int = 1024,
        deferred_dispatch: bool = False,
    ) -> None:
        self.min_flush_chars = max(1, int(min_flush_chars))
        self.max_chunk_chars = max(self.min_flush_chars, int(max_chunk_chars))
        self.max_history = max(16, int(max_history))
        self.deferred_dispatch = bool(deferred_dispatch)
        self._sink_id: int = _alloc_sink_id()
        self._sink_lock = threading.RLock()
        self._software_queue: deque[VersionedTTSOutput] = deque()
        self._session_epochs: dict[int, int] = {}
        self._min_valid_version_by_domain: dict[int, int] = {}
        self._in_flight_outputs: dict[int, VersionedTTSOutput] = {}
        self._delivering_outputs: dict[int, VersionedTTSOutput] = {}
        self._item_source_validators: dict[int, Callable[[], bool]] = {}
        self._item_emit_guards: dict[int, Callable[..., bool]] = {}
        self._cancelled_item_ids: set[int] = set()
        self._cancelled_item_order: deque[int] = deque()
        self._completed_item_ids: set[int] = set()
        self._completed_item_order: deque[int] = deque()
        self._bound_session_ids: set[int] = set()
        self._next_output_id: int = 1
        # Session-isolated buffers keyed by session_id -> (safety_domain, frozen_safety_version, session_output_epoch, chunks),
        # persisting BOTH source_validator and safety_emit_guard across external flush_remaining() (P0-R11-01A/B).
        self._session_bufs: dict[int, tuple[int, int | None, int, list[str]]] = {}
        self._session_buf_validators: dict[int, Callable[[], bool] | None] = {}
        self._session_buf_guards: dict[int, Callable[..., bool] | None] = {}
        self._session_buf_explicit_ver: dict[int, bool] = {}
        self.flushed_phrases: list[str] = []
        self._phrase_entry_ids: list[int] = []
        self._evicted_phrase_ring: deque[tuple[int, str]] = deque(maxlen=64)
        self._revoked_hist_ids: set[int] = set()
        self._revoked_hist_order: deque[int] = deque()
        self._next_hist_id: int = 1
        self.abort_events: list[str] = []
        self._min_valid_version: int = 0

    def _active_session_id(self) -> int:
        sid = getattr(_SINK_EMIT_TLS, "session_id", None)
        if sid is not None:
            return int(sid)
        with self._get_sink_lock():
            if len(self._bound_session_ids) == 1:
                return next(iter(self._bound_session_ids))
        return 0

    @property
    def _buf(self) -> list[str]:
        """Compatibility accessor for the active session's phrase chunk list."""
        sid = self._active_session_id()
        with self._get_sink_lock():
            if sid in self._session_bufs:
                return self._session_bufs[sid][3]
            if len(self._session_bufs) == 1:
                return next(iter(self._session_bufs.values()))[3]
            buf: list[str] = []
            cur_ep = int(self._session_epochs.get(sid, 0))
            self._session_bufs[sid] = (0, None, cur_ep, buf)
            return buf

    def clear_session_buffer(self, session_id: int) -> None:
        with self._get_sink_lock():
            sid = int(session_id)
            self._session_bufs.pop(sid, None)
            self._session_buf_validators.pop(sid, None)
            self._session_buf_guards.pop(sid, None)
            self._session_buf_explicit_ver.pop(sid, None)

    def cancel_generation(
        self, min_valid_version: int, reason: str = "horizon_safety_hold", *, safety_domain: int = 0
    ) -> None:
        super().cancel_generation(min_valid_version, reason, safety_domain=safety_domain)
        dom = int(safety_domain)
        with self._get_sink_lock():
            for sid in list(self._session_bufs):
                buf_dom, buf_ver, _, _ = self._session_bufs[sid]
                if dom > 0 and buf_dom != dom and buf_dom != 0:
                    continue
                eff_min = self._effective_min_version_locked(buf_dom if buf_dom > 0 else dom)
                if buf_ver is None or int(buf_ver) < eff_min:
                    del self._session_bufs[sid]
                    self._session_buf_validators.pop(sid, None)
                    self._session_buf_guards.pop(sid, None)
                    self._session_buf_explicit_ver.pop(sid, None)

    def cancel_session_output(self, session_id: int, reason: str = "user_barge_in") -> int:
        sid = int(session_id)
        new_ep = super().cancel_session_output(sid, reason)
        with self._get_sink_lock():
            self._session_bufs.pop(sid, None)
            self._session_buf_validators.pop(sid, None)
            self._session_buf_guards.pop(sid, None)
            self._session_buf_explicit_ver.pop(sid, None)
        return new_ep

    def cancel_all_outputs(self, reason: str = "sink_reset") -> None:
        super().cancel_all_outputs(reason)
        with self._get_sink_lock():
            self._session_bufs.clear()
            self._session_buf_validators.clear()
            self._session_buf_guards.clear()
            self._session_buf_explicit_ver.clear()

    def _record_phrase(self, phrase: str) -> None:
        with self._get_sink_lock():
            rec_id = self._next_hist_id
            self._next_hist_id += 1
            did_evict = False
            self.flushed_phrases.append(phrase)
            self._phrase_entry_ids.append(rec_id)
            while len(self.flushed_phrases) > self.max_history:
                ev = (self._phrase_entry_ids.pop(0), self.flushed_phrases.pop(0))
                self._evicted_phrase_ring.append(ev)
                did_evict = True
            _SINK_EMIT_TLS.last_phrase_rec = (rec_id, did_evict)

    def _rollback_recorded_phrase(self, rec_token: tuple[int, bool] | None) -> None:
        if rec_token is None:
            return
        rec_id, did_evict = rec_token
        with self._get_sink_lock():
            # Mark rec_id permanently revoked and strip it from the evicted ring so a rolled-back
            # entry that was already pushed out of active history can never resurrect (P2-R9-01).
            if rec_id not in self._revoked_hist_ids:
                self._revoked_hist_ids.add(rec_id)
                self._revoked_hist_order.append(rec_id)
                cap_rev = max(256, self.max_history * 2)
                while len(self._revoked_hist_order) > cap_rev:
                    self._revoked_hist_ids.discard(self._revoked_hist_order.popleft())
            if self._evicted_phrase_ring:
                self._evicted_phrase_ring = deque(
                    (ev for ev in self._evicted_phrase_ring if ev[0] != rec_id),
                    maxlen=self._evicted_phrase_ring.maxlen,
                )
            if len(self._phrase_entry_ids) != len(self.flushed_phrases):
                return
            for idx in range(len(self._phrase_entry_ids) - 1, -1, -1):
                if self._phrase_entry_ids[idx] == rec_id:
                    self._phrase_entry_ids.pop(idx)
                    self.flushed_phrases.pop(idx)
                    # Restore newest non-revoked evicted entry whenever active history now has space
                    # (handles both already-full and non-full -> full transitions cleanly; P2-R9-01).
                    if len(self.flushed_phrases) < self.max_history:
                        while self._evicted_phrase_ring:
                            restored_id, restored_phrase = self._evicted_phrase_ring.pop()
                            if restored_id in self._revoked_hist_ids:
                                continue
                            self._phrase_entry_ids.insert(0, restored_id)
                            self.flushed_phrases.insert(0, restored_phrase)
                            break
                    break

    def _record_abort(self, reason: str) -> None:
        with self._get_sink_lock():
            self.abort_events.append(reason)
            if len(self.abort_events) > self.max_history:
                del self.abort_events[: -self.max_history]

    def pending_text(self, *, session_id: int | None = None) -> str:
        tls_sid = getattr(_SINK_EMIT_TLS, "session_id", None)
        tls_dom_raw = getattr(_SINK_EMIT_TLS, "safety_domain", None)
        sid = int(session_id) if session_id is not None else (int(tls_sid) if tls_sid is not None else None)
        with self._get_sink_lock():
            if sid is None:
                if len(self._bound_session_ids) == 1:
                    sid = next(iter(self._bound_session_ids))
                elif len(self._session_bufs) == 1:
                    sid = next(iter(self._session_bufs))
                else:
                    sid = 0
            entry = self._session_bufs.get(sid)
            if entry is None:
                return ""
            buf_dom, buf_ver, buf_ep, chunks = entry
            cur_ep = int(self._session_epochs.get(sid, 0))
            eff_min = self._effective_min_version_locked(buf_dom)
            if (buf_ver is not None and int(buf_ver) < eff_min) or buf_ep < cur_ep:
                del self._session_bufs[sid]
                self._session_buf_validators.pop(sid, None)
                self._session_buf_guards.pop(sid, None)
                self._session_buf_explicit_ver.pop(sid, None)
                return ""
            if tls_dom_raw is not None and buf_dom != int(tls_dom_raw):
                return ""
            buf_src_val = self._session_buf_validators.get(sid)
            buf_guard = self._session_buf_guards.get(sid)
            text_snap = "".join(chunks)
        # Evaluate persisted predicates strictly OUTSIDE _sink_lock (P1-R10-06).
        pred_bad = (buf_src_val is not None and not self._eval_zero_arg_pred(buf_src_val)) or (
            buf_guard is not None and not self._eval_valid_guard(buf_guard, None)
        )
        if pred_bad:
            with self._get_sink_lock():
                cur_entry = self._session_bufs.get(sid)
                if cur_entry is not None and cur_entry[:3] == (buf_dom, buf_ver, buf_ep):
                    del self._session_bufs[sid]
                    self._session_buf_validators.pop(sid, None)
                    self._session_buf_guards.pop(sid, None)
                    self._session_buf_explicit_ver.pop(sid, None)
            return ""
        return text_snap

    def _current_emit_ctx(self) -> tuple[Callable[..., bool] | None, int | None, int, int | None, int]:
        guard = getattr(_SINK_EMIT_TLS, "guard", None)
        ver = getattr(_SINK_EMIT_TLS, "safety_version", None)
        sid = self._active_session_id()
        tls_ep = getattr(_SINK_EMIT_TLS, "session_output_epoch", None)
        dom = int(getattr(_SINK_EMIT_TLS, "safety_domain", 0) or 0)
        return guard, ver, sid, (None if tls_ep is None else int(tls_ep)), dom

    def _can_emit(
        self,
        *,
        expected_epoch: int | None = None,
        session_id: int | None = None,
        safety_domain: int | None = None,
        safety_version: int | None = None,
        source_validator: Callable[[], bool] | None = None,
        emit_guard: Callable[..., bool] | None = None,
        use_tls_version: bool = True,
    ) -> bool:
        tls_guard, tls_ver, active_sid, tls_ep, tls_dom = self._current_emit_ctx()
        sid = active_sid if session_id is None else int(session_id)
        dom = tls_dom if safety_domain is None else int(safety_domain)
        ep_chk = tls_ep if expected_epoch is None else int(expected_epoch)
        ver = safety_version if (safety_version is not None or not use_tls_version) else tls_ver
        eff_guard = emit_guard if emit_guard is not None else tls_guard
        eff_src_val = (
            source_validator
            if source_validator is not None
            else (getattr(_SINK_EMIT_TLS, "source_validator", None) if use_tls_version else None)
        )
        # P0-R10-01: Domain-scoped emissions MUST carry an explicit safety_version; never upgrade None!
        if dom > 0 and ver is None:
            return False
        with self._get_sink_lock():
            if ver is not None and int(ver) < self._effective_min_version_locked(dom):
                return False
            if ep_chk is not None and int(ep_chk) < int(self._session_epochs.get(sid, 0)):
                return False
        if eff_src_val is not None:
            try:
                if not bool(eff_src_val()):
                    return False
            except Exception:
                return False
        if eff_guard is not None and not bool(eff_guard()):
            return False
        return True

    def _deliver_phrase(
        self,
        phrase: str,
        *,
        epoch: int | None = None,
        session_id: int | None = None,
        safety_domain: int | None = None,
        safety_version: int | None = None,
        source_validator: Callable[[], bool] | None = None,
        emit_guard: Callable[..., bool] | None = None,
        explicit_ctx: bool = False,
    ) -> bool:
        tls_guard, tls_ver, active_sid, tls_ep, tls_dom = self._current_emit_ctx()
        sid = active_sid if session_id is None else int(session_id)
        dom = tls_dom if safety_domain is None else int(safety_domain)
        ver = safety_version if (explicit_ctx or safety_version is not None) else tls_ver
        eff_ep = (tls_ep if tls_ep is not None else self.session_output_epoch(sid)) if epoch is None else int(epoch)
        eff_src_val = (
            source_validator
            if (explicit_ctx or source_validator is not None)
            else getattr(_SINK_EMIT_TLS, "source_validator", None)
        )
        eff_guard = emit_guard if (explicit_ctx or emit_guard is not None) else tls_guard
        if not self._can_emit(
            expected_epoch=eff_ep,
            session_id=sid,
            safety_domain=dom,
            safety_version=ver,
            source_validator=eff_src_val,
            emit_guard=eff_guard,
            use_tls_version=not explicit_ctx,
        ):
            return False
        prev_rec = getattr(_SINK_EMIT_TLS, "last_phrase_rec", None)
        _SINK_EMIT_TLS.last_phrase_rec = None
        try:
            self._record_phrase(phrase)
            rec_token = getattr(_SINK_EMIT_TLS, "last_phrase_rec", None)
        finally:
            _SINK_EMIT_TLS.last_phrase_rec = prev_rec

        if not self._can_emit(
            expected_epoch=eff_ep,
            session_id=sid,
            safety_domain=dom,
            safety_version=ver,
            source_validator=eff_src_val,
            emit_guard=eff_guard,
            use_tls_version=not explicit_ctx,
        ):
            self._rollback_recorded_phrase(rec_token)
            return False
        ok = self.on_flush_versioned(
            phrase,
            safety_version=ver,
            session_id=sid,
            session_output_epoch=eff_ep,
            safety_domain=dom,
            is_valid=eff_guard,
            source_validator=eff_src_val,
        )
        if not ok:
            self._rollback_recorded_phrase(rec_token)
        return ok

    def on_token(self, text_delta: str) -> list[str]:
        if not text_delta:
            return []
        guard, ver, sid, tls_ep, dom = self._current_emit_ctx()
        src_val = getattr(_SINK_EMIT_TLS, "source_validator", None)
        if not self._can_emit(
            expected_epoch=tls_ep,
            session_id=sid,
            safety_domain=dom,
            safety_version=ver,
            source_validator=src_val,
            emit_guard=guard,
        ):
            if tls_ep is None or tls_ep >= self.session_output_epoch(sid):
                self.clear_session_buffer(sid)
            return []
        phrase_to_emit: str | None = None
        emit_epoch: int = 0
        frozen_ver: int = 0
        with self._get_sink_lock():
            if dom > 0 and ver is None:
                return []
            eff_min = self._effective_min_version_locked(dom)
            if ver is not None and int(ver) < eff_min:
                self._session_bufs.pop(sid, None)
                self._session_buf_validators.pop(sid, None)
                self._session_buf_guards.pop(sid, None)
                self._session_buf_explicit_ver.pop(sid, None)
                return []
            cur_ep = int(self._session_epochs.get(sid, 0))
            if tls_ep is not None and tls_ep < cur_ep:
                # Stale producer from pre-YIELD epoch: reject without touching newer epoch buffers (P0-R8-01A)!
                return []
            eff_ep = cur_ep if tls_ep is None else tls_ep
            # P0-R11-01A: Freeze concrete safety watermark AT BUFFER ENTRY even for global unversioned
            # tokens (dom=0, ver=None) so cancel_generation() during flush_remaining() can NEVER re-tag
            # pre-danger buffered text with a post-danger watermark!
            frozen_ver = int(ver) if ver is not None else int(eff_min)
            is_explicit_ver = ver is not None
            eff_src = src_val
            eff_guard = guard
            entry = self._session_bufs.get(sid)
            if entry is not None:
                e_dom, e_ver, e_ep, _ = entry
                e_src = self._session_buf_validators.get(sid)
                e_guard = self._session_buf_guards.get(sid)
                e_exp = bool(self._session_buf_explicit_ver.get(sid, False))
                if (
                    e_ep != eff_ep
                    or e_dom != dom
                    or e_ver != frozen_ver
                    or (e_exp and not is_explicit_ver)
                    or (e_src is not None and src_val is None)
                    or (e_guard is not None and guard is None)
                ):
                    entry = None
                else:
                    # Preserve ALL predicates across merged tokens in the same buffered phrase!
                    if e_src is not None and src_val is not None and e_src is not src_val:
                        _s1, _s2 = e_src, src_val
                        eff_src = lambda _a=_s1, _b=_s2: bool(_a()) and bool(_b())
                    elif e_src is not None:
                        eff_src = e_src
                    eff_guard = self._combine_guards(e_guard, guard)
            chunks = entry[3] if entry is not None else []
            chunks.append(text_delta)
            self._session_bufs[sid] = (dom, frozen_ver, eff_ep, chunks)
            self._session_buf_validators[sid] = eff_src
            self._session_buf_guards[sid] = eff_guard
            self._session_buf_explicit_ver[sid] = is_explicit_ver
            cur = "".join(chunks)
            should_flush = (
                len(cur) >= self.max_chunk_chars
                or (len(cur) >= self.min_flush_chars and cur[-1] in _TTS_BREAK_CHARS)
            )
            if should_flush:
                phrase_to_emit = cur.strip()
                emit_epoch = eff_ep
                self._session_bufs.pop(sid, None)
                self._session_buf_validators.pop(sid, None)
                self._session_buf_guards.pop(sid, None)
                self._session_buf_explicit_ver.pop(sid, None)
        if phrase_to_emit and self._deliver_phrase(
            phrase_to_emit,
            epoch=emit_epoch,
            session_id=sid,
            safety_domain=dom,
            safety_version=frozen_ver,
            source_validator=eff_src,
            emit_guard=eff_guard,
            explicit_ctx=True,
        ):
            return [phrase_to_emit]
        return []

    def flush_remaining(self, *, session_id: int | None = None) -> list[str]:
        tls_guard, ver, active_sid, tls_ep, dom = self._current_emit_ctx()
        tls_dom_raw = getattr(_SINK_EMIT_TLS, "safety_domain", None)
        with self._get_sink_lock():
            if session_id is not None:
                sid = int(session_id)
            elif getattr(_SINK_EMIT_TLS, "session_id", None) is not None:
                sid = active_sid
            elif len(self._bound_session_ids) == 1:
                sid = next(iter(self._bound_session_ids))
            elif len(self._session_bufs) == 1:
                sid = next(iter(self._session_bufs))
            else:
                sid = active_sid
            cur_ep = int(self._session_epochs.get(sid, 0))
            if tls_ep is not None and tls_ep < cur_ep:
                return []
            entry = self._session_bufs.get(sid)
            if entry is None:
                return []
            buf_dom, buf_ver, buf_ep, chunks = entry
            buf_src_val = self._session_buf_validators.get(sid)
            buf_guard = self._session_buf_guards.get(sid)
            if tls_ep is not None and buf_ep != tls_ep:
                return []
            # P0-R9-01A: Explicitly reject cross-domain buffered text (e.g., X/v0 buffered -> Y/v0 LISTEN)!
            if tls_dom_raw is not None and buf_dom != int(tls_dom_raw):
                del self._session_bufs[sid]
                self._session_buf_validators.pop(sid, None)
                self._session_buf_guards.pop(sid, None)
                self._session_buf_explicit_ver.pop(sid, None)
                return []
            del self._session_bufs[sid]
            self._session_buf_validators.pop(sid, None)
            self._session_buf_guards.pop(sid, None)
            self._session_buf_explicit_ver.pop(sid, None)
            eff_dom = buf_dom if buf_dom > 0 else dom
            # P0-R10-01 / P0-R11-01A: Concrete frozen safety_version is REQUIRED; never upgrade None!
            if buf_ver is None:
                return []
            eff_min = self._effective_min_version_locked(eff_dom)
            if buf_ep < cur_ep:
                return []
            if int(buf_ver) < eff_min:
                return []
            if ver is not None and int(buf_ver) != int(ver):
                return []
            phrase = "".join(chunks).strip()
        if not phrase:
            return []
        # P0-R11-01B / P1-R10-06: Evaluate BOTH persisted source_validator AND persisted buf_guard
        # combined with current tls_guard strictly OUTSIDE _sink_lock, and persist them onto the item!
        combined_guard = self._combine_guards(buf_guard, tls_guard)
        if buf_src_val is not None and not self._eval_zero_arg_pred(buf_src_val):
            return []
        if combined_guard is not None and not self._eval_valid_guard(combined_guard, None):
            return []
        if not self._deliver_phrase(
            phrase,
            epoch=buf_ep,
            session_id=sid,
            safety_domain=eff_dom,
            safety_version=buf_ver,
            source_validator=buf_src_val,
            emit_guard=combined_guard,
            explicit_ctx=True,
        ):
            return []
        return [phrase]

    def on_abort(self, reason: str = "user_barge_in", *, session_id: int | None = None) -> None:
        explicit_sid = int(session_id) if session_id is not None else getattr(_SINK_EMIT_TLS, "session_id", None)
        already = getattr(_SINK_EMIT_TLS, "already_cancelled_session", None)
        if explicit_sid is not None:
            if already != int(explicit_sid):
                self.cancel_session_output(int(explicit_sid), reason)
        else:
            with self._get_sink_lock():
                single_sid = next(iter(self._bound_session_ids)) if len(self._bound_session_ids) == 1 else None
            if single_sid is not None:
                if already != single_sid:
                    self.cancel_session_output(single_sid, reason)
            else:
                self.cancel_all_outputs(reason)
        self._record_abort(reason)


# ============================================================================
# 3. Neural Dual-Stream Fusion & Floor-Control Head (DuplexBridge)
# ============================================================================


class DuplexBridge(nn.Module):
    """Zero-shock dual-stream fusion + 4-way floor-control head attached to AdharaSRG."""

    def __init__(self, config: SRGConfig) -> None:
        super().__init__()
        self.d_model = int(config.d_model)
        self.tick_ms = int(config.duplex_tick_ms)

        self.user_silence_emb = nn.Parameter(torch.zeros(self.d_model))
        self.assistant_silence_emb = nn.Parameter(torch.zeros(self.d_model))
        # 4 activity states: 0=both_silent, 1=user_only, 2=assistant_only, 3=overlap_barge_in
        self.activity_emb = nn.Embedding(4, self.d_model)
        nn.init.zeros_(self.activity_emb.weight)

        self.in_norm = RMSNorm(self.d_model * 2, eps=config.norm_eps)
        self.stream_mix = nn.Linear(self.d_model * 2, self.d_model, bias=False)
        nn.init.zeros_(self.stream_mix.weight)

        self.control_head = nn.Linear(self.d_model, NUM_DUPLEX_ACTIONS, bias=True)
        nn.init.normal_(self.control_head.weight, std=0.01)
        nn.init.zeros_(self.control_head.bias)

        self.audio_bridge: AudioCodebookBridge | None = None
        if config.duplex_audio_codebooks > 0 and config.duplex_audio_vocab_size > 0:
            self.audio_bridge = AudioCodebookBridge(
                self.d_model,
                config.duplex_audio_codebooks,
                config.duplex_audio_vocab_size,
                norm_eps=config.norm_eps,
            )
        self.raw_audio_bridge: RawAudioFrameBridge | None = None
        if config.duplex_raw_audio_frame_samples > 0:
            self.raw_audio_bridge = RawAudioFrameBridge(
                self.d_model,
                config.duplex_raw_audio_frame_samples,
                hop_samples=config.duplex_raw_audio_hop_samples or None,
                norm_eps=config.norm_eps,
            )
        self.world_state_bridge: WorldStateFrameBridge | None = None
        if config.duplex_world_state_dim > 0:
            self.world_state_bridge = WorldStateFrameBridge(
                self.d_model,
                config.duplex_world_state_dim,
                norm_eps=config.norm_eps,
            )

    def fuse_inputs(
        self,
        tok_emb: nn.Embedding,
        user_ids: torch.Tensor,
        assistant_prev_ids: torch.Tensor,
        *,
        user_audio_codes: torch.Tensor | None = None,
        assistant_prev_audio_codes: torch.Tensor | None = None,
        user_audio_waveform: torch.Tensor | None = None,
        world_state_frames: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse simultaneous user & assistant streams into one (B, T, d_model) SRG input tensor.

        At step 0 (zero-init residual stream_mix & activity_emb):
        - user-only ticks equal tok_emb(user_ids) exactly;
        - assistant-only ticks equal tok_emb(assistant_prev_ids) exactly;
        - simultaneous overlap ticks average both streams and trigger activity=3 (barge-in).
        """
        u_active = user_ids != DUPLEX_SILENCE_ID
        a_active = assistant_prev_ids != DUPLEX_SILENCE_ID
        activity = u_active.long() + 2 * a_active.long()

        u_raw = tok_emb(user_ids)
        a_raw = tok_emb(assistant_prev_ids)
        u_sil = self.user_silence_emb.to(dtype=u_raw.dtype).view(1, 1, -1)
        a_sil = self.assistant_silence_emb.to(dtype=a_raw.dtype).view(1, 1, -1)
        u_vec = torch.where(u_active.unsqueeze(-1), u_raw, u_sil)
        a_vec = torch.where(a_active.unsqueeze(-1), a_raw, a_sil)

        only_u = u_active & (~a_active)
        only_a = a_active & (~u_active)
        base_mix = torch.where(
            only_u.unsqueeze(-1),
            u_vec,
            torch.where(only_a.unsqueeze(-1), a_vec, 0.5 * (u_vec + a_vec)),
        )
        cat = torch.cat([u_vec, a_vec], dim=-1)
        fused = base_mix + self.stream_mix(self.in_norm(cat)) + self.activity_emb(activity).to(dtype=base_mix.dtype)

        if self.audio_bridge is not None and (user_audio_codes is not None or assistant_prev_audio_codes is not None):
            audio_delta = self.audio_bridge.embed(user_audio_codes, assistant_prev_audio_codes)
            if audio_delta is not None:
                fused = fused + audio_delta.to(dtype=fused.dtype)
        if self.raw_audio_bridge is not None and user_audio_waveform is not None:
            raw_delta = self.raw_audio_bridge.embed_waveform(user_audio_waveform)
            t_fused = fused.shape[1]
            if raw_delta.shape[1] < t_fused:
                raw_delta = F.pad(raw_delta, (0, 0, 0, t_fused - raw_delta.shape[1]))
            elif raw_delta.shape[1] > t_fused:
                raw_delta = raw_delta[:, :t_fused, :]
            fused = fused + raw_delta.to(dtype=fused.dtype)
        if self.world_state_bridge is not None and world_state_frames is not None:
            wsv_delta = self.world_state_bridge.embed_state_frames(world_state_frames)
            t_fused = fused.shape[1]
            if wsv_delta.shape[1] < t_fused:
                wsv_delta = F.pad(wsv_delta, (0, 0, 0, t_fused - wsv_delta.shape[1]))
            elif wsv_delta.shape[1] > t_fused:
                wsv_delta = wsv_delta[:, :t_fused, :]
            fused = fused + wsv_delta.to(dtype=fused.dtype)
        return fused, activity

    def predict_outputs(self, norm_hidden: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        """Predict 4-way floor-control logits and optional parallel audio codebook logits."""
        control_logits = self.control_head(norm_hidden)
        audio_logits = self.audio_bridge.project(norm_hidden) if self.audio_bridge is not None else None
        return control_logits, audio_logits


# ============================================================================
# 4. Live O(1) Streaming Full-Duplex Runtime Session
# ============================================================================


@dataclass
class DuplexTickResult:
    """Output emitted by one full-duplex tick."""

    tick_index: int
    action: DuplexAction
    action_name: str
    action_probs: dict[str, float]
    emitted_token_id: int
    emitted_text: str
    tts_flushed: list[str]
    abort_tts: bool
    steps_executed: int
    tick_ms: float
    wrote_slots: int = 0
    max_beta: float = 0.0
    emitted_audio_codes: list[int] | None = None
    safety_version: int | None = None
    session_output_epoch: int | None = None
    safety_domain: int = 0
    entry_rejected_reason: str | None = None


class DuplexSession:
    """Stateful O(1) incremental full-duplex session over Adhara-SRG + optional TTS sink / audio codec."""

    def __init__(
        self,
        model: AdharaSRG,
        tokenizer: ByteBPETokenizer,
        *,
        tts_sink: TTSStreamSink | None = None,
        audio_codec: DuplexModalityCodec | None = None,
        silence_write_patience: int = 2,
        max_user_turn_tokens: int = 512,
        max_cache_tokens: int = 2048,
    ) -> None:
        if model.duplex is None:
            raise ValueError("AdharaSRG must have duplex enabled (call model.enable_duplex() or set duplex_enabled=True)")
        self.session_id: int = _alloc_session_id()
        self._state_lock = threading.RLock()
        self.model = model
        self.tokenizer = tokenizer
        self._tts_sink: TTSStreamSink | None = None
        self.tts_sink = tts_sink if tts_sink is not None else SentenceChunkedTextSink()
        self.audio_codec = audio_codec
        self.silence_write_patience = max(1, int(silence_write_patience))
        self.max_user_turn_tokens = max(16, int(max_user_turn_tokens))
        self.max_cache_tokens = max(0, int(max_cache_tokens))
        self._memory_commit_lock = threading.RLock()
        self._sink_binding_epoch: int = 0
        self._bus_bind_epoch: int = 0
        self._lifecycle_epoch: int = 0
        self._memory_lifecycle_epoch: int = 0
        self.reset()

    def snapshot_sink_binding(self) -> tuple[TTSStreamSink, int]:
        """Atomically read current sink identity and binding epoch under ``_state_lock`` (P0-R9-01B)."""
        with self._state_lock:
            return self.tts_sink, int(self._sink_binding_epoch)

    def lifecycle_epoch(self) -> int:
        """Atomically read current session lifecycle generation (incremented only on reset(); P1-R10-02)."""
        with self._state_lock:
            return int(getattr(self, "_lifecycle_epoch", 0))

    def snapshot_session_binding(self) -> tuple[TTSStreamSink, int, int]:
        """Atomically read ``(tts_sink, binding_epoch, lifecycle_epoch)`` under ``_state_lock``."""
        with self._state_lock:
            return self.tts_sink, int(self._sink_binding_epoch), int(getattr(self, "_lifecycle_epoch", 0))

    def snapshot_full_binding(self) -> tuple[TTSStreamSink, int, int, int]:
        """Atomically read ``(tts_sink, sink_binding_epoch, lifecycle_epoch, bus_bind_epoch)`` under ``_state_lock``."""
        with self._state_lock:
            return (
                self.tts_sink,
                int(self._sink_binding_epoch),
                int(getattr(self, "_lifecycle_epoch", 0)),
                int(getattr(self, "_bus_bind_epoch", 0)),
            )

    @property
    def tts_sink(self) -> TTSStreamSink:
        assert self._tts_sink is not None
        return self._tts_sink

    @tts_sink.setter
    def tts_sink(self, sink: TTSStreamSink) -> None:
        with self._state_lock:
            old = getattr(self, "_tts_sink", None)
            if old is not None and old is not sink:
                # P0-R8-01B / P0-R9-01B: Cancel orphaned queued/in-flight/buffered outputs on old sink
                # and advance _sink_binding_epoch BEFORE unbinding!
                cancel_old = getattr(old, "cancel_session_output", None)
                if callable(cancel_old):
                    cancel_old(self.session_id, "sink_rebound")
                elif isinstance(old, SentenceChunkedTextSink):
                    old.clear_session_buffer(self.session_id)
                unbind = getattr(old, "_unbind_session", None)
                if callable(unbind):
                    unbind(self.session_id)
                self._sink_binding_epoch = int(getattr(self, "_sink_binding_epoch", 0)) + 1
            self._tts_sink = sink
            bind = getattr(sink, "_bind_session", None)
            if callable(bind):
                bind(self.session_id)

    def _abort_sink_session(self, reason: str, *, record_abort: bool = True) -> None:
        """Cancel ONLY this session's buffers/queue/in-flight outputs FIRST, even if custom on_abort() raises (P1-R8-04)."""
        sink = self.tts_sink
        cancel_sess = getattr(sink, "cancel_session_output", None)
        if callable(cancel_sess):
            cancel_sess(self.session_id, reason)
        elif isinstance(sink, SentenceChunkedTextSink):
            sink.clear_session_buffer(self.session_id)
        if record_abort:
            prev_sid = getattr(_SINK_EMIT_TLS, "session_id", None)
            prev_already = getattr(_SINK_EMIT_TLS, "already_cancelled_session", None)
            _SINK_EMIT_TLS.session_id = self.session_id
            _SINK_EMIT_TLS.already_cancelled_session = self.session_id
            try:
                sink.on_abort(reason)
            finally:
                _SINK_EMIT_TLS.session_id = prev_sid
                _SINK_EMIT_TLS.already_cancelled_session = prev_already

    def reset(self) -> None:
        with self._state_lock:
            new_life = int(getattr(self, "_lifecycle_epoch", 0)) + 1
            self._lifecycle_epoch = new_life
            self._bus_bind_epoch = int(getattr(self, "_bus_bind_epoch", 0)) + 1
            self.kv_cache: dict[str, Any] | None = None
            self.assistant_prev_id: int = DUPLEX_SILENCE_ID
            self.assistant_prev_audio: list[int] | None = None
            self.tick_index: int = 0
            self.speaking: bool = False
            self._user_turn_ids: list[int] = []
            self._consec_user_silence: int = 0
            self._pending_out_tokens: list[int] = []
            self._decoded_prefix: str = ""
            self._utf8_decoder = codecs.getincrementaldecoder("utf-8")("replace")
            self._last_bus_safety_version: int | None = None
            self._last_bus_key: tuple[int, int] | None = None
            self._abort_sink_session("session_reset", record_abort=False)
        # Synchronize memory commit epoch OUTSIDE _state_lock using dedicated _memory_commit_lock so
        # force_safety_yield() NEVER blocks on _mem_lock (P1-R10-03 + P1-R11-01)!
        mem_lock = getattr(self, "_memory_commit_lock", None)
        if mem_lock is not None:
            with mem_lock:
                if int(getattr(self, "_memory_lifecycle_epoch", 0)) < new_life:
                    self._memory_lifecycle_epoch = new_life

    def abort_stale_buffers(self, *, reason: str = "inter_tick_safety_version_change") -> None:
        """Purge any pre-danger buffered/queued/in-flight TTS/UTF-8/audio state for THIS session."""
        with self._state_lock:
            self.speaking = False
            self.assistant_prev_id = DUPLEX_SILENCE_ID
            self.assistant_prev_audio = None
            self._reset_decoder_buffer()
            self._abort_sink_session(reason, record_abort=True)

    def _flush_utf8_final(self) -> str:
        """Finalize any trailing incomplete UTF-8 bytes cleanly on natural LISTEN/EOS end-of-turn."""
        tail = self._utf8_decoder.decode(b"", final=True)
        self._utf8_decoder.reset()
        self._pending_out_tokens.clear()
        self._decoded_prefix = ""
        return tail

    def _decode_incremental_delta(self, tok_id: int) -> str:
        """Decode UTF-8 multi-byte token streams in O(1) memory using an incremental UTF-8 decoder."""
        id_map = getattr(self.tokenizer, "_id_to_bytes", None)
        if isinstance(id_map, dict):
            raw = id_map.get(int(tok_id))
            if raw is None:
                return ""
            return self._utf8_decoder.decode(raw, final=False)
        return self.tokenizer.decode([int(tok_id)], skip_special=True)

    @staticmethod
    def _trim_cache_entry(entry: dict[str, Any] | None, max_len: int) -> None:
        if not entry or max_len <= 0:
            return
        for k in ("shared_latent_kv", "pos_coords", "doc_ids"):
            t = entry.get(k)
            if isinstance(t, torch.Tensor) and t.ndim >= 2 and t.shape[1] > max_len:
                entry[k] = t[:, -max_len:].contiguous()

    def _bound_kv_cache(self) -> None:
        if self.kv_cache is None or self.max_cache_tokens <= 0:
            return
        cap = self.max_cache_tokens
        for key in ("prelude", "steps", "coda"):
            entries = self.kv_cache.get(key)
            if isinstance(entries, list):
                for entry in entries:
                    self._trim_cache_entry(entry, cap)

    def _reset_decoder_buffer(self) -> None:
        self._pending_out_tokens.clear()
        self._decoded_prefix = ""
        self._utf8_decoder.reset()

    def force_safety_yield(
        self,
        *,
        reason: str = "horizon_safety_hold",
        expected_lifecycle_epoch: int | None = None,
    ) -> DuplexTickResult:
        """Execute an immediate <1 ms System-0a safety YIELD without waiting on System-1 forward or _mem_lock."""
        t0 = time.perf_counter()
        probs = {
            name: (1.0 if idx == int(DuplexAction.YIELD) else 0.0)
            for idx, name in enumerate(ACTION_NAMES)
        }
        with self._state_lock:
            # P1-R10-02: Validate lifecycle INSIDE the same _state_lock critical section as cancellation
            # so a delayed pre-reset safety YIELD can NEVER abort a post-reset session or bump its tick_index!
            if (
                expected_lifecycle_epoch is not None
                and int(getattr(self, "_lifecycle_epoch", 0)) != int(expected_lifecycle_epoch)
            ):
                return DuplexTickResult(
                    tick_index=-1,
                    action=DuplexAction.YIELD,
                    action_name=ACTION_NAMES[int(DuplexAction.YIELD)],
                    action_probs=probs,
                    emitted_token_id=DUPLEX_SILENCE_ID,
                    emitted_text="",
                    tts_flushed=[],
                    abort_tts=True,
                    steps_executed=0,
                    tick_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    wrote_slots=0,
                    max_beta=0.0,
                    session_output_epoch=0,
                    entry_rejected_reason="lifecycle_reset",
                )
            self.speaking = False
            self.assistant_prev_id = DUPLEX_SILENCE_ID
            self.assistant_prev_audio = None
            self._reset_decoder_buffer()
            self._abort_sink_session(reason, record_abort=True)
            cur_ep = (
                int(self.tts_sink.session_output_epoch(self.session_id))
                if callable(getattr(self.tts_sink, "session_output_epoch", None))
                else 0
            )
            self.tick_index += 1
            tick_id = self.tick_index - 1
        tick_ms = (time.perf_counter() - t0) * 1000.0
        return DuplexTickResult(
            tick_index=tick_id,
            action=DuplexAction.YIELD,
            action_name=ACTION_NAMES[int(DuplexAction.YIELD)],
            action_probs=probs,
            emitted_token_id=DUPLEX_SILENCE_ID,
            emitted_text="",
            tts_flushed=[],
            abort_tts=True,
            steps_executed=0,
            tick_ms=round(tick_ms, 3),
            wrote_slots=0,
            max_beta=0.0,
            session_output_epoch=cur_ep,
        )

    @torch.no_grad()
    def step(
        self,
        user_token_id: int = DUPLEX_SILENCE_ID,
        *,
        user_audio_codes: list[int] | None = None,
        raw_audio_chunk: Any | None = None,
        world_state_frame: torch.Tensor | list[float] | None = None,
        temperature: float = 0.0,
        top_k: int = 40,
        steps_override: int | None = None,
        adaptive_halt: bool = False,
        allow_write: bool = False,
        force_interrupt: bool = False,
        action_override: DuplexAction | None = None,
        safety_gate: Callable[[], bool] | None = None,
        safety_commit_guard: Callable[..., tuple[bool, Any]] | None = None,
        safety_emit_guard: Callable[[], bool] | None = None,
        safety_version: int | None = None,
        safety_domain: int = 0,
        expected_sink: TTSStreamSink | None = None,
        expected_binding_epoch: int | None = None,
        expected_bus_id: int | None = None,
        expected_bus_key: tuple[int, int] | None = None,
        expected_bus_bind_epoch: int | None = None,
        expected_lifecycle_epoch: int | None = None,
        source_validator: Callable[[], bool] | None = None,
    ) -> DuplexTickResult:
        """Advance the full-duplex stream by one O(1) tick."""
        t0 = time.perf_counter()
        was_training = self.model.training
        self.model.eval()
        try:
            return self._step_impl(
                user_token_id=user_token_id,
                user_audio_codes=user_audio_codes,
                raw_audio_chunk=raw_audio_chunk,
                world_state_frame=world_state_frame,
                temperature=temperature,
                top_k=top_k,
                steps_override=steps_override,
                adaptive_halt=adaptive_halt,
                allow_write=allow_write,
                force_interrupt=force_interrupt,
                action_override=action_override,
                safety_gate=safety_gate,
                safety_commit_guard=safety_commit_guard,
                safety_emit_guard=safety_emit_guard,
                safety_version=safety_version,
                safety_domain=int(safety_domain),
                expected_sink=expected_sink,
                expected_binding_epoch=expected_binding_epoch,
                expected_bus_id=expected_bus_id,
                expected_bus_key=expected_bus_key,
                expected_bus_bind_epoch=expected_bus_bind_epoch,
                expected_lifecycle_epoch=expected_lifecycle_epoch,
                source_validator=source_validator,
                t0=t0,
            )
        finally:
            if was_training:
                self.model.train()

    def _step_impl(
        self,
        *,
        user_token_id: int,
        user_audio_codes: list[int] | None,
        raw_audio_chunk: Any | None,
        world_state_frame: torch.Tensor | list[float] | None,
        temperature: float,
        top_k: int,
        steps_override: int | None,
        adaptive_halt: bool,
        allow_write: bool,
        force_interrupt: bool,
        action_override: DuplexAction | None,
        safety_gate: Callable[[], bool] | None,
        safety_commit_guard: Callable[..., tuple[bool, Any]] | None,
        safety_emit_guard: Callable[[], bool] | None,
        safety_version: int | None,
        safety_domain: int,
        expected_sink: TTSStreamSink | None,
        expected_binding_epoch: int | None,
        expected_bus_id: int | None,
        expected_bus_key: tuple[int, int] | None,
        expected_bus_bind_epoch: int | None,
        expected_lifecycle_epoch: int | None,
        source_validator: Callable[[], bool] | None,
        t0: float,
    ) -> DuplexTickResult:
        device = self.model.tok_emb.weight.device

        # P0-R8-01A / P0-R9-01B / P1-R9-02 / P1-R10-02 / P1-R10-05: Capture and validate
        # (producer_sink, binding_epoch, lifecycle_epoch, bus_bind_epoch, bus_key, producer_epoch) AT ENTRY.
        with self._state_lock:
            cur_bind_ep = int(getattr(self, "_sink_binding_epoch", 0))
            cur_life_ep = int(getattr(self, "_lifecycle_epoch", 0))
            cur_bus_ep = int(getattr(self, "_bus_bind_epoch", 0))
            cur_bus_key = getattr(self, "_last_bus_key", None)
            life_mismatch = (
                expected_lifecycle_epoch is not None and cur_life_ep != int(expected_lifecycle_epoch)
            )
            bus_mismatch = (
                expected_bus_bind_epoch is not None and cur_bus_ep != int(expected_bus_bind_epoch)
            ) or (
                expected_bus_key is not None
                and cur_bus_key != (int(expected_bus_key[0]), int(expected_bus_key[1]))
            ) or (
                expected_bus_id is not None
                and (cur_bus_key is None or int(cur_bus_key[0]) != int(expected_bus_id))
            )
            sink_mismatch = (
                (expected_sink is not None and self.tts_sink is not expected_sink)
                or (expected_binding_epoch is not None and cur_bind_ep != int(expected_binding_epoch))
            )
            if life_mismatch or sink_mismatch or bus_mismatch:
                rej_reason = "lifecycle_reset" if life_mismatch else "binding_changed"
                tick_ms = (time.perf_counter() - t0) * 1000.0
                probs = {
                    name: (1.0 if idx == int(DuplexAction.YIELD) else 0.0)
                    for idx, name in enumerate(ACTION_NAMES)
                }
                return DuplexTickResult(
                    tick_index=-1,
                    action=DuplexAction.YIELD,
                    action_name=ACTION_NAMES[int(DuplexAction.YIELD)],
                    action_probs=probs,
                    emitted_token_id=DUPLEX_SILENCE_ID,
                    emitted_text="",
                    tts_flushed=[],
                    abort_tts=True,
                    steps_executed=0,
                    tick_ms=round(tick_ms, 3),
                    wrote_slots=0,
                    max_beta=0.0,
                    emitted_audio_codes=None,
                    safety_version=safety_version,
                    session_output_epoch=0,
                    safety_domain=safety_domain,
                    entry_rejected_reason=rej_reason,
                )
            producer_sink = self.tts_sink
            producer_binding_epoch = cur_bind_ep
            producer_lifecycle_epoch = cur_life_ep
            producer_bus_bind_epoch = cur_bus_ep
            ep_fn_entry = getattr(producer_sink, "session_output_epoch", None)
            producer_epoch = int(ep_fn_entry(self.session_id)) if callable(ep_fn_entry) else 0
            entry_assistant_prev_id = int(self.assistant_prev_id)
            entry_assistant_prev_audio = (
                list(self.assistant_prev_audio) if self.assistant_prev_audio is not None else None
            )
            entry_kv_cache = self.kv_cache

        def _is_producer_stale() -> bool:
            if self.tts_sink is not producer_sink:
                return True
            if int(getattr(self, "_sink_binding_epoch", 0)) != producer_binding_epoch:
                return True
            if int(getattr(self, "_lifecycle_epoch", 0)) != producer_lifecycle_epoch:
                return True
            if expected_bus_bind_epoch is not None and int(getattr(self, "_bus_bind_epoch", 0)) != producer_bus_bind_epoch:
                return True
            if expected_bus_key is not None:
                bk = getattr(self, "_last_bus_key", None)
                if bk != (int(expected_bus_key[0]), int(expected_bus_key[1])):
                    return True
            elif expected_bus_id is not None:
                bk = getattr(self, "_last_bus_key", None)
                if bk is None or int(bk[0]) != int(expected_bus_id):
                    return True
            ep_fn = getattr(producer_sink, "session_output_epoch", None)
            if callable(ep_fn) and int(ep_fn(self.session_id)) != producer_epoch:
                return True
            return False

        if user_audio_codes is None and raw_audio_chunk is not None and self.audio_codec is not None:
            user_audio_codes = list(self.audio_codec.encode_chunk(raw_audio_chunk))

        u_t = torch.tensor([[int(user_token_id)]], device=device, dtype=torch.long)
        a_t = torch.tensor([[entry_assistant_prev_id]], device=device, dtype=torch.long)
        u_aud_t = (
            torch.tensor([[user_audio_codes]], device=device, dtype=torch.long)
            if user_audio_codes is not None
            else None
        )
        a_aud_t = (
            torch.tensor([[entry_assistant_prev_audio]], device=device, dtype=torch.long)
            if entry_assistant_prev_audio is not None
            else None
        )

        wsv_t = None
        if world_state_frame is not None:
            if isinstance(world_state_frame, torch.Tensor):
                wsv_t = world_state_frame.to(device=device, dtype=self.model.tok_emb.weight.dtype)
                if wsv_t.ndim == 1:
                    wsv_t = wsv_t.view(1, 1, -1)
                elif wsv_t.ndim == 2:
                    wsv_t = wsv_t.unsqueeze(1)
            else:
                wsv_t = torch.tensor([[list(world_state_frame)]], device=device, dtype=self.model.tok_emb.weight.dtype)

        # Keep one continuous document stream across ticks within a duplex session.
        doc_t = torch.zeros((1, 1), device=device, dtype=torch.long)
        out = self.model.forward_duplex(
            u_t,
            a_t,
            user_audio_codes=u_aud_t,
            assistant_prev_audio_codes=a_aud_t,
            world_state_frames=wsv_t,
            doc_ids=doc_t,
            steps_override=steps_override,
            kv_cache=entry_kv_cache,
            use_cache=True,
            adaptive_halt=adaptive_halt,
            update_stats=False,
        )

        ctrl_logits = out["control_logits"][0, -1].float()
        ctrl_probs_t = F.softmax(ctrl_logits, dim=-1)
        ctrl_probs = {name: round(float(ctrl_probs_t[idx].item()), 4) for idx, name in enumerate(ACTION_NAMES)}

        # P0-R8-01A / P1-R9-02 / P1-R10-04: If a concurrent YIELD / reset / sink or bus rebind
        # invalidated this producer while forward_duplex() ran, silently self-discard WITHOUT restoring
        # speaking / kv_cache / audio state, WITHOUT cancelling the newer epoch, and explicitly report
        # entry_rejected_reason="binding_changed" on same-lifecycle rebind so outer FIFO restores token!
        with self._state_lock:
            if _is_producer_stale():
                same_life = int(getattr(self, "_lifecycle_epoch", 0)) == producer_lifecycle_epoch
                if same_life:
                    self.tick_index += 1
                    ret_tick = self.tick_index - 1
                    rebound_mid_fwd = (
                        self.tts_sink is not producer_sink
                        or int(getattr(self, "_sink_binding_epoch", 0)) != producer_binding_epoch
                        or (
                            expected_bus_bind_epoch is not None
                            and int(getattr(self, "_bus_bind_epoch", 0)) != producer_bus_bind_epoch
                        )
                        or (
                            expected_bus_key is not None
                            and getattr(self, "_last_bus_key", None) != (int(expected_bus_key[0]), int(expected_bus_key[1]))
                        )
                    )
                    rej_reason = "binding_changed" if rebound_mid_fwd else None
                else:
                    ret_tick = -1
                    rej_reason = "lifecycle_reset"
                tick_ms = (time.perf_counter() - t0) * 1000.0
                return DuplexTickResult(
                    tick_index=ret_tick,
                    action=DuplexAction.YIELD,
                    action_name=ACTION_NAMES[int(DuplexAction.YIELD)],
                    action_probs=ctrl_probs,
                    emitted_token_id=DUPLEX_SILENCE_ID,
                    emitted_text="",
                    tts_flushed=[],
                    abort_tts=True,
                    steps_executed=int(out["steps_executed"]),
                    tick_ms=round(tick_ms, 3),
                    wrote_slots=0,
                    max_beta=0.0,
                    emitted_audio_codes=None,
                    safety_version=safety_version,
                    session_output_epoch=producer_epoch,
                    safety_domain=safety_domain,
                    entry_rejected_reason=rej_reason,
                )
            self.kv_cache = out["kv_cache"]
            self._bound_kv_cache()

        safety_tripped = bool(safety_gate is not None and safety_gate())
        if safety_tripped:
            action = DuplexAction.YIELD
        elif force_interrupt and self.speaking:
            action = DuplexAction.YIELD
        elif action_override is not None:
            action = DuplexAction(int(action_override))
        else:
            action = DuplexAction(int(torch.argmax(ctrl_logits).item()))

        emitted_id = DUPLEX_SILENCE_ID
        emitted_text = ""
        tts_flushed: list[str] = []
        abort_tts = False
        emitted_audio: list[int] | None = None

        def _force_yield_abort(reason: str) -> None:
            nonlocal action, abort_tts, emitted_id, emitted_text, tts_flushed, emitted_audio
            action = DuplexAction.YIELD
            abort_tts = True
            emitted_id = DUPLEX_SILENCE_ID
            emitted_text = ""
            tts_flushed = []
            emitted_audio = None
            with self._state_lock:
                # Never overwrite or cancel a newer epoch if this producer was already superseded!
                if _is_producer_stale():
                    return
                self.speaking = False
                self.assistant_prev_id = DUPLEX_SILENCE_ID
                self.assistant_prev_audio = None
                self._reset_decoder_buffer()
                self._abort_sink_session(reason, record_abort=True)

        # Pre-check safety_commit_guard arity ONCE via inspect.signature (NEVER catch TypeError
        # from inside commit_fn and retry external side effects! Fixes P1-R5-01).
        guard_accepts_payload = False
        if safety_commit_guard is not None:
            try:
                sig = inspect.signature(safety_commit_guard)
                pos_params = [
                    p for p in sig.parameters.values()
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                ]
                has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
                guard_accepts_payload = has_varargs or len(pos_params) >= 2
            except (TypeError, ValueError):
                guard_accepts_payload = False

        _STALE_SENTINEL = object()

        def _guarded_commit(fn: Callable[[], Any], *, payload: Any = None) -> tuple[bool, Any]:
            base_emit_guard = safety_emit_guard
            if base_emit_guard is None and safety_gate is not None:
                base_emit_guard = lambda: not bool(safety_gate())

            def _combined_emit_guard() -> bool:
                if _is_producer_stale():
                    return False
                if base_emit_guard is not None and not bool(base_emit_guard()):
                    return False
                return True

            prev_guard = getattr(_SINK_EMIT_TLS, "guard", None)
            prev_ver = getattr(_SINK_EMIT_TLS, "safety_version", None)
            prev_sid = getattr(_SINK_EMIT_TLS, "session_id", None)
            prev_ep = getattr(_SINK_EMIT_TLS, "session_output_epoch", None)
            prev_dom = getattr(_SINK_EMIT_TLS, "safety_domain", None)
            prev_src_val = getattr(_SINK_EMIT_TLS, "source_validator", None)
            _SINK_EMIT_TLS.guard = _combined_emit_guard
            _SINK_EMIT_TLS.safety_version = safety_version
            _SINK_EMIT_TLS.session_id = self.session_id
            _SINK_EMIT_TLS.session_output_epoch = producer_epoch
            _SINK_EMIT_TLS.safety_domain = safety_domain
            _SINK_EMIT_TLS.source_validator = source_validator
            try:
                if _is_producer_stale():
                    return False, None
                if safety_commit_guard is not None:
                    if guard_accepts_payload:
                        ok_c, val_c = safety_commit_guard(fn, payload)
                    else:
                        ok_c, val_c = safety_commit_guard(fn)
                    if (not ok_c) or val_c is _STALE_SENTINEL:
                        return False, None
                    return True, val_c
                if safety_gate is not None and safety_gate():
                    return False, None
                val_c = fn()
                if val_c is _STALE_SENTINEL:
                    return False, None
                return True, val_c
            finally:
                _SINK_EMIT_TLS.guard = prev_guard
                _SINK_EMIT_TLS.safety_version = prev_ver
                _SINK_EMIT_TLS.session_id = prev_sid
                _SINK_EMIT_TLS.session_output_epoch = prev_ep
                _SINK_EMIT_TLS.safety_domain = prev_dom
                _SINK_EMIT_TLS.source_validator = prev_src_val

        if action == DuplexAction.YIELD:
            _force_yield_abort("horizon_safety_hold" if safety_tripped else "user_barge_in")
        elif action == DuplexAction.LISTEN:
            def _commit_listen() -> Any:
                with self._state_lock:
                    if _is_producer_stale():
                        return _STALE_SENTINEL
                    tail_utf8 = self._flush_utf8_final()
                    was_speaking = self.speaking
                    self.speaking = False
                    self.assistant_prev_id = DUPLEX_SILENCE_ID
                    self.assistant_prev_audio = None
                flushed: list[str] = []
                if tail_utf8:
                    flushed.extend(producer_sink.on_token(tail_utf8))
                if isinstance(producer_sink, SentenceChunkedTextSink) and (
                    was_speaking or bool(producer_sink.pending_text(session_id=self.session_id))
                ):
                    flushed.extend(producer_sink.flush_remaining())
                return flushed

            ok, res_flushed = _guarded_commit(_commit_listen, payload=("LISTEN",))
            if ok:
                tts_flushed.extend(res_flushed)
            else:
                _force_yield_abort("horizon_safety_hold")
        else:
            text_logits = out["logits"][0, -1].float().clone()
            # Never emit PAD_ID (silence) when floor controller chose SPEAK or BACKCHANNEL.
            text_logits[DUPLEX_SILENCE_ID] = float("-inf")
            if temperature <= 0.0:
                next_id = int(torch.argmax(text_logits).item())
            else:
                scaled = text_logits / float(temperature)
                if 0 < top_k < scaled.shape[-1]:
                    v, _ = torch.topk(scaled, k=top_k)
                    scaled = scaled.masked_fill(scaled < v[-1], float("-inf"))
                next_id = int(torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1).item())

            cand_audio: list[int] | None = None
            if out.get("audio_logits") is not None:
                cand_audio = [int(torch.argmax(al[0, -1]).item()) for al in out["audio_logits"]]

            if next_id == EOS_ID:
                def _commit_eos() -> Any:
                    with self._state_lock:
                        if _is_producer_stale():
                            return _STALE_SENTINEL
                        tail_utf8 = self._flush_utf8_final()
                        self.speaking = False
                        self.assistant_prev_id = DUPLEX_SILENCE_ID
                        self.assistant_prev_audio = cand_audio
                    flushed: list[str] = []
                    if tail_utf8:
                        flushed.extend(producer_sink.on_token(tail_utf8))
                    if isinstance(producer_sink, SentenceChunkedTextSink):
                        flushed.extend(producer_sink.flush_remaining())
                    if _is_producer_stale():
                        return _STALE_SENTINEL
                    return flushed, cand_audio

                ok, res_pair = _guarded_commit(
                    _commit_eos,
                    payload=("EOS", tuple(cand_audio) if cand_audio is not None else ()),
                )
                if ok:
                    res_flushed, committed_audio = res_pair
                    tts_flushed.extend(res_flushed)
                    emitted_id = EOS_ID
                    emitted_audio = committed_audio
                else:
                    _force_yield_abort("horizon_safety_hold")
            else:
                def _commit_speak() -> Any:
                    with self._state_lock:
                        if _is_producer_stale():
                            return _STALE_SENTINEL
                        cand_text_loc = self._decode_incremental_delta(next_id)
                        self.speaking = action == DuplexAction.SPEAK
                        self.assistant_prev_id = next_id
                        if cand_audio is not None:
                            self.assistant_prev_audio = cand_audio
                    flushed_loc = list(producer_sink.on_token(cand_text_loc)) if cand_text_loc else []
                    if _is_producer_stale():
                        return _STALE_SENTINEL
                    return cand_text_loc, flushed_loc

                ok, res_speak = _guarded_commit(
                    _commit_speak,
                    payload=(action.name, next_id, tuple(cand_audio) if cand_audio is not None else ()),
                )
                if ok:
                    emitted_text, res_flushed = res_speak
                    emitted_id = next_id
                    tts_flushed.extend(res_flushed)
                    emitted_audio = cand_audio
                else:
                    _force_yield_abort("horizon_safety_hold")

        # Strict user-only online episodic write on end-of-user-utterance silence boundary,
        # guarded by _lifecycle_epoch so a delayed pre-reset tick can NEVER pollute a post-reset
        # session's _user_turn_ids, _consec_user_silence, episodic memory, or tick_index (P1-R9-02).
        # Normal barge-in / YIELD within the same lifecycle epoch preserves legitimate user input.
        wrote_slots = 0
        max_beta = 0.0
        user_only_to_commit: torch.Tensor | None = None
        with self._state_lock:
            if int(getattr(self, "_lifecycle_epoch", 0)) != producer_lifecycle_epoch:
                ret_tick = -1
            else:
                if int(user_token_id) != DUPLEX_SILENCE_ID:
                    self._user_turn_ids.append(int(user_token_id))
                    if len(self._user_turn_ids) > self.max_user_turn_tokens:
                        del self._user_turn_ids[: -self.max_user_turn_tokens]
                    self._consec_user_silence = 0
                else:
                    self._consec_user_silence += 1
                    if self._user_turn_ids and self._consec_user_silence == self.silence_write_patience:
                        if allow_write:
                            user_only_to_commit = torch.tensor(
                                [[BOS_ID, *self._user_turn_ids]], device=device, dtype=torch.long
                            )
                        self._user_turn_ids.clear()
                self.tick_index += 1
                ret_tick = self.tick_index - 1

        if user_only_to_commit is not None:
            # P1-R10-03 + P1-R11-01: Run expensive forward + write-gate proposal OUTSIDE locks, then
            # atomically verify lifecycle under dedicated _memory_commit_lock (DISJOINT from _state_lock
            # so force_safety_yield() NEVER waits on _mem_lock or memory snapshots!).
            mem_commit_lock = getattr(self, "_memory_commit_lock", None)
            if mem_commit_lock is None:
                mem_commit_lock = threading.RLock()
                self._memory_commit_lock = mem_commit_lock

            def _tx_commit(apply_fn: Callable[[], Any]) -> tuple[bool, Any]:
                with mem_commit_lock:
                    if (
                        int(getattr(self, "_memory_lifecycle_epoch", 0)) != producer_lifecycle_epoch
                        or int(getattr(self, "_lifecycle_epoch", 0)) != producer_lifecycle_epoch
                    ):
                        return False, None
                    return True, apply_fn()

            if int(getattr(self, "_lifecycle_epoch", 0)) == producer_lifecycle_epoch:
                obs = self.model.observe_user_turn(
                    user_only_to_commit,
                    allow_write=True,
                    differentiable=False,
                    commit=True,
                    commit_transaction=_tx_commit,
                )
                wrote_slots = int(obs.get("committed", 0))
                max_beta = float(obs.get("max_beta", 0.0))

        tick_ms = (time.perf_counter() - t0) * 1000.0

        return DuplexTickResult(
            tick_index=ret_tick,
            action=action,
            action_name=ACTION_NAMES[int(action)],
            action_probs=ctrl_probs,
            emitted_token_id=emitted_id,
            emitted_text=emitted_text,
            tts_flushed=tts_flushed,
            abort_tts=abort_tts,
            steps_executed=int(out["steps_executed"]),
            tick_ms=round(tick_ms, 3),
            wrote_slots=wrote_slots,
            max_beta=max_beta,
            emitted_audio_codes=emitted_audio,
            safety_version=safety_version,
            session_output_epoch=producer_epoch,
            safety_domain=safety_domain,
        )

    def step_text_chunk(
        self,
        user_text: str = "",
        *,
        temperature: float = 0.0,
        top_k: int = 40,
        steps_override: int | None = None,
        adaptive_halt: bool = False,
        allow_write: bool = False,
        force_interrupt: bool = False,
    ) -> list[DuplexTickResult]:
        """Feed an incremental user text chunk (or empty silence tick), aborting cleanly if reset() occurs mid-chunk (P1-R10-02)."""
        start_life_ep = self.lifecycle_epoch()
        ids = self.tokenizer.encode(user_text, allow_special=False) if user_text else [DUPLEX_SILENCE_ID]
        results: list[DuplexTickResult] = []
        for idx, tok_id in enumerate(ids):
            if self.lifecycle_epoch() != start_life_ep:
                break
            r = self.step(
                tok_id,
                temperature=temperature,
                top_k=top_k,
                steps_override=steps_override,
                adaptive_halt=adaptive_halt,
                allow_write=allow_write,
                force_interrupt=force_interrupt and idx == 0 and bool(user_text),
                action_override=DuplexAction.LISTEN if (force_interrupt and idx > 0 and bool(user_text)) else None,
                expected_lifecycle_epoch=start_life_ep,
            )
            results.append(r)
            if r.entry_rejected_reason == "lifecycle_reset" or self.lifecycle_epoch() != start_life_ep:
                break
        return results

    def drain_speaking(
        self,
        *,
        max_ticks: int = 64,
        temperature: float = 0.0,
        top_k: int = 40,
        steps_override: int | None = None,
        adaptive_halt: bool = False,
        allow_write: bool = False,
    ) -> list[DuplexTickResult]:
        """Run silence ticks until assistant finishes speaking or yields, aborting cleanly if reset() occurs."""
        start_life_ep = self.lifecycle_epoch()
        results: list[DuplexTickResult] = []
        for _ in range(max(1, int(max_ticks))):
            if self.lifecycle_epoch() != start_life_ep:
                break
            r = self.step(
                DUPLEX_SILENCE_ID,
                temperature=temperature,
                top_k=top_k,
                steps_override=steps_override,
                adaptive_halt=adaptive_halt,
                allow_write=allow_write,
                expected_lifecycle_epoch=start_life_ep,
            )
            results.append(r)
            if r.entry_rejected_reason == "lifecycle_reset" or self.lifecycle_epoch() != start_life_ep:
                break
            if r.emitted_token_id == EOS_ID or r.action in (DuplexAction.LISTEN, DuplexAction.YIELD):
                break
        return results


# ============================================================================
# 5. Supervised Full-Duplex Timeline Builder & Training Loop
# ============================================================================


@dataclass
class DuplexSample:
    """One dual-stream conversational episode supporting overlap barge-in and backchannels."""

    user_text: str
    assistant_text: str
    interrupt_text: str = ""
    interrupt_after_tokens: int = 0
    post_interrupt_text: str = ""
    backchannel_text: str = ""
    backchannel_at_user_token: int = 0
    lead_silence: int = 1
    tail_silence: int = 1


def build_duplex_timeline(
    tokenizer: ByteBPETokenizer,
    sample: DuplexSample,
    *,
    max_seq_len: int | None = None,
) -> dict[str, torch.Tensor]:
    """Encode a DuplexSample into aligned dual-stream tensors for parallel teacher-forced training."""
    u_tokens = tokenizer.encode(sample.user_text, allow_special=False)
    a_tokens = tokenizer.encode(sample.assistant_text, allow_special=False) + [EOS_ID]
    bc_tokens = tokenizer.encode(sample.backchannel_text, allow_special=False) if sample.backchannel_text else []
    int_tokens = tokenizer.encode(sample.interrupt_text, allow_special=False) if sample.interrupt_text else []
    post_tokens = (
        tokenizer.encode(sample.post_interrupt_text, allow_special=False) + [EOS_ID]
        if sample.post_interrupt_text
        else []
    )

    user_ids: list[int] = []
    ai_prev_ids: list[int] = []
    tgt_text: list[int] = []
    tgt_action: list[int] = []

    def _append(u_id: int, a_prev: int, t_id: int, act: DuplexAction) -> None:
        user_ids.append(int(u_id))
        ai_prev_ids.append(int(a_prev))
        tgt_text.append(int(t_id))
        tgt_action.append(int(act))

    # 1. Optional lead-in idle ticks
    for _ in range(max(0, int(sample.lead_silence))):
        _append(DUPLEX_SILENCE_ID, DUPLEX_SILENCE_ID, -100, DuplexAction.LISTEN)

    # 2. User speaks while assistant listens (with optional non-interrupting backchannel)
    prev_ai = DUPLEX_SILENCE_ID
    bc_start = max(0, int(sample.backchannel_at_user_token))
    for i, u_tok in enumerate(u_tokens):
        bc_offset = i - bc_start
        if bc_tokens and 0 <= bc_offset < len(bc_tokens):
            tok_out = bc_tokens[bc_offset]
            _append(u_tok, prev_ai, tok_out, DuplexAction.BACKCHANNEL)
            prev_ai = tok_out
        else:
            _append(u_tok, prev_ai, -100, DuplexAction.LISTEN)
            prev_ai = DUPLEX_SILENCE_ID

    # 3. Assistant speaks (optionally interrupted mid-utterance by user barge-in)
    prev_ai = DUPLEX_SILENCE_ID
    has_interrupt = bool(int_tokens) and len(a_tokens) > 1
    cut_at = (
        max(1, min(len(a_tokens) - 1, int(sample.interrupt_after_tokens)))
        if has_interrupt
        else len(a_tokens)
    )
    for tok_out in a_tokens[:cut_at]:
        _append(DUPLEX_SILENCE_ID, prev_ai, tok_out, DuplexAction.SPEAK)
        prev_ai = DUPLEX_SILENCE_ID if tok_out == EOS_ID else tok_out

    if has_interrupt:
        # First tick of barge-in: user token overlaps with assistant's active speech -> YIELD!
        _append(int_tokens[0], prev_ai, -100, DuplexAction.YIELD)
        prev_ai = DUPLEX_SILENCE_ID
        for u_tok in int_tokens[1:]:
            _append(u_tok, DUPLEX_SILENCE_ID, -100, DuplexAction.LISTEN)
        # Pivot reply addressing the interruption
        for tok_out in post_tokens:
            _append(DUPLEX_SILENCE_ID, prev_ai, tok_out, DuplexAction.SPEAK)
            prev_ai = DUPLEX_SILENCE_ID if tok_out == EOS_ID else tok_out

    # 4. Trailing silence ticks
    for _ in range(max(0, int(sample.tail_silence))):
        _append(DUPLEX_SILENCE_ID, DUPLEX_SILENCE_ID, -100, DuplexAction.LISTEN)

    if max_seq_len is not None and len(user_ids) > max_seq_len:
        user_ids = user_ids[:max_seq_len]
        ai_prev_ids = ai_prev_ids[:max_seq_len]
        tgt_text = tgt_text[:max_seq_len]
        tgt_action = tgt_action[:max_seq_len]

    return {
        "user_ids": torch.tensor(user_ids, dtype=torch.long),
        "assistant_prev_ids": torch.tensor(ai_prev_ids, dtype=torch.long),
        "target_text_ids": torch.tensor(tgt_text, dtype=torch.long),
        "target_actions": torch.tensor(tgt_action, dtype=torch.long),
    }


@dataclass
class DuplexTrainConfig:
    steps: int = 80
    batch_size: int = 8
    lr: float = 3e-4
    control_loss_weight: float = 1.0
    yield_class_weight: float = 2.0
    audio_loss_weight: float = 1.0
    halt_loss_weight: float = 0.0
    freeze_backbone: bool = False
    device: str = "auto"
    seed: int = 42


@dataclass
class DuplexTrainReport:
    steps_run: int
    initial_loss: float
    final_loss: float
    final_text_loss: float
    final_control_loss: float
    control_accuracy: float
    yield_accuracy: float | None
    loss_history: list[float] = field(default_factory=list)


def train_duplex(
    model: AdharaSRG,
    tokenizer: ByteBPETokenizer,
    samples: list[DuplexSample],
    cfg: DuplexTrainConfig,
) -> DuplexTrainReport:
    """Train Adhara-SRG's dual-stream text full-duplex bridge and floor controller."""
    if not samples:
        raise ValueError("train_duplex requires at least one DuplexSample")
    if model.duplex is None:
        model.enable_duplex()

    device = resolve_device(cfg.device)
    model.to(device)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    timelines = [build_duplex_timeline(tokenizer, s, max_seq_len=model.config.max_seq_len) for s in samples]

    orig_req_grad = {name: p.requires_grad for name, p in model.named_parameters()}
    if cfg.freeze_backbone:
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("duplex.") or name.startswith("halt_head."))
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("no trainable parameters found for train_duplex")

    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-2)
    action_weights = torch.tensor(
        [1.0, 1.0, 1.2, float(cfg.yield_class_weight)],
        device=device,
        dtype=torch.float32,
    )

    loss_history: list[float] = []
    last_text_loss = 0.0
    last_ctrl_loss = 0.0
    model.train()

    try:
        for _ in range(max(1, int(cfg.steps))):
            batch_items = [timelines[rng.randrange(len(timelines))] for _ in range(max(1, int(cfg.batch_size)))]
            max_t = max(int(item["user_ids"].shape[0]) for item in batch_items)
            bsz = len(batch_items)

            u_b = torch.full((bsz, max_t), DUPLEX_SILENCE_ID, device=device, dtype=torch.long)
            a_b = torch.full((bsz, max_t), DUPLEX_SILENCE_ID, device=device, dtype=torch.long)
            t_b = torch.full((bsz, max_t), -100, device=device, dtype=torch.long)
            c_b = torch.full((bsz, max_t), -100, device=device, dtype=torch.long)

            for i, item in enumerate(batch_items):
                t_len = int(item["user_ids"].shape[0])
                u_b[i, :t_len] = item["user_ids"].to(device)
                a_b[i, :t_len] = item["assistant_prev_ids"].to(device)
                t_b[i, :t_len] = item["target_text_ids"].to(device)
                c_b[i, :t_len] = item["target_actions"].to(device)

            opt.zero_grad(set_to_none=True)
            out = model.forward_duplex(
                u_b,
                a_b,
                target_text_ids=t_b,
                target_actions=c_b,
                control_loss_weight=cfg.control_loss_weight,
                action_class_weights=action_weights,
                halt_loss_weight=cfg.halt_loss_weight,
                doc_ids=torch.zeros((bsz, max_t), device=device, dtype=torch.long),
            )
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            loss_val = float(loss.detach().item())
            loss_history.append(loss_val)
            last_text_loss = float(out["text_loss"].detach().item()) if out["text_loss"] is not None else 0.0
            last_ctrl_loss = float(out["control_loss"].detach().item()) if out["control_loss"] is not None else 0.0
    finally:
        for name, p in model.named_parameters():
            if name in orig_req_grad:
                p.requires_grad_(orig_req_grad[name])

    # Evaluate floor-control accuracy and barge-in YIELD recall on training timelines.
    model.eval()
    ctrl_correct = 0
    ctrl_total = 0
    yield_correct = 0
    yield_total = 0
    with torch.no_grad():
        for item in timelines:
            u_t = item["user_ids"].unsqueeze(0).to(device)
            a_t = item["assistant_prev_ids"].unsqueeze(0).to(device)
            c_t = item["target_actions"].to(device)
            out = model.forward_duplex(
                u_t,
                a_t,
                doc_ids=torch.zeros_like(u_t),
                update_stats=False,
            )
            pred = out["control_logits"][0].argmax(dim=-1)
            ctrl_correct += int((pred == c_t).sum().item())
            ctrl_total += int(c_t.numel())
            y_mask = c_t == int(DuplexAction.YIELD)
            if bool(y_mask.any().item()):
                yield_correct += int((pred[y_mask] == int(DuplexAction.YIELD)).sum().item())
                yield_total += int(y_mask.sum().item())

    return DuplexTrainReport(
        steps_run=len(loss_history),
        initial_loss=loss_history[0],
        final_loss=loss_history[-1],
        final_text_loss=last_text_loss,
        final_control_loss=last_ctrl_loss,
        control_accuracy=ctrl_correct / float(max(1, ctrl_total)),
        yield_accuracy=(yield_correct / float(yield_total)) if yield_total else None,
        loss_history=loss_history,
    )
