"""Live GPU-Resident Dynamic-Memory Server for Project Adhara v4.0.

Loads AdharaNeuralBrain + live dynamic VRAM memory (live_W1, live_W2, live_S1, live_S2)
+ Homeostasis + SurpriseReplayBuffer + SleepConsolidator directly into GPU VRAM
(or CPU RAM fallback).

- Zero pretrained base weights
- Zero hardcoded reply strings or regex dialogue scripts
- Memory writes directly into model VRAM parameters after every conversation turn
- Periodic / on-demand slow-wave sleep consolidation transfers fast memory to slow weights

Launch example:
    python -m neural.serve --soul-dir souls/adhara_v4 --host 0.0.0.0 --port 8766 --device auto
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing import Annotated

from .homeostasis import ConsciousnessState, Homeostasis

from .config import AI_ID, BOS_ID, EOS_ID, MEM_ID, PRESETS, SEP_ID, USER_ID, NeuralBrainConfig, default_latent_state
from .continual import adapt_owner
from .corpus import normalize_record, parse_raw_text
from .evidence import EvidenceCorruptionError, normalize_question
from .learning import LearningLoop, create_learning_router, detect_implicit_dissatisfaction, explicit_correction
from .practice import practice_sleep
from .memory_compiler import MemoryCompiler
from .model import AdharaNeuralBrain
from .openai_compat import create_openai_router
from .sleep_replay import ReplayEpisode, SleepConsolidator, SurpriseReplayBuffer
from .sleep_guard import guarded_sleep
from .tenant_memory import PerUserMemoryPool, WriteAdmissionGate, sanitize_user_id
from .tokenizer import ByteBPETokenizer
from .device_utils import (
    accelerator_runtime_info,
    configure_accelerator,
    resolve_device,
    resolve_serve_dtype,
)
from .webui_proxy import mount_openwebui_proxy, proxy_http_request

STATIC_DIR = Path(__file__).resolve().parent / "static"
CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
DEFAULT_PROFILE_PATH = CONFIG_DIR / "default_profile.json"
SHORT_TERM_STREAM_TOKEN_BUDGET = 131_072

ChatText = Annotated[str, StringConstraints(min_length=1, max_length=32000, strip_whitespace=True)]


def _format_time_gap(elapsed_seconds: float) -> str:
    """Compact ASCII relative time-gap cue for temporal awareness across pauses (zero CJK)."""
    sec = float(elapsed_seconds)
    if sec < 600.0:
        return ""
    if sec < 3600.0:
        return f"[+{int(sec // 60)}m] "
    if sec < 86400.0:
        return f"[+{int(sec // 3600)}h] "
    if sec < 604800.0:
        return f"[+{int(sec // 86400)}d] "
    return f"[+{int(sec // 604800)}w] "


def _resolve_serve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    return resolve_serve_dtype(dtype_arg, device)


def _load_profile(soul_dir: Path) -> dict[str, Any]:
    soul_profile = soul_dir / "profile.json"
    if soul_profile.is_file():
        return json.loads(soul_profile.read_text(encoding="utf-8"))
    if DEFAULT_PROFILE_PATH.is_file():
        return json.loads(DEFAULT_PROFILE_PATH.read_text(encoding="utf-8"))
    return {"display_name": "Adhara", "temperament_genome": {}}


class ChatPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: ChatText
    max_new_tokens: int = Field(default=256, ge=1, le=2048)
    max_think_tokens: int = Field(default=96, ge=8, le=512)
    temperature: float = Field(default=0.55, ge=0.0, le=2.0)
    top_p: float = Field(default=0.85, gt=0.0, le=1.0)
    top_k: int = Field(default=50, ge=0, le=500)
    repetition_penalty: float = Field(default=1.12, ge=1.0, le=2.0)
    memorize: bool = True
    evidence_mode: Literal["auto", "strict", "off"] = "auto"
    think: Literal["auto", "always", "never"] | bool = "auto"
    user_id: str = Field(default="default", max_length=128)
    recent_turns: list[tuple[str, str]] | None = None
    latent_steps: int | None = Field(default=None, ge=1, le=128)
    continuous_thought_steps: int = Field(default=0, ge=0, le=128)
    search_candidates: int = Field(default=0, ge=0, le=32)
    max_history_tokens: int | None = Field(default=None, ge=1)


class MemoryCompilePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_text: str = Field(min_length=1, max_length=4000)


class CompiledMemoryTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    q: str = Field(min_length=1, max_length=1200)
    thought: str = Field(default="", max_length=1200)
    a: str = Field(min_length=1, max_length=1500)


class MemoryInjectPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_text: str = Field(default="", max_length=4000)
    compiled_turns: list[CompiledMemoryTurn] | None = None
    user_id: str = Field(default="default", max_length=128)
    strength: Literal["normal", "strong"] = "strong"
    consolidate: bool = False


class FeedbackPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(min_length=1, max_length=80)
    value: Literal[-1, 1]
    corrected_target: ChatText | None = None
    corrected_thought: ChatText | None = None


class SleepPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: int = Field(default=8, ge=1, le=200)
    batch_size: int = Field(default=4, ge=1, le=64)
    relax_blend: float = Field(default=0.15, ge=0.0, le=1.0)
    train_experts_only: bool = False


class LiveFeedPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_text: str = Field(min_length=1, max_length=2_000_000)
    memory_steps: int = Field(default=2, ge=1, le=10)
    consolidate_steps: int = Field(default=0, ge=0, le=100)


class _IncrementalTokenDecoder:
    """UTF-8 safe streaming decoder for ByteBPETokenizer (never emits half-character U+FFFD)."""

    def __init__(self, tokenizer: ByteBPETokenizer) -> None:
        self._tok = tokenizer
        self._ids: list[int] = []
        self._emitted: str = ""

    def push(self, token_id: int) -> str:
        self._ids.append(int(token_id))
        decoded = self._tok.decode(self._ids, skip_special=True)
        # Hold back any incomplete trailing UTF-8 sequence represented by U+FFFD
        stable = decoded.rstrip("\ufffd")
        if len(stable) > len(self._emitted) and stable.startswith(self._emitted):
            delta = stable[len(self._emitted) :]
            self._emitted = stable
            return delta
        return ""

    def flush(self) -> str:
        decoded = self._tok.decode(self._ids, skip_special=True)
        if len(decoded) > len(self._emitted) and decoded.startswith(self._emitted):
            delta = decoded[len(self._emitted) :]
            self._emitted = decoded
            return delta
        return ""


class NeuralSoulSession:
    """Thread-safe live GPU runtime for one Adhara v4.0 soul."""

    def __init__(
        self,
        soul_dir: str | Path,
        *,
        preset: str = "base",
        device: str = "auto",
        dtype: str = "auto",
        online_memory_steps: int = 1,
        auto_sleep_every: int = 64,
        auto_save_every: int = 16,
        max_ram_users: int = 64,
        learning_enabled: bool = True,
        auto_learn_every: int = 0,
        max_history_tokens: int | None = None,
        online_update_every: int = 0,
        online_experts_only: bool = False,
        sleep_practice: bool = True,
    ) -> None:
        self.soul_dir = Path(soul_dir)
        self.soul_dir.mkdir(parents=True, exist_ok=True)
        self.device = resolve_device(device)
        self.dtype = _resolve_serve_dtype(dtype, self.device)
        self.online_memory_steps = max(1, int(online_memory_steps))
        self.auto_sleep_every = max(0, int(auto_sleep_every))
        self.auto_save_every = max(0, int(auto_save_every))
        self.learning_enabled = learning_enabled
        self.auto_learn_every = max(0, int(auto_learn_every)) if learning_enabled else 0
        self.online_update_every = max(0, int(online_update_every)) if learning_enabled else 0
        self.online_experts_only = bool(online_experts_only)
        self.sleep_practice = bool(learning_enabled and sleep_practice)
        self._correction_target: str | None = None
        self.max_history_tokens: int | None = (
            int(max_history_tokens) if (max_history_tokens is not None and int(max_history_tokens) > 0) else None
        )
        self._lock = threading.Lock()

        configure_accelerator(self.device)

        self.profile = _load_profile(self.soul_dir)
        self.homeostasis = Homeostasis(self.profile)

        ckpt_path = self.soul_dir / "soul.pt"
        if ckpt_path.is_file():
            self.model, self.tokenizer, self.meta = AdharaNeuralBrain.load_soul(
                self.soul_dir, device=self.device, dtype=self.dtype
            )
        else:
            config = NeuralBrainConfig.from_preset(preset)
            tok_path = self.soul_dir / "tokenizer.json"
            self.tokenizer = ByteBPETokenizer.load(tok_path) if tok_path.is_file() else ByteBPETokenizer()
            self.model = AdharaNeuralBrain(config).to(device=self.device, dtype=self.dtype)
            self.meta = {"created_from_scratch": True, "pretrained_base": None, "train_steps": 0}

        self._latent_state: list[float] = default_latent_state(self.model.config.affect_dim)
        self._restore_homeostasis()

        self.model.eval()
        self.replay_buffer = SurpriseReplayBuffer.load(self.soul_dir / "replay_buffer.json")
        # A portable checkpoint may lack replay, while rejected teaching may only be in replay.
        self.replay_buffer.teaching_turns = max(
            self.replay_buffer.teaching_turns, int(self.meta.get("teaching_turns", 0)),
        )
        self._sleep_anchors: list[ReplayEpisode] = self._load_sleep_anchors()
        self._sleep_probes = self._load_sleep_probes()
        self.consolidator = SleepConsolidator(
            self.model,
            self.replay_buffer,
            anchor_episodes=self._sleep_anchors,
        )
        self.admission_gate = WriteAdmissionGate()
        self.memory_compiler = MemoryCompiler()
        self.tenant_pool = PerUserMemoryPool(
            self.model,
            self.soul_dir,
            self.profile,
            max_ram_users=max_ram_users,
        )
        # Ensure "default" slot holds restored 16D latent state from homeostasis.json
        default_slot = self.tenant_pool._warm.get("default")
        if default_slot is not None:
            default_slot.latent_state = list(self._latent_state)
            default_slot.live_turns = int(self.meta.get("owner_turns", self.meta.get("live_turns", 0)))

        self.turn_count = int(self.meta.get("live_turns", 0))
        self.sleep_count = int(self.meta.get("sleep_cycles", 0))
        self._turn_records: dict[str, dict[str, Any]] = {}
        self._turn_order: deque[str] = deque(maxlen=256)
        self._embed_cache: dict[str, list[float]] = {}
        self._last_soft_rejected: dict[str, tuple[str, str, float]] = {}
        self.learning = LearningLoop(self)

    def embed_text(self, text: str) -> list[float]:
        """Compute cached unit-normalized sentence embedding via Adhara's own neural states."""
        key = str(text or "").strip()
        if not key:
            return []
        cached = self._embed_cache.get(key)
        if cached is not None:
            return cached
        vec = self.model.encode_text_embedding(self.tokenizer, key, use_live_memory=False).tolist()
        if len(self._embed_cache) >= 512:
            self._embed_cache.clear()
        self._embed_cache[key] = vec
        return vec

    def _load_sleep_probes(self) -> list[ReplayEpisode]:
        path = self.soul_dir / "sleep_probes.jsonl"
        if not path.is_file():
            path = CONFIG_DIR / "sleep_probes.jsonl"
        probes = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            ids = self.tokenizer.encode_chat_turn(record["q"], record["a"])
            if len(ids) <= self.model.config.max_seq_len:
                probes.append(ReplayEpisode(
                    ids, default_latent_state(self.model.config.affect_dim), surprise=0.0, source="probe",
                ))
            if len(probes) >= 64:
                break
        return probes

    @contextmanager
    def _owner_memory(self):
        """Owner-only operations cannot consume or prune a mounted guest's memory."""
        previous = self.tenant_pool.active_user_id
        slot = self.tenant_pool.activate("default", self.homeostasis, latent_state=self._latent_state)
        try:
            yield slot
        finally:
            if previous != "default":
                self.tenant_pool.activate(previous, self.homeostasis, latent_state=self._latent_state)

    def _load_sleep_anchors(self, max_anchors: int = 128) -> list[ReplayEpisode]:
        """Load curated fluency/identity anchor episodes to prevent catastrophic drift during sleep."""
        candidates: list[Path] = [self.soul_dir / "sleep_anchors.jsonl"]
        if self.tokenizer.vocab_size >= 1000:
            candidates.extend(
                [
                    CONFIG_DIR / "corpus_identity_v41.jsonl",
                    CONFIG_DIR / "corpus_v42_core_logic.jsonl",
                ]
            )
        anchors: list[ReplayEpisode] = []
        default_aff = default_latent_state(self.model.config.affect_dim)
        for path in candidates:
            if not path.is_file():
                continue
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    if len(anchors) >= max_anchors:
                        return anchors
                    s = line.strip()
                    if not s:
                        continue
                    rec = json.loads(s)
                    for sample in normalize_record(rec):
                        ids = sample.encode(self.tokenizer)
                        if len(ids) >= 4:
                            anchors.append(
                                ReplayEpisode(
                                    token_ids=ids[: self.model.config.max_seq_len],
                                    affect=list(default_aff),
                                    surprise=0.2,
                                    reward=1.0,
                                    source="sleep_anchor",
                                    pinned=True,
                                )
                            )
                            if len(anchors) >= max_anchors:
                                return anchors
            except Exception:
                continue
        return anchors

    def _restore_homeostasis(self) -> None:
        h_path = self.soul_dir / "homeostasis.json"
        if not h_path.is_file():
            return
        try:
            data = json.loads(h_path.read_text(encoding="utf-8"))
            vals = data.get("values")
            if isinstance(vals, list) and len(vals) == 4:
                self.homeostasis.restore(tuple(float(v) for v in vals))
            latent = data.get("latent_state")
            if isinstance(latent, list) and len(latent) == int(self.model.config.affect_dim):
                self._latent_state = [max(-1.0, min(1.0, float(v))) for v in latent]
        except Exception:
            pass

    def _save_homeostasis(self) -> None:
        h_path = self.soul_dir / "homeostasis.json"
        tmp = h_path.with_suffix(".json.tmp")
        payload = {
            "values": list(self.homeostasis.values()),
            "latent_state": list(self._latent_state),
            "saved_at": time.time(),
        }
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, h_path)

    def affect_vector(self) -> list[float]:
        target_dim = int(self.model.config.affect_dim)
        if target_dim == 4:
            energy, boredom, valence, social_drive = self.homeostasis.values()
            return [float(energy), float(boredom), float(valence), float(social_drive)]
        if len(self._latent_state) != target_dim:
            self._latent_state = default_latent_state(target_dim)
        return list(self._latent_state)

    def homeostasis_dict(self) -> dict[str, Any]:
        energy, boredom, valence, social_drive = self.homeostasis.values()
        vec = self.affect_vector()
        latent_norm = math.sqrt(sum(v * v for v in vec))
        return {
            "affect_dim": int(self.model.config.affect_dim),
            "latent_state": [round(float(v), 4) for v in vec],
            "latent_norm": round(float(latent_norm), 4),
            "energy": round(float(energy), 4),
            "boredom": round(float(boredom), 4),
            "valence": round(float(valence), 4),
            "social_drive": round(float(social_drive), 4),
            "trust_baseline": round(float(self.homeostasis.trust_baseline), 4),
        }

    def hardware_stats(self) -> dict[str, Any]:
        info = accelerator_runtime_info(self.device)
        info["dtype"] = str(self.dtype).replace("torch.", "")
        return info

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "version": "4.0",
                "soul_dir": str(self.soul_dir),
                "display_name": self.profile.get("display_name", "Adhara"),
                "preset": self.model.config.preset,
                "vocab_size": self.tokenizer.vocab_size,
                "max_seq_len": self.model.config.max_seq_len,
                "effective_ctx_len": self.model.effective_inference_ctx_len,
                "short_term_stream_budget": SHORT_TERM_STREAM_TOKEN_BUDGET,
                "sleep_anchors_loaded": len(self._sleep_anchors),
                "sleep_probes_loaded": len(self._sleep_probes),
                "last_sleep": self.meta.get("last_sleep"),
                "auto_learn_every": self.auto_learn_every,
                "online_update_every": self.online_update_every,
                "online_experts_only": self.online_experts_only,
                "sleep_practice": self.sleep_practice,
                "teaching_turns": self.replay_buffer.teaching_turns,
                "created_from_scratch": bool(self.meta.get("created_from_scratch", True)),
                "pretrained_base": self.meta.get("pretrained_base"),
                "train_steps": int(self.meta.get("train_steps", 0)),
                "live_turns": self.turn_count,
                "sleep_cycles": self.sleep_count,
                "params": self.model.parameter_summary(),
                "memory": self.model.memory_stats(),
                "homeostasis": self.homeostasis_dict(),
                "replay_buffer": self.replay_buffer.stats(),
                "security": {
                    "tenants": self.tenant_pool.stats(),
                    "admission_gate": self.admission_gate.stats(),
                },
                "hardware": self.hardware_stats(),
            }

    def chat(
        self,
        text: str,
        *,
        max_new_tokens: int = 256,
        max_think_tokens: int = 96,
        temperature: float = 0.55,
        top_p: float = 0.85,
        top_k: int = 50,
        repetition_penalty: float = 1.12,
        memorize: bool = True,
        evidence_mode: Literal["auto", "strict", "off"] = "auto",
        think: Literal["auto", "always", "never"] | bool = "auto",
        recent_turns: Sequence[tuple[str, str]] | None = None,
        on_stream_event: Callable[[dict[str, Any]], None] | None = None,
        user_id: str | None = None,
        latent_steps: int | None = None,
        continuous_thought_steps: int = 0,
        search_candidates: int = 0,
        max_history_tokens: int | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            now = time.time()
            slot = self.tenant_pool.activate(user_id, self.homeostasis, latent_state=self._latent_state)
            memorize = memorize and self.learning_enabled
            prior_turn = self._correction_target
            if slot.user_id == "default":
                self._correction_target = None
            learning = self.learning.resolve(slot.user_id, text, evidence_mode)
            origin = learning["reply_origin"]
            if origin == "model" and memorize:
                self.homeostasis.tick(now, state=ConsciousnessState.AWAKE, cognitive_load=0.30)
                dissat = detect_implicit_dissatisfaction(text)
                if dissat is not None:
                    prev_tid = next(
                        (
                            tid
                            for tid in reversed(self._turn_order)
                            if self._turn_records[tid]["user_id"] == slot.user_id
                            and self._turn_records[tid]["origin"] == "model"
                            and (now - float(self._turn_records[tid]["created_at"])) <= 600.0
                        ),
                        None,
                    )
                    if prev_tid is not None:
                        prev_rec = self._turn_records[prev_tid]
                        prev_reply = str(prev_rec.get("reply_text") or "").strip()
                        if prev_reply:
                            self._last_soft_rejected[slot.user_id] = (
                                str(prev_rec["user_text"]),
                                prev_reply,
                                now,
                            )
                            learning["implicit_feedback"] = {
                                "kind": dissat,
                                "target_turn_id": prev_tid,
                            }
            affect = self.affect_vector()

            eff_ctx = self.model.effective_inference_ctx_len
            auto_budget = max(256, int(eff_ctx * 0.72)) if eff_ctx >= 1024 else max(16, int(eff_ctx * 0.55))
            cap = max_history_tokens if max_history_tokens is not None else self.max_history_tokens
            history_token_budget = min(int(cap), auto_budget) if (cap is not None and int(cap) > 0) else auto_budget
            max_echo_turns = max(48, min(512, history_token_budget // 128))
            max_turn_chars = max(2400, min(32768, history_token_budget * 2))

            # Build working-memory verbatim echo scaled cleanly to the model's context budget
            # plus salient earlier anchors from this user's short-term stream.
            echo_turns: list[tuple[str, str]] = []
            if recent_turns:
                for u_prev, a_prev in list(recent_turns)[-max_echo_turns:]:
                    u_s = str(u_prev or "").strip()[:max_turn_chars]
                    a_s = str(a_prev or "").strip()[:max_turn_chars]
                    if u_s and a_s:
                        echo_turns.append((u_s, a_s))
            elif slot.short_term_stream:
                prev_turn_ts: float | None = None
                for item in slot.short_term_stream[-max_echo_turns:]:
                    u_s = str(item.get("u") or "").strip()[:max_turn_chars]
                    a_s = str(item.get("a") or "").strip()[:max_turn_chars]
                    t_ts = float(item.get("ts") or 0.0)
                    if u_s and a_s:
                        gap = _format_time_gap(t_ts - prev_turn_ts) if (prev_turn_ts and t_ts > prev_turn_ts) else ""
                        echo_turns.append((f"{gap}{u_s}", a_s))
                        if t_ts > 0.0:
                            prev_turn_ts = t_ts

            # Pull up to 4 pinned or high-surprise anchor turns from older stream history
            anchor_turns: list[tuple[str, str]] = []
            if len(slot.short_term_stream) > len(echo_turns):
                older_pool = slot.short_term_stream[: max(0, len(slot.short_term_stream) - len(echo_turns))]
                salient = [
                    it
                    for it in older_pool
                    if bool(it.get("pinned", False)) or float(it.get("surprise", 0.0)) >= 0.45
                ]
                salient.sort(key=lambda it: (1 if it.get("pinned") else 0, float(it.get("surprise", 0.0))), reverse=True)
                for it in salient[:4]:
                    au = str(it.get("u") or "").strip()[:480]
                    aa = str(it.get("a") or "").strip()[:480]
                    if au and aa:
                        anchor_turns.append((au, aa))

            # Lightweight relative time-gap perception when returning after >= 10 minutes
            prompt_user_text = text
            if slot.short_term_stream:
                last_ts = float(slot.short_term_stream[-1].get("ts") or 0.0)
                if last_ts > 0.0 and now > last_ts:
                    gap_prefix = _format_time_gap(now - last_ts)
                    if gap_prefix:
                        prompt_user_text = f"{gap_prefix}{text}"

            thought = ""
            chose_to_think = False
            think_probability = 0.0
            search_telemetry: dict[str, Any] | None = None

            if origin != "model":
                direct_reply = learning.pop("answer", "")
                gen = {"new_token_ids": [], "memory_surprise": 0.0, "stopped_reason": origin}
                if direct_reply and on_stream_event is not None:
                    on_stream_event({"type": "reply_delta", "text": direct_reply})
            elif int(search_candidates) > 1:
                prompt_ids = self.tokenizer.encode_conversation_prompt(
                    prompt_user_text,
                    recent_turns=echo_turns or None,
                    anchor_turns=anchor_turns or None,
                    autonomous=False,
                    start_thinking=False,
                    max_history_tokens=history_token_budget,
                )
                s_res = self.model.reason_with_search(
                    prompt_ids,
                    decode_fn=lambda ids: self.tokenizer.decode(ids, skip_special=True),
                    num_candidates=int(search_candidates),
                    max_new_tokens=max_new_tokens,
                    n_thought_steps=max(0, int(continuous_thought_steps)),
                    latent_steps=latent_steps,
                    temperature=max(0.1, float(temperature)),
                    top_k=top_k,
                    stop_token_ids=(EOS_ID, USER_ID, SEP_ID),
                )
                best_cand = s_res.best
                gen = {
                    "new_token_ids": list(best_cand.token_ids),
                    "memory_surprise": 0.0,
                    "stopped_reason": "search_best",
                    "predicted_affect": [],
                }
                search_telemetry = {
                    "candidates": len(s_res.candidates),
                    "backtracks_triggered": int(s_res.backtracks_triggered),
                    "thought_steps": int(s_res.thought_steps),
                    "latent_steps_used": (int(s_res.latent_steps_used) if s_res.latent_steps_used is not None else None),
                    "best_score": round(float(best_cand.combined_score), 4),
                    "best_value_score": round(float(best_cand.value_score), 4),
                }
                if on_stream_event is not None:
                    dec_r = self.tokenizer.decode(gen["new_token_ids"], skip_special=True)
                    if dec_r:
                        on_stream_event({"type": "reply_delta", "text": dec_r})
            elif think == "auto":
                prompt_ids = self.tokenizer.encode_conversation_prompt(
                    prompt_user_text,
                    recent_turns=echo_turns or None,
                    anchor_turns=anchor_turns or None,
                    autonomous=True,
                    max_history_tokens=history_token_budget,
                )
                think_dec = _IncrementalTokenDecoder(self.tokenizer)
                reply_dec = _IncrementalTokenDecoder(self.tokenizer)

                def _bridge_event(ev: dict[str, Any]) -> None:
                    if on_stream_event is None:
                        return
                    etype = ev.get("type")
                    if etype == "think_start":
                        on_stream_event({"type": "think_start", "think_probability": ev.get("think_probability", 0.0)})
                    elif etype == "think_token":
                        delta = think_dec.push(int(ev["token_id"]))
                        if delta:
                            on_stream_event({"type": "think_delta", "text": delta})
                    elif etype == "think_end":
                        rem = think_dec.flush()
                        if rem:
                            on_stream_event({"type": "think_delta", "text": rem})
                        on_stream_event({"type": "think_end"})
                    elif etype == "reply_token":
                        delta = reply_dec.push(int(ev["token_id"]))
                        if delta:
                            on_stream_event({"type": "reply_delta", "text": delta})

                gen = self.model.generate_autonomous(
                    prompt_ids,
                    affect=affect,
                    max_think_tokens=max_think_tokens,
                    max_reply_tokens=max_new_tokens,
                    think_temperature=max(0.1, min(1.5, temperature * 0.85)),
                    reply_temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    use_live_memory=True,
                    stop_token_ids=(EOS_ID, USER_ID, SEP_ID),
                    on_event=_bridge_event if on_stream_event is not None else None,
                    latent_steps=latent_steps,
                    continuous_thought_steps=continuous_thought_steps,
                )
                if on_stream_event is not None:
                    rem_reply = reply_dec.flush()
                    if rem_reply:
                        on_stream_event({"type": "reply_delta", "text": rem_reply})
                chose_to_think = bool(gen["chose_to_think"])
                think_probability = float(gen["think_probability"])
                if chose_to_think:
                    thought = self.tokenizer.decode(gen["thought_token_ids"], skip_special=True)
            elif think is True or think == "always":
                prompt_ids = self.tokenizer.encode_conversation_prompt(
                    prompt_user_text,
                    recent_turns=echo_turns or None,
                    anchor_turns=anchor_turns or None,
                    autonomous=False,
                    start_thinking=True,
                    max_history_tokens=history_token_budget,
                )
                gen = self.model.generate_with_thought(
                    prompt_ids,
                    affect=affect,
                    max_think_tokens=max_think_tokens,
                    max_reply_tokens=max_new_tokens,
                    think_temperature=max(0.1, min(1.5, temperature * 0.85)),
                    reply_temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    use_live_memory=True,
                    stop_token_ids=(EOS_ID, USER_ID, SEP_ID),
                    latent_steps=latent_steps,
                    continuous_thought_steps=continuous_thought_steps,
                )
                chose_to_think = True
                think_probability = 1.0
                thought = self.tokenizer.decode(gen["thought_token_ids"], skip_special=True)
                if on_stream_event is not None:
                    if thought:
                        on_stream_event({"type": "think_start", "think_probability": 1.0})
                        on_stream_event({"type": "think_delta", "text": thought})
                        on_stream_event({"type": "think_end"})
                    dec_r = self.tokenizer.decode(gen["new_token_ids"], skip_special=True)
                    if dec_r:
                        on_stream_event({"type": "reply_delta", "text": dec_r})
            else:
                prompt_ids = self.tokenizer.encode_conversation_prompt(
                    prompt_user_text,
                    recent_turns=echo_turns or None,
                    anchor_turns=anchor_turns or None,
                    autonomous=False,
                    start_thinking=False,
                    max_history_tokens=history_token_budget,
                )
                gen = self.model.generate(
                    prompt_ids,
                    affect=affect,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    use_live_memory=True,
                    stop_token_ids=(EOS_ID, USER_ID, SEP_ID),
                    latent_steps=latent_steps,
                    continuous_thought_steps=max(0, int(continuous_thought_steps)),
                )
                if on_stream_event is not None:
                    dec_r = self.tokenizer.decode(gen["new_token_ids"], skip_special=True)
                    if dec_r:
                        on_stream_event({"type": "reply_delta", "text": dec_r})
            reply = direct_reply if origin != "model" else self.tokenizer.decode(gen["new_token_ids"], skip_special=True)
            pred_head = [float(v) for v in (gen.get("predicted_affect") or [])]
            if len(pred_head) == 2:
                pred_valence = pred_head[0]
                pred_arousal = pred_head[1]
                affect_intensity = abs(pred_valence)
            elif pred_head:
                dim_n = max(1, int(self.model.config.affect_dim))
                cand_slice = pred_head[:dim_n]
                pred_valence = cand_slice[0]
                affect_intensity = min(1.0, math.sqrt(sum(v * v for v in cand_slice) / float(dim_n)))
                pred_arousal = affect_intensity
            else:
                pred_valence = 0.0
                pred_arousal = 0.0
                affect_intensity = 0.0

            # Continuous internal state update driven purely by neural surprise and latent state transition
            mem_telemetry: dict[str, Any] = {
                "surprise_before": float(gen["memory_surprise"]),
                "surprise_after": float(gen["memory_surprise"]),
                "weight_delta": 0.0,
            }
            turn_ids = self.tokenizer.encode_chat_turn(
                text,
                reply,
                thought_text=thought if (chose_to_think and thought) else None,
                add_bos=True,
                add_eos=True,
            )
            write_allowed = False
            write_reason = "memorize_disabled"
            if origin == "evidence":
                write_reason = "evidence_read"
            elif origin == "abstain":
                if memorize:
                    write_reason = self.learning.request_gap(slot, learning["question"])
                    learning["queued"] = write_reason == "pending"
            elif memorize:
                decision = self.admission_gate.evaluate(
                    user_text=text,
                    reply_text=reply,
                    current_trust=slot.trust_score,
                    surprise_estimate=float(gen["memory_surprise"]),
                )
                slot.trust_score = decision.trust_after
                write_allowed = decision.allow_write
                write_reason = decision.reason
                if decision.allow_write:
                    # Organic neurogenesis: trusted/owner brains grow brand-new specialized memory banks
                    # when existing memory banks saturate on genuinely novel high-surprise knowledge.
                    can_grow = slot.user_id == "default" or float(slot.trust_score) >= 0.75
                    mem_telemetry = self.model.memorize_online(
                        turn_ids,
                        affect=affect,
                        steps=self.online_memory_steps,
                        reward_scale=decision.write_scale * (1.0 + 0.35 * affect_intensity),
                        allow_grow=can_grow,
                    )
                    ep = slot.replay_buffer.add(
                        turn_ids,
                        affect,
                        surprise=float(mem_telemetry["surprise_before"]),
                        reward=0.0,
                        source="live_chat",
                        now=now,
                    )
                    ep.evidence_key = text.strip() if len(text) <= 512 else ""
                    if slot.user_id == "default":
                        # Only user-authored text is a self-supervised target. Feedback
                        # replaces this entry with the verified question and answer.
                        owner_ids = (
                            [BOS_ID, USER_ID, *self.tokenizer.encode(text, allow_special=False)]
                            if self.online_update_every else turn_ids
                        )
                        owner_ep = self.replay_buffer.add(
                            owner_ids,
                            affect,
                            surprise=float(mem_telemetry["surprise_before"]),
                            reward=0.0,
                            source="owner_input" if self.online_update_every else "live_chat",
                            now=now,
                        )
                        owner_ep.evidence_key = ep.evidence_key
                        owner_ep.practice_pending = bool(self.sleep_practice and ep.evidence_key)
                    slot.live_turns += 1
                    self.turn_count += 1
                    slot.append_short_term_turn(
                        text,
                        reply,
                        tokens=len(turn_ids),
                        surprise=float(mem_telemetry["surprise_before"]),
                        ts=now,
                        pinned=False,
                        max_tokens=SHORT_TERM_STREAM_TOKEN_BUDGET,
                    )
                else:
                    slot.blocked_writes += 1

            if write_allowed:
                novelty = min(1.0, float(mem_telemetry["surprise_before"]))
                self.homeostasis.boredom = max(0.0, self.homeostasis.boredom * (1.0 - 0.30 * novelty))
                self.homeostasis.valence = max(-1.0, min(1.0, self.homeostasis.valence + 0.08 * pred_valence))
                self.homeostasis.social_drive *= 0.85

            if write_allowed and int(self.model.config.affect_dim) != 4:
                self._latent_state = self.model.evolve_latent_state(
                    self._latent_state,
                    pred_head,
                    surprise=float(mem_telemetry["surprise_before"]),
                    interaction_signal=float(slot.trust_score),
                )

            if write_allowed:
                self.tenant_pool.commit_active(
                    self.homeostasis,
                    latent_state=self._latent_state,
                    persist_disk=(slot.user_id != "default" and slot.live_turns % 4 == 0),
                )

            turn_id = None
            if write_allowed or (memorize and origin == "evidence"):
                turn_id = uuid4().hex
                if len(self._turn_order) == self._turn_order.maxlen:
                    evicted = self._turn_order.popleft()
                    self._turn_records.pop(evicted, None)
                self._turn_order.append(turn_id)
                self._turn_records[turn_id] = {
                    "user_id": slot.user_id, "user_text": text, "reply_text": reply,
                    "origin": origin, "created_at": now,
                    "surprise": float(mem_telemetry["surprise_before"]),
                }

            if write_allowed and self.auto_learn_every and slot.live_turns % self.auto_learn_every == 0:
                try:
                    learning["next"] = self.learning.next_unlocked(slot.user_id)
                except (ValueError, PermissionError, OverflowError, EvidenceCorruptionError) as exc:
                    learning["next"] = {"action": "paused", "reason": str(exc)}

            sleep_report = None
            if write_allowed and slot.user_id == "default":
                correction = None
                if self.sleep_practice:
                    answer = explicit_correction(text)
                    if answer:
                        result = self.learning.correct_previous(slot, prior_turn, answer, now)
                        if result.get("learned"):
                            correction = result["question"]
                            learning["correction"] = "recorded"
                        elif result:
                            learning["correction"] = result["status"]
                    elif len(text) <= 512 and text.rstrip().endswith(("?", "？")):
                        self._correction_target = turn_id
                sleep_due = self.auto_sleep_every and slot.live_turns % self.auto_sleep_every == 0
                online_due = self.online_update_every and slot.live_turns % self.online_update_every == 0
                if correction and self.online_update_every:
                    sleep_report = self._adapt_unlocked(correction_key=correction)
                elif self.online_update_every and (online_due or (sleep_due and self.sleep_practice)):
                    sleep_report = self._sleep_unlocked(
                        steps=6, batch_size=4, relax_blend=0.0, train_experts_only=True,
                        practice_first=bool(sleep_due), practice_only=not online_due,
                        turns_since_growth=self._turns_since_growth(),
                    )
                elif sleep_due and (len(self.replay_buffer) >= 4 or self.sleep_practice):
                    sleep_report = self._sleep_unlocked(steps=6, batch_size=4, relax_blend=0.12,
                                                        train_experts_only=self.online_experts_only)
            if (write_allowed and not (sleep_report or {}).get("accepted")
                    and self.auto_save_every > 0 and self.turn_count % self.auto_save_every == 0):
                self._save_unlocked()

            return {
                "turn_id": turn_id,
                "reply_origin": origin,
                "learning": learning,
                "thought": thought,
                "reply": reply,
                "chose_to_think": chose_to_think,
                "think_probability": round(think_probability, 4),
                "think_mode": think if isinstance(think, str) else ("always" if think else "never"),
                "tokens_generated": len(gen["new_token_ids"]),
                "thought_tokens": len(gen.get("thought_token_ids", ())),
                "stopped_reason": gen["stopped_reason"],
                "predicted_affect": {
                    "valence_delta": round(float(pred_valence), 4),
                    "arousal": round(float(pred_arousal), 4),
                },
                "memory": {
                    "surprise_before": round(float(mem_telemetry["surprise_before"]), 5),
                    "surprise_after": round(float(mem_telemetry["surprise_after"]), 5),
                    "mean_alpha": round(float(mem_telemetry.get("mean_alpha", 0.0)), 5),
                    "mean_eta": round(float(mem_telemetry.get("mean_eta", 0.0)), 5),
                    "weight_delta": round(float(mem_telemetry["weight_delta"]), 5),
                    "grown_layers": int(mem_telemetry.get("grown_layers", 0)),
                    "total_live_params": self.model.parameter_summary()["total_live_params"],
                    "total_vram_updates": self.model.memory_stats()["total_updates"],
                },
                "security": {
                    "user_id": slot.user_id,
                    "write_allowed": write_allowed,
                    "write_reason": write_reason,
                    "trust_score": round(slot.trust_score, 4),
                },
                "homeostasis": self.homeostasis_dict(),
                "auto_sleep": sleep_report,
                "search": search_telemetry,
                "history_token_budget": history_token_budget,
                "continuous_thought_steps": int(gen.get("continuous_thought_steps", 0)),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def feedback(
        self,
        turn_id: str,
        value: int,
        *,
        corrected_target: str | None = None,
        corrected_thought: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            record = self._turn_records.get(turn_id)
            if record is None:
                raise KeyError(f"unknown turn_id {turn_id!r}")
            slot = self.tenant_pool.activate(
                record.get("user_id", "default"),
                self.homeostasis,
                latent_state=self._latent_state,
            )

            if value not in {-1, 1} or (corrected_thought and not corrected_target):
                raise ValueError("invalid feedback")
            request = (value, corrected_target, corrected_thought)
            if "feedback" in record:
                if record["feedback"] != request:
                    raise ValueError("turn already rated")
                return {**record["result"], "duplicate": True, "learned": False}
            question = record["user_text"]
            outcome = {}
            if corrected_target or (value > 0 and record["origin"] == "model" and record["reply_text"].strip()):
                current = self.learning.ledger(slot.user_id).lookup(question)
                if any(p["recorded_at"] > record["created_at"] for p in current["provenance"]):
                    raise ValueError("stale feedback; use teach to revise the current answer")
                outcome = self.learning.learn(
                    slot, question, corrected_target or record["reply_text"], thought=corrected_thought,
                    source="human_correction" if corrected_target else "positive_feedback", source_id=turn_id,
                )
                # Automatically harvest high-signal (chosen, rejected) SimPO preference pairs
                old_reply = str(record.get("reply_text") or "").strip()
                if (
                    corrected_target
                    and record["origin"] == "model"
                    and old_reply
                    and corrected_target.strip() != old_reply
                ):
                    key = normalize_question(question)
                    slot.replay_buffer.add_preference(
                        key,
                        corrected_target.strip(),
                        old_reply,
                        chosen_thought=corrected_thought or "",
                        source="human_correction",
                        evidence_key=key,
                    )
                    if slot.user_id == "default":
                        self.replay_buffer.add_preference(
                            key,
                            corrected_target.strip(),
                            old_reply,
                            chosen_thought=corrected_thought or "",
                            source="human_correction",
                            evidence_key=key,
                        )
                        self.replay_buffer.save(self.soul_dir / "replay_buffer.json")
                elif value > 0 and record["origin"] == "model" and old_reply:
                    soft = self._last_soft_rejected.get(slot.user_id)
                    if soft is not None and soft[1] != old_reply and (time.time() - soft[2]) <= 600.0:
                        key = normalize_question(question)
                        slot.replay_buffer.add_preference(
                            key, old_reply, soft[1], source="implicit_correction", evidence_key=key,
                        )
                        if slot.user_id == "default":
                            self.replay_buffer.add_preference(
                                key, old_reply, soft[1], source="implicit_correction", evidence_key=key,
                            )
                            self.replay_buffer.save(self.soul_dir / "replay_buffer.json")
                        self._last_soft_rejected.pop(slot.user_id, None)
            elif value < 0:
                if record["origin"] == "evidence":
                    raise ValueError("provide corrected_target to revise a recorded answer")
                if record["origin"] == "model" and str(record.get("reply_text") or "").strip():
                    self._last_soft_rejected[slot.user_id] = (
                        question, str(record["reply_text"]).strip(), time.time(),
                    )
                outcome["status"] = self.learning.request_gap(slot, question)
            mem_telemetry = outcome.get("memory", {})
            self.homeostasis.react(float(value), social=True)
            self.tenant_pool.commit_active(
                self.homeostasis,
                latent_state=self._latent_state,
                persist_disk=(slot.user_id != "default"),
            )

            result = {
                "ok": True,
                "turn_id": turn_id,
                "value": int(value),
                "learned": outcome.get("learned", False),
                "status": outcome.get("status", "unchanged"),
                "corrected": bool(corrected_target),
                "memory": {
                    "surprise_before": round(float(mem_telemetry.get("surprise_before", 0.0)), 5),
                    "surprise_after": round(float(mem_telemetry.get("surprise_after", 0.0)), 5),
                    "weight_delta": round(float(mem_telemetry.get("weight_delta", 0.0)), 5),
                },
                "homeostasis": self.homeostasis_dict(),
            }

            if self.online_update_every and slot.user_id == "default" and result["learned"]:
                result["auto_sleep"] = self._adapt_unlocked(
                    correction_key=outcome["question"] if corrected_target else None,
                )
            record.update(feedback=request, result=result)
            return result

    def feed_live(self, raw_text: str, *, memory_steps: int = 2, consolidate_steps: int = 0) -> dict[str, Any]:
        samples = parse_raw_text(raw_text)
        if not samples:
            return {"samples_ingested": 0, "consolidated": None}

        with self._lock, self._owner_memory():
            affect = self.affect_vector()
            surprises_before: list[float] = []
            surprises_after: list[float] = []
            ingested = 0

            for sample in samples:
                ids = sample.encode(self.tokenizer)
                if len(ids) < 2:
                    continue
                sample_affect = list(affect)
                if sample.mood != 0.0 and len(sample_affect) > 2:
                    sample_affect[2] = float(sample.mood)
                stats = self.model.memorize_online(
                    ids, affect=sample_affect, steps=memory_steps, reward_scale=1.1, allow_grow=True
                )
                self.replay_buffer.add(
                    ids,
                    sample_affect,
                    surprise=float(stats["surprise_before"]),
                    reward=0.5,
                    source="live_feed",
                )
                surprises_before.append(float(stats["surprise_before"]))
                surprises_after.append(float(stats["surprise_after"]))
                ingested += 1

            sleep_report = None
            if consolidate_steps > 0 and ingested > 0:
                sleep_report = self._sleep_unlocked(steps=consolidate_steps, batch_size=4, relax_blend=0.1)
            else:
                self._save_unlocked()

            return {
                "samples_ingested": ingested,
                "mean_surprise_before": round(sum(surprises_before) / max(1, len(surprises_before)), 5),
                "mean_surprise_after": round(sum(surprises_after) / max(1, len(surprises_after)), 5),
                "total_vram_updates": self.model.memory_stats()["total_updates"],
                "consolidated": sleep_report,
            }

    def _growth_clock(self) -> int:
        return self.tenant_pool._warm["default"].live_turns + self.replay_buffer.teaching_turns

    def _turns_since_growth(self) -> int:
        last_growth = int(self.meta.get("last_growth_event", self.meta.get("last_growth_turn", -3)))
        return self._growth_clock() - last_growth

    def _adapt_unlocked(self, *, correction_key: str | None = None) -> dict[str, Any]:
        return self._sleep_unlocked(
            steps=6, batch_size=4, relax_blend=0.0, train_experts_only=True,
            turns_since_growth=self._turns_since_growth(), correction_key=correction_key,
        )

    def _sleep_unlocked(
        self,
        *,
        steps: int,
        batch_size: int,
        relax_blend: float,
        train_experts_only: bool = False,
        turns_since_growth: int | None = None,
        correction_key: str | None = None,
        practice_first: bool = False,
        practice_only: bool = False,
    ) -> dict[str, Any]:
        if not self.learning_enabled:
            raise PermissionError("learning_disabled")
        removed = self.learning.reconcile_replay()
        if removed:
            self.replay_buffer.save(self.soul_dir / "replay_buffer.json")
        retained = [ep for ep in self.replay_buffer.episodes if ep.consolidated and ep.evidence_key
                    and ep.source in {"human_correction", "positive_feedback", "verified_lab"}]
        probes = [*self._sleep_probes, *retained[-8:]] if self._sleep_probes else []
        baselines = self.meta.get("probe_baselines", {})

        def practice():
            if not self.sleep_practice:
                return None
            attempt = int(self.meta.get("practice_attempts", 0))
            outcome = practice_sleep(
                self.consolidator, tokenizer=self.tokenizer, probes=probes, cycle=self.sleep_count,
                turns_since_growth=self._turns_since_growth(), probe_baselines=baselines,
                steps=steps, batch_size=batch_size, attempt=attempt,
            )
            if outcome:
                self.meta["practice_attempts"] = attempt + 1
            return outcome

        report = practice() if practice_first else None
        if report is None and practice_only:
            return {"accepted": False, "reason": "no_practice"}
        if report is None and turns_since_growth is not None:
            report = adapt_owner(
                self.consolidator, probes=probes, tokenizer=self.tokenizer,
                cycle=self.sleep_count, turns_since_growth=turns_since_growth,
                correction_key=correction_key, allow_backbone=not self.online_experts_only,
                probe_baselines=baselines,
            )
        elif report is None:
            report = guarded_sleep(
                self.consolidator,
                probes=probes,
                steps=steps,
                batch_size=batch_size,
                relax_blend=relax_blend,
                tokenizer=self.tokenizer,
                train_experts_only=train_experts_only,
                probe_baselines=baselines,
            )
            if report["reason"] == "no_new_replay":
                report = practice() or report
        if report.get("experts_added"):
            self.meta["last_growth_event"] = self._growth_clock()
        report["stale_removed"] = removed
        report["total_live_params"] = self.model.parameter_summary()["total_live_params"]
        self.learning.last_sleep = report
        if report["accepted"]:
            self.meta["probe_baselines"] = baselines
            self._embed_cache.clear()
            self.homeostasis.energy = min(1.0, self.homeostasis.energy + 0.5)
            self.sleep_count += 1
            self._save_unlocked()
        return report

    def grow_micro_experts(
        self,
        *,
        label: str,
        seed_text: str | None = None,
        rank: int | None = None,
        freeze_existing: bool = True,
    ) -> dict[str, Any]:
        with self._lock, self._owner_memory():
            return self.learning.grow_expert(
                "default",
                label=label,
                seed_text=seed_text,
                rank=rank,
                freeze_existing=freeze_existing,
            )

    def grow_brain(self, count: int = 1) -> dict[str, Any]:
        with self._lock, self._owner_memory():
            res = self.model.grow_memory_banks(count=count)
            self._save_unlocked()
            return res

    def prune_brain(
        self,
        *,
        min_updates: int = 2,
        min_w2_norm: float = 0.02,
        min_age_seconds: float = 300.0,
    ) -> dict[str, Any]:
        with self._lock, self._owner_memory():
            res = self.model.prune_memory_banks(
                min_updates=min_updates,
                min_w2_norm=min_w2_norm,
                min_age_seconds=min_age_seconds,
            )
            self._save_unlocked()
            return res

    def sleep(
        self,
        *,
        steps: int = 8,
        batch_size: int = 4,
        relax_blend: float = 0.15,
        train_experts_only: bool = False,
    ) -> dict[str, Any]:
        with self._lock, self._owner_memory():
            return self._sleep_unlocked(
                steps=steps,
                batch_size=batch_size,
                relax_blend=relax_blend,
                train_experts_only=train_experts_only,
            )

    def _save_unlocked(self) -> Path:
        if not self.learning_enabled:
            raise PermissionError("preview sessions cannot overwrite training checkpoints")
        # Flush per-user isolated slots first, and ensure shared soul.pt ALWAYS saves only "default" slot
        prev_uid = self.tenant_pool.active_user_id
        self.tenant_pool.save_all_dirty(self.homeostasis, latent_state=self._latent_state)
        if prev_uid != "default":
            self.tenant_pool.activate("default", self.homeostasis, latent_state=self._latent_state)
        try:
            self.meta.update(
                {
                    "live_turns": self.turn_count,
                    "owner_turns": self.tenant_pool._warm["default"].live_turns,
                    "teaching_turns": self.replay_buffer.teaching_turns,
                    "last_sleep": self.learning.last_sleep,
                    "sleep_cycles": self.sleep_count,
                    "saved_at": time.time(),
                }
            )
            path = self.model.save_soul(self.soul_dir, tokenizer=self.tokenizer, extra_meta=self.meta)
            self._save_homeostasis()
            self.replay_buffer.save(self.soul_dir / "replay_buffer.json")
            return path
        finally:
            if prev_uid != "default":
                self.tenant_pool.activate(prev_uid, self.homeostasis, latent_state=self._latent_state)

    def security_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "tenants": self.tenant_pool.stats(),
                "admission_gate": self.admission_gate.stats(),
            }

    def user_memory_status(self, user_id: str) -> dict[str, Any]:
        with self._lock:
            return self.tenant_pool.user_summary(user_id, self.homeostasis, latent_state=self._latent_state)

    def reset_user_memory(self, user_id: str) -> dict[str, Any]:
        with self._lock:
            if not self.learning_enabled:
                raise PermissionError("learning_disabled")
            uid = sanitize_user_id(user_id)
            result = self.tenant_pool.reset_user(uid, self.homeostasis, latent_state=self._latent_state)
            self.learning.ledger(uid).reset()
            self.learning.lab(uid).reset()
            for tid in list(self._turn_order):
                if self._turn_records[tid]["user_id"] == uid:
                    del self._turn_records[tid]
                    self._turn_order.remove(tid)
            self._last_soft_rejected.pop(uid, None)
            if uid == "default":
                self._correction_target = None
                self.replay_buffer.episodes.clear()
                self.replay_buffer.preference_pairs.clear()
                self.replay_buffer.teaching_turns = 0
                self._embed_cache.clear()
                self.learning.last_sleep = None
                self.meta.pop("last_growth_turn", None)
                self.meta.pop("last_growth_event", None)
                self.meta.pop("practice_attempts", None)
                self._save_unlocked()
            return result

    def compile_memory(self, raw_text: str) -> dict[str, Any]:
        return self.memory_compiler.compile(raw_text)

    def inject_memory(
        self,
        *,
        raw_text: str = "",
        compiled_turns: Sequence[dict[str, str]] | None = None,
        user_id: str | None = None,
        strength: Literal["normal", "strong"] = "strong",
        consolidate: bool = False,
    ) -> dict[str, Any]:
        """Force-compile and inject a memory directly into the target user's dynamic VRAM weights."""
        if compiled_turns:
            turns = [
                {
                    "q": str(t.get("q") or "").strip(),
                    "thought": str(t.get("thought") or "").strip(),
                    "a": str(t.get("a") or "").strip(),
                }
                for t in compiled_turns
                if str(t.get("q") or "").strip() and str(t.get("a") or "").strip()
            ]
            matched_rules = ["user_edited"]
        else:
            comp = self.memory_compiler.compile(raw_text)
            turns = comp["compiled_turns"]
            matched_rules = comp["matched_rules"]

        if not turns:
            raise ValueError("no valid memory traces to inject")

        with self._lock:
            now = time.time()
            slot = self.tenant_pool.activate(user_id, self.homeostasis, latent_state=self._latent_state)
            # Still protect against prompt-injection / unsafe poisoning payloads
            combined_check = raw_text or " ".join(t["q"] + " " + t["a"] for t in turns)
            decision = self.admission_gate.evaluate(
                user_text=combined_check,
                reply_text=turns[0]["a"],
                current_trust=max(slot.trust_score, 0.5),
                surprise_estimate=0.0,
            )
            if not decision.allow_write and decision.reason in {"prompt_injection", "unsafe_poisoning"}:
                slot.trust_score = decision.trust_after
                slot.blocked_writes += 1
                return {
                    "ok": False,
                    "blocked": True,
                    "reason": decision.reason,
                    "user_id": slot.user_id,
                    "compiled_turns": turns,
                }

            affect = self.affect_vector()
            mem_steps = 4 if strength == "strong" else 2
            reward_scale = 1.9 if strength == "strong" else 1.35
            surp_before_list: list[float] = []
            surp_after_list: list[float] = []
            total_delta = 0.0

            for tr in turns:
                ids = self.tokenizer.encode_chat_turn(
                    tr["q"],
                    tr["a"],
                    thought_text=tr["thought"] or None,
                    add_bos=True,
                    add_eos=True,
                )
                if len(ids) < 3:
                    continue
                stats = self.model.memorize_online(
                    ids,
                    affect=affect,
                    steps=mem_steps,
                    reward_scale=reward_scale,
                )
                surp_before_list.append(float(stats["surprise_before"]))
                surp_after_list.append(float(stats["surprise_after"]))
                total_delta += float(stats["weight_delta"])

                slot.replay_buffer.add(
                    ids,
                    affect,
                    surprise=max(0.8, float(stats["surprise_before"])),
                    reward=1.8,
                    source="forced_memory",
                    pinned=True,
                    now=now,
                )
                slot.append_short_term_turn(
                    tr["q"],
                    tr["a"],
                    tokens=len(ids),
                    surprise=max(0.8, float(stats["surprise_before"])),
                    ts=now,
                    pinned=True,
                    max_tokens=SHORT_TERM_STREAM_TOKEN_BUDGET,
                )
                if slot.user_id == "default":
                    self.replay_buffer.add(
                        ids,
                        affect,
                        surprise=max(0.8, float(stats["surprise_before"])),
                        reward=1.8,
                        source="forced_memory",
                        pinned=True,
                        now=now,
                    )

            slot.live_turns += 1
            self.turn_count += 1
            self.tenant_pool.commit_active(
                self.homeostasis,
                latent_state=self._latent_state,
                persist_disk=(slot.user_id != "default"),
            )

            sleep_report = None
            if consolidate and slot.user_id == "default" and len(self.replay_buffer) >= 1:
                sleep_report = self._sleep_unlocked(steps=6, batch_size=min(4, len(self.replay_buffer)), relax_blend=0.05)
            elif slot.user_id == "default" and self.auto_save_every > 0:
                self._save_unlocked()

            return {
                "ok": True,
                "blocked": False,
                "user_id": slot.user_id,
                "matched_rules": matched_rules,
                "compiled_turns": turns,
                "traces_written": len(surp_before_list),
                "mean_surprise_before": round(sum(surp_before_list) / max(1, len(surp_before_list)), 5),
                "mean_surprise_after": round(sum(surp_after_list) / max(1, len(surp_after_list)), 5),
                "weight_delta": round(total_delta, 5),
                "total_vram_updates": self.model.memory_stats()["total_updates"],
                "consolidated": sleep_report,
            }

    def brain_telemetry(self) -> dict[str, Any]:
        """Rich per-layer live neural & VRAM fast-memory telemetry for the Brain Visualizer."""
        with self._lock:
            layers: list[dict[str, Any]] = []
            for idx, blk in enumerate(self.model.blocks):
                mstats = (
                    blk.memory.live_stats()
                    if blk.memory is not None
                    else {"w1_norm": 0.0, "w2_norm": 0.0, "s1_norm": 0.0, "s2_norm": 0.0, "drift_from_init": 0.0, "updates": 0}
                )
                if blk.memory is not None and hasattr(blk.memory, "gate_proj"):
                    gb = blk.memory.gate_proj.bias.detach().float().tolist()
                    a_b, e_b, t_b, r_b = (
                        float(torch.sigmoid(torch.tensor(gb[0])).item()),
                        float(torch.sigmoid(torch.tensor(gb[1])).item()),
                        float(torch.sigmoid(torch.tensor(gb[2])).item()),
                        float(torch.sigmoid(torch.tensor(gb[3])).item()),
                    )
                elif blk.memory is not None and hasattr(blk.memory, "decay_write_proj"):
                    dwb = blk.memory.decay_write_proj.bias.detach().float()
                    nh = int(blk.memory.n_heads)
                    a_b = float(torch.sigmoid(dwb[:nh]).mean().item())
                    e_b = float(torch.sigmoid(dwb[nh:]).mean().item())
                    t_b, r_b = 0.0, 1.0
                else:
                    a_b = e_b = t_b = r_b = 0.0
                attn_norm = (
                    float(blk.attn.qkv_proj.weight.detach().float().norm().item())
                    if blk.attn is not None
                    else float(blk.memory.qkv_proj.weight.detach().float().norm().item())
                )
                layers.append(
                    {
                        "layer": idx,
                        "layer_kind": "linear_delta" if blk.is_linear else ("sparse_attn" if blk.is_v25_hybrid else "hybrid_titans"),
                        "w1_norm": round(mstats["w1_norm"], 4),
                        "w2_norm": round(mstats["w2_norm"], 4),
                        "s1_norm": round(mstats.get("s1_norm", 0.0), 4),
                        "s2_norm": round(mstats.get("s2_norm", 0.0), 4),
                        "drift": round(mstats["drift_from_init"], 4),
                        "updates": mstats["updates"],
                        "attn_norm": round(attn_norm, 3),
                        "ffn_norm": round(float(blk.ffn.w1.weight.detach().float().norm().item()), 3),
                        "alpha_bias": round(a_b, 4),
                        "eta_bias": round(e_b, 4),
                        "theta_bias": round(t_b, 4),
                        "read_bias": round(r_b, 4),
                    }
                )
            recent = [
                {
                    "turn_id": tid,
                    "user": self._turn_records[tid]["user_text"][:120],
                    "reply": self._turn_records[tid]["reply_text"][:160],
                    "surprise": round(float(self._turn_records[tid]["surprise"]), 4),
                }
                for tid in list(self._turn_order)[-8:]
                if tid in self._turn_records
            ]
            return {
                "now": time.time(),
                "mode": "live_serve",
                "display_name": self.profile.get("display_name", "Adhara"),
                "preset": self.model.config.preset,
                "vocab_size": self.tokenizer.vocab_size,
                "train_steps": int(self.meta.get("train_steps", 0)),
                "live_turns": self.turn_count,
                "sleep_cycles": self.sleep_count,
                "params": self.model.parameter_summary(),
                "homeostasis": self.homeostasis_dict(),
                "hardware": self.hardware_stats(),
                "replay_buffer": self.replay_buffer.stats(),
                "layers": layers,
                "recent_events": recent,
            }

    def save(self) -> dict[str, Any]:
        with self._lock:
            path = self._save_unlocked()
            return {"ok": True, "soul_path": str(path), "live_turns": self.turn_count}


def create_app(session: NeuralSoulSession, *, openwebui_upstream: str | None = None) -> FastAPI:
    app = FastAPI(title="Adhara2 Live Neural Brain", version="1.0.0")
    app.include_router(create_learning_router(session.learning))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(create_openai_router(session.chat))

    @app.get("/")
    async def index(request: Request) -> Any:
        if openwebui_upstream and request.query_params.get("webui") == "1":
            return await proxy_http_request(request, openwebui_upstream, "/")
        html_path = STATIC_DIR / "monitor.html"
        if html_path.is_file():
            return FileResponse(html_path)
        fallback = STATIC_DIR / "index.html"
        if fallback.is_file():
            return FileResponse(fallback)
        return session.status()

    @app.get("/brain")
    async def brain_page() -> Any:
        html_path = STATIC_DIR / "brain.html"
        if html_path.is_file():
            return FileResponse(html_path)
        return session.brain_telemetry()

    @app.get("/chat")
    async def chat_page() -> Any:
        html_path = STATIC_DIR / "chat.html"
        if html_path.is_file():
            return FileResponse(html_path)
        fallback = STATIC_DIR / "index.html"
        if fallback.is_file():
            return FileResponse(fallback)
        return session.status()

    @app.get("/api/brain/telemetry")
    async def api_brain_telemetry() -> dict[str, Any]:
        return await asyncio.to_thread(session.brain_telemetry)

    @app.get("/api/overview")
    async def api_overview() -> dict[str, Any]:
        st = await asyncio.to_thread(session.status)
        hw = st.get("hardware") or {}
        return {
            "now": time.time(),
            "trainer_running": False,
            "soul_dir": st["soul_dir"],
            "gpu": {
                "name": hw.get("gpu_name", hw.get("device", "")),
                "util_pct": 0.0,
                "mem_used_mb": hw.get("vram_allocated_mb", 0.0),
                "mem_total_mb": hw.get("vram_total_mb", 12288.0),
                "temp_c": 0.0,
                "power_w": 0.0,
            },
            "status": {
                "step": st["train_steps"],
                "target_steps": st["train_steps"],
                "train_loss": session.meta.get("last_loss"),
                "val_loss": session.meta.get("last_val_loss"),
                "memory_surprise": session.meta.get("last_memory_surprise"),
                "tokens_seen": session.meta.get("tokens_seen", 0),
                "tokens_per_sec": 0.0,
                "eta_minutes": None,
            },
            "stage": "LIVE SERVING · Adhara2 Online Dynamic Memory",
            "history": [],
            "samples": [],
            "log_tail": [],
            "checkpoint": {
                "available": True,
                "loaded": True,
                "loaded_stale": False,
                "train_steps": st["train_steps"],
                "size_mb": 0.0,
            },
        }

    @app.post("/api/preview/reload")
    async def api_preview_reload() -> dict[str, Any]:
        return {"ok": True, "device": str(session.device), "status": session.status()}

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        return session.status()

    @app.post("/api/chat")
    async def api_chat(payload: ChatPayload) -> dict[str, Any]:
        return await asyncio.to_thread(
            session.chat,
            **payload.model_dump(),
        )

    @app.post("/api/chat/stream")
    async def api_chat_stream(payload: ChatPayload) -> StreamingResponse:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        def _emit(ev: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, ev)

        async def _worker() -> None:
            try:
                res = await asyncio.to_thread(
                    session.chat,
                    on_stream_event=_emit,
                    **payload.model_dump(),
                )
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "done", "result": res})
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "error": str(exc)})

        worker_task = asyncio.create_task(_worker())

        async def _sse():
            try:
                while True:
                    ev = await queue.get()
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    if ev.get("type") in {"done", "error"}:
                        break
            finally:
                if not worker_task.done():
                    await worker_task

        return StreamingResponse(_sse(), media_type="text/event-stream")

    @app.post("/api/memory/compile")
    async def api_memory_compile(payload: MemoryCompilePayload) -> dict[str, Any]:
        return session.compile_memory(payload.raw_text)

    @app.post("/api/memory/inject")
    async def api_memory_inject(payload: MemoryInjectPayload) -> dict[str, Any]:
        try:
            turns = [t.model_dump() for t in payload.compiled_turns] if payload.compiled_turns else None
            return await asyncio.to_thread(
                session.inject_memory,
                raw_text=payload.raw_text,
                compiled_turns=turns,
                user_id=payload.user_id,
                strength=payload.strength,
                consolidate=payload.consolidate,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/security/status")
    async def api_security_status() -> dict[str, Any]:
        return await asyncio.to_thread(session.security_status)

    @app.get("/api/users/{user_id}/memory")
    async def api_user_memory_status(user_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(session.user_memory_status, user_id)

    @app.delete("/api/users/{user_id}/memory")
    @app.post("/api/users/{user_id}/reset")
    async def api_user_memory_reset(user_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(session.reset_user_memory, user_id)

    @app.post("/api/feedback")
    async def api_feedback(payload: FeedbackPayload) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                session.feedback,
                payload.turn_id,
                payload.value,
                corrected_target=payload.corrected_target,
                corrected_thought=payload.corrected_thought,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (OverflowError, EvidenceCorruptionError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/feed")
    async def api_feed(payload: LiveFeedPayload) -> dict[str, Any]:
        return await asyncio.to_thread(
            session.feed_live,
            payload.raw_text,
            memory_steps=payload.memory_steps,
            consolidate_steps=payload.consolidate_steps,
        )

    @app.post("/api/sleep")
    async def api_sleep(payload: SleepPayload | None = None) -> dict[str, Any]:
        req = payload or SleepPayload()
        return await asyncio.to_thread(
            session.sleep,
            steps=req.steps,
            batch_size=req.batch_size,
            relax_blend=req.relax_blend,
            train_experts_only=req.train_experts_only,
        )

    @app.post("/api/brain/grow")
    async def api_brain_grow(count: int = 1) -> dict[str, Any]:
        return await asyncio.to_thread(session.grow_brain, max(1, min(8, int(count))))

    @app.post("/api/brain/prune")
    async def api_brain_prune() -> dict[str, Any]:
        return await asyncio.to_thread(session.prune_brain)

    @app.post("/api/save")
    async def api_save() -> dict[str, Any]:
        return await asyncio.to_thread(session.save)

    @app.websocket("/ws")
    async def ws_chat(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.send_json({"type": "status", "data": session.status()})
        try:
            while True:
                raw = await websocket.receive_json()
                kind = str(raw.get("type") or "chat")
                if kind == "chat":
                    req = ChatPayload.model_validate({k: v for k, v in raw.items() if k != "type"})
                    res = await asyncio.to_thread(
                        session.chat,
                        **req.model_dump(),
                    )
                    await websocket.send_json({"type": "reply", "data": res})
                elif kind == "feedback":
                    req = FeedbackPayload.model_validate({k: v for k, v in raw.items() if k != "type"})
                    res = await asyncio.to_thread(
                        session.feedback,
                        req.turn_id,
                        req.value,
                        corrected_target=req.corrected_target,
                        corrected_thought=req.corrected_thought,
                    )
                    await websocket.send_json({"type": "feedback", "data": res})
                elif kind == "sleep":
                    req = SleepPayload.model_validate({k: v for k, v in raw.items() if k != "type"})
                    res = await asyncio.to_thread(
                        session.sleep, steps=req.steps, batch_size=req.batch_size, relax_blend=req.relax_blend
                    )
                    await websocket.send_json({"type": "sleep", "data": res})
                elif kind == "status":
                    await websocket.send_json({"type": "status", "data": session.status()})
        except WebSocketDisconnect:
            return

    if openwebui_upstream:
        mount_openwebui_proxy(app, openwebui_upstream)

    return app


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Project Adhara v4.0 live GPU dynamic-memory server.")
    p.add_argument("--soul-dir", required=True, help="Directory of v4.0 soul checkpoint (or new soul path).")
    p.add_argument("--preset", default="base", choices=sorted(PRESETS), help="Preset if bootstrapping a new soul.")
    p.add_argument("--host", default="0.0.0.0", help="Bind host.")
    p.add_argument("--port", type=int, default=8766, help="Bind port.")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "npu", "cpu"], help="Execution device.")
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="Serving precision.")
    p.add_argument("--online-memory-steps", type=int, default=3, help="VRAM memory descent steps per turn.")
    p.add_argument("--auto-sleep-every", type=int, default=64, help="Auto sleep consolidation interval (0 disables).")
    p.add_argument("--no-sleep-practice", action="store_true", help="Disable owner chat lessons and automatic correction parsing.")
    p.add_argument("--online-update-every", type=int, default=0,
                   help="Adapt every N owner turns and on feedback. Explicit corrections can update one FFN matrix.")
    p.add_argument("--online-experts-only", action="store_true",
                   help="Keep all original backbone weights frozen during automatic dialogue updates.")
    p.add_argument("--auto-save-every", type=int, default=16, help="Auto checkpoint save interval (0 disables).")
    p.add_argument("--auto-learn-every", type=int, default=0, help="Ask or advance one lab step every N admitted turns.")
    p.add_argument("--openwebui-upstream", default="http://127.0.0.1:8080", help="Local Open WebUI upstream URL (empty disables).")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    session = NeuralSoulSession(
        args.soul_dir,
        preset=args.preset,
        device=args.device,
        dtype=args.dtype,
        online_memory_steps=args.online_memory_steps,
        auto_sleep_every=args.auto_sleep_every,
        online_update_every=args.online_update_every,
        online_experts_only=args.online_experts_only,
        sleep_practice=not args.no_sleep_practice,
        auto_save_every=args.auto_save_every,
        auto_learn_every=args.auto_learn_every,
    )
    app = create_app(session, openwebui_upstream=args.openwebui_upstream or None)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
