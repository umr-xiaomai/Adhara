"""Live Web Console for Project Adhara v4.0 Training Telemetry & Checkpoint Chat.

Serves on port 6006 (or any configured port) without disturbing active GPU training:
- Live RTX GPU stats via nvidia-smi
- Parsed train_loss / val_loss / memory_surprise curve & sample evolution timeline
- On-demand neural chat against the latest saved soul.pt checkpoint (CPU preview while
  training is active so GPU VRAM is never disrupted; CUDA once training finishes)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing import Annotated, Literal

from .config import NeuralBrainConfig
from .device_utils import query_hardware_telemetry
from .memory_compiler import MemoryCompiler
from .openai_compat import create_openai_router
from .serve import (
    ChatPayload,
    FeedbackPayload,
    MemoryCompilePayload,
    MemoryInjectPayload,
    NeuralSoulSession,
    SleepPayload,
)
from .webui_proxy import mount_openwebui_proxy, proxy_http_request

STATIC_DIR = Path(__file__).resolve().parent / "static"

_STEP_RE = re.compile(
    r"step\s+(\d+)/(\d+)\s*\|\s*loss=([0-9.]+)(?:\s*\|\s*val=([0-9.]+))?"
    r"\s*\|\s*mem_surp=([0-9.]+)\s*\|\s*lr=([0-9.eE+-]+)\s*\|\s*([0-9,]+)\s*tok/s"
    r"(?:\s*\|\s*eta=([0-9.]+)m)?(?:\s*\|\s*(?:vram|mem)=([0-9.]+)MB)?"
)
_SAMPLE_RE = re.compile(r"^\s*\[sample\]\s*(.+?)\s*->\s*(.*)$")
_THOUGHT_RE = re.compile(r"^\s*\[thought\]\s*(.*)$")

ChatText = Annotated[str, StringConstraints(min_length=1, max_length=2000, strip_whitespace=True)]


class PreviewChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: ChatText
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    max_think_tokens: int = Field(default=80, ge=8, le=256)
    temperature: float = Field(default=0.75, ge=0.0, le=2.0)
    memorize: bool = True
    think: Literal["auto", "always", "never"] | bool = "auto"


def _read_gpu_info() -> dict[str, Any]:
    hw = query_hardware_telemetry()
    if not hw.get("available"):
        return {}
    return {
        "name": hw.get("name", ""),
        "backend": hw.get("backend", ""),
        "util_pct": float(hw.get("utilization_pct", 0.0)),
        "mem_used_mb": float(hw.get("memory_used_mb", 0.0)),
        "mem_total_mb": float(hw.get("memory_total_mb", 0.0)),
        "temp_c": float(hw.get("temperature_c", 0.0)),
        "power_w": float(hw.get("power_w", 0.0)),
    }


def _is_trainer_running() -> bool:
    try:
        out = subprocess.check_output(
            ["pgrep", "-f", "[n]eural.trainer"], stderr=subprocess.DEVNULL, timeout=2, text=True
        ).strip()
        return bool(out)
    except Exception:
        return False


def _is_preparing() -> bool:
    try:
        out = subprocess.check_output(
            ["pgrep", "-f", "[b]uild_v43_4090_logic"], stderr=subprocess.DEVNULL, timeout=2, text=True
        ).strip()
        return bool(out)
    except Exception:
        return False


def _parse_train_log(log_path: Path) -> dict[str, Any]:
    if not log_path.is_file():
        return {"stage": "", "history": [], "samples": [], "tail": []}

    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    stage = ""
    history: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    last_step = 0

    pending_thought = ""
    for line in lines:
        if "=== STAGE" in line or "=== ALL STAGES" in line:
            stage = line.strip()
        m = _STEP_RE.search(line)
        if m:
            step = int(m.group(1))
            last_step = step
            pending_thought = ""
            history.append(
                {
                    "step": step,
                    "target": int(m.group(2)),
                    "loss": float(m.group(3)),
                    "val": float(m.group(4)) if m.group(4) else None,
                    "mem_surp": float(m.group(5)),
                    "lr": float(m.group(6)),
                    "tok_s": float(m.group(7).replace(",", "")),
                    "eta_m": float(m.group(8)) if m.group(8) else None,
                    "vram_mb": float(m.group(9)) if m.group(9) else None,
                }
            )
            continue
        tm = _THOUGHT_RE.match(line)
        if tm and last_step > 0:
            pending_thought = tm.group(1)
            continue
        sm = _SAMPLE_RE.match(line)
        if sm and last_step > 0:
            samples.append(
                {
                    "step": last_step,
                    "prompt": sm.group(1),
                    "thought": pending_thought,
                    "reply": sm.group(2),
                }
            )
            pending_thought = ""

    return {
        "stage": stage,
        "history": history[-300:],
        "samples": samples[-40:],
        "tail": lines[-30:],
    }


class MonitorHub:
    def __init__(self, soul_dir: Path, log_path: Path, preview_device: str = "cpu") -> None:
        self.soul_dir = soul_dir
        self.log_path = log_path
        self.preview_device = preview_device
        self._lock = threading.Lock()
        self._session: NeuralSoulSession | None = None
        self._loaded_mtime: float = 0.0
        self._cached_layers_mtime: float = 0.0
        self._cached_layers: list[dict[str, Any]] = []
        self._cached_params: dict[str, int] = {}
        self.memory_compiler = MemoryCompiler()

    def ensure_session(self) -> NeuralSoulSession:
        ckpt = self._ckpt_path()
        if not ckpt.is_file():
            raise FileNotFoundError("checkpoint soul.pt not yet written")
        with self._lock:
            if self._session is None or ckpt.stat().st_mtime > self._loaded_mtime + 1.0:
                dev = "cpu" if _is_trainer_running() else self.preview_device
                self._session = NeuralSoulSession(
                    self.soul_dir,
                    device=dev,
                    dtype="auto",
                    online_memory_steps=1,
                    auto_sleep_every=0,
                    auto_save_every=0,
                    learning_enabled=False,
                )
                self._loaded_mtime = ckpt.stat().st_mtime
            return self._session

    def _ckpt_path(self) -> Path:
        return self.soul_dir / "soul.pt"

    def checkpoint_info(self) -> dict[str, Any]:
        ckpt = self._ckpt_path()
        if not ckpt.is_file():
            return {"available": False, "loaded": False, "mtime": 0.0, "size_mb": 0.0}
        st = ckpt.stat()
        meta: dict[str, Any] = {}
        meta_path = self.soul_dir / "meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        return {
            "available": True,
            "loaded": self._session is not None,
            "loaded_stale": self._session is not None and st.st_mtime > self._loaded_mtime + 0.5,
            "mtime": st.st_mtime,
            "size_mb": round(st.st_size / (1024 * 1024), 1),
            "train_steps": meta.get("train_steps", 0),
            "device": self.preview_device,
        }

    def _model_info(self) -> dict[str, Any]:
        cfg_path = self.soul_dir / "config.json"
        cfg: NeuralBrainConfig | None = None
        if cfg_path.is_file():
            try:
                cfg = NeuralBrainConfig.load(cfg_path)
            except Exception:
                cfg = None
        if cfg is None:
            name_low = str(self.soul_dir).lower()
            if "_1b" in name_low or "1b" in Path(self.soul_dir).name.lower():
                preset = "1b"
            elif "pro" in name_low:
                preset = "pro"
            elif "mid" in name_low:
                preset = "mid"
            else:
                preset = "base"
            cfg = NeuralBrainConfig.from_preset(preset)
        est = cfg.estimate_params()
        return {
            "preset": cfg.preset,
            "n_layers": int(cfg.n_layers),
            "affect_dim": int(cfg.affect_dim),
            "vocab_size": int(cfg.vocab_size),
            "slow_params": int(est["slow_backbone_params"]),
            "fast_params": int(est["live_fast_memory_weights"]),
            "total_params": int(est["total_params"]),
        }

    def overview(self) -> dict[str, Any]:
        status_path = self.soul_dir / "train_status.json"
        status: dict[str, Any] = {}
        if status_path.is_file():
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
            except Exception:
                status = {}

        parsed = _parse_train_log(self.log_path)
        trainer_running = _is_trainer_running()
        preparing = (not trainer_running) and _is_preparing()
        log_tail = list(parsed["tail"])
        if preparing and len(log_tail) < 8:
            prep_log = self.log_path.parent / "build_corpora_v2.log"
            if prep_log.is_file():
                try:
                    raw = prep_log.read_text(encoding="utf-8", errors="ignore").replace("\r", "\n")
                    clean_lines = [ln.strip() for ln in raw.splitlines() if ln.strip().startswith("[")]
                    if clean_lines:
                        log_tail.append("--- corpus builder live progress ---")
                        log_tail.extend(clean_lines[-18:])
                except Exception:
                    pass
        return {
            "now": time.time(),
            "trainer_running": trainer_running,
            "preparing": preparing,
            "soul_dir": str(self.soul_dir),
            "model_info": self._model_info(),
            "gpu": _read_gpu_info(),
            "status": status,
            "stage": parsed["stage"],
            "history": parsed["history"],
            "samples": parsed["samples"],
            "log_tail": log_tail,
            "checkpoint": self.checkpoint_info(),
        }

    def reload_preview(self) -> dict[str, Any]:
        ckpt = self._ckpt_path()
        if not ckpt.is_file():
            raise FileNotFoundError("checkpoint soul.pt not yet written")
        with self._lock:
            # Automatically use CPU while GPU training is active so training VRAM is untouched
            dev = "cpu" if _is_trainer_running() else self.preview_device
            self._session = NeuralSoulSession(
                self.soul_dir,
                device=dev,
                dtype="auto",
                online_memory_steps=1,
                auto_sleep_every=0,
                auto_save_every=0,
                learning_enabled=False,
            )
            self._loaded_mtime = ckpt.stat().st_mtime
            return {"ok": True, "device": dev, "status": self._session.status()}

    def _extract_ckpt_layers(self) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Read real per-layer weight & memory stats from latest soul.pt (cached by mtime)."""
        if self._session is not None:
            tel = self._session.brain_telemetry()
            return tel["layers"], tel["params"]
        ckpt = self._ckpt_path()
        if not ckpt.is_file():
            return [], {}
        mtime = ckpt.stat().st_mtime
        if self._cached_layers and abs(mtime - self._cached_layers_mtime) < 0.1:
            return self._cached_layers, self._cached_params
        try:
            payload = torch.load(ckpt, map_location="cpu", weights_only=True)
            sd = payload.get("state_dict") or {}
            cfg = payload.get("config") or {}
            n_layers = int(cfg.get("n_layers", 12))
            layers: list[dict[str, Any]] = []
            for idx in range(n_layers):
                p = f"blocks.{idx}."
                w1 = sd.get(p + "memory.live_W1")
                w2 = sd.get(p + "memory.live_W2")
                s1 = sd.get(p + "memory.live_S1")
                s2 = sd.get(p + "memory.live_S2")
                w1i = sd.get(p + "memory.W1_init")
                w2i = sd.get(p + "memory.W2_init")
                gb = sd.get(p + "memory.gate_proj.bias")
                qkv = sd.get(p + "attn.qkv_proj.weight")
                ffn = sd.get(p + "ffn.w1.weight")
                upd = sd.get(p + "memory.live_updates")
                gb_l = torch.sigmoid(gb.float()).tolist() if gb is not None else [0.05, 0.25, 0.73, 0.18]
                drift = 0.0
                if w1 is not None and w1i is not None and w2 is not None and w2i is not None:
                    drift = float((w1.float() - w1i.float()).norm().item() + (w2.float() - w2i.float()).norm().item())
                layers.append(
                    {
                        "layer": idx,
                        "w1_norm": round(float(w1.float().norm().item()), 4) if w1 is not None else 0.0,
                        "w2_norm": round(float(w2.float().norm().item()), 4) if w2 is not None else 0.0,
                        "s1_norm": round(float(s1.float().norm().item()), 4) if s1 is not None else 0.0,
                        "s2_norm": round(float(s2.float().norm().item()), 4) if s2 is not None else 0.0,
                        "drift": round(drift, 4),
                        "updates": int(upd.item()) if upd is not None else 0,
                        "attn_norm": round(float(qkv.float().norm().item()), 3) if qkv is not None else 0.0,
                        "ffn_norm": round(float(ffn.float().norm().item()), 3) if ffn is not None else 0.0,
                        "alpha_bias": round(float(gb_l[0]), 4),
                        "eta_bias": round(float(gb_l[1]), 4),
                        "theta_bias": round(float(gb_l[2]), 4),
                        "read_bias": round(float(gb_l[3]), 4),
                    }
                )
            slow = sum(t.numel() for k, t in sd.items() if "live_" not in k)
            fast = sum(t.numel() for k, t in sd.items() if "live_W" in k)
            self._cached_layers = layers
            self._cached_params = {
                "slow_backbone_params": slow,
                "live_fast_memory_weights": fast,
                "total_live_params": slow + fast,
            }
            self._cached_layers_mtime = mtime
            return self._cached_layers, self._cached_params
        except Exception:
            return self._cached_layers, self._cached_params

    def brain_telemetry(self) -> dict[str, Any]:
        ov = self.overview()
        layers, params = self._extract_ckpt_layers()
        st = ov.get("status") or {}
        homeo = (
            self._session.homeostasis_dict()
            if self._session is not None
            else {"energy": 0.88, "boredom": 0.12, "valence": 0.15, "social_drive": 0.55, "trust_baseline": 0.58}
        )
        return {
            "now": ov["now"],
            "mode": "training_monitor" if ov["trainer_running"] else "checkpoint_ready",
            "trainer_running": ov["trainer_running"],
            "stage": ov["stage"],
            "status": st,
            "gpu": ov["gpu"],
            "checkpoint": ov["checkpoint"],
            "params": params,
            "homeostasis": homeo,
            "layers": layers,
            "history": ov["history"][-80:],
            "samples": ov["samples"][-12:],
        }

    def chat_for_openai(
        self,
        *,
        text: str,
        max_new_tokens: int = 256,
        max_think_tokens: int = 96,
        temperature: float = 0.75,
        top_p: float = 0.9,
        memorize: bool = True,
        think: Literal["auto", "always", "never"] | bool = "auto",
        recent_turns: Sequence[tuple[str, str]] | None = None,
        on_stream_event: Callable[[dict[str, Any]], None] | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            ckpt = self._ckpt_path()
            if not ckpt.is_file():
                raise FileNotFoundError("checkpoint soul.pt not yet written")
            # Auto-refresh session when a newer checkpoint is saved (if idle)
            if self._session is None or ckpt.stat().st_mtime > self._loaded_mtime + 1.0:
                dev = "cpu" if _is_trainer_running() else self.preview_device
                self._session = NeuralSoulSession(
                    self.soul_dir,
                    device=dev,
                    dtype="auto",
                    online_memory_steps=1,
                    auto_sleep_every=0,
                    auto_save_every=0,
                    learning_enabled=False,
                )
                self._loaded_mtime = ckpt.stat().st_mtime
            return self._session.chat(
                text,
                max_new_tokens=max_new_tokens,
                max_think_tokens=max_think_tokens,
                temperature=temperature,
                top_p=top_p,
                memorize=memorize,
                think=think,
                recent_turns=recent_turns,
                on_stream_event=on_stream_event,
                user_id=user_id,
            )

    def preview_chat(self, req: PreviewChatRequest) -> dict[str, Any]:
        with self._lock:
            if self._session is None:
                ckpt = self._ckpt_path()
                if not ckpt.is_file():
                    raise FileNotFoundError("checkpoint soul.pt not yet written")
                dev = "cpu" if _is_trainer_running() else self.preview_device
                self._session = NeuralSoulSession(
                    self.soul_dir,
                    device=dev,
                    dtype="auto",
                    online_memory_steps=2,
                    auto_sleep_every=0,
                    auto_save_every=0,
                    learning_enabled=False,
                )
                self._loaded_mtime = ckpt.stat().st_mtime
            return self._session.chat(
                req.text,
                max_new_tokens=req.max_new_tokens,
                max_think_tokens=req.max_think_tokens,
                temperature=req.temperature,
                memorize=req.memorize,
                think=req.think,
            )


def create_monitor_app(hub: MonitorHub, *, openwebui_upstream: str | None = "http://127.0.0.1:8080") -> FastAPI:
    app = FastAPI(title="Adhara2 — Live Monitor & Brain Telemetry", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(
        create_openai_router(hub.chat_for_openai, is_ready_fn=lambda: hub.checkpoint_info()["available"])
    )

    @app.get("/")
    async def index(request: Request) -> Any:
        if openwebui_upstream and request.query_params.get("webui") == "1":
            return await proxy_http_request(request, openwebui_upstream, "/")
        html_path = STATIC_DIR / "monitor.html"
        if html_path.is_file():
            return FileResponse(html_path)
        return hub.overview()

    @app.get("/brain")
    async def brain_page() -> Any:
        html_path = STATIC_DIR / "brain.html"
        if html_path.is_file():
            return FileResponse(html_path)
        return await asyncio.to_thread(hub.brain_telemetry)

    @app.get("/chat")
    async def chat_page() -> Any:
        html_path = STATIC_DIR / "chat.html"
        if html_path.is_file():
            return FileResponse(html_path)
        return hub.overview()

    @app.post("/api/chat")
    async def api_chat(payload: ChatPayload) -> dict[str, Any]:
        try:
            sess = await asyncio.to_thread(hub.ensure_session)
            return await asyncio.to_thread(
                sess.chat,
                payload.text,
                max_new_tokens=payload.max_new_tokens,
                max_think_tokens=payload.max_think_tokens,
                temperature=payload.temperature,
                top_p=payload.top_p,
                top_k=payload.top_k,
                repetition_penalty=payload.repetition_penalty,
                memorize=payload.memorize,
                think=payload.think,
                recent_turns=payload.recent_turns,
                user_id=payload.user_id,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/chat/stream")
    async def api_chat_stream(payload: ChatPayload) -> StreamingResponse:
        try:
            sess = await asyncio.to_thread(hub.ensure_session)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        def _emit(ev: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, ev)

        async def _worker() -> None:
            try:
                res = await asyncio.to_thread(
                    sess.chat,
                    payload.text,
                    max_new_tokens=payload.max_new_tokens,
                    max_think_tokens=payload.max_think_tokens,
                    temperature=payload.temperature,
                    top_p=payload.top_p,
                    top_k=payload.top_k,
                    repetition_penalty=payload.repetition_penalty,
                    memorize=payload.memorize,
                    think=payload.think,
                    recent_turns=payload.recent_turns,
                    on_stream_event=_emit,
                    user_id=payload.user_id,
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
        return hub.memory_compiler.compile(payload.raw_text)

    @app.post("/api/memory/inject")
    async def api_memory_inject(payload: MemoryInjectPayload) -> dict[str, Any]:
        try:
            sess = await asyncio.to_thread(hub.ensure_session)
            turns = [t.model_dump() for t in payload.compiled_turns] if payload.compiled_turns else None
            return await asyncio.to_thread(
                sess.inject_memory,
                raw_text=payload.raw_text,
                compiled_turns=turns,
                user_id=payload.user_id,
                strength=payload.strength,
                consolidate=False,  # never mutate soul.pt on disk while GPU trainer is writing it
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/feedback")
    async def api_feedback(payload: FeedbackPayload) -> dict[str, Any]:
        try:
            sess = await asyncio.to_thread(hub.ensure_session)
            return await asyncio.to_thread(
                sess.feedback,
                payload.turn_id,
                payload.value,
                corrected_target=payload.corrected_target,
                corrected_thought=payload.corrected_thought,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sleep")
    async def api_sleep(payload: SleepPayload | None = None) -> dict[str, Any]:
        if _is_trainer_running():
            return {"ok": False, "detail": "GPU training active; sleep consolidation unlocks once training completes."}
        sess = await asyncio.to_thread(hub.ensure_session)
        req = payload or SleepPayload()
        return await asyncio.to_thread(sess.sleep, steps=req.steps, batch_size=req.batch_size, relax_blend=req.relax_blend)

    @app.get("/api/security/status")
    async def api_security_status() -> dict[str, Any]:
        try:
            sess = await asyncio.to_thread(hub.ensure_session)
            return await asyncio.to_thread(sess.security_status)
        except FileNotFoundError:
            return {"tenants": {"active_user_id": "default", "warm_ram_users": 0, "cold_disk_users": 0}, "admission_gate": {"total_evaluated": 0, "total_blocked": 0}}

    @app.get("/api/users/{user_id}/memory")
    async def api_user_memory(user_id: str) -> dict[str, Any]:
        try:
            sess = await asyncio.to_thread(hub.ensure_session)
            return await asyncio.to_thread(sess.user_memory_status, user_id)
        except FileNotFoundError:
            return {"user_id": user_id, "exists": False, "live_turns": 0, "trust_score": 0.85, "blocked_writes": 0}

    @app.delete("/api/users/{user_id}/memory")
    @app.post("/api/users/{user_id}/reset")
    async def api_user_reset(user_id: str) -> dict[str, Any]:
        sess = await asyncio.to_thread(hub.ensure_session)
        return await asyncio.to_thread(sess.reset_user_memory, user_id)

    @app.get("/api/brain/telemetry")
    async def api_brain_telemetry() -> dict[str, Any]:
        return await asyncio.to_thread(hub.brain_telemetry)

    @app.get("/api/overview")
    async def api_overview() -> dict[str, Any]:
        return await asyncio.to_thread(hub.overview)

    @app.post("/api/preview/reload")
    async def api_reload() -> dict[str, Any]:
        try:
            return await asyncio.to_thread(hub.reload_preview)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/preview/chat")
    async def api_preview_chat(payload: PreviewChatRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(hub.preview_chat, payload)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    if openwebui_upstream:
        mount_openwebui_proxy(app, openwebui_upstream)

    return app


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Project Adhara v4.0 Live Web Monitor & Checkpoint Chat.")
    p.add_argument("--soul-dir", required=True, help="Active v4.0 soul directory.")
    p.add_argument("--log-file", required=True, help="Path to training log file.")
    p.add_argument("--host", default="0.0.0.0", help="Bind host.")
    p.add_argument("--port", type=int, default=6006, help="Bind port.")
    p.add_argument("--preview-device", default="auto", choices=["auto", "cuda", "npu", "cpu"])
    args = p.parse_args(argv)

    hub = MonitorHub(Path(args.soul_dir), Path(args.log_file), preview_device=args.preview_device)
    app = create_monitor_app(hub)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
