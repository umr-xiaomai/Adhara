"""Single-turn inference and separately guarded background updates for Adhara-SRG."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import threading
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from .audit import anatomy_report
from .config import EOS_ID, SRGConfig
from .duplex import DUPLEX_SILENCE_ID, DuplexAction, DuplexSession, SentenceChunkedTextSink
from .model import AdharaSRG
from .tokenizer import ByteBPETokenizer
from .updater import OfflineUpdater, Pairs


class ChatRequest(BaseModel):
    message: str
    max_new_tokens: int = 96
    temperature: float = 0.0
    allow_write: bool = True
    autonomous_think: bool = False
    steps_override: int | None = None
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    reset_session: bool = False


class Feedback(BaseModel):
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class DuplexTickRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=128)
    text: str = ""
    audio_codes: list[int] | None = None
    reset: bool = False
    drain: bool = False
    max_drain_ticks: int = 32
    temperature: float = 0.0
    allow_write: bool = False
    force_interrupt: bool = False
    steps_override: int | None = None


@dataclass(frozen=True)
class WriteSignal:
    message: str
    max_beta: float
    wrote_slots: int


class OfflineUpdateBuffer:
    """Bounded, process-local queues. Only the worker consumes labels."""

    def __init__(self, capacity: int = 256):
        self._lock = threading.Lock()
        self._candidates = deque(maxlen=capacity)
        self._confirmed = deque(maxlen=capacity)

    def record(self, signal: WriteSignal):
        with self._lock:
            self._candidates.append(signal)

    def confirm(self, item: Feedback):
        with self._lock:
            if len(self._confirmed) == self._confirmed.maxlen:
                raise BufferError("confirmed queue full")
            self._confirmed.append(item.model_copy(deep=True))

    def pending(self) -> Feedback | None:
        with self._lock:
            return self._confirmed[0] if self._confirmed else None

    def finish(self):
        with self._lock:
            self._confirmed.popleft()

    def counts(self):
        with self._lock:
            return {"candidates": len(self._candidates), "confirmed": len(self._confirmed)}


def publish(model: AdharaSRG, tok: ByteBPETokenizer, target: Path):
    """First publish renames a directory. Only model.pt changes on later commits."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = model.save_checkpoint(Path(tmp) / "new", tok)
        if not target.exists() or not any(target.iterdir()):
            os.replace(staged, target)
            return
        if (SRGConfig.load(target / "config.json") != model.config
                or ByteBPETokenizer.load(target / "tokenizer.json").to_dict() != tok.to_dict()):
            raise ValueError("incompatible destination checkpoint")
        os.replace(staged / "model.pt", target / "model.pt")


def _encode(tok, item):
    return tok.encode_chat_turn(item.question), tok.encode(item.answer, allow_special=False) + [EOS_ID]


def _correct(model, pair):
    prompt, answer = pair
    return model.generate(prompt, max_new_tokens=len(answer), temperature=0.0) == answer[:-1]


class OfflineWorker:
    def __init__(self, runtime, directory, retention, updater, interval):
        if not math.isfinite(interval) or interval < 0:
            raise ValueError("invalid auto update interval")
        self.runtime = runtime
        self.directory = Path(directory) if directory else None
        self.guard: Pairs = [_encode(runtime.tokenizer, item) for item in retention]
        self.buffer = OfflineUpdateBuffer()
        self.committed_slots = runtime.model.unit_pool.snapshot_writable_slots()
        self.updater = updater or OfflineUpdater(split_top_locked=4, target_correction_loss=0.25)
        self.interval = interval
        self._running = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.last_result = None

    def _autonomous(self, idle):
        """Explicit opt-in to publishing only the neural slot proposals."""
        rt = self.runtime
        if self.directory is None:
            return {"accepted": False, "reason": "checkpoint_required"}
        with rt.lock:
            if idle and time.monotonic() - rt.last_activity < self.interval:
                return {"accepted": False, "reason": "not_idle"}
            if idle and not any(p.span is not None and p.span.keys[p.writable_mask].count_nonzero()
                                for p in rt.model.unit_pool.pages):
                return {"accepted": False, "reason": "no_slot_proposals"}
            revision = rt.revision
            candidate = copy.deepcopy(rt.model)
            tok = copy.deepcopy(rt.tokenizer)
        # If the operator configured probes, also enforce them for autonomous
        # publication. Use the committed baseline so transient proposals cannot
        # make a failed probe appear historically incorrect.
        preserved = []
        if self.guard:
            live = candidate.unit_pool.snapshot_writable_slots()
            candidate.unit_pool.restore_writable_slots(self.committed_slots)
            preserved = [p for p in self.guard if _correct(candidate, p)]
            candidate.unit_pool.restore_writable_slots(live)
        result = self.updater.consolidate_slots(candidate)
        if result["accepted"] and not all(_correct(candidate, p) for p in preserved):
            result = {"accepted": False, "reason": "retention_decode_failed"}
        with rt.lock:
            if revision != rt.revision or (idle and time.monotonic() - rt.last_activity < self.interval):
                return {"accepted": False, "reason": "stale_snapshot"}
            if result["accepted"]:
                slots = candidate.unit_pool.snapshot_writable_slots()
                publish(candidate, tok, self.directory)
                self.committed_slots = slots
                rt.model = candidate
                rt.sessions.clear()
                rt.revision += 1
            self.last_result = result
            return result

    def run(self, *, idle=False, autonomous=False):
        if not self._running.acquire(blocking=False):
            return {"accepted": False, "reason": "busy"}
        try:
            if autonomous:
                return self._autonomous(idle)
            item = self.buffer.pending()
            if item is None:
                return {"accepted": False, "reason": "no_confirmed_feedback"}
            if not self.guard or self.directory is None:
                return {"accepted": False, "reason": "checkpoint_and_retention_required"}
            rt = self.runtime
            with rt.lock:
                if idle and time.monotonic() - rt.last_activity < self.interval:
                    return {"accepted": False, "reason": "not_idle"}
                revision = rt.revision
                candidate = copy.deepcopy(rt.model)
                tok = copy.deepcopy(rt.tokenizer)
            # An accepted publication must preserve correct answers in both
            # the live snapshot and the last committed slot state.
            live_known = [_correct(candidate, p) for p in self.guard]
            # Transient writes from unrelated chat must not be promoted or persisted.
            candidate.unit_pool.restore_writable_slots(self.committed_slots)
            pair = _encode(tok, item)
            if any(q == pair[0] for q, _ in self.guard):
                result = {"accepted": False, "reason": "overlap_with_validation"}
            else:
                preserved = [p for p, known in zip(self.guard, live_known) if known or _correct(candidate, p)]
                report = self.updater.update(candidate, [pair], retention_val_pairs=self.guard)
                result = {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                          for k, v in asdict(report).items()}
                candidate.eval()
                if report.accepted and not _correct(candidate, pair):
                    result.update(accepted=False, reason="correction_decode_failed")
                if result["accepted"] and not all(_correct(candidate, p) for p in preserved):
                    result.update(accepted=False, reason="retention_decode_failed")
            with rt.lock:
                if rt.revision != revision:
                    return {"accepted": False, "reason": "stale_snapshot"}
                if result["accepted"]:
                    slots = candidate.unit_pool.snapshot_writable_slots()
                    publish(candidate, tok, self.directory)
                    self.committed_slots = slots
                    rt.model = candidate
                    rt.sessions.clear()
                    rt.revision += 1
                self.buffer.finish()
                self.last_result = result
                return result
        finally:
            self._running.release()

    def _loop(self):
        while not self._stop.wait(self.interval):
            try:
                autonomous = self.runtime.auto_consolidate and self.buffer.pending() is None
                self.run(idle=True, autonomous=autonomous)
            except Exception as exc:
                self.last_result = {"accepted": False, "reason": type(exc).__name__}

    def start(self):
        if self.interval and self._thread is None:
            if self.directory is None or (not self.guard and not self.runtime.auto_consolidate):
                raise ValueError("automatic confirmed updates require a checkpoint directory and retention set")
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="adhara-updater", daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()
            self._thread = None


class SRGRuntime:
    """One serialized live model. Updates train on a private copy outside the lock."""

    def __init__(
        self, model: AdharaSRG, tokenizer: ByteBPETokenizer, *, force_online_write: bool = False,
        checkpoint_dir: str | Path | None = None, retention: tuple[Feedback, ...] = (),
        auto_update_interval: float = 0, updater: OfflineUpdater | None = None,
        disable_online_write: bool = False, session_capacity: int = 0, auto_consolidate: bool = False,
    ):
        self.lock = threading.RLock()
        if session_capacity < 0:
            raise ValueError("session capacity must be nonnegative")
        self.session_capacity = session_capacity
        self.sessions = OrderedDict()
        self.duplex_sessions: OrderedDict[str, DuplexSession] = OrderedDict()
        self.auto_consolidate = auto_consolidate
        if auto_consolidate and (not model.online_write_trained or not model.config.span_top_k):
            raise ValueError("automatic consolidation requires a trained paged writer")
        self.revision = 0
        self.last_activity = time.monotonic()
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.force_online_write = force_online_write
        self.disable_online_write = disable_online_write
        self.offline = OfflineWorker(self, checkpoint_dir, retention, updater, auto_update_interval)
        if not model.online_write_trained:
            state = "forced on" if self.online_write_enabled else "disabled"
            print(f"Online writes {state}: untrained write head. Run meta-training or use --force-online-write.",
                  file=sys.stderr)

    @property
    def online_write_enabled(self):
        return not self.disable_online_write and (self.model.online_write_trained or self.force_online_write)

    @classmethod
    def from_dir(cls, model_dir: str | Path, *, device: str = "auto", **kwargs):
        from .device_utils import resolve_device

        model, tok = AdharaSRG.load_checkpoint(model_dir, device=resolve_device(device))
        return cls(model, tok, **kwargs)

    def reply(self, req: ChatRequest) -> dict[str, Any]:
        with self.lock:
            state = None
            if req.session_id is not None and self.session_capacity:
                if req.reset_session:
                    self.sessions.pop(req.session_id, None)
                state = self.sessions.get(req.session_id, {})
            result = self.model.reply(
                self.tokenizer, req.message, max_new_tokens=req.max_new_tokens,
                temperature=req.temperature, allow_write=req.allow_write and self.online_write_enabled,
                autonomous_think=req.autonomous_think, steps_override=req.steps_override, session_state=state,
            )
            if state is not None:
                self.sessions[req.session_id] = state
                self.sessions.move_to_end(req.session_id)
                if len(self.sessions) > self.session_capacity:
                    self.sessions.popitem(last=False)
            if result["wrote_slots"]:
                self.revision += 1
            self.last_activity = time.monotonic()
            return result

    def chat(self, req: ChatRequest) -> dict[str, Any]:
        result = self.reply(req)
        if result["wrote_slots"]:
            self.offline.buffer.record(WriteSignal(req.message, result["max_beta"], result["wrote_slots"]))
        return result

    def feedback(self, item: Feedback):
        with self.lock:
            self.offline.buffer.confirm(item)
            self.last_activity = time.monotonic()

    def _get_duplex_session(self, session_id: str, *, reset: bool = False) -> DuplexSession:
        if self.model.duplex is None:
            raise ValueError("duplex is not enabled on this checkpoint")
        if reset:
            self.duplex_sessions.pop(session_id, None)
        sess = self.duplex_sessions.get(session_id)
        if sess is None:
            sess = DuplexSession(self.model, self.tokenizer, tts_sink=SentenceChunkedTextSink())
            self.duplex_sessions[session_id] = sess
        self.duplex_sessions.move_to_end(session_id)
        cap = max(8, self.session_capacity)
        while len(self.duplex_sessions) > cap:
            self.duplex_sessions.popitem(last=False)
        return sess

    def duplex_tick(self, req: DuplexTickRequest) -> dict[str, Any]:
        with self.lock:
            sess = self._get_duplex_session(req.session_id, reset=req.reset)
            allow_w = bool(req.allow_write and self.online_write_enabled)
            if req.audio_codes is not None:
                ticks = [
                    sess.step(
                        DUPLEX_SILENCE_ID,
                        user_audio_codes=req.audio_codes,
                        temperature=req.temperature,
                        steps_override=req.steps_override,
                        allow_write=allow_w,
                        force_interrupt=req.force_interrupt,
                    )
                ]
            elif req.drain and not req.text:
                ticks = sess.drain_speaking(
                    max_ticks=req.max_drain_ticks,
                    temperature=req.temperature,
                    steps_override=req.steps_override,
                    allow_write=allow_w,
                )
            else:
                ticks = sess.step_text_chunk(
                    req.text,
                    temperature=req.temperature,
                    steps_override=req.steps_override,
                    allow_write=allow_w,
                    force_interrupt=req.force_interrupt,
                )
            wrote_total = sum(t.wrote_slots for t in ticks)
            if wrote_total:
                self.revision += 1
            self.last_activity = time.monotonic()
            return {
                "session_id": req.session_id,
                "speaking": sess.speaking,
                "emitted_text": "".join(t.emitted_text for t in ticks),
                "tts_flushed": [p for t in ticks for p in t.tts_flushed],
                "abort_tts": any(t.abort_tts for t in ticks),
                "last_action": ticks[-1].action_name if ticks else "listen",
                "wrote_slots": wrote_total,
                "total_ms": round(sum(t.tick_ms for t in ticks), 3),
                "ticks": [
                    {
                        "tick_index": t.tick_index,
                        "action": t.action_name,
                        "emitted_token_id": t.emitted_token_id,
                        "emitted_text": t.emitted_text,
                        "tts_flushed": t.tts_flushed,
                        "abort_tts": t.abort_tts,
                        "steps_executed": t.steps_executed,
                        "tick_ms": t.tick_ms,
                        "emitted_audio_codes": t.emitted_audio_codes,
                    }
                    for t in ticks
                ],
            }

    def status(self):
        with self.lock:
            return {
                "architecture": "Adhara-SRG (Self-Routing Graph)",
                "preset": self.model.config.preset_name,
                "duplex_enabled": self.model.duplex is not None,
                "duplex_tick_ms": self.model.config.duplex_tick_ms,
                "duplex_audio_codebooks": self.model.config.duplex_audio_codebooks,
                "online_write_trained": self.model.online_write_trained,
                "online_write_enabled": self.online_write_enabled,
                "anatomy": anatomy_report(self.model),
                "revision": self.revision,
                "sessions": len(self.sessions),
                "duplex_sessions": len(self.duplex_sessions),
                "session_capacity": self.session_capacity,
                "auto_consolidate": self.auto_consolidate,
                "offline": {**self.offline.buffer.counts(), "interval": self.offline.interval,
                            "last_update": self.offline.last_result},
            }


def create_app(runtime: SRGRuntime) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        runtime.offline.start()
        try:
            yield
        finally:
            runtime.offline.stop()

    app = FastAPI(title="Adhara-SRG Runtime", version="3.1.0", lifespan=lifespan)

    @app.get("/api/status")
    def get_status():
        return runtime.status()

    @app.post("/api/chat")
    def post_chat(req: ChatRequest):
        return runtime.chat(req)

    @app.post("/v1/feedback", status_code=202)
    def feedback(req: Feedback):
        try:
            runtime.feedback(req)
        except BufferError as exc:
            raise HTTPException(429, str(exc)) from exc
        return {"queued": True}

    @app.post("/v1/update/run")
    def update(autonomous: bool = False):
        return runtime.offline.run(autonomous=autonomous)

    @app.post("/v1/duplex/tick")
    def post_duplex_tick(req: DuplexTickRequest):
        try:
            return runtime.duplex_tick(req)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.websocket("/ws/duplex")
    async def ws_duplex(websocket: WebSocket):
        await websocket.accept()
        session_id = websocket.query_params.get("session_id", "ws_default")
        try:
            while True:
                raw = await websocket.receive_json()
                req = DuplexTickRequest(
                    session_id=str(raw.get("session_id", session_id)),
                    text=str(raw.get("text", "")),
                    audio_codes=raw.get("audio_codes"),
                    reset=bool(raw.get("reset", False)),
                    drain=bool(raw.get("drain", False)),
                    max_drain_ticks=int(raw.get("max_drain_ticks", 32)),
                    temperature=float(raw.get("temperature", 0.0)),
                    allow_write=bool(raw.get("allow_write", False)),
                    force_interrupt=bool(raw.get("force_interrupt", False)),
                    steps_override=raw.get("steps_override"),
                )
                try:
                    payload = runtime.duplex_tick(req)
                except ValueError as exc:
                    await websocket.send_json({"error": str(exc)})
                    continue
                await websocket.send_json(payload)
        except WebSocketDisconnect:
            return

    return app


def read_labels(path):
    if path:
        with Path(path).open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    yield Feedback.model_validate_json(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--preset", default="tiny")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--force-online-write", action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--retention-file", type=Path)
    parser.add_argument("--feedback-file", type=Path)
    parser.add_argument("--auto-update-interval", type=float, default=0, help="Idle seconds, 0 disables scheduling")
    parser.add_argument("--auto-consolidate", action="store_true", help="Allow unlabeled slot publication on idle")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--session-capacity", type=int, default=0, help="Bounded recurrent sessions, zero disables")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prompt")
    mode.add_argument("--serve", action="store_true")
    mode.add_argument("--update-run", action="store_true")
    args = parser.parse_args(argv)
    retention = tuple(read_labels(args.retention_file))
    if args.auto_update_interval and not args.serve:
        parser.error("--auto-update-interval requires --serve")
    if args.auto_consolidate and not args.auto_update_interval:
        parser.error("--auto-consolidate requires --auto-update-interval")
    if (args.update_run or args.auto_update_interval) and not args.checkpoint_dir:
        parser.error("updates require --checkpoint-dir")
    if (args.update_run or (args.auto_update_interval and (not args.auto_consolidate or args.feedback_file))) and not retention:
        parser.error("confirmed updates require a nonempty --retention-file")
    if args.update_run and not args.feedback_file:
        parser.error("--update-run requires --feedback-file")
    if args.feedback_file and not (args.update_run or args.serve):
        parser.error("--feedback-file requires --update-run or --serve")
    options = dict(force_online_write=args.force_online_write, disable_online_write=args.no_write,
                   session_capacity=args.session_capacity, checkpoint_dir=args.checkpoint_dir,
                   retention=retention, auto_update_interval=args.auto_update_interval,
                   auto_consolidate=args.auto_consolidate)
    if args.model_dir:
        runtime = SRGRuntime.from_dir(args.model_dir, device=args.device, **options)
    else:
        from .device_utils import resolve_device
        tok = ByteBPETokenizer(regex_version="v2")
        cfg = SRGConfig.from_preset(args.preset)
        runtime = SRGRuntime(AdharaSRG(cfg).to(resolve_device(args.device)), tok, **options)

    if args.update_run:
        results = []
        for label in read_labels(args.feedback_file):
            runtime.feedback(label)
            results.append(runtime.offline.run())
        print(json.dumps(results))
        return 0 if results and all(r["accepted"] for r in results) else 1
    if args.serve:
        import uvicorn

        for label in read_labels(args.feedback_file):
            runtime.feedback(label)
        uvicorn.run(create_app(runtime), host="127.0.0.1", port=args.port)
    elif args.prompt:
        print(runtime.chat(ChatRequest(message=args.prompt))["reply"])
    else:
        print("Adhara-SRG status:", runtime.status()["anatomy"]["parameters"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
