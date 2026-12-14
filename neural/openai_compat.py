"""OpenAI-compatible /v1 API router for Project Adhara v4.1 (Open WebUI native backend).

Exposes ONE unified model (`adhara`):
- GET  /v1/models             -> [adhara]
- POST /v1/chat/completions   -> standard JSON & SSE streaming.
                                 Adhara herself autonomously decides whether to pause and
                                 think (<MEM>) before answering or answer directly (<AI>);
                                 when she chooses to think, <think>...</think> is emitted so
                                 Open WebUI folds her inner thought cleanly.

Automatically detects Open WebUI background housekeeping tasks (e.g. auto-title / follow-up
prompts starting with "### Task:") and runs them with memorize=False so housekeeping prompts
never pollute Adhara's live VRAM dynamic weights.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field


MODEL_ID = "adhara"


class OpenAIMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: Any = ""


class OpenAIChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = MODEL_ID
    messages: list[OpenAIMessage] = Field(min_length=1)
    temperature: float | None = Field(default=0.55, ge=0.0, le=2.0)
    top_p: float | None = Field(default=0.85, gt=0.0, le=1.0)
    max_tokens: int | None = Field(default=256, ge=1, le=2048)
    stream: bool = False
    user: str | None = Field(default=None, max_length=128)


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(parts).strip()
    return str(content or "").strip()


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def _strip_think(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text).strip()


def _extract_recent_turns(
    messages: list[OpenAIMessage],
    *,
    last_user_idx: int,
    max_turns: int = 2,
    max_chars: int = 180,
) -> list[tuple[str, str]]:
    """Extract at most the last 2 completed (user, assistant) pairs as minimal working-memory echo."""
    pairs: list[tuple[str, str]] = []
    pending_u: str | None = None
    for idx in range(last_user_idx):
        role = messages[idx].role.lower()
        txt = _extract_text(messages[idx].content)
        if not txt:
            continue
        if role == "user":
            pending_u = txt[:max_chars]
        elif role == "assistant" and pending_u is not None:
            cleaned_a = _strip_think(txt)[:max_chars]
            if cleaned_a:
                pairs.append((pending_u, cleaned_a))
            pending_u = None
    return pairs[-max_turns:]


def _is_webui_housekeeping(text: str) -> bool:
    """Detect Open WebUI internal title/tag/follow-up prompts so they don't write to live memory."""
    low = text.lstrip().lower()
    return (
        low.startswith("### task:")
        or "generate a concise, 3-5 word title" in low
        or "suggest 3-5 relevant follow-up" in low
        or "generate 1-3 broad tags" in low
    )


def create_openai_router(
    chat_fn: Callable[..., dict[str, Any]],
    *,
    is_ready_fn: Callable[[], bool] | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/v1", tags=["openai-compat"])

    @router.get("/models")
    async def list_models() -> dict[str, Any]:
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {
                    "id": MODEL_ID,
                    "object": "model",
                    "created": now,
                    "owned_by": "project-adhara",
                },
            ],
        }

    sig_params = inspect.signature(chat_fn).parameters
    supports_recent_turns = "recent_turns" in sig_params
    supports_stream_cb = "on_stream_event" in sig_params
    supports_user_id = "user_id" in sig_params

    @router.post("/chat/completions")
    async def chat_completions(req: OpenAIChatRequest, request: Request) -> Any:
        if is_ready_fn is not None and not is_ready_fn():
            raise HTTPException(
                status_code=503,
                detail="Adhara checkpoint is not ready yet; wait for first soul.pt save.",
            )

        resolved_user_id = (
            request.headers.get("x-openwebui-user-id")
            or request.headers.get("x-adhara-user-id")
            or request.headers.get("x-user-id")
            or req.user
            or "default"
        ).strip() or "default"

        user_text = ""
        last_user_idx = len(req.messages) - 1
        for idx in range(len(req.messages) - 1, -1, -1):
            if req.messages[idx].role.lower() == "user":
                cand = _extract_text(req.messages[idx].content)
                if cand:
                    user_text = cand
                    last_user_idx = idx
                    break
        if not user_text:
            user_text = _extract_text(req.messages[-1].content)
        if not user_text:
            raise HTTPException(status_code=400, detail="empty user message")

        housekeeping = _is_webui_housekeeping(user_text)
        # Single unified model: Adhara herself autonomously chooses whether to think (<MEM>) or answer directly (<AI>)
        think_mode = False if housekeeping else "auto"
        memorize = not housekeeping
        max_new = min(1024, int(req.max_tokens or 384))
        if housekeeping:
            max_new = min(64, max_new)
        temp = float(req.temperature if req.temperature is not None else 0.55)
        top_p = float(req.top_p if req.top_p is not None else 0.85)
        recent_turns = (
            []
            if housekeeping
            else _extract_recent_turns(req.messages, last_user_idx=last_user_idx, max_turns=48, max_chars=2400)
        )

        call_kwargs: dict[str, Any] = {
            "text": user_text,
            "max_new_tokens": max_new,
            "max_think_tokens": 224,
            "temperature": temp,
            "top_p": top_p,
            "memorize": memorize,
            "think": think_mode,
        }
        if supports_recent_turns:
            call_kwargs["recent_turns"] = recent_turns
        if supports_user_id:
            call_kwargs["user_id"] = resolved_user_id

        completion_id = f"chatcmpl-{uuid4().hex[:16]}"
        created = int(time.time())
        prompt_tokens = max(1, len(user_text) // 2)

        if not req.stream:
            try:
                result = await asyncio.to_thread(chat_fn, **call_kwargs)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc

            chose_to_think = bool(result.get("chose_to_think", False))
            thought = str(result.get("thought") or "").strip()
            reply = str(result.get("reply") or "").strip()
            if chose_to_think and thought:
                full_content = f"<think>\n{thought}\n</think>\n{reply}"
            else:
                full_content = reply

            comp_tokens = int(result.get("tokens_generated", 0)) + int(result.get("thought_tokens", 0))
            return {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": MODEL_ID,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": full_content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "total_tokens": prompt_tokens + comp_tokens,
                },
            }

        # True token-by-token live SSE streaming when chat_fn supports on_stream_event
        if supports_stream_cb:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

            def _emit(ev: dict[str, Any]) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, ev)

            async def _worker() -> None:
                try:
                    await asyncio.to_thread(chat_fn, on_stream_event=_emit, **call_kwargs)
                    loop.call_soon_threadsafe(queue.put_nowait, {"type": "_done"})
                except Exception as exc:
                    loop.call_soon_threadsafe(queue.put_nowait, {"type": "_error", "error": str(exc)})

            worker_task = asyncio.create_task(_worker())

            async def _live_sse():
                first_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"

                def _chunk_sse(piece: str) -> str:
                    c = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                    }
                    return f"data: {json.dumps(c, ensure_ascii=False)}\n\n"

                think_pending = False
                think_opened = False
                try:
                    while True:
                        ev = await queue.get()
                        etype = ev.get("type")
                        if etype == "think_start":
                            think_pending = True
                        elif etype == "think_delta":
                            txt = str(ev.get("text") or "")
                            if txt:
                                if think_pending and not think_opened:
                                    yield _chunk_sse("<think>\n")
                                    think_opened = True
                                    think_pending = False
                                yield _chunk_sse(txt)
                        elif etype == "think_end":
                            think_pending = False
                            if think_opened:
                                yield _chunk_sse("\n</think>\n")
                                think_opened = False
                        elif etype == "reply_delta":
                            think_pending = False
                            if think_opened:
                                yield _chunk_sse("\n</think>\n")
                                think_opened = False
                            txt = str(ev.get("text") or "")
                            if txt:
                                yield _chunk_sse(txt)
                        elif etype == "_error":
                            break
                        elif etype == "_done":
                            if think_opened:
                                yield _chunk_sse("\n</think>\n")
                                think_opened = False
                            break
                finally:
                    if not worker_task.done():
                        await worker_task

                final_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_live_sse(), media_type="text/event-stream")

        # Backwards-compatible fallback if a custom chat_fn doesn't expose on_stream_event
        try:
            result = await asyncio.to_thread(chat_fn, **call_kwargs)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        chose_to_think = bool(result.get("chose_to_think", False))
        thought = str(result.get("thought") or "").strip()
        reply = str(result.get("reply") or "").strip()
        full_content = f"<think>\n{thought}\n</think>\n{reply}" if (chose_to_think and thought) else reply

        async def _sse_stream():
            first_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": MODEL_ID,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"

            step = 4
            for i in range(0, len(full_content), step):
                piece = full_content[i : i + step]
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.008)

            final_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": MODEL_ID,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_sse_stream(), media_type="text/event-stream")

    return router
