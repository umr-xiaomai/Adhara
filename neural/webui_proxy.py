"""Transparent HTTP & WebSocket reverse proxy forwarding Open WebUI routes on port 6006.

Allows the single exposed port 6006 to serve:
- /                -> Adhara MiMo-RL style observability dashboard
- /brain           -> Adhara HaloFlux-style 12-layer neural brain visualizer
- /?webui=1        -> Real Open WebUI (proxied from local 127.0.0.1:8080)
- /_app/*, /static/*, /api/config, /api/v1/*, /api/chat/*, /ws/socket.io/*, /c/*, ...
                   -> Transparently proxied (HTTP streaming + WebSocket) to local Open WebUI
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import websockets
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
        "content-encoding",
    }
)


def _filter_headers(headers: Any) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in _HOP_BY_HOP}


async def proxy_http_request(request: Request, upstream_base: str, target_path: str) -> Response:
    base = upstream_base.rstrip("/")
    query = request.url.query
    # Strip our routing switch param before forwarding to Open WebUI
    if query:
        parts = [p for p in query.split("&") if p and not p.startswith("webui=")]
        query = "&".join(parts)
    url = f"{base}{target_path}" + (f"?{query}" if query else "")

    body = await request.body()
    req_headers = _filter_headers(request.headers)

    client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0), follow_redirects=False)
    try:
        upstream_req = client.build_request(
            method=request.method,
            url=url,
            headers=req_headers,
            content=body if body else None,
        )
        upstream_resp = await client.send(upstream_req, stream=True)
    except Exception as exc:
        await client.aclose()
        return Response(
            content=f"Open WebUI upstream ({base}) unavailable: {exc}",
            status_code=502,
            media_type="text/plain",
        )

    resp_headers = _filter_headers(upstream_resp.headers)
    # Allow same-origin iframe embedding inside our port 6006 MiMo dashboard tab
    resp_headers.pop("x-frame-options", None)
    resp_headers.pop("X-Frame-Options", None)

    async def _iter_stream():
        try:
            async for chunk in upstream_resp.aiter_bytes():
                yield chunk
        finally:
            await upstream_resp.aclose()
            await client.aclose()

    return StreamingResponse(
        _iter_stream(),
        status_code=upstream_resp.status_code,
        headers=resp_headers,
        media_type=upstream_resp.headers.get("content-type"),
    )


def mount_openwebui_proxy(app: FastAPI, upstream_base: str = "http://127.0.0.1:8080") -> None:
    """Attach catch-all HTTP and WebSocket proxy routes AFTER all native Adhara routes."""
    ws_base = upstream_base.replace("http://", "ws://").replace("https://", "wss://").rstrip("/")

    @app.websocket("/ws/{ws_path:path}")
    async def proxy_ws(websocket: WebSocket, ws_path: str) -> None:
        await websocket.accept()
        query = websocket.url.query
        target = f"{ws_base}/ws/{ws_path}" + (f"?{query}" if query else "")
        extra_headers = {}
        if "cookie" in websocket.headers:
            extra_headers["cookie"] = websocket.headers["cookie"]
        try:
            async with websockets.connect(target, additional_headers=extra_headers or None, max_size=None) as up_ws:
                async def _c2u() -> None:
                    while True:
                        msg = await websocket.receive()
                        if msg.get("type") == "websocket.disconnect":
                            break
                        if msg.get("text") is not None:
                            await up_ws.send(msg["text"])
                        elif msg.get("bytes") is not None:
                            await up_ws.send(msg["bytes"])

                async def _u2c() -> None:
                    async for data in up_ws:
                        if isinstance(data, str):
                            await websocket.send_text(data)
                        else:
                            await websocket.send_bytes(data)

                t1 = asyncio.create_task(_c2u())
                t2 = asyncio.create_task(_u2c())
                done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
                for p in pending:
                    p.cancel()
                for d in done:
                    _ = d.exception()
        except (WebSocketDisconnect, Exception):
            pass

    @app.api_route(
        "/{full_path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        include_in_schema=False,
    )
    async def proxy_fallback(request: Request, full_path: str) -> Response:
        return await proxy_http_request(request, upstream_base, "/" + full_path)
