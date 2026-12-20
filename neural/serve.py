"""History-free, zero-regex CLI and FastAPI runtime for Adhara-SRG."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from .audit import anatomy_report
from .config import SRGConfig
from .model import AdharaSRG
from .tokenizer import ByteBPETokenizer


class ChatRequest(BaseModel):
    message: str
    max_new_tokens: int = 96
    temperature: float = 0.0
    allow_write: bool = True
    autonomous_think: bool = False
    steps_override: int | None = None


class SRGRuntime:
    """History-free neural runtime backed strictly by portable Adhara-SRG weights."""

    def __init__(self, model: AdharaSRG, tokenizer: ByteBPETokenizer) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model.eval()

    @classmethod
    def from_dir(cls, model_dir: str | Path, *, device: str = "auto") -> SRGRuntime:
        from .device_utils import resolve_device

        dev = resolve_device(device)
        model, tok = AdharaSRG.load_checkpoint(model_dir, device=dev)
        return cls(model, tok)

    def chat(self, req: ChatRequest) -> dict[str, Any]:
        return self.model.reply(
            self.tokenizer,
            req.message,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            allow_write=req.allow_write,
            autonomous_think=req.autonomous_think,
            steps_override=req.steps_override,
        )

    def status(self) -> dict[str, Any]:
        return {
            "architecture": "Adhara-SRG (Self-Routing Graph)",
            "preset": self.model.config.preset_name,
            "anatomy": anatomy_report(self.model),
        }


def create_app(runtime: SRGRuntime) -> FastAPI:
    app = FastAPI(title="Adhara-SRG Runtime", version="3.0.0")

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        return runtime.status()

    @app.post("/api/chat")
    def post_chat(req: ChatRequest) -> dict[str, Any]:
        return runtime.chat(req)

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Adhara-SRG history-free CLI / server")
    parser.add_argument("--model-dir", type=str, default="", help="Path to portable checkpoint directory")
    parser.add_argument("--preset", type=str, default="tiny", help="Fresh preset when --model-dir is omitted")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--prompt", type=str, default="", help="Single-shot history-free prompt")
    parser.add_argument("--no-write", action="store_true", help="Disable online writable-slot updates")
    args = parser.parse_args(argv)

    if args.model_dir:
        runtime = SRGRuntime.from_dir(args.model_dir, device=args.device)
    else:
        cfg = SRGConfig.from_preset(args.preset)
        tok = ByteBPETokenizer(regex_version="v2")
        runtime = SRGRuntime(AdharaSRG(cfg), tok)

    if args.prompt:
        res = runtime.chat(ChatRequest(message=args.prompt, allow_write=not args.no_write))
        print(res["reply"])
        return 0

    print("Adhara-SRG status:", runtime.status()["anatomy"]["parameters"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
