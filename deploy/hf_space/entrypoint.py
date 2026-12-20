"""Container entrypoint for Project Adhara Hugging Face / Docker Space.

Downloads an Adhara soul checkpoint using only Python's standard library (urllib.request)
when ADHARA_HF_REPO or ADHARA_MODEL_BASE_URL is configured, then launches neural.serve.
Falls back to an ephemeral tiny live brain demo if no remote checkpoint is configured.
"""

from __future__ import annotations

import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

REQUIRED_FILES = ("soul.pt", "config.json", "tokenizer.json")
OPTIONAL_FILES = ("meta.json",)


def _download(url: str, dst: Path, *, required: bool) -> bool:
    if dst.is_file() and dst.stat().st_size > 0:
        print(f"[hf-space] Using cached {dst.name}", flush=True)
        return True
    req = urllib.request.Request(url, headers={"User-Agent": "HoiLai-Adhara2-Space/1.0"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        print(f"[hf-space] Downloading {url} ...", flush=True)
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
        os.replace(tmp, dst)
        print(f"[hf-space] Saved {dst.name} ({dst.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
        return True
    except urllib.error.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        if not required and exc.code == 404:
            print(f"[hf-space] Optional file not present: {dst.name}", flush=True)
            return False
        raise
    except Exception:
        tmp.unlink(missing_ok=True)
        if not required:
            return False
        raise


def _resolve_base_url() -> str:
    explicit = os.environ.get("ADHARA_MODEL_BASE_URL", "").strip().rstrip("/")
    if explicit:
        return explicit
    repo = os.environ.get("ADHARA_HF_REPO", "").strip().strip("/")
    if not repo:
        return ""
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").strip().rstrip("/")
    revision = os.environ.get("ADHARA_HF_REVISION", "main").strip() or "main"
    return f"{endpoint}/{repo}/resolve/{revision}"


def main() -> None:
    soul_dir = Path(os.environ.get("ADHARA_SOUL_DIR", "/tmp/adhara_soul"))
    soul_dir.mkdir(parents=True, exist_ok=True)

    base_url = _resolve_base_url()
    if base_url:
        for fname in REQUIRED_FILES:
            _download(f"{base_url}/{fname}", soul_dir / fname, required=True)
        for fname in OPTIONAL_FILES:
            _download(f"{base_url}/{fname}", soul_dir / fname, required=False)
    else:
        print(
            "[hf-space] ADHARA_HF_REPO is unset; launching ephemeral live brain demo.",
            flush=True,
        )

    port = os.environ.get("PORT", "7860")
    device = os.environ.get("ADHARA_DEVICE", "cpu")
    dtype = os.environ.get("ADHARA_DTYPE", "fp32")
    preset = os.environ.get("ADHARA_PRESET", "tiny")
    online_steps = os.environ.get("ADHARA_ONLINE_MEMORY_STEPS", "2")

    cmd = [
        sys.executable,
        "-B",
        "-m",
        "neural.serve",
        "--soul-dir",
        str(soul_dir),
        "--preset",
        preset,
        "--host",
        "0.0.0.0",
        "--port",
        port,
        "--device",
        device,
        "--dtype",
        dtype,
        "--online-memory-steps",
        online_steps,
        "--read-only",
        "--auto-sleep-every",
        "0",
        "--auto-save-every",
        "0",
        "--openwebui-upstream",
        "",
    ]
    print(f"[hf-space] Starting: {' '.join(cmd)}", flush=True)
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
