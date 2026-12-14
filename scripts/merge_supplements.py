#!/usr/bin/env python3
"""Fast zero-rebuild merger: audits Codex supplement JSONLs and interleaves them into v3 Stage 1 & Stage 2."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_corpus import CLINICAL_ROLE_RE, POLLUTION_RE

CODE_FENCE_RE = re.compile(r"```|\bdef\s+\w+\s*\(|\bclass\s+\w+\s*[\(:]|#include|SELECT\s+.+\s+FROM", re.IGNORECASE)


def audit_jsonl(path: Path) -> tuple[list[str], dict[str, Any]]:
    if not path.is_file():
        return [], {"exists": False, "raw": 0, "clean": 0, "leaks": 0, "bad_json": 0}
    clean_lines: list[str] = []
    seen: set[str] = set()
    raw_n = 0
    bad_json = 0
    leaks = 0
    turns_sum = 0
    chars_sum = 0
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if not s:
            continue
        raw_n += 1
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            bad_json += 1
            continue
        msgs = obj.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            bad_json += 1
            continue
        ok = True
        norm_msgs: list[dict[str, str]] = []
        for idx, m in enumerate(msgs):
            if not isinstance(m, dict):
                ok = False
                break
            role = str(m.get("role") or "").strip().lower()
            expected = "user" if idx % 2 == 0 else "assistant"
            if role != expected:
                ok = False
                break
            content = str(m.get("content") or "").strip()
            thought = str(m.get("thought") or "").strip()
            if not content:
                ok = False
                break
            if POLLUTION_RE.search(content) or CLINICAL_ROLE_RE.search(content) or CODE_FENCE_RE.search(content):
                leaks += 1
                ok = False
                break
            if thought and (POLLUTION_RE.search(thought) or CLINICAL_ROLE_RE.search(thought) or CODE_FENCE_RE.search(thought)):
                leaks += 1
                ok = False
                break
            item = {"role": role, "content": content}
            if role == "assistant" and thought:
                item["thought"] = thought
            norm_msgs.append(item)
        if not ok or len(norm_msgs) < 2 or norm_msgs[-1]["role"] != "assistant":
            continue
        preview = " ".join(m["content"] for m in norm_msgs)[:220].lower()
        h = hashlib.md5(preview.encode("utf-8", errors="ignore")).hexdigest()[:16]
        if h in seen:
            continue
        seen.add(h)
        turns_sum += len(norm_msgs) // 2
        chars_sum += sum(len(m["content"]) + len(m.get("thought", "")) for m in norm_msgs)
        clean_lines.append(json.dumps({"messages": norm_msgs}, ensure_ascii=False))

    n = max(1, len(clean_lines))
    # Anti-boilerplate / Python-template check: detect if any >=14-char clause repeats in >10% of rows
    clause_doc_freq: dict[str, int] = {}
    for ln in clean_lines:
        obj = json.loads(ln)
        clauses_in_doc: set[str] = set()
        for m in obj["messages"]:
            for piece in re.split(r"[。！？!?.\n]+", m["content"]):
                c = piece.strip()
                if len(c) >= 14:
                    clauses_in_doc.add(c)
        for c in clauses_in_doc:
            clause_doc_freq[c] = clause_doc_freq.get(c, 0) + 1
    top_repeats = sorted(clause_doc_freq.items(), key=lambda kv: kv[1], reverse=True)[:5]
    max_repeat_ratio = (top_repeats[0][1] / n) if (top_repeats and n >= 10) else 0.0
    is_templated = max_repeat_ratio > 0.12

    return ([] if is_templated else clean_lines), {
        "exists": True,
        "raw": raw_n,
        "clean": len(clean_lines),
        "leaks": leaks,
        "bad_json": bad_json,
        "avg_turns": round(turns_sum / n, 1),
        "avg_chars": round(chars_sum / n),
        "max_clause_repeat_pct": round(max_repeat_ratio * 100.0, 1),
        "rejected_as_template": is_templated,
        "top_repeated_clause": top_repeats[0] if top_repeats else None,
    }


def interleave_into_corpus(corpus_path: Path, extra_lines: list[str], *, seed: int = 42, make_gzip: bool = True) -> int:
    if not extra_lines or not corpus_path.is_file():
        return 0
    rng = random.Random(seed)
    rng.shuffle(extra_lines)
    # Count base rows first so we interleave extra lines uniformly throughout the file without blowing RAM
    with corpus_path.open("r", encoding="utf-8") as f:
        base_rows = sum(1 for _ in f)
    step = max(1, base_rows // max(1, len(extra_lines)))
    tmp = corpus_path.with_suffix(".jsonl.merge_tmp")
    extra_idx = 0
    written = 0
    with corpus_path.open("r", encoding="utf-8") as src, tmp.open("w", encoding="utf-8") as dst:
        for i, line in enumerate(src):
            dst.write(line)
            written += 1
            if extra_idx < len(extra_lines) and (i + 1) % step == 0:
                dst.write(extra_lines[extra_idx] + "\n")
                extra_idx += 1
                written += 1
        while extra_idx < len(extra_lines):
            dst.write(extra_lines[extra_idx] + "\n")
            extra_idx += 1
            written += 1
    os.replace(tmp, corpus_path)
    print(f"[MERGED] {corpus_path.name}: +{len(extra_lines):,} interleaved rows -> total={written:,} ({corpus_path.stat().st_size/1024/1024:.1f} MB)", flush=True)
    if make_gzip:
        gz_path = corpus_path.with_suffix(".jsonl.gz")
        with corpus_path.open("rb") as src_b, gzip.open(gz_path, "wb", compresslevel=5) as dst_gz:
            shutil.copyfileobj(src_b, dst_gz, length=1024 * 1024)
        print(f"[GZIP] {gz_path.name}: {gz_path.stat().st_size/1024/1024:.1f} MB", flush=True)
    return len(extra_lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Audit and interleave Codex supplement JSONLs into v3 corpora.")
    p.add_argument("--corpora-dir", default=os.environ.get("ADHARA_CORPORA_DIR", "./corpora"))
    p.add_argument("--no-gzip", action="store_true")
    args = p.parse_args()

    cdir = Path(args.corpora_dir)
    sdir = cdir / "synthetic"
    specs = [
        ("codex_supplement_long_multiturn_4k.jsonl", 10, 18),
        ("codex_supplement_live_learning.jsonl", 8, 12),
        ("codex_supplement_deep_empathy.jsonl", 8, 10),
    ]
    s1_extra: list[str] = []
    s2_extra: list[str] = []
    for fname, mul_s1, mul_s2 in specs:
        clean, stats = audit_jsonl(sdir / fname)
        print(f"[AUDIT] {fname}: {stats}", flush=True)
        if clean:
            s1_extra.extend(clean * mul_s1)
            s2_extra.extend(clean * mul_s2)

    if not s1_extra and not s2_extra:
        print("[INFO] No Codex supplement files found yet.", flush=True)
        return

    interleave_into_corpus(cdir / "stage1_fluency_multiturn.jsonl", s1_extra, seed=301, make_gzip=not args.no_gzip)
    interleave_into_corpus(cdir / "stage2_logic_street_smart.jsonl", s2_extra, seed=302, make_gzip=not args.no_gzip)
    print("[DONE] Codex supplements audited and merged cleanly!", flush=True)


if __name__ == "__main__":
    main()
