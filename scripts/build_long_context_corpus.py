"""Build genuine long-context + associative-memory training corpora for Adhara2.5.

Combines three complementary data streams into clean JSONL outputs (e.g.
``corpora/adhara25_longctx``):
1. Naturally long multi-turn & reasoning documents filtered from existing bilingual
   JSONL / JSONL.GZ corpora.
2. Whole-repository multi-file code documents (concatenated with explicit file headers)
   for genuine cross-file symbol resolution at 4K-32K lengths.
3. Natural-haystack Long-Range Needle-in-a-Haystack & Repeated-Overwrite Memory episodes
   (using authentic corpus paragraphs as distractor haystacks between fact introductions,
   subsequent overwrites, and final recall queries) — directly teaching both
   Block-Sparse Retrieval Attention and Context-Dropout Gated DeltaNet fast weights.

Training bindings use fresh symbolic identifiers, independent of the evaluation file.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import statistics
from pathlib import Path
from typing import Any, Iterator

_CODE_EXTS = {".py", ".md", ".sh", ".json", ".yaml", ".yml", ".toml"}
_SKIP_DIRS = {".git", ".venv", ".venv310", "__pycache__", "node_modules", "souls", "corpora_v43", ".pytest_cache", "evaluation", "work", "runs", "tests"}

def _open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return path.open("r", encoding="utf-8", errors="ignore")


def _extract_text_from_obj(obj: Any) -> str:
    if isinstance(obj, str):
        return obj.strip()
    if not isinstance(obj, dict):
        return ""
    if isinstance(obj.get("text"), str) and obj["text"].strip():
        return obj["text"].strip()
    if isinstance(obj.get("messages"), list):
        parts: list[str] = []
        for m in obj["messages"]:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).strip().lower()
            content = str(m.get("content", "")).strip()
            if not content:
                continue
            if role == "user":
                parts.append(f"User: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")
            elif role == "system":
                parts.append(f"System: {content}")
            else:
                parts.append(content)
        return "\n".join(parts).strip()
    if isinstance(obj.get("turns"), list):
        parts = []
        for t in obj["turns"]:
            if isinstance(t, dict):
                u = str(t.get("user", "")).strip()
                a = str(t.get("ai", t.get("assistant", ""))).strip()
                if u:
                    parts.append(f"User: {u}")
                if a:
                    parts.append(f"Assistant: {a}")
        return "\n".join(parts).strip()
    u = str(obj.get("user", obj.get("prompt", obj.get("instruction", obj.get("q", ""))))).strip()
    a = str(obj.get("ai", obj.get("assistant", obj.get("response", obj.get("output", obj.get("a", "")))))).strip()
    if u and a:
        return f"User: {u}\nAssistant: {a}"
    return (u or a).strip()


def _iter_source_docs(paths: list[Path], max_docs_per_file: int) -> Iterator[str]:
    for p in paths:
        if not p.is_file():
            continue
        count = 0
        if p.suffix.lower() == ".json":
            try:
                data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue
            items = data if isinstance(data, list) else [data]
            for obj in items:
                txt = _extract_text_from_obj(obj)
                if len(txt) >= 120:
                    yield txt
                    count += 1
                    if count >= max_docs_per_file:
                        break
            continue
        with _open_text(p) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    obj = line
                txt = _extract_text_from_obj(obj)
                if len(txt) >= 120:
                    yield txt
                    count += 1
                    if count >= max_docs_per_file:
                        break


def _collect_repo_code_docs(repo_dirs: list[Path], *, target_chars: int = 18000) -> list[str]:
    """Pack whole-repository source files chronologically into long multi-file code documents."""
    docs: list[str] = []
    for root in repo_dirs:
        if not root.is_dir():
            continue
        files: list[Path] = []
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            if any(part in _SKIP_DIRS for part in p.parts):
                continue
            if p.suffix.lower() not in _CODE_EXTS:
                continue
            try:
                if p.stat().st_size > 200_000 or p.stat().st_size < 100:
                    continue
            except OSError:
                continue
            files.append(p)

        buf: list[str] = []
        buf_len = 0
        for f in files:
            rel = str(f.relative_to(root)).replace("\\", "/")
            try:
                body = f.read_text(encoding="utf-8", errors="ignore").strip()
            except Exception:
                continue
            if not body:
                continue
            chunk = f"# === FILE: {rel} ===\n{body}\n"
            if buf and buf_len + len(chunk) > target_chars:
                docs.append("\n".join(buf))
                buf = []
                buf_len = 0
            buf.append(chunk)
            buf_len += len(chunk)
        if buf:
            docs.append("\n".join(buf))
    return docs


def _build_haystack_slice(pool: list[str], rng: random.Random, target_chars: int) -> str:
    chunks: list[str] = []
    cur = 0
    while cur < target_chars and pool:
        s = pool[rng.randrange(len(pool))]
        chunks.append(s)
        cur += len(s) + 2
    joined = "\n\n".join(chunks)
    return joined[:target_chars]


def _make_memory_episode(
    haystack_pool: list[str],
    rng: random.Random,
    *,
    haystack_chars: int,
    n_facts: int,
    with_overwrite: bool,
) -> dict[str, Any]:
    """Mix random key/value assignments with externally supplied paragraphs."""
    if not haystack_pool or n_facts < 1:
        raise ValueError("a nonempty document pool and positive fact count are required")
    keys = rng.sample(range(100000, 1000000), n_facts)
    values = rng.sample(range(1000000, 10000000), n_facts + min(2, n_facts))
    facts = {str(k): str(v) for k, v in zip(keys, values)}
    intro_lines = [f"{k}={v}" for k, v in facts.items()]

    # Spread intro, distractor haystack, optional overwrites, and final recall query across the full document
    segments: list[str] = []
    intro_pos = rng.uniform(0.05, 0.30)
    pre_chars = int(haystack_chars * intro_pos)
    if pre_chars > 120:
        segments.append(_build_haystack_slice(haystack_pool, rng, pre_chars))
    segments.append("\n".join(intro_lines))

    rem_chars = max(400, haystack_chars - pre_chars)
    changed = []
    if with_overwrite:
        mid = rem_chars // 2
        segments.append(_build_haystack_slice(haystack_pool, rng, mid))
        changed = rng.sample(list(facts), rng.randint(1, min(2, len(facts))))
        for key in changed:
            facts[key] = str(values.pop())
            segments.append(f"{key}={facts[key]}")
        rem_chars -= mid
    segments.append(_build_haystack_slice(haystack_pool, rng, rem_chars))

    # Include at least one overwritten key whenever an update was requested.
    questions = changed + rng.sample([k for k in facts if k not in changed], len(facts) - len(changed))
    messages: list[dict[str, str]] = []
    for key in questions[:2]:
        prefix = "\n\n".join(segments) + "\n\n" if not messages else ""
        messages.append({"role": "user", "content": prefix + key + "?"})
        messages.append({"role": "assistant", "content": facts[key]})

    return {"messages": messages, "source": "longctx_needle_overwrite" if with_overwrite else "longctx_needle"}


def build_long_context_corpus(
    *,
    source_files: list[Path],
    repo_dirs: list[Path],
    out_dir: Path,
    max_raw_docs_per_file: int = 40000,
    target_long_docs: int = 8000,
    target_needle_episodes: int = 4000,
    min_haystack_chars: int = 1800,
    max_haystack_chars: int = 18000,
    seed: int = 2026,
) -> dict[str, Any]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_docs: list[str] = []
    for txt in _iter_source_docs(source_files, max_raw_docs_per_file):
        raw_docs.append(txt)
    if not raw_docs:
        raise RuntimeError(f"No valid source documents found in {source_files}")

    # Split naturally long docs (>=1600 chars) and short/medium prose pool for authentic haystacks
    long_prose = [d for d in raw_docs if len(d) >= 1600]
    haystack_pool = [d for d in raw_docs if 200 <= len(d) <= 2200]
    if not haystack_pool:
        haystack_pool = raw_docs

    # Pack groups of related medium docs into 4K-16K multi-section long documents if needed
    rng.shuffle(long_prose)
    selected_long: list[dict[str, Any]] = [
        {"text": d, "source": "natural_long_doc"} for d in long_prose[:target_long_docs]
    ]
    if len(selected_long) < target_long_docs:
        need = target_long_docs - len(selected_long)
        for _ in range(need):
            tgt_len = rng.randint(4000, 14000)
            packed = _build_haystack_slice(haystack_pool, rng, tgt_len)
            selected_long.append({"text": packed, "source": "packed_long_prose"})

    code_docs = [
        {"text": d, "source": "repo_code_long"} for d in _collect_repo_code_docs(repo_dirs, target_chars=18000)
    ]

    needle_docs: list[dict[str, Any]] = []
    for i in range(target_needle_episodes):
        # Log-uniform length distribution spanning short -> 16K+ long-range dependencies
        frac = (i % 10) / 9.0
        h_chars = int(min_haystack_chars + (max_haystack_chars - min_haystack_chars) * (frac ** 1.4))
        h_chars = max(min_haystack_chars, min(max_haystack_chars, int(h_chars * rng.uniform(0.85, 1.15))))
        ep = _make_memory_episode(
            haystack_pool,
            rng,
            haystack_chars=h_chars,
            n_facts=rng.randint(2, 4),
            with_overwrite=(i % 2 == 1),
        )
        needle_docs.append(ep)

    all_records = selected_long + code_docs * 3 + needle_docs
    rng.shuffle(all_records)

    out_jsonl = out_dir / "adhara25_longctx_mix.jsonl"
    lengths: list[int] = []
    by_source: dict[str, int] = {}
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for rec in all_records:
            src = str(rec.get("source", "unknown"))
            by_source[src] = by_source.get(src, 0) + 1
            if "text" in rec:
                lengths.append(len(rec["text"]))
            elif "messages" in rec:
                lengths.append(sum(len(m.get("content", "")) for m in rec["messages"]))
            elif "turns" in rec:
                lengths.append(sum(len(t.get("user", "")) + len(t.get("ai", "")) for t in rec["turns"]))
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    lengths.sort()
    n = len(lengths)
    stats = {
        "output_jsonl": str(out_jsonl),
        "total_records": n,
        "total_chars": sum(lengths),
        "size_mb": round(out_jsonl.stat().st_size / (1024 * 1024), 2),
        "p50_chars": lengths[n // 2] if n else 0,
        "p90_chars": lengths[int(n * 0.90)] if n else 0,
        "p99_chars": lengths[int(n * 0.99)] if n else 0,
        "max_chars": lengths[-1] if n else 0,
        "mean_chars": round(statistics.mean(lengths), 1) if n else 0.0,
        "by_source": by_source,
    }
    (out_dir / "corpus_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description="Build genuine long-context + memory-overwrite corpus for Adhara2.5.")
    p.add_argument("--sources", nargs="+", required=True, help="Source .jsonl/.jsonl.gz/.json files.")
    p.add_argument("--repos", nargs="*", default=[], help="Optional repository directories for whole-repo code docs.")
    p.add_argument("--out-dir", required=True, help="Output directory (e.g. corpora/adhara25_longctx).")
    p.add_argument("--max-raw-per-file", type=int, default=40000)
    p.add_argument("--long-docs", type=int, default=8000)
    p.add_argument("--needle-episodes", type=int, default=4000)
    p.add_argument("--min-haystack-chars", type=int, default=1800)
    p.add_argument("--max-haystack-chars", type=int, default=18000)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    stats = build_long_context_corpus(
        source_files=[Path(s) for s in args.sources],
        repo_dirs=[Path(r) for r in args.repos],
        out_dir=Path(args.out_dir),
        max_raw_docs_per_file=args.max_raw_per_file,
        target_long_docs=args.long_docs,
        target_needle_episodes=args.needle_episodes,
        min_haystack_chars=args.min_haystack_chars,
        max_haystack_chars=args.max_haystack_chars,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
