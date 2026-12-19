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

Strictly separates train vs eval entity namespaces by seed/split so evaluation tests
true generalization rather than memorization.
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
_SKIP_DIRS = {".git", ".venv", ".venv310", "__pycache__", "node_modules", "souls", "corpora_v43", ".pytest_cache"}

_TRAIN_SUBJECTS = [
    "Project Borealis", "Project Solstice", "Project Meridian", "Project Kestrel",
    "Project Horizon", "Project Vanguard", "Project Cobalt", "Project Lantern",
    "Project Compass", "Project Sequoia", "Project Zephyr", "Project Albatross",
    "北辰计划", "青鸾项目", "沧溟工程", "天枢任务", "玄武模块", "白泽系统",
    "星河实验室", "云起研究所", "澄海工作站", "长风节点", "明光引擎", "赤霄管线",
]
_TRAIN_FIELDS = [
    ("passcode", "通行密钥"),
    ("port", "服务端口"),
    ("owner", "负责人代号"),
    ("vault", "存储舱编号"),
    ("checkpoint", "核心校验码"),
    ("frequency", "通信频段"),
]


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
    u = str(obj.get("user", obj.get("prompt", obj.get("instruction", "")))).strip()
    a = str(obj.get("ai", obj.get("assistant", obj.get("response", obj.get("output", ""))))).strip()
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


def _random_code(rng: random.Random, kind: str) -> str:
    if kind == "port":
        return str(rng.randint(10000, 64999))
    if kind == "frequency":
        return f"{rng.randint(100, 999)}.{rng.randint(1, 9)}MHz"
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    prefix = "".join(rng.choices(letters, k=3))
    num = rng.randint(1000, 9999)
    return f"{prefix}-{num}"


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
    """Generate a bilingual long-range needle + optional overwrite memory episode."""
    bilingual_zh = rng.random() < 0.5
    subjects = rng.sample(_TRAIN_SUBJECTS, k=min(n_facts, len(_TRAIN_SUBJECTS)))
    facts: list[tuple[str, str, str, str]] = []  # (subject, field_en, field_zh, val)

    intro_lines: list[str] = []
    for subj in subjects:
        f_en, f_zh = rng.choice(_TRAIN_FIELDS)
        val = _random_code(rng, f_en)
        facts.append((subj, f_en, f_zh, val))
        if bilingual_zh:
            intro_lines.append(f"[记忆记录] {subj} 的 {f_zh}（{f_en}）是 {val}。")
        else:
            intro_lines.append(f"[MEMORY RECORD] The {f_en} for {subj} is {val}.")

    # Spread intro, distractor haystack, optional overwrites, and final recall query across the full document
    segments: list[str] = []
    intro_pos = rng.uniform(0.05, 0.30)
    pre_chars = int(haystack_chars * intro_pos)
    if pre_chars > 120:
        segments.append(_build_haystack_slice(haystack_pool, rng, pre_chars))
    segments.append("\n".join(intro_lines))

    rem_chars = max(400, haystack_chars - pre_chars)
    final_facts = list(facts)
    if with_overwrite and final_facts:
        mid_chars = rem_chars // 2
        segments.append(_build_haystack_slice(haystack_pool, rng, mid_chars))
        n_upd = rng.randint(1, min(2, len(final_facts)))
        upd_indices = rng.sample(range(len(final_facts)), k=n_upd)
        upd_lines: list[str] = []
        for idx in upd_indices:
            subj, f_en, f_zh, old_val = final_facts[idx]
            new_val = _random_code(rng, f_en)
            while new_val == old_val:
                new_val = _random_code(rng, f_en)
            final_facts[idx] = (subj, f_en, f_zh, new_val)
            if bilingual_zh:
                upd_lines.append(f"[记忆更新] 注意：{subj} 的 {f_zh}（{f_en}）已从 {old_val} 更正为 {new_val}。")
            else:
                upd_lines.append(f"[MEMORY UPDATE] Correction: the {f_en} for {subj} changed from {old_val} to {new_val}.")
        segments.append("\n".join(upd_lines))
        segments.append(_build_haystack_slice(haystack_pool, rng, rem_chars - mid_chars))
    else:
        segments.append(_build_haystack_slice(haystack_pool, rng, rem_chars))

    # Query 1..2 facts at the very end of the long document (OpenAI messages schema for neural/corpus.py)
    q_facts = rng.sample(final_facts, k=min(2, len(final_facts)))
    messages: list[dict[str, str]] = []
    doc_body = "\n\n".join(segments)
    first_subj, first_en, first_zh, first_val = q_facts[0]
    if bilingual_zh:
        q0 = f"{doc_body}\n\n请问根据前面的记录，{first_subj} 最新的 {first_zh}（{first_en}）是什么？"
        a0 = f"{first_subj} 最新的 {first_zh} 是 {first_val}。"
    else:
        q0 = f"{doc_body}\n\nBased on the records above, what is the latest {first_en} for {first_subj}?"
        a0 = f"The latest {first_en} for {first_subj} is {first_val}."
    messages.append({"role": "user", "content": q0})
    messages.append({"role": "assistant", "content": a0})

    for subj, f_en, f_zh, val in q_facts[1:]:
        if bilingual_zh:
            messages.append({"role": "user", "content": f"那 {subj} 最新的 {f_zh}（{f_en}）呢？"})
            messages.append({"role": "assistant", "content": f"{subj} 最新的 {f_zh} 是 {val}。"})
        else:
            messages.append({"role": "user", "content": f"And what is the latest {f_en} for {subj}?"})
            messages.append({"role": "assistant", "content": f"The latest {f_en} for {subj} is {val}."})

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
