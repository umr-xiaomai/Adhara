"""Multi-format corpus loader for Adhara-SRG.

Reads standard open-source AI training datasets directly without external wrappers:
- JSONL / JSON arrays: q/a, question/answer, Alpaca/Belle (instruction/input/output),
  OpenAI messages, ShareGPT conversations, structured fact, plain text
- Plain .txt / .md reading files (including Q:/A: blocks or continuous prose)
- Whole directories scanned recursively
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from .config import BOS_ID, EOS_ID
from .tokenizer import ByteBPETokenizer

def _dialogue_lines(text: str):
    role = None
    lines = []
    for line in text.splitlines():
        head, sep, body = line.partition(":")
        if sep and head in {"Human", "Assistant"}:
            if role:
                yield role, "\n".join(lines).strip()
            role, lines = head.lower(), [body]
        else:
            lines.append(line)
    if role:
        yield role, "\n".join(lines).strip()


@dataclass(slots=True)
class CorpusSample:
    """Normalized training sample ready for scratch BPE training or LM sequence packing."""

    kind: str  # "turns" | "text"
    turns: list[tuple[str, str] | tuple[str, str | None, str]]
    text: str = ""
    mood: float = 0.0

    def raw_texts(self) -> list[str]:
        if self.kind == "turns":
            out: list[str] = []
            for turn in self.turns:
                for piece in turn:
                    if piece:
                        out.append(piece)
            return out
        return [self.text] if self.text else []

    def encode(self, tokenizer: ByteBPETokenizer) -> list[int]:
        if self.kind == "turns" and self.turns:
            if len(self.turns) == 1:
                t = self.turns[0]
                if len(t) == 3:
                    u, th, a = t
                    return tokenizer.encode_chat_turn(u, a, thought_text=th, add_bos=True, add_eos=True)
                u, a = t
                return tokenizer.encode_chat_turn(u, a, add_bos=True, add_eos=True)
            return tokenizer.encode_multi_turn(self.turns)
        if self.text:
            return [BOS_ID, *tokenizer.encode(self.text, allow_special=False), EOS_ID]
        return []


def normalize_record(item: Mapping[str, Any]) -> list[CorpusSample]:
    """Normalize a single JSON object from any standard dataset schema."""
    mood = max(-1.0, min(1.0, float(item.get("mood", 0.0) or 0.0)))
    kind = str(item.get("type", "")).strip().lower()

    if kind == "fact":
        subj = str(item.get("subject") or "").strip()
        prop = str(item.get("property") or "").strip()
        res = str(item.get("result") or "").strip()
        if subj and res:
            line = f"{subj} {prop} {res}".strip() if prop else f"{subj} -> {res}"
            return [CorpusSample(kind="text", turns=[], text=line, mood=mood)]
        return []

    if isinstance(item.get("messages"), list):
        turns: list[tuple[str, str] | tuple[str, str | None, str]] = []
        pending_u: str | None = None
        for msg in item["messages"]:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").lower()
            content = str(msg.get("content") or "").strip()
            thought = str(msg.get("thought") or msg.get("thinking") or "").strip() or None
            if not content:
                continue
            if role in {"user", "human"}:
                pending_u = content
            elif role in {"assistant", "ai", "gpt", "model"} and pending_u is not None:
                turns.append((pending_u, thought, content) if thought else (pending_u, content))
                pending_u = None
        return [CorpusSample(kind="turns", turns=turns, mood=mood)] if turns else []

    if isinstance(item.get("conversations"), list):
        turns = []
        pending_u = None
        for turn in item["conversations"]:
            if not isinstance(turn, Mapping):
                continue
            sender = str(turn.get("from") or turn.get("role") or "").lower()
            content = str(turn.get("value") or turn.get("content") or "").strip()
            if not content:
                continue
            if sender in {"human", "user"}:
                pending_u = content
            elif sender in {"gpt", "assistant", "ai", "bot"} and pending_u is not None:
                turns.append((pending_u, content))
                pending_u = None
        return [CorpusSample(kind="turns", turns=turns, mood=mood)] if turns else []

    if "instruction" in item and "output" in item:
        inst = str(item.get("instruction") or "").strip()
        extra = str(item.get("input") or "").strip()
        a = str(item.get("output") or "").strip()
        # Handle Belle-style multi-turn strings embedded in "instruction": "Human: ...\nAssistant: ...\nHuman: ..."
        if inst.startswith("Human:") and "\nAssistant:" in inst and a:
            turns = []
            pending_u = None
            for role, val in _dialogue_lines(inst):
                if role == "human" and val:
                    pending_u = val
                elif role == "assistant" and val and pending_u is not None:
                    turns.append((pending_u, val))
                    pending_u = None
            if pending_u is not None:
                turns.append((pending_u, a))
            if turns:
                return [CorpusSample(kind="turns", turns=turns, mood=mood)]
        u = f"{inst}\n{extra}".strip() if extra else inst
        thought = str(item.get("thought") or item.get("thinking") or item.get("reasoning") or "").strip() or None
        if u and a:
            t = (u, thought, a) if thought else (u, a)
            return [CorpusSample(kind="turns", turns=[t], mood=mood)]
        return []

    # Firefly format: {"input": "...", "target": "..."}
    if "input" in item and "target" in item:
        u = str(item.get("input") or "").strip()
        a = str(item.get("target") or "").strip()
        if u and a:
            return [CorpusSample(kind="turns", turns=[(u, a)], mood=mood)]
        return []

    # Direct QA format (q/a, question/answer, prompt/response) with optional thought/thinking
    q = item.get("q") or item.get("question") or item.get("prompt")
    a = item.get("a") or item.get("answer") or item.get("response")
    if isinstance(q, str) and isinstance(a, str):
        u_s, a_s = q.strip(), a.strip()
        thought = str(item.get("thought") or item.get("thinking") or item.get("reasoning") or "").strip() or None
        if u_s and a_s:
            t = (u_s, thought, a_s) if thought else (u_s, a_s)
            return [CorpusSample(kind="turns", turns=[t], mood=mood)]
        return []

    text = item.get("text") or item.get("content") or item.get("completion")
    if isinstance(text, str) and text.strip():
        return [CorpusSample(kind="text", turns=[], text=text.strip(), mood=mood)]
    return []


@cache
def _corpus_roles() -> tuple[set[str], set[str]]:
    """Load optional localized input labels only while parsing training text."""
    path = Path(__file__).resolve().parents[1] / "config" / "corpus_roles.json"
    aliases = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return ({"q", "user", "human", *aliases.get("question", [])},
            {"a", "ai", "assistant", "gpt", *aliases.get("answer", [])})


def parse_raw_text(raw_text: str) -> list[CorpusSample]:
    """Parse JSONL, JSON array, Q:/A: blocks, or plain reading paragraphs."""
    stripped = raw_text.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        try:
            arr = json.loads(stripped)
            if isinstance(arr, list):
                out: list[CorpusSample] = []
                for entry in arr:
                    if isinstance(entry, Mapping):
                        out.extend(normalize_record(entry))
                return out
        except ValueError:
            pass

    samples: list[CorpusSample] = []
    pending_q: str | None = None
    para_lines: list[str] = []

    def _flush_para() -> None:
        if para_lines:
            joined = "\n".join(para_lines).strip()
            if joined:
                samples.append(CorpusSample(kind="text", turns=[], text=joined))
            para_lines.clear()

    question_roles, answer_roles = _corpus_roles()
    for line in stripped.splitlines():
        s = line.strip()
        if not s:
            _flush_para()
            continue
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, Mapping):
                    _flush_para()
                    pending_q = None
                    samples.extend(normalize_record(obj))
                    continue
            except ValueError:
                pass
        pos = next((i for i, ch in enumerate(s) if ch in ":："), len(s))
        head, sep, body = s[:pos], s[pos:pos + 1], s[pos + 1:]
        role = head.strip().casefold() if sep and body.strip() else ""
        if role in question_roles:
            _flush_para()
            pending_q = body.strip()
            continue
        if role in answer_roles and pending_q is not None:
            ans = body.strip()
            if ans:
                samples.append(CorpusSample(kind="turns", turns=[(pending_q, ans)]))
            pending_q = None
            continue
        pending_q = None
        para_lines.append(s)
    _flush_para()
    return samples


def iter_corpus_files(paths: Sequence[str | Path]) -> list[Path]:
    """Expand files and directories into sorted corpus file paths."""
    allowed = {".jsonl", ".json", ".txt", ".md"}
    found: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in allowed:
                    found.append(child)
    return found


def iter_corpus_samples(
    paths: Sequence[str | Path],
    *,
    max_samples: int | None = None,
) -> Iterator[CorpusSample]:
    """Stream normalized CorpusSample objects from files/directories."""
    yielded = 0
    for file_path in iter_corpus_files(paths):
        suffix = file_path.suffix.lower()
        if suffix == ".jsonl":
            with file_path.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except ValueError:
                        continue
                    if isinstance(obj, Mapping):
                        for sample in normalize_record(obj):
                            yield sample
                            yielded += 1
                            if max_samples is not None and yielded >= max_samples:
                                return
        elif suffix == ".json":
            try:
                data = json.loads(file_path.read_text(encoding="utf-8", errors="ignore"))
            except ValueError:
                continue
            entries = data if isinstance(data, list) else ([data] if isinstance(data, Mapping) else [])
            for entry in entries:
                if isinstance(entry, Mapping):
                    for sample in normalize_record(entry):
                        yield sample
                        yielded += 1
                        if max_samples is not None and yielded >= max_samples:
                            return
        else:
            raw = file_path.read_text(encoding="utf-8", errors="ignore")
            for sample in parse_raw_text(raw):
                yield sample
                yielded += 1
                if max_samples is not None and yielded >= max_samples:
                    return
