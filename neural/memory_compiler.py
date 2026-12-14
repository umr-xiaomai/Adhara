"""Native Neural Memory Compiler for Project Adhara v4.2.

Translates arbitrary plain-language facts, user preferences, or chat utterances into
Adhara-native multi-angle <USER> / <MEM> / <AI> dialogue memory traces so that
`memorize_online` (and optional slow-wave sleep consolidation) absorbs the memory
far more reliably than raw unstructured sentences—with ZERO external LLM calls.

All language-specific phrasing templates are loaded dynamically from
`config/memory_compiler_templates.json`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DEFAULT_TEMPLATES_PATH = Path(__file__).resolve().parents[1] / "config" / "memory_compiler_templates.json"
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _detect_lang(text: str) -> str:
    return "zh" if _CJK_RE.search(text) else "en"


def _render_template(tmpl: str, ctx: dict[str, str]) -> str:
    out = tmpl
    for k, v in ctx.items():
        out = out.replace("{" + k + "}", v)
    return out.strip()


class MemoryCompiler:
    """Data-driven translator turning plain user memories into Adhara-native neural traces."""

    def __init__(self, templates_path: Path = DEFAULT_TEMPLATES_PATH) -> None:
        self.templates_path = Path(templates_path)
        self._clause_re: re.Pattern[str] = re.compile(r"[.!?;\\n]+")
        self._rules: list[tuple[str, str, re.Pattern[str], list[dict[str, str]]]] = []
        self._fallback: dict[str, list[dict[str, str]]] = {
            "en": [
                {
                    "q": "Remember: {raw}",
                    "thought": "Important user memory to retain: {raw}.",
                    "a": "Remembered: {raw}.",
                }
            ]
        }
        self._load()

    def _load(self) -> None:
        if not self.templates_path.is_file():
            return
        data = json.loads(self.templates_path.read_text(encoding="utf-8"))
        split_pat = data.get("clause_split_regex")
        if isinstance(split_pat, str) and split_pat:
            self._clause_re = re.compile(split_pat, re.IGNORECASE)
        rules_out = []
        for rule in data.get("rules") or []:
            if not isinstance(rule, dict):
                continue
            pat = str(rule.get("pattern") or "")
            traces = rule.get("traces") or []
            if not pat or not isinstance(traces, list):
                continue
            rules_out.append(
                (
                    str(rule.get("id") or "rule"),
                    str(rule.get("lang") or "any"),
                    re.compile(pat, re.IGNORECASE),
                    traces,
                )
            )
        if rules_out:
            self._rules = rules_out
        fb = data.get("fallback")
        if isinstance(fb, dict) and fb:
            self._fallback = fb

    def split_clauses(self, raw_text: str) -> list[str]:
        text = re.sub(r"\s+", " ", raw_text.strip())
        if not text:
            return []
        parts = [p.strip(" ,.!?;:") for p in self._clause_re.split(text) if p and p.strip(" ,.!?;:")]
        return parts[:8] if parts else [text]

    def compile(self, raw_text: str, *, max_traces: int = 12) -> dict[str, Any]:
        """Compile a plain statement into structured Adhara-native {q, thought, a} memory traces."""
        cleaned = raw_text.strip()
        if not cleaned:
            return {"raw_text": "", "clauses": [], "matched_rules": [], "compiled_turns": []}

        clauses = self.split_clauses(cleaned)
        compiled: list[dict[str, str]] = []
        matched_rules: list[str] = []

        for clause in clauses:
            lang = _detect_lang(clause)
            matched = False
            for rule_id, rule_lang, pat, trace_tmpls in self._rules:
                if rule_lang not in {"any", lang}:
                    continue
                m = pat.match(clause)
                if m:
                    ctx = {"raw": clause}
                    for idx, val in enumerate(m.groups(), start=1):
                        ctx[f"g{idx}"] = (val or "").strip()
                    for tmpl in trace_tmpls:
                        q_s = _render_template(str(tmpl.get("q") or ""), ctx)
                        a_s = _render_template(str(tmpl.get("a") or ""), ctx)
                        th_s = _render_template(str(tmpl.get("thought") or ""), ctx)
                        if q_s and a_s:
                            compiled.append({"q": q_s, "thought": th_s, "a": a_s})
                    matched_rules.append(rule_id)
                    matched = True
                    break

            if not matched:
                fb_list = self._fallback.get(lang) or self._fallback.get("en") or []
                ctx = {"raw": clause}
                for tmpl in fb_list:
                    q_s = _render_template(str(tmpl.get("q") or ""), ctx)
                    a_s = _render_template(str(tmpl.get("a") or ""), ctx)
                    th_s = _render_template(str(tmpl.get("thought") or ""), ctx)
                    if q_s and a_s:
                        compiled.append({"q": q_s, "thought": th_s, "a": a_s})
                matched_rules.append(f"fallback_{lang}")

            if len(compiled) >= max_traces:
                break

        return {
            "raw_text": cleaned,
            "clauses": clauses,
            "matched_rules": matched_rules,
            "compiled_turns": compiled[:max_traces],
        }
