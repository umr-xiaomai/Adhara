#!/usr/bin/env python3
"""Adhara2 — 18yo Street-Smart Pure Language-Logic & Multi-Turn Corpus Builder.

Philosophy (100% pure language logic, zero encyclopedia/code bloat):
  Train our 20-layer `mid` (386M) brain on RTX 4090 (48 GB, 72h) like a sharp,
  articulate 18-year-old adult who hasn't been to school yet:
    - Fluent, natural multi-turn human conversation & crisp word order (70% ZH / 25% EN / 5% OTHER)
    - Deep everyday logical reasoning & autonomous <MEM> thinking chains
    - Catching flawed user inputs (false premises, multi-turn contradictions, missing info, typos)
    - Honest active-learning instinct ("I haven't learned that yet—explain it to me!" -> learns live)
    - ZERO encyclopedia dumps, ZERO coding homework, ZERO medical/legal exams, ZERO AI disclaimers.

Uses ModelScope SDK (20+ MB/s in China, zero HF 429 rate limits) with verified repo IDs.
Outputs:
  1. stage1_fluency_multiturn.jsonl  — High-fluency multi-turn dialogue + everyday logic backbone
  2. stage2_logic_street_smart.jsonl — Heavy <MEM> reasoning, flawed-premise traps, 4-10 turn context,
                                           honest active learning, and everyday emotional warmth
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPORA_ROOT = Path(os.environ.get("ADHARA_CORPORA_DIR", "/workspace/adhara2_corpora"))
RAW_DIR = CORPORA_ROOT / "raw"
OUT_STAGE1 = CORPORA_ROOT / "stage1_fluency_multiturn.jsonl"
OUT_STAGE2 = CORPORA_ROOT / "stage2_logic_street_smart.jsonl"

SEED_IDENTITY = REPO_ROOT / "config" / "corpus_self_identity.jsonl"
SEED_STREET_SMART = REPO_ROOT / "config" / "corpus_street_smart_18yo.jsonl"
SEED_THINK = REPO_ROOT / "config" / "corpus_thinking_seed.jsonl"
SEED_DEV_CONCEPTS = REPO_ROOT / "config" / "corpus_dev_concepts_nocode.jsonl"
SEED_TIME_AWARENESS = REPO_ROOT / "config" / "corpus_time_awareness.jsonl"
SYNTH_DIR = CORPORA_ROOT / "synthetic"
OUT_SLEEP_ANCHORS = CORPORA_ROOT / "sleep_anchors.jsonl"

# 1. Strict zero-refusal, zero-competitor, zero-AI-disclaimer filter (CN simplified+traditional + EN)
POLLUTION_RE = re.compile(
    r"DeepSeek|OpenAI|ChatGPT|GPT-?3|GPT-?4|Claude|Anthropic|Open[-\s]*Assistant|LAION|"
    r"文心一言|通义千问|讯飞星火|智谱清言|ChatGLM|BELLE|Qwen|Llama|Vicuna|Alpaca|Mistral|Gemini|Copilot|SoulChat|"
    r"豆包|月之暗面|Kimi|MiniMax|混元大模型|商汤日日新|书生浦语|InternLM|"
    r"开源协议开发的|基于开源协议|开源\s*AI\s*助手|开源的人工智能|an?\s+open[- ]source\s+AI\s+assistant|"
    r"作为\s*(?:一个|一個|一名|一款)?\s*(?:大型|大|生成式|文本|文字處理)?\s*(?:AI|人工智能|机器|機器|程序|程式|模型|语言模型|語言模型|智能体|智能助手|聊天机器人|计算机|软件)|"
    r"由[^\n。！？!?]{0,16}(?:公司|团队|團隊)开发|"
    r"as\s+an?\s+(?:generative\s+|large\s+|text\s+)?(?:ai|artificial intelligence|language model|llm|machine|bot|assistant|chatbot)|"
    r"developed by (?:openai|laion|anthropic|google|meta)|trained by (?:openai|laion|anthropic|google|meta)|"
    r"我是\s*(?:一个|一個|一名|一款)?\s*(?:基于|基於|由|通用|文字處理|语言模型|語言模型)?[^\n。！？!?]{0,16}(?:人工智能|AI|智能)(?:语言模型|語言模型|助手|程序|系统|系統)|"
    r"我是\s*(?:一个|一個|一名|一款)?\s*(?:文本)?(?:人工智能|AI|智能)(?:语言模型|語言模型|助手|程序|系统)?|"
    r"我(?:只是|仅仅是|僅僅是|不过是)\s*(?:一个|一個|一名|一款)?\s*(?:文本)?(?:AI|人工智能|程序|模型|算法|机器|机器人|软件|工具)|"
    r"(?:由于|由於)我(?:是|只是)\s*(?:一个|一個|一名)?\s*(?:AI|人工智能|语言模型|語言模型|模型|程序)|"
    r"我(?:没有|沒有|无法拥有|無法擁有|不具备|不具備|不会有|不能拥有|不能体验|并无)(?:真实|真實)?(?:的)?(?:感情|情绪|情緒|情感|感受|主观|个人观点|喜好|偏好|意识|身体)|"
    r"(?:很抱歉|非常抱歉|对不起|對不起|抱歉|不好意思)[，,。！!]?\s*(?:作为.*?)?(?:由于|由於)?我(?:无法|無法|不能|不便|不支持|没有办法|无法满足|无法回答|无法提供|没法)|"
    r"我(?:无法|無法)(?:回答|提供|满足|给出|评价|表达|预测|判断|协助|完成|执行|生成|为您|分析图片|分析圖片)|"
    r"我不能(?:回答|提供|满足|给出|评价|表达|协助|完成|执行|生成|为您|这么做)|"
    r"不道德和不负责任|不符合我的原则|超出(?:了)?我的能力范围|"
    r"有什么(?:我)?可以帮您(?:的吗)?|还有什么可以为您效劳|请问我有什么可以帮助到你|"
    r"i(?:'m| am)\s+(?:just\s+|only\s+|merely\s+)?an?\s+(?:open[- ]source\s+)?(?:ai|artificial intelligence|language model|machine|program|bot|assistant)|"
    r"i\s+(?:do not|don't|cannot|can't)\s+have\s+(?:any\s+)?(?:personal\s+)?(?:feelings|emotions|beliefs|opinions|preferences|consciousness|experiences)|"
    r"(?:i'm sorry|i apologize|sorry),?\s*(?:but\s+)?i\s+(?:cannot|can't|am unable to|won't|will not)|"
    r"i\s+(?:cannot|can't|am unable to)\s+(?:fulfill|comply|assist with|answer that|provide personal|express opinions)|"
    r"against my (?:programming|guidelines|policy|principles)|"
    r"纯\s*CPU\s*就能|不用庞大的矩阵浮点神经网络|本地\s*Ubuntu\s*服务器\s*CPU|位打包稀疏向量",
    re.IGNORECASE,
)

CLINICAL_ROLE_RE = re.compile(
    r"来访者|心理咨询师|咨询师|疗法指南|咨询阶段|咨询目标|理情行为疗法|单元咨询|认知行为疗法方案|"
    r"探讨你的感受|用日记记录|找到更多的力量|感到舒适的方式|迈进的一大步|"
    r"你愿意和我分享一下.{0,12}看法|觉察自己的情绪|接纳自己的情绪|正念冥想练习|认知重构|情绪日记"
)

# 2. Pure language-logic filter: drop coding assignments, heavy STEM/LaTeX, medical/law exam dumps,
#    and mechanical translation/template tasks so 100% of 386M weights focus on language, logic & dialogue!
TRIVIA_CODE_ACADEMIC_RE = re.compile(
    r"```|def\s+\w+\s*\(|class\s+\w+\s*[\(:]|#include\s*<|public\s+static\s+void|console\.log\(|"
    r"SELECT\s+.+\s+FROM\s+|CREATE\s+TABLE|import\s+(?:numpy|pandas|torch|react|java\.|os\b)|"
    r"\\frac\{|\\int_|\\sum_|\\begin\{|\\mathbb\{|\\sqrt\{|\\alpha|\\beta|\\theta|"
    r"微积分|拉格朗日|泰勒展开|偏导数|黎曼猜想|矩阵特征值|傅里叶变换|薛定谔方程|麦克斯韦方程|"
    r"临床表现|给药剂量|静脉滴注|病理切片|心肌梗死|抗生素联合|适应症|不良反应|鉴别诊断|"
    r"刑法第\d+条|民法典第\d+条|民事诉讼法|行政复议法|股份有限公司法|证券法规定|"
    r"translate\s+the\s+following|transcribe\s+the|regular\s+expression|"
    r"(?:write|generate|create)\s+(?:a\s+|an\s+|some\s+)?(?:python|java|c\+\+|c#|sql|javascript|typescript|php|ruby|swift|kotlin|rust|go)\s+(?:code|function|script|class|program)|"
    r"翻译以下|将以下.*翻译|把下面这段.*翻译|写一段.*(?:Python|Java|C\+\+|C#|SQL|HTML|CSS|JS|PHP|TypeScript)代码|"
    r"生成一封.*商务邮件|写一篇关于.*的(?:新闻稿|公文|通知|演讲稿|党政|调研报告)|"
    r"use\s+stream\s+of\s+consciousness\s+to\s+answer|given\s+the\s+question:|possible\s+a:|"
    r"what\s+is\s+the\s+answer:\s*which\s+|^\s*article\s*:\s*|^\s*passage\s*:\s*|"
    r"choose\s+the\s+correct\s+(?:answer|option)|select\s+the\s+best\s+option|"
    r"^\s*(?:请将|请把|将|把)?(?:以上|上述|上面|下面)(?:的)?(?:对话|文章|文本|段落|内容)",
    re.IGNORECASE,
)

# Avoid stiff bureaucratic 6+ bullet-point essays so replies stay human and conversational
LONG_LIST_RE = re.compile(r"(?:^|\n)\s*(?:6\.|7\.|8\.|六、|七、|6、|7、)")
THINK_TAG_RE = re.compile(
    r"(?:<think>(.*?)</think>|<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>)\s*(?:<\|begin_of_solution\|>)?(.*?)(?:<\|end_of_solution\|>)?$",
    re.DOTALL | re.IGNORECASE,
)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
LATIN_RE = re.compile(r"[A-Za-z]")


def detect_lang(text: str) -> str:
    cjk = len(CJK_RE.findall(text))
    lat = len(LATIN_RE.findall(text))
    tot = max(1, len(text))
    if cjk / tot >= 0.14 or cjk >= 8:
        return "zh"
    if lat / tot >= 0.45:
        return "en"
    return "other"


def ms_download_files(
    repo_id: str,
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
    subdir_name: str | None = None,
    min_cached_files: int | None = None,
) -> Path | None:
    """Download selected dataset files cleanly via ModelScope SDK (fast in China, zero 429)."""
    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except ImportError:
        print("[ERR] modelscope not installed. Run: pip install -U modelscope pyarrow")
        return None

    target_dir = RAW_DIR / (subdir_name or repo_id.replace("/", "__"))
    target_dir.mkdir(parents=True, exist_ok=True)
    cached = [
        p
        for p in target_dir.rglob("*")
        if p.is_file() and p.stat().st_size > 10_000 and p.suffix.lower() in (".parquet", ".jsonl", ".json", ".gz")
    ]
    need_files = min_cached_files
    if need_files is None and allow_patterns and all("*" not in pat for pat in allow_patterns):
        need_files = len(allow_patterns)
    if cached and (need_files is None or len(cached) >= need_files):
        print(f"[MS-CACHE] {repo_id}: reusing {len(cached)} cached file(s) in {target_dir}")
        return target_dir
    print(f"[MS-DL] {repo_id} (have={len(cached)}, need={need_files}, patterns={allow_patterns}) -> {target_dir}")
    for attempt in range(1, 4):
        try:
            path = snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(target_dir),
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
            )
            return Path(path)
        except Exception as exc:
            print(f"[WARN] ModelScope download attempt {attempt}/3 failed for {repo_id}: {exc}")
            if attempt < 3:
                time.sleep(3 * attempt)
    return target_dir if any(target_dir.rglob("*.parquet")) or any(target_dir.rglob("*.json*")) else None


def iter_records(path: Path, max_rows: int | None = None) -> Iterator[dict[str, Any]]:
    count = 0
    low = path.name.lower()
    if low.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
        except ImportError:
            print(f"[WARN] pyarrow missing for {path.name}")
            return
        try:
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=4096):
                for row in batch.to_pylist():
                    if isinstance(row, dict):
                        yield row
                        count += 1
                        if max_rows and count >= max_rows:
                            return
        except Exception as exc:
            print(f"[WARN] parquet error {path.name}: {exc}")
        return

    if low.endswith(".jsonl.gz") or low.endswith(".json.gz"):
        try:
            with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
                first = f.read(1)
                f.seek(0)
                if first == "[":
                    arr = json.load(f)
                    for row in arr:
                        if isinstance(row, dict):
                            yield row
                            count += 1
                            if max_rows and count >= max_rows:
                                return
                else:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(row, dict):
                            yield row
                            count += 1
                            if max_rows and count >= max_rows:
                                return
        except Exception as exc:
            print(f"[WARN] gzip error {path.name}: {exc}")
        return

    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            first = f.read(1)
            f.seek(0)
            if first == "[":
                arr = json.load(f)
                for row in arr:
                    if isinstance(row, dict):
                        yield row
                        count += 1
                        if max_rows and count >= max_rows:
                            return
            else:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(row, dict):
                        yield row
                        count += 1
                        if max_rows and count >= max_rows:
                            return
    except Exception as exc:
        print(f"[WARN] read error {path.name}: {exc}")


def clean_text(s: Any) -> str:
    if not isinstance(s, str):
        return ""
    return re.sub(r"\n{3,}", "\n\n", s.replace("\r\n", "\n")).strip()


def split_think_and_reply(raw: str) -> tuple[str, str]:
    m = THINK_TAG_RE.match(raw.strip())
    if not m:
        return "", raw.strip()
    thought = m.group(1) if m.group(1) is not None else (m.group(2) or "")
    reply = m.group(3) or ""
    return clean_text(thought), clean_text(reply)


def is_pure_language_logic(text: str, *, allow_longer: bool = False) -> bool:
    """Enforce zero disclaimers, zero clinical jargon, zero code/trivia dumps."""
    if not text or len(text) < 2:
        return False
    if POLLUTION_RE.search(text):
        return False
    if CLINICAL_ROLE_RE.search(text):
        return False
    if TRIVIA_CODE_ACADEMIC_RE.search(text):
        return False
    if not allow_longer and LONG_LIST_RE.search(text):
        return False
    return True


def normalize_row(
    row: dict[str, Any],
    *,
    keep_thought: bool = True,
    max_turns: int = 16,
    max_turn_chars: int = 2400,
    max_thought_chars: int = 1000,
    allow_longer: bool = False,
) -> dict[str, Any] | None:
    """Convert any common chat/instruction schema into clean Adhara multi-turn or QA JSONL."""
    # Case 1: messages / conversations / history list (supports role/content, from/value, human/assistant, [u, a])
    msgs_raw = row.get("messages") or row.get("conversations") or row.get("conversation") or row.get("history")
    if isinstance(msgs_raw, list) and msgs_raw:
        expanded: list[tuple[str, str, str]] = []
        for m in msgs_raw:
            if isinstance(m, dict):
                if "human" in m and "assistant" in m:
                    u, a = clean_text(m.get("human")), clean_text(m.get("assistant"))
                    if u and a:
                        expanded.append(("user", u, ""))
                        expanded.append(("assistant", a, ""))
                elif "user" in m and "assistant" in m:
                    u, a = clean_text(m.get("user")), clean_text(m.get("assistant"))
                    if u and a:
                        expanded.append(("user", u, ""))
                        expanded.append(("assistant", a, ""))
                elif "input" in m and "output" in m:
                    u, a = clean_text(m.get("input")), clean_text(m.get("output"))
                    if u and a:
                        expanded.append(("user", u, ""))
                        expanded.append(("assistant", a, ""))
                else:
                    role_raw = str(m.get("role") or m.get("from") or "").lower().strip()
                    if role_raw in ("user", "human", "prompter", "client", "seeker", "patient"):
                        role = "user"
                    elif role_raw in ("assistant", "gpt", "bot", "model", "counselor", "supporter", "therapist"):
                        role = "assistant"
                    else:
                        continue
                    content = clean_text(m.get("content") or m.get("value") or m.get("text") or "")
                    thought = clean_text(m.get("thought") or m.get("reasoning_content") or "")
                    expanded.append((role, content, thought))
            elif isinstance(m, (list, tuple)) and len(m) == 2:
                u, a = clean_text(m[0]), clean_text(m[1])
                if u and a:
                    expanded.append(("user", u, ""))
                    expanded.append(("assistant", a, ""))

        cleaned: list[dict[str, str]] = []
        for role, content, thought in expanded:
            if role == "assistant" and not thought and ("<think>" in content.lower() or "<|begin_of_thought|>" in content.lower()):
                t_part, r_part = split_think_and_reply(content)
                thought, content = t_part, r_part
            if not keep_thought:
                thought = ""
            if not content or len(content) > max_turn_chars:
                return None
            if thought and len(thought) > max_thought_chars:
                thought = ""  # drop bloated essays rather than truncating mid-thought
            if not is_pure_language_logic(content, allow_longer=allow_longer):
                return None
            if thought and not is_pure_language_logic(thought, allow_longer=True):
                return None

            # Enforce strict user/assistant alternation
            if cleaned and cleaned[-1]["role"] == role:
                continue
            if not cleaned and role != "user":
                continue
            item: dict[str, str] = {"role": role, "content": content}
            if role == "assistant" and thought:
                item["thought"] = thought
            cleaned.append(item)

        if cleaned and cleaned[-1]["role"] != "assistant":
            cleaned.pop()
        if len(cleaned) < 2:
            return None
        # Keep up to max_turns pairs (fits comfortably in seq_len=1024)
        cleaned = cleaned[: max_turns * 2]
        if len(cleaned) == 2 and "thought" not in cleaned[1]:
            return {"q": cleaned[0]["content"], "a": cleaned[1]["content"]}
        if len(cleaned) == 2 and "thought" in cleaned[1]:
            return {"q": cleaned[0]["content"], "thought": cleaned[1]["thought"], "a": cleaned[1]["content"]}
        return {"messages": cleaned}

    # Case 2: single-turn QA / instruction / R1 / Qwen3 distill
    q = clean_text(
        row.get("q")
        or row.get("question")
        or row.get("instruction")
        or row.get("input")
        or row.get("prompt")
        or row.get("inputs")
        or ""
    )
    extra_in = clean_text(row.get("input") or "") if row.get("instruction") else ""
    if extra_in and extra_in != q:
        q = f"{q}\n{extra_in}"

    a = clean_text(
        row.get("a")
        or row.get("answer")
        or row.get("output")
        or row.get("response")
        or row.get("content")
        or row.get("targets")
        or ""
    )
    thought = clean_text(row.get("thought") or row.get("reasoning_content") or row.get("reasoning") or "")
    if not thought and ("<think>" in a.lower() or "<|begin_of_thought|>" in a.lower()):
        t_part, r_part = split_think_and_reply(a)
        thought, a = t_part, r_part
    if not keep_thought:
        thought = ""

    if not q or not a:
        return None
    if len(q) > max_turn_chars or len(a) > max_turn_chars:
        return None
    if thought and len(thought) > max_thought_chars:
        thought = ""
    if not is_pure_language_logic(q, allow_longer=allow_longer) or not is_pure_language_logic(a, allow_longer=allow_longer):
        return None
    if thought and not is_pure_language_logic(thought, allow_longer=True):
        return None

    out: dict[str, Any] = {"q": q, "a": a}
    if thought:
        out["thought"] = thought
    return out


def row_text_preview(rec: dict[str, Any]) -> str:
    if "messages" in rec:
        return " ".join(m.get("content", "") for m in rec["messages"])
    return f"{rec.get('q', '')} {rec.get('a', '')}"


def load_seed_lines(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            try:
                out.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    return out


def _process_file_worker(
    args: tuple[str, bool, int | None, str | None],
) -> tuple[str, list[tuple[str, str, dict[str, Any]]]]:
    """Worker process: parse, filter, language-tag, and hash-key one dataset file on a CPU core."""
    fpath_str, keep_thought, max_rows_per_file, force_lang = args
    fpath = Path(fpath_str)
    results: list[tuple[str, str, dict[str, Any]]] = []
    for raw_row in iter_records(fpath, max_rows=max_rows_per_file):
        repo_tag = str(raw_row.get("repo_name") or raw_row.get("category") or raw_row.get("source") or "").lower()
        if any(k in repo_tag for k in ("med", "math", "code", "exam", "stem", "law", "finance")):
            if "ruozhiba" not in repo_tag and "logic" not in repo_tag and "general" not in repo_tag and "commonsense" not in repo_tag:
                continue
        rec = normalize_row(raw_row, keep_thought=keep_thought)
        if rec is None:
            continue
        if force_lang == "other":
            lang_meta = str(raw_row.get("language") or raw_row.get("language_code") or "").lower()
            if lang_meta in ("english", "eng", "en", "chinese", "zho", "zh", "simplified chinese", "traditional chinese"):
                continue
            lang = "other"
        elif force_lang:
            lang = force_lang
        else:
            lang = detect_lang(row_text_preview(rec))
        preview = row_text_preview(rec)[:220].strip().lower()
        dedup_key = hashlib.md5(preview.encode("utf-8", errors="ignore")).hexdigest()[:16]
        results.append((lang, dedup_key, rec))
    return fpath.name, results


def collect_from_dir(
    root: Path | None,
    *,
    buckets: dict[str, list[dict[str, Any]]],
    max_per_lang: dict[str, int],
    keep_thought: bool = True,
    max_files: int | None = None,
    max_rows_per_file: int | None = None,
    skip_name_substrings: tuple[str, ...] = ("code", "coding", "math", "python", "sql", "exam", "medical", "law", "translate", "data-analysis"),
    allow_file_filter: tuple[str, ...] | None = None,
    force_lang: str | None = None,
    seen_keys: set[str] | None = None,
    workers: int = 1,
    source_tag: str = "",
) -> int:
    if root is None or not root.exists():
        return 0
    if force_lang and len(buckets[force_lang]) >= max_per_lang.get(force_lang, 0):
        print(f"[COLLECT] {source_tag or root.name}: skipped (bucket {force_lang!r} full)")
        return 0
    if all(len(buckets[k]) >= max_per_lang.get(k, 0) for k in ("zh", "en", "other")):
        print(f"[COLLECT] {source_tag or root.name}: skipped (all buckets full)")
        return 0

    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in (".parquet", ".jsonl", ".json", ".gz")
    )
    selected: list[Path] = []
    for fpath in files:
        low = fpath.name.lower()
        if allow_file_filter and not any(k in low for k in allow_file_filter):
            continue
        if any(bad in low for bad in skip_name_substrings):
            continue
        selected.append(fpath)
        if max_files is not None and len(selected) >= max_files:
            break
    if not selected:
        return 0

    added = 0
    dupes = 0
    tasks = [(str(fp), keep_thought, max_rows_per_file, force_lang) for fp in selected]

    def _consume(rows: list[tuple[str, str, dict[str, Any]]]) -> None:
        nonlocal added, dupes
        for lang, dkey, rec in rows:
            if len(buckets[lang]) >= max_per_lang.get(lang, 0):
                continue
            if seen_keys is not None:
                if dkey in seen_keys:
                    dupes += 1
                    continue
                seen_keys.add(dkey)
            buckets[lang].append(rec)
            added += 1

    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for _, rows in pool.map(_process_file_worker, tasks):
                _consume(rows)
                if force_lang and len(buckets[force_lang]) >= max_per_lang.get(force_lang, 0):
                    break
                if all(len(buckets[k]) >= max_per_lang.get(k, 0) for k in ("zh", "en", "other")):
                    break
    else:
        for task in tasks:
            _, rows = _process_file_worker(task)
            _consume(rows)
            if force_lang and len(buckets[force_lang]) >= max_per_lang.get(force_lang, 0):
                break
            if all(len(buckets[k]) >= max_per_lang.get(k, 0) for k in ("zh", "en", "other")):
                break

    print(
        f"[COLLECT] {source_tag or root.name}: +{added:,} rows (dupes={dupes:,} | "
        f"totals zh={len(buckets['zh']):,} en={len(buckets['en']):,} other={len(buckets['other']):,})",
        flush=True,
    )
    return added


def balance_70_25_5(
    buckets: dict[str, list[dict[str, Any]]],
    *,
    target_total: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample exact 70% ZH / 25% EN / 5% OTHER mix (with gentle wrap-around only on small buckets)."""
    rng = random.Random(seed)
    for k in buckets:
        rng.shuffle(buckets[k])

    want = {
        "zh": int(round(target_total * 0.70)),
        "en": int(round(target_total * 0.25)),
        "other": target_total - int(round(target_total * 0.70)) - int(round(target_total * 0.25)),
    }
    out: list[dict[str, Any]] = []
    actual: dict[str, int] = {}
    for lang, n in want.items():
        pool = buckets.get(lang) or []
        if not pool:
            actual[lang] = 0
            continue
        if len(pool) >= n:
            chosen = pool[:n]
        else:
            # Cap oversampling to 3x so small language buckets don't overfit
            cap = min(n, len(pool) * 3)
            reps = (cap // len(pool)) + 1
            chosen = (pool * reps)[:cap]
        out.extend(chosen)
        actual[lang] = len(chosen)

    tot = max(1, sum(actual.values()))
    print(
        f"[MIX] total={tot:,} | "
        f"ZH={actual['zh']:,} ({actual['zh']/tot*100:.1f}%) | "
        f"EN={actual['en']:,} ({actual['en']/tot*100:.1f}%) | "
        f"OTHER={actual['other']:,} ({actual['other']/tot*100:.1f}%)"
    )
    return out


def synthesize_context_recall_turns(
    source_rows: list[dict[str, Any]],
    *,
    max_items: int = 4000,
    seed: int = 2027,
) -> list[dict[str, Any]]:
    """Synthesize multi-turn exact-recall / quote-back training dialogues from real turns.

    Trains crisp cross-turn induction heads so asking '我刚才说了什么？' / 'What did I just say?'
    accurately attends back across <SEP> and recalls the user's real prior utterance instead of
    hallucinating generic filler.
    """
    rng = random.Random(seed)
    zh_prompts = [
        "我刚才说了什么？",
        "我上一句问了啥？",
        "复述一下我刚才那句话。",
        "你记得我刚才说的是什么吗？",
        "我前面刚问了你啥来着？",
    ]
    en_prompts = [
        "What did I just say?",
        "Can you repeat what I just asked you?",
        "Wait, what was my last message?",
    ]
    candidates = [r for r in source_rows if isinstance(r, dict)]
    rng.shuffle(candidates)
    out: list[dict[str, Any]] = []
    for rec in candidates:
        if len(out) >= max_items:
            break
        if "messages" in rec and len(rec["messages"]) >= 2:
            u1 = str(rec["messages"][0].get("content") or "").strip()
            a1 = str(rec["messages"][1].get("content") or "").strip()
            base_msgs = [
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
            ]
            if len(rec["messages"]) >= 4:
                u2 = str(rec["messages"][2].get("content") or "").strip()
                a2 = str(rec["messages"][3].get("content") or "").strip()
                if 2 <= len(u2) <= 140 and 2 <= len(a2) <= 260:
                    base_msgs.extend([{"role": "user", "content": u2}, {"role": "assistant", "content": a2}])
                    last_u = u2
                else:
                    last_u = u1
            else:
                last_u = u1
        else:
            u1 = str(rec.get("q") or "").strip()
            a1 = str(rec.get("a") or "").strip()
            base_msgs = [{"role": "user", "content": u1}, {"role": "assistant", "content": a1}]
            last_u = u1

        if not (2 <= len(last_u) <= 140 and 2 <= len(base_msgs[1]["content"]) <= 280):
            continue
        lang = detect_lang(last_u)
        if lang == "zh":
            q_ask = rng.choice(zh_prompts)
            thought = f"回看上一轮对方发的原话是：“{last_u}”。直接准确复述给他，别瞎编。"
            ans = f"你刚才说的是：“{last_u}”呀！"
        elif lang == "en":
            q_ask = rng.choice(en_prompts)
            thought = f"Look back at the user's previous turn: \"{last_u}\". Quote it back accurately."
            ans = f"You just said: \"{last_u}\"."
        else:
            continue
        out.append(
            {
                "messages": base_msgs
                + [
                    {"role": "user", "content": q_ask},
                    {"role": "assistant", "thought": thought, "content": ans},
                ]
            }
        )
    print(f"[RECALL-SYNTH] generated {len(out):,} exact multi-turn quote-back dialogues")
    return out


def write_and_audit(
    records: list[dict[str, Any]],
    out_path: Path,
    *,
    seed_allowlist: set[str],
    seed: int = 42,
) -> None:
    rng = random.Random(seed)
    rng.shuffle(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".jsonl.tmp")
    leaks = 0
    multiturn = 0
    with_thought = 0
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            line = json.dumps(rec, ensure_ascii=False)
            if "messages" in rec and len(rec["messages"]) >= 4:
                multiturn += 1
            if "thought" in rec or (
                "messages" in rec and any(m.get("thought") for m in rec["messages"])
            ):
                with_thought += 1
            if line not in seed_allowlist and (POLLUTION_RE.search(line) or CLINICAL_ROLE_RE.search(line)):
                leaks += 1
                continue
            f.write(line + "\n")
    tmp.replace(out_path)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"[WRITE] {out_path.name}: rows={len(records) - leaks:,} ({sz_mb:.1f} MB) | "
        f"multi_turn={multiturn:,} | with_thought={with_thought:,} | audit_leaks_dropped={leaks}"
    )


def build_all(*, smoke: bool = False, scale: str = "standard", workers: int = 8, make_gzip: bool = False) -> None:
    CORPORA_ROOT.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    is_large = str(scale).lower() == "large"

    # 1. Load curated street-smart 18yo, self-identity, dev-concepts (no-code), and time-awareness seeds
    id_seeds = load_seed_lines(SEED_IDENTITY)
    ss_seeds = load_seed_lines(SEED_STREET_SMART)
    th_seeds = load_seed_lines(SEED_THINK)
    dev_seeds = load_seed_lines(SEED_DEV_CONCEPTS)
    time_seeds = load_seed_lines(SEED_TIME_AWARENESS)

    # Load optional API-synthesized targeted golden corpora if already built in CORPORA_ROOT/synthetic
    synth_dir = CORPORA_ROOT / "synthetic"
    out_sleep_anchors = CORPORA_ROOT / "sleep_anchors.jsonl"
    synth_empathy = load_seed_lines(synth_dir / "synth_empathy_counseling.jsonl")
    synth_dev = load_seed_lines(synth_dir / "synth_dev_concepts_nocode.jsonl")
    synth_time = load_seed_lines(synth_dir / "synth_time_window_memory.jsonl")
    synth_logic = load_seed_lines(synth_dir / "synth_reasoning_honesty_traps.jsonl")
    codex_long = load_seed_lines(synth_dir / "codex_supplement_long_multiturn_4k.jsonl")
    codex_learn = load_seed_lines(synth_dir / "codex_supplement_live_learning.jsonl")
    codex_empathy = load_seed_lines(synth_dir / "codex_supplement_deep_empathy.jsonl")

    seed_allowlist = {
        json.dumps(r, ensure_ascii=False)
        for r in (id_seeds + ss_seeds + th_seeds + dev_seeds + time_seeds)
    }
    print(
        f"[SEEDS] scale={scale} workers={workers} | identity={len(id_seeds)} | "
        f"street_smart_18yo={len(ss_seeds)} | think={len(th_seeds)} | "
        f"dev_nocode={len(dev_seeds)}+{len(synth_dev)} | time={len(time_seeds)}+{len(synth_time)} | "
        f"synth_empathy={len(synth_empathy)} | synth_logic={len(synth_logic)}",
        flush=True,
    )

    # Save curated 128-row sleep_anchors.jsonl for online anti-forgetting sleep consolidation
    anchor_pool = (id_seeds[:28] + ss_seeds[:36] + th_seeds[:20] + dev_seeds[:24] + time_seeds[:20])[:128]
    if anchor_pool:
        out_sleep_anchors.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in anchor_pool) + "\n",
            encoding="utf-8",
        )
        print(f"[ANCHORS] wrote {len(anchor_pool)} sleep anchor episodes -> {out_sleep_anchors.name}", flush=True)

    if smoke:
        # Fast offline smoke build using only local seeds (validates pipeline in <2s)
        s1 = (id_seeds * 4) + (ss_seeds * 6) + (th_seeds * 4) + (dev_seeds * 4) + (time_seeds * 4)
        s2 = (id_seeds * 4) + (ss_seeds * 8) + (th_seeds * 4) + (dev_seeds * 4) + (time_seeds * 4)
        write_and_audit(s1, OUT_STAGE1, seed_allowlist=seed_allowlist, seed=101)
        write_and_audit(s2, OUT_STAGE2, seed_allowlist=seed_allowlist, seed=202)
        return

    # 2. Download verified ModelScope pure language-logic & multi-turn dialogue datasets
    # Chinese conversational multi-turn (zero coding/math/translate/data-analysis!)
    smoltalk_zh_dir = ms_download_files(
        "opencsg/smoltalk-chinese",
        allow_patterns=[
            "advice-seeking.parquet",
            "brainstorming.parquet",
            "creative-writing.parquet",
            "document-qa.parquet",
            "editing.parquet",
            "everyday.parquet",
            "format-constrain.parquet",
            "information-seeking.parquet",
            "planning.parquet",
            "reasoning.parquet",
            "rewrite.parquet",
            "role-playing.parquet",
            "summary.parquet",
        ],
        ignore_patterns=["*code*", "*math*", "*sql*", "*translate*", "*data-analysis*", "*old/*"],
    )
    magpie_zh_dir = ms_download_files(
        "Magpie-Align/Magpie-Qwen2-Pro-200K-Chinese",
        allow_patterns=["data/*.parquet"],
    )
    qwen3_dir = ms_download_files(
        "swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT",
        allow_patterns=["*.jsonl"],
    )
    r1_dir = ms_download_files(
        "liucong/Chinese-DeepSeek-R1-Distill-data-110k",
        allow_patterns=["*.jsonl"],
    )
    coig_dir = ms_download_files(
        "m-a-p/COIG-CQIA",
        allow_patterns=["COIG-CQIA-full.jsonl"],
    )
    ruozhiba_dir = ms_download_files(
        "DanKe123abc/yuki_ruozhiba_1.5k",
        allow_patterns=["*.jsonl"],
    )
    psydt_dir = ms_download_files(
        "YIRONGCHEN/PsyDTCorpus",
        allow_patterns=["*.json", "*.jsonl"],
    )
    soulchat_dir = ms_download_files(
        "YIRONGCHEN/SoulChat-R1",
        allow_patterns=["*.json", "*.jsonl"],
    )

    # Large-scale verified expansion repos (zero code/math: commonsense, subjective, Gen, Magpie-2.5, full UltraChat, Aya splits)
    inf_commonsense_dir: Path | None = None
    inf_subjective_dir: Path | None = None
    inf_gen_dir: Path | None = None
    magpie25_dir: Path | None = None
    aya_split_dir: Path | None = None
    if is_large:
        inf_commonsense_dir = ms_download_files(
            "BAAI/Infinity-Instruct",
            allow_patterns=[f"7M_domains/commonsense/train-{i:05d}-of-00033.parquet" for i in range(12)],
            subdir_name="BAAI__Infinity-Instruct__commonsense",
        )
        inf_subjective_dir = ms_download_files(
            "BAAI/Infinity-Instruct",
            allow_patterns=[f"7M_domains/subjective/train-{i:05d}-of-00014.parquet" for i in range(14)],
            subdir_name="BAAI__Infinity-Instruct__subjective",
        )
        inf_gen_dir = ms_download_files(
            "BAAI/Infinity-Instruct",
            allow_patterns=[f"Gen/train-{i:05d}-of-00015.parquet" for i in range(15)],
            subdir_name="BAAI__Infinity-Instruct__Gen",
        )
        magpie25_dir = ms_download_files(
            "Magpie-Align/Magpie-Qwen2.5-Pro-1M-v0.1",
            allow_patterns=[f"data/train-{i:05d}-of-00016.parquet" for i in range(10)],
        )
        aya_split_dir = ms_download_files(
            "CohereForAI/aya_collection_language_split",
            allow_patterns=[
                "japanese/test-*.parquet",
                "korean/test-*.parquet",
                "french/test-*.parquet",
                "german/test-*.parquet",
                "russian/test-*.parquet",
            ],
            min_cached_files=5,
        )

    # English natural multi-turn & reasoning (non-code)
    smoltalk_en_dir = ms_download_files(
        "HuggingFaceTB/smoltalk",
        allow_patterns=[
            "data/everyday-conversations/*.parquet",
            "data/smol-magpie-ultra/*.parquet",
            "data/smol-summarize/*.parquet",
            "data/smol-rewrite/*.parquet",
            "data/smol-constraints/*.parquet",
        ],
        ignore_patterns=["*code*", "*math*", "*python*"],
    )
    ultrachat_patterns = (
        ["data/train_sft-*.parquet", "data/train_gen-*.parquet"]
        if is_large
        else ["data/train_sft-00000*.parquet", "data/train_sft-00001*.parquet", "data/train_sft-00002*.parquet"]
    )
    ultrachat_dir = ms_download_files(
        "HuggingFaceH4/ultrachat_200k",
        allow_patterns=ultrachat_patterns,
    )
    hermes_dir = ms_download_files(
        "teknium/OpenHermes-2.5",
        allow_patterns=["*.json"],
    )
    openthoughts_dir = ms_download_files(
        "open-thoughts/OpenThoughts-114k",
        allow_patterns=["data/train-00000*.parquet", "data/train-00001*.parquet"],
    )

    # Other languages natural dialogue (5%)
    aya_dir = ms_download_files(
        "CohereForAI/aya_dataset",
        allow_patterns=["data/*.parquet"],
    )

    # 3. Assemble Stage 1 (Fluency, Natural Multi-Turn Rhythm, Crisp Word Order, ~900M-1.1B unique tokens in large)
    s1_buckets: dict[str, list[dict[str, Any]]] = {"zh": [], "en": [], "other": []}
    s1_seen: set[str] = set()
    if is_large:
        s1_caps = {"zh": 1_550_000, "en": 560_000, "other": 115_000}
        s1_target = 2_100_000
    else:
        s1_caps = {"zh": 320_000, "en": 120_000, "other": 30_000}
        s1_target = 420_000

    # Natural multi-turn Chinese + English FIRST so FLAN/exam trivia never crowds out real conversation!
    collect_from_dir(smoltalk_zh_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=False, seen_keys=s1_seen, workers=workers, source_tag="smoltalk-zh")
    collect_from_dir(magpie_zh_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=False, seen_keys=s1_seen, workers=workers, source_tag="magpie-zh-200k")
    collect_from_dir(smoltalk_en_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=False, seen_keys=s1_seen, workers=workers, source_tag="smoltalk-en")
    collect_from_dir(ultrachat_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=False, seen_keys=s1_seen, workers=workers, source_tag="ultrachat-en")
    # Warm everyday empathy & gentle counseling (~6-8% of total tokens after combining PsyDT + SoulChat + synthetic empathy!)
    collect_from_dir(psydt_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=False, seen_keys=s1_seen, workers=workers, source_tag="psydt-warm-eq")
    collect_from_dir(soulchat_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=True, seen_keys=s1_seen, workers=workers, source_tag="soulchat-warm-eq")
    if is_large:
        collect_from_dir(magpie25_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=False, seen_keys=s1_seen, workers=workers, source_tag="magpie-qwen25-1m")
        collect_from_dir(inf_subjective_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=False, seen_keys=s1_seen, workers=workers, source_tag="infinity-subjective")
        collect_from_dir(inf_gen_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=False, seen_keys=s1_seen, workers=workers, source_tag="infinity-gen")
        collect_from_dir(inf_commonsense_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=False, max_rows_per_file=10_000, seen_keys=s1_seen, workers=workers, source_tag="infinity-commonsense")
    collect_from_dir(coig_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=False, seen_keys=s1_seen, workers=workers, source_tag="coig-cqia")
    collect_from_dir(qwen3_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=True, max_rows_per_file=80_000, seen_keys=s1_seen, workers=workers, source_tag="qwen3-distill-s1")
    collect_from_dir(r1_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=True, max_rows_per_file=60_000, seen_keys=s1_seen, workers=workers, source_tag="r1-distill-s1")
    collect_from_dir(hermes_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=False, max_rows_per_file=200_000 if is_large else 100_000, seen_keys=s1_seen, workers=workers, source_tag="openhermes-en")
    collect_from_dir(aya_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=False, force_lang="other", seen_keys=s1_seen, workers=workers, source_tag="aya-multi")
    if is_large:
        collect_from_dir(aya_split_dir, buckets=s1_buckets, max_per_lang=s1_caps, keep_thought=False, force_lang="other", seen_keys=s1_seen, workers=workers, source_tag="aya-ja-ko-fr-de-ru")

    # Stage 1 target mix + exact multi-turn recall synthesis + targeted golden corpora & seeds
    avail_total = min(
        int(len(s1_buckets["zh"]) / 0.70) if s1_buckets["zh"] else 100_000,
        int(len(s1_buckets["en"]) / 0.25) if s1_buckets["en"] else 100_000,
    )
    s1_rows = balance_70_25_5(s1_buckets, target_total=min(s1_target, max(100_000, avail_total)), seed=101)
    s1_rows.extend(synthesize_context_recall_turns(s1_rows, max_items=16_000 if is_large else 4_000, seed=101))
    # Oversample targeted high-value empathy/dev-concepts/time-awareness/logic corpora cleanly so
    # empathy+counseling lands at ~6-8% and dev-concepts + time-awareness are thoroughly internalized!
    if synth_empathy:
        s1_rows.extend(synth_empathy * (12 if is_large else 4))
    if synth_dev:
        s1_rows.extend(synth_dev * (6 if is_large else 3))
    if synth_time:
        s1_rows.extend(synth_time * (6 if is_large else 3))
    if synth_logic:
        s1_rows.extend(synth_logic * (4 if is_large else 2))
    if codex_long:
        s1_rows.extend(codex_long * (10 if is_large else 4))
    if codex_learn:
        s1_rows.extend(codex_learn * (8 if is_large else 3))
    if codex_empathy:
        s1_rows.extend(codex_empathy * (8 if is_large else 3))
    s1_rows.extend(id_seeds * (55 if is_large else 18))
    s1_rows.extend(ss_seeds * (70 if is_large else 25))
    s1_rows.extend(th_seeds * (35 if is_large else 12))
    s1_rows.extend(dev_seeds * (55 if is_large else 20))
    s1_rows.extend(time_seeds * (65 if is_large else 20))
    write_and_audit(s1_rows, OUT_STAGE1, seed_allowlist=seed_allowlist, seed=101)
    s1_buckets.clear()
    s1_seen.clear()
    s1_rows.clear()

    # 4. Assemble Stage 2 (Deep <MEM> Logic, Flawed-Premise Spotting, 4K Long Multi-Turn, Empathy & Dev Intuition)
    s2_buckets: dict[str, list[dict[str, Any]]] = {"zh": [], "en": [], "other": []}
    s2_seen: set[str] = set()
    if is_large:
        s2_caps = {"zh": 450_000, "en": 165_000, "other": 35_000}
        s2_target = 600_000
    else:
        s2_caps = {"zh": 160_000, "en": 60_000, "other": 16_000}
        s2_target = 200_000

    # Reasoning, DeepSeek-R1/Qwen3 <MEM> thoughts & logic traps FIRST!
    collect_from_dir(qwen3_dir, buckets=s2_buckets, max_per_lang=s2_caps, keep_thought=True, seen_keys=s2_seen, workers=workers, source_tag="qwen3-logic-s2")
    collect_from_dir(r1_dir, buckets=s2_buckets, max_per_lang=s2_caps, keep_thought=True, seen_keys=s2_seen, workers=workers, source_tag="r1-general-logic-s2")
    collect_from_dir(ruozhiba_dir, buckets=s2_buckets, max_per_lang=s2_caps, keep_thought=True, seen_keys=s2_seen, workers=workers, source_tag="ruozhiba-traps")
    collect_from_dir(coig_dir, buckets=s2_buckets, max_per_lang=s2_caps, keep_thought=True, seen_keys=s2_seen, workers=workers, source_tag="coig-logic-s2")
    # Warm emotional listening & counseling replay (~7% share in Stage 2)
    collect_from_dir(psydt_dir, buckets=s2_buckets, max_per_lang=s2_caps, keep_thought=False, seen_keys=s2_seen, workers=workers, source_tag="psydt-warm-s2")
    collect_from_dir(soulchat_dir, buckets=s2_buckets, max_per_lang=s2_caps, keep_thought=True, seen_keys=s2_seen, workers=workers, source_tag="soulchat-warm-s2")
    # English reasoning + natural long multi-turn replay BEFORE Infinity-commonsense!
    collect_from_dir(openthoughts_dir, buckets=s2_buckets, max_per_lang=s2_caps, keep_thought=True, max_rows_per_file=45_000 if is_large else 25_000, seen_keys=s2_seen, workers=workers, source_tag="openthoughts-en")
    collect_from_dir(smoltalk_en_dir, buckets=s2_buckets, max_per_lang=s2_caps, keep_thought=False, max_rows_per_file=30_000, seen_keys=s2_seen, workers=workers, source_tag="smoltalk-en-replay")
    collect_from_dir(ultrachat_dir, buckets=s2_buckets, max_per_lang=s2_caps, keep_thought=False, max_rows_per_file=35_000, seen_keys=s2_seen, workers=workers, source_tag="ultrachat-replay")
    if is_large:
        collect_from_dir(magpie25_dir, buckets=s2_buckets, max_per_lang=s2_caps, keep_thought=False, max_rows_per_file=15_000, seen_keys=s2_seen, workers=workers, source_tag="magpie25-s2")
        collect_from_dir(inf_subjective_dir, buckets=s2_buckets, max_per_lang=s2_caps, keep_thought=True, max_rows_per_file=15_000, seen_keys=s2_seen, workers=workers, source_tag="infinity-subjective-s2")
        collect_from_dir(inf_commonsense_dir, buckets=s2_buckets, max_per_lang=s2_caps, keep_thought=True, max_rows_per_file=6_000, seen_keys=s2_seen, workers=workers, source_tag="infinity-commonsense-s2")
    # Natural everyday multi-turn replay
    collect_from_dir(smoltalk_zh_dir, buckets=s2_buckets, max_per_lang=s2_caps, keep_thought=False, max_rows_per_file=35_000, seen_keys=s2_seen, workers=workers, source_tag="smoltalk-zh-replay")
    # Multilingual replay
    collect_from_dir(aya_dir, buckets=s2_buckets, max_per_lang=s2_caps, keep_thought=False, max_rows_per_file=30_000, force_lang="other", seen_keys=s2_seen, workers=workers, source_tag="aya-replay")
    if is_large:
        collect_from_dir(aya_split_dir, buckets=s2_buckets, max_per_lang=s2_caps, keep_thought=False, max_rows_per_file=10_000, force_lang="other", seen_keys=s2_seen, workers=workers, source_tag="aya-splits-s2")

    # Stage 2 target mix + exact multi-turn recall + everyday arithmetic + targeted golden corpora & seeds
    avail_s2 = min(
        int(len(s2_buckets["zh"]) / 0.70) if s2_buckets["zh"] else 60_000,
        int(len(s2_buckets["en"]) / 0.25) if s2_buckets["en"] else 60_000,
    )
    s2_rows = balance_70_25_5(s2_buckets, target_total=min(s2_target, max(60_000, avail_s2)), seed=202)
    s2_rows.extend(synthesize_context_recall_turns(s2_rows, max_items=12_000 if is_large else 4_000, seed=202))
    if synth_empathy:
        s2_rows.extend(synth_empathy * (6 if is_large else 2))
    if synth_dev:
        s2_rows.extend(synth_dev * (5 if is_large else 2))
    if synth_time:
        s2_rows.extend(synth_time * (6 if is_large else 3))
    if synth_logic:
        s2_rows.extend(synth_logic * (6 if is_large else 3))
    if codex_long:
        s2_rows.extend(codex_long * (18 if is_large else 6))
    if codex_learn:
        s2_rows.extend(codex_learn * (12 if is_large else 4))
    if codex_empathy:
        s2_rows.extend(codex_empathy * (10 if is_large else 4))
    rng_math = random.Random(2026)
    everyday_math: list[dict[str, Any]] = []
    for a in range(1, 11):
        for b in range(1, 11):
            everyday_math.append({"q": f"{a}+{b}=?", "a": f"{a}+{b}={a + b}。"})
            if rng_math.random() < 0.4:
                everyday_math.append({"q": f"{a}×{b}等于多少？", "a": f"{a}×{b}={a * b}。"})
    for _ in range(400 if is_large else 300):
        a, b = rng_math.randint(11, 99), rng_math.randint(11, 99)
        everyday_math.append({"q": f"{a}+{b}等于多少？", "thought": f"个位 {a%10}+{b%10}={a%10+b%10}，十位 {a//10*10}+{b//10*10}={(a//10+b//10)*10}，合起来 {a+b}。", "a": f"{a}+{b}={a+b}。"})
    s2_rows.extend(everyday_math)
    s2_rows.extend(id_seeds * (45 if is_large else 18))
    s2_rows.extend(ss_seeds * (100 if is_large else 45))
    s2_rows.extend(th_seeds * (45 if is_large else 18))
    s2_rows.extend(dev_seeds * (55 if is_large else 20))
    s2_rows.extend(time_seeds * (65 if is_large else 20))
    write_and_audit(s2_rows, OUT_STAGE2, seed_allowlist=seed_allowlist, seed=202)

    if make_gzip:
        for p in (OUT_STAGE1, OUT_STAGE2):
            gz_path = p.with_suffix(".jsonl.gz")
            print(f"[GZIP] compressing {p.name} -> {gz_path.name}...", flush=True)
            with p.open("rb") as src, gzip.open(gz_path, "wb", compresslevel=5) as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            print(f"[GZIP] {gz_path.name}: {gz_path.stat().st_size / (1024*1024):.1f} MB", flush=True)

    print("[DONE] Adhara2 pure language-logic corpora ready!", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Build Adhara2 pure language-logic corpora.")
    p.add_argument("--smoke", action="store_true", help="Fast offline smoke build using local seeds only.")
    p.add_argument("--scale", default="standard", choices=["standard", "large"], help="standard (~420k/200k) or large (~1.5M/400k).")
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 1)), help="Parallel CPU workers for cleaning.")
    p.add_argument("--gzip", action="store_true", help="Also emit compressed .jsonl.gz archives for fast server upload.")
    args = p.parse_args()
    build_all(smoke=args.smoke, scale=args.scale, workers=args.workers, make_gzip=args.gzip)


if __name__ == "__main__":
    main()
