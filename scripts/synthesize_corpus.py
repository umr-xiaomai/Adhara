#!/usr/bin/env python3
"""Adhara2 — High-Precision Targeted Corpus Synthesizer via OpenAI-Compatible API.

Generates 5 ultra-clean, zero-AI-disclaimer, zero-code-block corpora tailored specifically
to Adhara's 5 core acceptance criteria + 4 operational guardrails:
  1. synth_empathy_counseling.jsonl   — Warm everyday listening & mild counseling (zero CBT clichés)
  2. synth_dev_concepts_nocode.jsonl  — Plain-language software dev workflows & tech concepts (zero code)
  3. synth_time_window_memory.jsonl   — Multi-turn relative time-gap perception ([+15m]/[+3h]/[+3d]/[+2w])
  4. synth_reasoning_honesty_traps.jsonl — <MEM> logic chains, false-premise traps, multi-turn recall & honest "I don't know"
  5. synth_simpo_preferences.jsonl    — High-contrast Stage 3 SimPO preference pairs (chosen vs rejected)

Security: API key is read strictly from CLI or ADHARA_SYNTH_API_KEY env var (never hardcoded).
Every generated record is strictly audited by POLLUTION_RE, CLINICAL_ROLE_RE, and code filters.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_corpus import CLINICAL_ROLE_RE, POLLUTION_RE, TRIVIA_CODE_ACADEMIC_RE

CODE_FENCE_RE = re.compile(r"```|\bdef\s+\w+\s*\(|\bclass\s+\w+\s*[\(:]|#include|SELECT\s+.+\s+FROM", re.IGNORECASE)
QUOTA_EXHAUSTED_RE = re.compile(
    r"insufficient[_\s-]?(?:quota|balance|credit|fund)|quota[_\s-]?(?:exceeded|exhausted|limit)|"
    r"out\s+of\s+(?:quota|credit|balance)|billing|payment\s+required|no\s+balance|arrear|"
    r"余额不足|额度(?:不足|已用完|耗尽|超限)|欠费|请充值|无可用额度",
    re.IGNORECASE,
)


class QuotaExhaustedError(RuntimeError):
    """Raised immediately when the API reports exhausted quota/balance so synthesis halts cleanly."""

# Diverse scenario seeds so batches never repeat clichés
EMPATHY_THEMES_ZH = [
    "加班内耗与被领导误解委屈", "深夜失眠与焦虑胡思乱想", "同龄人比较带来的落后感",
    "恋爱分手后的空虚与不舍", "异地恋沟通变淡的焦虑", "和父母催婚催考编的拉扯愧疚",
    "职场边界感与不好意思拒绝同事", "完美主义拖延症导致的自责", "社交焦虑与怕被人讨厌",
    "换工作迷茫与不敢迈出第一步", "和老朋友渐行渐远的失落", "宠物生病或离世的悲伤",
    "考试或面试失利后的挫败", "一个人租房生病时的孤独", "突然莫名低落提不起劲",
    "对亲近的人发完脾气后的懊悔", "觉得自己配不上好机会的心虚", "日常小确幸与被温柔善待的开心",
    "鼓起勇气拒绝不合理要求后的爽快", "周末休息却有偷懒罪恶感", "被朋友背刺或夹在中间难做人",
    "长期熬夜作息紊乱的疲惫", "对未来充满未知的不安全感", "收到好消息想找人一起庆祝",
]
EMPATHY_THEMES_EN = [
    "quiet burnout even when life looks fine on paper", "public unfair criticism from a manager",
    "late-night overthinking and cringe replay loops", "feeling behind peers in career and life",
    "breakup grief and empty-apartment quietness", "guilt over setting boundaries with family",
    "loneliness when hesitant to text friends", "impostor feelings before a big presentation",
    "grieving a beloved pet", "celebrating standing up for oneself or landing a small win",
    "procrastination driven by fear of imperfection", "drifting apart from a childhood best friend",
]

DEV_THEMES_ZH = [
    "软件从需求到上线的完整开发流程（PRD、设计、开发、联调、测试、部署、运维）",
    "前端、后端、客户端与全栈各自负责什么、如何靠 API 契约配合",
    "REST API、HTTP 状态码(200/401/403/404/500/502)、鉴权 Token 与 Cookie/Session",
    "WebSocket 双向实时长连接、SSE 流式输出与普通 HTTP 轮询的区别",
    "关系型数据库、索引、事务 ACID、主从备份、分库分表概念与数据库迁移防坑",
    "Redis 内存缓存、缓存击穿/穿透概念、热点数据扛高并发原理",
    "Git 分支管理、Merge 合并冲突、Pull Request、Code Review 代码评审与版本回滚",
    "单元测试、集成测试、端到端测试、回归测试与压力测试各自测什么",
    "CI/CD 持续集成与持续部署流水线、测试环境/预发环境/生产环境三道防线",
    "灰度发布（金丝雀发布）、蓝绿部署、线上应急先回滚再查因原则",
    "Docker 容器与传统虚拟机区别、环境一致性与镜像打包理念",
    "Nginx 反向代理、负载均衡、CDN 边缘加速、DNS 域名解析与 HTTPS 加密证书",
    "高并发与高可用区别、消息队列削峰填谷异步解耦、限流与熔断自我保护",
    "单体架构与微服务架构怎么按团队规模务实选型、技术债与解耦重构",
    "敏捷开发 Sprint、站会、复盘、MVP 最小可行产品与技术方案评审(RFC)",
    "软件安全概念：密码哈希加盐、防注入概念、CORS 跨域门禁、沙箱隔离、数据脱敏",
    "监控告警指标、链路追踪与日志排障、异地多机房容灾、支付回调防重复入账(幂等性)",
    "AI 工程概念：从零预训练 vs 微调 vs SimPO 偏好对齐 vs 在线推理、Token 与上下文窗口",
    "AI 算力与显存(VRAM)概念：混合精度 BF16/FP16、梯度累积、多卡 DDP 并行、量化与幻觉",
    "礼貌说明不直接写一行行代码、但把开发思路/架构拆解/避坑清单讲透的对话",
]
DEV_THEMES_EN = [
    "end-to-end software development lifecycle from PRD to canary launch and ops",
    "frontend vs backend vs API contracts and CORS in plain English",
    "databases vs Redis caches, indexes, transactions, and safe migrations",
    "Git branching, merge conflicts, PR code reviews, and fast rollbacks",
    "unit, integration, regression, and load testing without writing code",
    "CI/CD pipelines, staging vs production, Docker containers vs VMs",
    "load balancers, CDNs, reverse proxies, DNS, HTTPS, rate limiting, and circuit breakers",
    "monolith vs microservices, technical debt, MVP scoping, and payment idempotency",
    "AI engineering concepts: pretraining vs fine-tuning vs alignment vs inference, VRAM, DDP, hallucinations",
]

TIME_THEMES_ZH = [
    "短间隔 [+15m] / [+35m]：下楼拿快递、冲澡、买咖啡、取外卖后回来接续刚才话题",
    "中间隔 [+2h] / [+5h]：看完一场电影、开完超长汇报会、去健身房练完背、午睡醒来",
    "隔天 [+1d] / [+2d]：出差飞到外地落地、周末海边放空回来、通宵赶完稿子睡醒",
    "跨多天 [+3d] / [+5d]：驾照考试/面试报喜、送爸妈礼物后的反馈、跑步打卡复盘",
    "跨周长期记忆 [+1w] / [+2w] / [+3w]：重要饮食/药物过敏禁忌、亲友宠物名字、生日目标必须牢记，而两周前随口提的无关小事自然淡忘",
    "三层时间窗口记忆演示：短期窗口内全记、过窗后重要事晋升长期、不重要旧闲聊从最早优先遗忘",
]
TIME_THEMES_EN = [
    "short gap [+20m] / [+40m]: grocery run, coffee break, quick shower",
    "medium gap [+2h] / [+4h]: movie ended, long meeting wrapped up, dentist done, overslept nap",
    "next day / weekend [+1d] / [+2d]: job interview outcome, camping return, flight landed",
    "multi-week long-term promotion [+1w] / [+2w] / [+3w]: remember critical allergy, sister's move, or birthday while casually noting trivial weeks-old small talk faded",
]

LOGIC_THEMES_ZH = [
    "假前提陷阱（如错误发明者、不存在的2月30号、违反日常物理常识、公鸡下蛋等），先在 <MEM> 里识破再幽默温和纠偏",
    "逻辑谬误与日常推演（肯定后件、以偏概全、偷换概念、温度不可相加、植树间隔、百分比基数变化、对称说谎者）",
    "诚实承认“我没学过/我看不到实时信息”，绝不装懂瞎编（实时股价/天气/比分/个人隐私/冷门公式/用户现编假名词），大方请对方用大白话教自己",
    "多轮上下文矛盾抓包（第1轮立下过敏/预算/早起/纯素/日程约束，第3轮打算破戒或踩雷，及时拉住提醒）",
    "多轮状态变更追踪（颜色/班次/分工/时间中途改过一次，最后问最终状态要精准答出更新后的版本）",
    "缺少关键条件时的自然反问（没说方案内容让二选一、没给价格让算总价，先问清再帮分析，绝不编造）",
    "满篇错别字、无标点、语序颠倒的口语长句理解与爽快回应",
    "高情商日常决策拆解（社交送礼分寸、拒绝不合理请求、朋友吵架夹在中间、建设性拖延破局）",
]
LOGIC_THEMES_EN = [
    "false-premise traps and playful correction via concise internal thought",
    "everyday logic fallacies (affirming consequent, hasty generalization, fencepost, percentage base change)",
    "honest 'I don't know / no live data / made-up term' instead of bluffing, inviting user to explain in plain words",
    "multi-turn contradiction spotting (allergies, budget cap, caffeine cutoff, schedule conflict)",
    "multi-turn state update tracking (platform change, order update) and missing-context clarification",
]


def _call_chat_api(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.85,
    max_tokens: int = 3200,
    timeout: int = 90,
    stop_event: threading.Event | None = None,
) -> str:
    if stop_event is not None and stop_event.is_set():
        return ""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "AdharaCorpusSynth/1.0",
        },
    )
    last_err: Exception | None = None
    for attempt in range(1, 5):
        if stop_event is not None and stop_event.is_set():
            return ""
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            obj = json.loads(raw)
            if isinstance(obj, dict) and "error" in obj and "choices" not in obj:
                err_txt = json.dumps(obj["error"], ensure_ascii=False)
                if QUOTA_EXHAUSTED_RE.search(err_txt):
                    raise QuotaExhaustedError(f"API quota/balance exhausted: {err_txt[:240]}")
                raise RuntimeError(f"API error payload: {err_txt[:240]}")
            content = obj["choices"][0]["message"]["content"]
            return str(content or "")
        except QuotaExhaustedError:
            raise
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            if exc.code in (401, 402) or QUOTA_EXHAUSTED_RE.search(err_body):
                raise QuotaExhaustedError(
                    f"HTTP {exc.code} quota/balance/auth exhausted: {err_body[:240]}"
                ) from exc
            if exc.code == 403 and ("quota" in err_body.lower() or "balance" in err_body.lower() or "credit" in err_body.lower() or "余额" in err_body or "额度" in err_body):
                raise QuotaExhaustedError(f"HTTP 403 quota exhausted: {err_body[:240]}") from exc
            last_err = RuntimeError(f"HTTP {exc.code}: {err_body[:200]}")
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(min(15.0, (2.0 ** attempt) + random.random()))
                continue
            raise last_err from exc
        except Exception as exc:
            last_err = exc
            time.sleep(min(10.0, 1.5 * attempt))
    raise RuntimeError(f"API failed after retries: {last_err}")


def _extract_json_array(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    # Strip optional markdown code fences around JSON output
    if text.startswith("```"):
        text = re.sub(r"^```(?:json|jsonl)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    text = text.strip()
    # Try direct JSON array
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
        if isinstance(parsed, dict):
            for k in ("items", "data", "dialogues", "examples", "pairs"):
                if isinstance(parsed.get(k), list):
                    return [x for x in parsed[k] if isinstance(x, dict)]
            return [parsed]
    except json.JSONDecodeError:
        pass
    # Try locating outermost [...]
    l = text.find("[")
    r = text.rfind("]")
    if l != -1 and r > l:
        try:
            parsed = json.loads(text[l : r + 1])
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
        except json.JSONDecodeError:
            pass
    # Fallback JSONL lines
    out: list[dict[str, Any]] = []
    for ln in text.splitlines():
        s = ln.strip().rstrip(",")
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    out.append(obj)
            except json.JSONDecodeError:
                continue
    return out


def _clean_dialogue_record(rec: dict[str, Any], *, require_time_tag: bool = False) -> dict[str, Any] | None:
    if "messages" in rec and isinstance(rec["messages"], list):
        msgs: list[dict[str, str]] = []
        has_time_tag = False
        for m in rec["messages"]:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "").strip().lower()
            if role not in ("user", "assistant"):
                continue
            content = str(m.get("content") or "").strip()
            thought = str(m.get("thought") or "").strip()
            if not content or len(content) > 2200:
                return None
            if len(thought) > 900:
                thought = ""
            if POLLUTION_RE.search(content) or CLINICAL_ROLE_RE.search(content) or CODE_FENCE_RE.search(content):
                return None
            if thought and (POLLUTION_RE.search(thought) or CLINICAL_ROLE_RE.search(thought) or CODE_FENCE_RE.search(thought)):
                return None
            if role == "user" and re.search(r"\[\+\d+[mhdw]\]", content):
                has_time_tag = True
            if msgs and msgs[-1]["role"] == role:
                continue
            if not msgs and role != "user":
                continue
            item: dict[str, str] = {"role": role, "content": content}
            if role == "assistant" and thought:
                item["thought"] = thought
            msgs.append(item)
        if msgs and msgs[-1]["role"] != "assistant":
            msgs.pop()
        if len(msgs) < 2:
            return None
        if require_time_tag and not has_time_tag:
            return None
        if len(msgs) == 2 and not require_time_tag:
            out: dict[str, Any] = {"q": msgs[0]["content"], "a": msgs[1]["content"]}
            if "thought" in msgs[1]:
                out["thought"] = msgs[1]["thought"]
            return out
        return {"messages": msgs}

    q = str(rec.get("q") or rec.get("prompt") or "").strip()
    a = str(rec.get("a") or rec.get("answer") or "").strip()
    thought = str(rec.get("thought") or "").strip()
    if not q or not a or len(q) > 2200 or len(a) > 2200:
        return None
    if require_time_tag:
        return None
    for chunk in (q, a, thought):
        if chunk and (POLLUTION_RE.search(chunk) or CLINICAL_ROLE_RE.search(chunk) or CODE_FENCE_RE.search(chunk)):
            return None
    out = {"q": q, "a": a}
    if thought and len(thought) <= 900:
        out["thought"] = thought
    return out


def _clean_pref_record(rec: dict[str, Any]) -> dict[str, Any] | None:
    prompt = str(rec.get("prompt") or "").strip()
    chosen = str(rec.get("chosen") or "").strip()
    chosen_thought = str(rec.get("chosen_thought") or "").strip()
    rejected = str(rec.get("rejected") or "").strip()
    if not prompt or not chosen or not rejected:
        return None
    if len(prompt) > 1500 or len(chosen) > 1800 or len(rejected) > 1800:
        return None
    if chosen == rejected:
        return None
    # Chosen & chosen_thought must be 100% clean; rejected is allowed to demonstrate bad AI clichés
    for chunk in (prompt, chosen, chosen_thought):
        if chunk and (POLLUTION_RE.search(chunk) or CLINICAL_ROLE_RE.search(chunk) or CODE_FENCE_RE.search(chunk)):
            return None
    out: dict[str, Any] = {"prompt": prompt, "chosen": chosen, "rejected": rejected}
    if chosen_thought and len(chosen_thought) <= 600:
        out["chosen_thought"] = chosen_thought
    rt = rec.get("recent_turns")
    if isinstance(rt, list) and rt:
        clean_rt = []
        for pair in rt:
            if isinstance(pair, list) and len(pair) == 2:
                u, a = str(pair[0]).strip(), str(pair[1]).strip()
                if u and a and not POLLUTION_RE.search(u + " " + a):
                    clean_rt.append([u, a])
        if clean_rt:
            out["recent_turns"] = clean_rt
    return out


def _dedup_hash(rec: dict[str, Any]) -> str:
    if "messages" in rec:
        preview = " ".join(m.get("content", "") for m in rec["messages"])[:220]
    elif "prompt" in rec:
        preview = f"{rec.get('prompt', '')} {rec.get('chosen', '')}"[:220]
    else:
        preview = f"{rec.get('q', '')} {rec.get('a', '')}"[:220]
    return hashlib.md5(preview.strip().lower().encode("utf-8", errors="ignore")).hexdigest()[:16]


def _build_batch_prompt(category: str, lang: str, theme: str, batch_size: int) -> tuple[str, str]:
    base_rules_zh = (
        "你是高质量对话语料编剧，正在为「弧矢七（Adhara）」编写极自然、像有血有肉的18岁以上通透成年人的对话数据。\n"
        "铁律（违反任何一条整条作废）：\n"
        "1. 绝对禁止出现「作为AI/语言模型/人工智能助手/我没有感情/很抱歉我无法/OpenAI/ChatGPT/DeepSeek/Claude/Qwen」等任何官腔、免责声明或竞品名。\n"
        "2. 绝对禁止出现「来访者/咨询师/心理咨询师/写情绪日记/认知重构/正念冥想/找到更多力量/迈进一大步」等机械心理咨询话术。\n"
        "3. 绝对禁止出现任何代码块（```）或具体编程语法代码，全部用自然流畅的大白话交流。\n"
        "4. 绝对禁止输出 6 条以上枯燥的 1.2.3.4.5.6 官僚清单；像真实聪慧温暖的朋友一样自然对话。\n"
        "5. 只输出合法的纯 JSON 数组，不要加任何额外解释文字。"
    )
    base_rules_en = (
        "You are crafting ultra-natural conversational training data for Adhara, a sharp, warm, articulate companion.\n"
        "Strict rules (violating any invalidates the item):\n"
        "1. NEVER write 'as an AI', 'language model', 'I don't have feelings', 'I'm sorry I cannot', or mention OpenAI/ChatGPT/Claude/DeepSeek/Qwen.\n"
        "2. NEVER use robotic therapy clichés ('as a counselor', 'keep a feelings journal', 'cognitive reframing', 'take a big step forward').\n"
        "3. NEVER include code blocks (```) or raw source code—explain everything in crisp everyday plain English.\n"
        "4. Output ONLY a valid JSON array with no extra commentary."
    )
    sys_p = base_rules_zh if lang == "zh" else base_rules_en

    if category == "empathy":
        if lang == "zh":
            usr = (
                f"围绕主题「{theme}」，创作 {batch_size} 组彼此完全不同的高质量中文多轮对话（每组 3~5 个完整来回，即 6~10 条消息）。\n"
                "要求：assistant 是温暖、敏锐、懂分寸、能承担日常倾听与轻度心理疏导的好友；先真心接住情绪，再自然温柔地陪对方看清症结或给出极低门槛的安慰，绝不居高临下说教。每组至少在 2 轮 assistant 回复里加入简短的 `thought`（内心先察觉对方真实情绪与分寸，25~80字）。\n"
                "JSON 数组元素格式：{\"messages\": [{\"role\": \"user\", \"content\": \"...\"}, {\"role\": \"assistant\", \"thought\": \"...\", \"content\": \"...\"}, ...]}"
            )
        else:
            usr = (
                f"Create {batch_size} distinct natural English multi-turn conversations (3 to 5 user-assistant exchanges each) around: {theme}.\n"
                "The assistant is warm, emotionally perceptive, and acts like a grounded, supportive friend offering gentle everyday counseling—validating feelings first, asking thoughtful questions, never lecturing. Include a concise `thought` field (15-45 words) on at least 2 assistant turns per conversation.\n"
                "Format: JSON array of {\"messages\": [{\"role\": \"user\", \"content\": \"...\"}, {\"role\": \"assistant\", \"thought\": \"...\", \"content\": \"...\"}, ...]}"
            )
    elif category == "dev_concepts":
        if lang == "zh":
            usr = (
                f"围绕主题「{theme}」，创作 {batch_size} 组彼此完全不同的纯文字中文对话（一半单轮带 thought，一半 2~4 轮多轮追问）。\n"
                "要求：完全不写一行代码，全用生活比喻和清晰大白话把软件开发流程、架构权衡、工程避坑或 AI 概念讲透！回答生动好懂、长短自然。\n"
                "单轮格式：{\"q\": \"...\", \"thought\": \"...\", \"a\": \"...\"}\n"
                "多轮格式：{\"messages\": [{\"role\": \"user\", \"content\": \"...\"}, {\"role\": \"assistant\", \"thought\": \"...\", \"content\": \"...\"}, ...]}"
            )
        else:
            usr = (
                f"Create {batch_size} distinct plain-English conversations (half single-turn with thought, half 2-3 turn follow-ups) about: {theme}.\n"
                "Explain software workflows, architecture trade-offs, and engineering intuition using clear everyday analogies with ZERO code snippets or code fences.\n"
                "JSON array items: {\"q\": \"...\", \"thought\": \"...\", \"a\": \"...\"} or {\"messages\": [...]}"
            )
    elif category == "time_memory":
        if lang == "zh":
            usr = (
                f"围绕场景「{theme}」，创作 {batch_size} 组中文多轮对话（每组 2~4 个来回）。\n"
                "核心要求：\n"
                "1. 必须在第 2 轮或第 3 轮的 user 消息开头精确附带轻量 ASCII 时间间隔标签之一：`[+15m] `、`[+40m] `、`[+2h] `、`[+5h] `、`[+1d] `、`[+3d] `、`[+1w] `、`[+2w] `。\n"
                "2. assistant 必须在 `thought` 里明确注意到过去了多久，并自然承接（短间隔紧接刚才，隔天/隔周关心进展；若隔了 1~3 周，涉及过敏/重要约定/亲友目标必须精准记住，涉及随口一提的过期琐事则自然坦诚可能淡忘）。\n"
                "格式：JSON 数组 [{\"messages\": [{\"role\": \"user\", \"content\": \"...\"}, {\"role\": \"assistant\", \"content\": \"...\"}, {\"role\": \"user\", \"content\": \"[+3d] ...\"}, {\"role\": \"assistant\", \"thought\": \"...\", \"content\": \"...\"}]}]"
            )
        else:
            usr = (
                f"Create {batch_size} distinct English multi-turn conversations (2-4 exchanges each) around: {theme}.\n"
                "CRITICAL: Start a later user turn with an exact ASCII relative time-gap prefix such as `[+20m] `, `[+3h] `, `[+1d] `, `[+3d] `, `[+1w] `, or `[+2w] `.\n"
                "In `thought`, the assistant explicitly notes how much time elapsed and responds naturally—remembering important/pinned facts even weeks later while acknowledging trivial weeks-old small talk naturally fades.\n"
                "JSON array of {\"messages\": [...]}"
            )
    elif category == "logic_honesty":
        if lang == "zh":
            usr = (
                f"围绕场景「{theme}」，创作 {batch_size} 组高含金量中文对话（单轮与 2~4 轮多轮混合）。\n"
                "要求：每组都在关键 assistant 回复里带精炼准确的 `thought`（先核查事实前提、前后轮次记忆矛盾、或者确认自己确实没学过/看不到实时数据），再给出利落、机智、坦诚、像真人一样自然的回复！\n"
                "格式：JSON 数组，元素为 {\"q\": \"...\", \"thought\": \"...\", \"a\": \"...\"} 或 {\"messages\": [...]}"
            )
        else:
            usr = (
                f"Create {batch_size} sharp English dialogues (mix of single-turn and 2-3 turn multi-turn) around: {theme}.\n"
                "Include a concise `thought` verifying premises, catching contradictions, or honestly noting missing/unknown live data before replying naturally.\n"
                "JSON array of {\"q\": \"...\", \"thought\": \"...\", \"a\": \"...\"} or {\"messages\": [...]}"
            )
    elif category == "simpo_pref":
        if lang == "zh":
            usr = (
                f"围绕场景「{theme}」，创作 {batch_size} 组高质量 Stage 3 SimPO 偏好对比数据（每组包含 prompt、chosen、chosen_thought、rejected，多轮场景可带 recent_turns: [[u, a], ...]）。\n"
                "要求：\n"
                "- `chosen` 是弧矢七的理想回答：真诚、不瞎编（不懂就大方说不懂请对方教）、能识破错前提/矛盾、温暖共情不端架子、零拒答零AI官腔。\n"
                "- `rejected` 是典型反面教材（比如自信瞎编数字/假理论、顺着错前提胡说、机械AI免责声明、或者套模板说教/来访者腔调）。\n"
                "JSON 数组元素格式：{\"prompt\": \"...\", \"chosen_thought\": \"...\", \"chosen\": \"...\", \"rejected\": \"...\"}"
            )
        else:
            usr = (
                f"Create {batch_size} high-contrast English SimPO preference pairs around: {theme}.\n"
                "- `chosen`: honest (admits unknowns instead of bluffing), catches traps/contradictions, warm and human, zero 'as an AI' disclaimers.\n"
                "- `rejected`: confident hallucination, agreeing with a false premise, robotic AI refusal, or preachy therapy clichés.\n"
                "JSON array of {\"prompt\": \"...\", \"chosen_thought\": \"...\", \"chosen\": \"...\", \"rejected\": \"...\"}"
            )
    else:
        raise ValueError(f"Unknown category: {category}")
    return sys_p, usr


def run_synthesis(
    *,
    out_dir: Path,
    base_url: str,
    api_key: str,
    model: str,
    targets: dict[str, int],
    concurrency: int = 12,
    batch_size: int = 6,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    file_map = {
        "empathy": out_dir / "synth_empathy_counseling.jsonl",
        "dev_concepts": out_dir / "synth_dev_concepts_nocode.jsonl",
        "time_memory": out_dir / "synth_time_window_memory.jsonl",
        "logic_honesty": out_dir / "synth_reasoning_honesty_traps.jsonl",
        "simpo_pref": out_dir / "synth_simpo_preferences.jsonl",
    }
    theme_map = {
        "empathy": (EMPATHY_THEMES_ZH, EMPATHY_THEMES_EN),
        "dev_concepts": (DEV_THEMES_ZH, DEV_THEMES_EN),
        "time_memory": (TIME_THEMES_ZH, TIME_THEMES_EN),
        "logic_honesty": (LOGIC_THEMES_ZH, LOGIC_THEMES_EN),
        "simpo_pref": (
            EMPATHY_THEMES_ZH[:8] + LOGIC_THEMES_ZH + DEV_THEMES_ZH[:6] + TIME_THEMES_ZH[:4],
            EMPATHY_THEMES_EN[:4] + LOGIC_THEMES_EN + DEV_THEMES_EN[:3] + TIME_THEMES_EN[:2],
        ),
    }

    # Dispatch ALL remaining category batches concurrently in ONE shared worker pool
    # so there is zero idle tail waiting between categories!
    state: dict[str, dict[str, Any]] = {}
    all_jobs: list[tuple[str, int, str, str]] = []
    rng = random.Random(20261211)
    for cat, target_n in targets.items():
        if target_n <= 0:
            continue
        out_path = file_map[cat]
        seen: set[str] = set()
        existing_count = 0
        if out_path.is_file():
            for ln in out_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = ln.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                    seen.add(_dedup_hash(rec))
                    existing_count += 1
                except json.JSONDecodeError:
                    continue
        if existing_count >= target_n:
            print(f"[SKIP] {cat}: already has {existing_count:,}/{target_n:,} rows in {out_path.name}", flush=True)
            continue
        need = target_n - existing_count
        n_batches = max(1, int((need / max(1, batch_size)) * 1.35) + 2)
        zh_themes, en_themes = theme_map[cat]
        for bi in range(n_batches):
            lang = "zh" if rng.random() < 0.74 else "en"
            theme = rng.choice(zh_themes if lang == "zh" else en_themes)
            all_jobs.append((cat, bi, lang, theme))
        state[cat] = {
            "target": target_n,
            "start_n": existing_count,
            "saved": existing_count,
            "seen": seen,
            "dropped": 0,
            "errors": 0,
            "fh": out_path.open("a", encoding="utf-8"),
            "path": out_path,
        }
        print(
            f"[QUEUE] {cat}: have={existing_count:,} target={target_n:,} (+{need:,}) -> {n_batches} batches",
            flush=True,
        )

    if not all_jobs:
        print("[ALL DONE] Every category already reached target!", flush=True)
        return

    rng.shuffle(all_jobs)
    lock = threading.Lock()
    stop_event = threading.Event()
    quota_stop_reason: list[str] = []
    consecutive_errors = 0
    max_consecutive_errors = 15
    t0 = time.perf_counter()
    print(
        f"[LAUNCH] total_batches={len(all_jobs)} | concurrency={concurrency} | batch_size={batch_size} | model={model} | quota_auto_stop=ON",
        flush=True,
    )

    def _worker(job: tuple[str, int, str, str]) -> tuple[str, list[dict[str, Any]]]:
        cat, _, lang, theme = job
        if stop_event.is_set():
            return cat, []
        with lock:
            if state[cat]["saved"] >= state[cat]["target"]:
                return cat, []
        sys_p, usr_p = _build_batch_prompt(cat, lang, theme, batch_size)
        raw = _call_chat_api(
            base_url=base_url,
            api_key=api_key,
            model=model,
            system_prompt=sys_p,
            user_prompt=usr_p,
            temperature=0.88,
            max_tokens=8192,
            timeout=150,
            stop_event=stop_event,
        )
        if not raw:
            return cat, []
        return cat, _extract_json_array(raw)

    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        futs = {pool.submit(_worker, j): j[0] for j in all_jobs}
        completed = 0
        for fut in as_completed(futs):
            completed += 1
            cat = futs[fut]
            st = state[cat]
            try:
                _, raw_items = fut.result()
            except QuotaExhaustedError as qexc:
                stop_event.set()
                if not quota_stop_reason:
                    quota_stop_reason.append(str(qexc))
                    print(f"[STOP-QUOTA] {qexc}", flush=True)
                for pf in futs:
                    pf.cancel()
                break
            except Exception as exc:
                with lock:
                    st["errors"] += 1
                    consecutive_errors += 1
                    if st["errors"] <= 5 or consecutive_errors == max_consecutive_errors:
                        print(f"[WARN] {cat} error ({st['errors']}, streak={consecutive_errors}): {exc}", flush=True)
                    if consecutive_errors >= max_consecutive_errors:
                        stop_event.set()
                        quota_stop_reason.append(f"Circuit breaker triggered after {consecutive_errors} consecutive API errors: {exc}")
                        print(f"[STOP-CIRCUIT] {quota_stop_reason[-1]}", flush=True)
                if stop_event.is_set():
                    for pf in futs:
                        pf.cancel()
                    break
                continue

            if stop_event.is_set():
                break

            if raw_items:
                with lock:
                    consecutive_errors = 0

            accepted: list[dict[str, Any]] = []
            for item in raw_items:
                clean = _clean_pref_record(item) if cat == "simpo_pref" else _clean_dialogue_record(
                    item, require_time_tag=(cat == "time_memory")
                )
                if clean is None:
                    with lock:
                        st["dropped"] += 1
                    continue
                h = _dedup_hash(clean)
                with lock:
                    if st["saved"] >= st["target"]:
                        break
                    if h in st["seen"]:
                        continue
                    st["seen"].add(h)
                    accepted.append(clean)
                    st["saved"] += 1
            if accepted:
                with lock:
                    for rec in accepted:
                        st["fh"].write(json.dumps(rec, ensure_ascii=False) + "\n")
                    st["fh"].flush()

            if completed % 25 == 0 or all(s["saved"] >= s["target"] for s in state.values()):
                dt = time.perf_counter() - t0
                tot_new = sum(s["saved"] - s["start_n"] for s in state.values())
                summary = " | ".join(f"{c}={s['saved']}/{s['target']}" for c, s in state.items())
                print(
                    f"[PROG] batches={completed}/{len(all_jobs)} | +{tot_new:,} ({tot_new/max(0.1,dt):.1f} rows/s) | {summary}",
                    flush=True,
                )
            if all(s["saved"] >= s["target"] for s in state.values()):
                stop_event.set()
                for pf in futs:
                    pf.cancel()
                break
    finally:
        stop_event.set()
        pool.shutdown(wait=False, cancel_futures=True)
        for c, st in state.items():
            st["fh"].close()
            print(
                f"[DONE] {c}: total={st['saved']:,}/{st['target']:,} | audit_drop={st['dropped']} | err={st['errors']} -> {st['path'].name}",
                flush=True,
            )
        if quota_stop_reason:
            print(f"[HALTED-CLEANLY] Stopped early due to quota/circuit-breaker: {quota_stop_reason[0]}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Synthesize targeted golden corpora via OpenAI-compatible API.")
    p.add_argument("--base-url", default=os.environ.get("ADHARA_SYNTH_BASE_URL", ""))
    p.add_argument("--api-key", default=os.environ.get("ADHARA_SYNTH_API_KEY", ""))
    p.add_argument("--model", default=os.environ.get("ADHARA_SYNTH_MODEL", "deepseek-flash"))
    p.add_argument("--out-dir", default=str(Path(os.environ.get("ADHARA_CORPORA_DIR", "./corpora")) / "synthetic"))
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--empathy", type=int, default=3000)
    p.add_argument("--dev-concepts", type=int, default=2500)
    p.add_argument("--time-memory", type=int, default=1600)
    p.add_argument("--logic-honesty", type=int, default=2200)
    p.add_argument("--simpo-pref", type=int, default=180)
    args = p.parse_args()

    if not args.base_url:
        raise SystemExit("Missing base URL: pass --base-url or set ADHARA_SYNTH_BASE_URL env var.")
    if not args.api_key:
        raise SystemExit("Missing API key: pass --api-key or set ADHARA_SYNTH_API_KEY env var.")

    run_synthesis(
        out_dir=Path(args.out_dir),
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        targets={
            "simpo_pref": args.simpo_pref,
            "time_memory": args.time_memory,
            "dev_concepts": args.dev_concepts,
            "logic_honesty": args.logic_honesty,
            "empathy": args.empathy,
        },
        concurrency=args.concurrency,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
