#!/usr/bin/env python3
"""Offline synthesis from an explicitly supplied curriculum and API endpoint."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import random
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

from scripts.build_corpus import contains_code, excluded


class QuotaExhaustedError(RuntimeError):
    """Raised immediately when the API reports exhausted quota/balance so synthesis halts cleanly."""

def _quota_error(message: str) -> bool:
    text = "".join(ch for ch in message.casefold() if ch.isalnum())
    return any(tag in text for tag in ("quota", "insufficientbalance", "insufficientcredit", "outofcredit",
                                       "billing", "paymentrequired", "nobalance", "arrear", "余额不足", "额度",
                                       "欠费", "请充值", "insufficientfund", "outofbalance"))


def _has_time_tag(text: str) -> bool:
    for tail in text.split("[+")[1:]:
        field, end, _ = tail.partition("]")
        if end and len(field) > 1 and field[-1] in "mhdw" and field[:-1].isdecimal():
            return True
    return False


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
                if _quota_error(err_txt):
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
            if exc.code in (401, 402) or _quota_error(err_body):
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
        text = text[3:].removesuffix(chr(96) * 3).strip()
        for tag in ("jsonl", "json"):
            if text[:len(tag)].lower() == tag:
                text = text[len(tag):].strip()
                break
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
            if excluded(content) or contains_code(content):
                return None
            if thought and (excluded(thought) or contains_code(thought)):
                return None
            if role == "user" and _has_time_tag(content):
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
        if chunk and (excluded(chunk) or contains_code(chunk)):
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
        if chunk and (excluded(chunk) or contains_code(chunk)):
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
                if u and a and not excluded(u + " " + a):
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


def run_synthesis(
    *,
    out_dir: Path,
    base_url: str,
    api_key: str,
    model: str,
    targets: dict[str, int],
    curriculum: dict,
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
    theme_map = {name: (spec["zh"]["themes"], spec["en"]["themes"]) for name, spec in curriculum.items()}
    for name, count in targets.items():
        if count and (name not in theme_map or not all(theme_map[name])):
            raise ValueError(f"missing external curriculum for {name}")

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
        item = curriculum[cat][lang]
        sys_p = item["system"]
        usr_p = item["prompt"].replace("{theme}", theme).replace("{batch_size}", str(batch_size))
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
    p.add_argument("--curriculum", type=Path, required=True,
                   help="JSON category -> zh/en -> {system, prompt, themes}. Placeholders {theme}, {batch_size}.")
    args = p.parse_args()

    if not args.base_url:
        raise SystemExit("Missing base URL: pass --base-url or set ADHARA_SYNTH_BASE_URL env var.")
    if not args.api_key:
        raise SystemExit("Missing API key: pass --api-key or set ADHARA_SYNTH_API_KEY env var.")

    run_synthesis(
        out_dir=Path(args.out_dir),
        curriculum=json.loads(args.curriculum.read_text(encoding="utf-8")),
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
