"""Dreaming RLVR / GRPO Engine, Pluggable Objective Verifiers, and System-2 Search for Adhara2.5.

Pure PyTorch + Python standard-library implementation (zero external LLM / RL frameworks):
1. Safe Objective Verifiers (zero human labels, zero LLM-as-a-judge):
   - ExactMathVerifier: AST-sandboxed arithmetic expression evaluator + intermediate step checker.
   - SymbolicRuleVerifier: deterministic Python oracle for logic / multi-hop / algorithmic tasks.
   - PythonUnitTestVerifier: isolated subprocess Python test runner with strict timeout.
2. System-2 Reasoning with Native PRM Backtracking (reason_with_search):
   - Combines Continuous Latent <MEM> Thinking, Test-Time Depth Scaling (latent_steps),
     native ProcessValueHead V(h_t) mid-trajectory dead-end pruning/backtracking, and
     epistemic uncertainty ranking.
3. DreamingGRPOTrainer:
   - Reference-free Group Relative Policy Optimization (GRPO) with PPO clipping, k3 KL anchor,
     end-to-end gradients through continuous latent thought steps, simultaneous PRM value_head
     distillation from real verifier outcomes, and optional Sketch-ONSP orthogonal null-space
     projection for zero-forgetting continual reasoning evolution.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import os
import random
import re
import secrets
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .config import EOS_ID
from .device_utils import autocast_context
from .neurogenic import OrthogonalNullSpaceProjector
from .sparse_modules import update_router_bias


@dataclass
class VerificationResult:
    passed: bool
    reward: float
    detail: str = ""


class ObjectiveVerifier(Protocol):
    def verify(self, response: str, meta: dict[str, Any]) -> VerificationResult:
        ...


_SAFE_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_eval_arithmetic(expr: str) -> float:
    """Safely evaluate a pure numeric arithmetic expression via AST (never calls eval)."""
    cleaned = str(expr or "").strip()
    if not cleaned or len(cleaned) > 256:
        raise ValueError("empty or oversized expression")
    tree = ast.parse(cleaned, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return float(_SAFE_UNARYOPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > 16.0 or abs(left) > 1e6:
                    raise ValueError("exponent out of safe bounds")
                return float(left ** right)
            if type(node.op) in _SAFE_BINOPS:
                if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and abs(right) < 1e-12:
                    raise ZeroDivisionError("division by zero")
                return float(_SAFE_BINOPS[type(node.op)](left, right))
        raise ValueError(f"disallowed AST node: {type(node).__name__}")

    val = _eval(tree)
    if not math.isfinite(val):
        raise ValueError("non-finite arithmetic result")
    return val


_NUM_PATTERN = re.compile(r"[-+]?\d+(?:\.\d+)?")
_EQ_PATTERN = re.compile(r"([-+]?\d+(?:\.\d+)?(?:\s*[+\-*/%]\s*[-+]?\d+(?:\.\d+)?)+)\s*=\s*([-+]?\d+(?:\.\d+)?)")


class ExactMathVerifier:
    """Objective arithmetic verifier supporting exact answer match + optional guarded partial step credit."""

    def __init__(self, *, tol: float = 1e-4, partial_step_reward: float = 0.0) -> None:
        self.tol = float(tol)
        self.partial_step_reward = max(0.0, min(0.5, float(partial_step_reward)))

    @staticmethod
    def extract_final_number(text: str) -> float | None:
        raw = str(text or "").strip()
        if not raw:
            return None
        for marker in ("####", "Answer:", "ANSWER:", "="):
            if marker in raw:
                tail = raw.rsplit(marker, 1)[-1]
                nums = _NUM_PATTERN.findall(tail)
                if nums:
                    return float(nums[0])
        nums = _NUM_PATTERN.findall(raw)
        return float(nums[-1]) if nums else None

    def verify(self, response: str, meta: dict[str, Any]) -> VerificationResult:
        if "answer" in meta and meta["answer"] is not None:
            expected = float(meta["answer"])
        elif "expression" in meta:
            expected = safe_eval_arithmetic(str(meta["expression"]))
        else:
            raise ValueError("ExactMathVerifier requires 'answer' or 'expression' in task meta")

        pred = self.extract_final_number(response)
        if pred is not None and abs(pred - expected) <= self.tol:
            return VerificationResult(passed=True, reward=1.0, detail=f"exact_match:{pred}")

        # Optional anti-hacking partial credit for valid non-trivial intermediate steps tied to problem operands
        if self.partial_step_reward > 0.0:
            expr_raw = str(meta.get("expression") or "")
            problem_nums = {round(float(x), 6) for x in _NUM_PATTERN.findall(expr_raw)} if expr_raw else set()
            valid_eqs = 0
            for lhs, rhs in _EQ_PATTERN.findall(str(response or "")):
                try:
                    lhs_nums = {round(float(x), 6) for x in _NUM_PATTERN.findall(lhs)}
                    if problem_nums:
                        if lhs_nums.isdisjoint(problem_nums):
                            continue
                    elif lhs_nums and all(abs(v) <= 2.0 for v in lhs_nums):
                        continue
                    if abs(safe_eval_arithmetic(lhs) - float(rhs)) <= self.tol:
                        valid_eqs += 1
                except Exception:
                    continue
            if valid_eqs > 0:
                return VerificationResult(
                    passed=False,
                    reward=self.partial_step_reward,
                    detail=f"partial_valid_steps:{valid_eqs};pred={pred};exp={expected}",
                )
        return VerificationResult(passed=False, reward=0.0, detail=f"mismatch:pred={pred};exp={expected}")


class SymbolicRuleVerifier:
    """Deterministic programmable verifier for symbolic, logical, or token-level reasoning tasks."""

    def __init__(self, oracle: Callable[[str, dict[str, Any]], VerificationResult]) -> None:
        self.oracle = oracle

    def verify(self, response: str, meta: dict[str, Any]) -> VerificationResult:
        return self.oracle(response, meta)


_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_SENSITIVE_ENV_FRAGMENTS = ("TOKEN", "KEY", "SECRET", "PASS", "AUTH", "CREDENTIAL", "HF_", "OPENAI", "ANTHROPIC")


def _sanitized_sandbox_env(work_dir: str) -> dict[str, str]:
    """Build a stripped subprocess environment removing host credentials/tokens."""
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if any(frag in ku for frag in _SENSITIVE_ENV_FRAGMENTS):
            continue
        if ku in ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "LANG", "LC_ALL"):
            env[k] = v
    env["TEMP"] = work_dir
    env["TMP"] = work_dir
    env["TMPDIR"] = work_dir
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _run_sandboxed_python(
    script: str, *, timeout_s: float = 2.0, max_output_chars: int = 8192
) -> tuple[int, str, str, bool]:
    """Execute Python code in an isolated temp directory with stripped env and hard timeout."""
    with tempfile.TemporaryDirectory(prefix="adhara_rlvr_") as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                capture_output=True,
                text=True,
                timeout=max(0.2, float(timeout_s)),
                cwd=tmpdir,
                env=_sanitized_sandbox_env(tmpdir),
            )
            out = (proc.stdout or "")[:max_output_chars]
            err = (proc.stderr or "")[:max_output_chars]
            return int(proc.returncode), out, err, False
        except subprocess.TimeoutExpired:
            return -1, "", "TimeoutExpired", True


class ExactStringVerifier:
    """Objective verifier for exact, normalized, multi-answer, or regex-matched reasoning tasks."""

    def __init__(self, *, case_sensitive: bool = False) -> None:
        self.case_sensitive = bool(case_sensitive)

    @staticmethod
    def _extract_answer_tail(text: str) -> str:
        raw = str(text or "").strip()
        for marker in ("####", "Answer:", "ANSWER:"):
            if marker in raw:
                return raw.rsplit(marker, 1)[-1].strip()
        return raw

    def _norm(self, text: str) -> str:
        s = re.sub(r"\s+", " ", str(text or "").strip())
        return s if self.case_sensitive else s.lower()

    def verify(self, response: str, meta: dict[str, Any]) -> VerificationResult:
        tail = self._extract_answer_tail(response)
        pattern = meta.get("pattern")
        if pattern:
            flags = 0 if self.case_sensitive else re.IGNORECASE
            matched = (
                re.search(str(pattern), tail, flags=flags) is not None
                or re.search(str(pattern), str(response or ""), flags=flags) is not None
            )
            return VerificationResult(
                passed=matched,
                reward=1.0 if matched else 0.0,
                detail="regex_match" if matched else "regex_mismatch",
            )

        expected = meta.get("expected")
        if expected is None:
            expected = meta.get("answers")
        if expected is None:
            raise ValueError("ExactStringVerifier requires 'expected', 'answers', or 'pattern' in task meta")
        targets = [expected] if isinstance(expected, str) else [str(x) for x in expected]
        norm_tail = self._norm(tail)
        norm_full = self._norm(response)
        for tgt in targets:
            nt = self._norm(tgt)
            if nt and (norm_tail == nt or norm_full == nt):
                return VerificationResult(passed=True, reward=1.0, detail=f"exact_match:{tgt}")
        return VerificationResult(passed=False, reward=0.0, detail=f"mismatch:got={norm_tail[:80]}")


def _run_python_tests_tamperproof(
    code: str,
    tests: Sequence[str],
    *,
    timeout_s: float = 2.0,
    max_output_chars: int = 8192,
) -> dict[str, Any]:
    """Run candidate code and assertions in an isolated namespace with random nonce result file.

    User code cannot spoof pass counts via stdout prints or ``sys.exit(0)`` because results are
    reported strictly through a pre-bound file handle with a per-run cryptographic nonce.
    """
    nonce = secrets.token_hex(16)
    res_name = f".adhara_res_{secrets.token_hex(8)}.json"
    with tempfile.TemporaryDirectory(prefix="adhara_rlvr_") as tmpdir:
        res_path = os.path.join(tmpdir, res_name)
        harness = "\n".join(
            [
                "import json as _json",
                "_open = open",
                "_dumps = _json.dumps",
                f"_res_path = {res_path!r}",
                f"_nonce = {nonce!r}",
                f"_tests = {list(tests)!r}",
                f"_code = {code!r}",
                "_ns = {'__name__': '__main__'}",
                "_passed = 0",
                "_total = len(_tests)",
                "_errs = []",
                "_code_err = ''",
                "try:",
                "    exec(compile(_code, '<solution>', 'exec'), _ns)",
                "except BaseException as _e:",
                "    _code_err = type(_e).__name__ + ': ' + str(_e)[:200]",
                "if not _code_err:",
                "    for _stmt in _tests:",
                "        try:",
                "            exec(compile(_stmt, '<test>', 'exec'), _ns)",
                "            _passed += 1",
                "        except BaseException as _e:",
                "            _errs.append(str(_stmt) + ' -> ' + type(_e).__name__ + ': ' + str(_e)[:120])",
                "with _open(_res_path, 'w', encoding='utf-8') as _fh:",
                "    _fh.write(_dumps({'nonce': _nonce, 'passed': _passed, 'total': _total, 'errs': _errs[:2], 'code_err': _code_err}))",
            ]
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                capture_output=True,
                text=True,
                timeout=max(0.2, float(timeout_s)),
                cwd=tmpdir,
                env=_sanitized_sandbox_env(tmpdir),
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "timed_out": True, "passed": 0, "total": max(1, len(tests)), "errs": [], "code_err": "TimeoutExpired"}
        except Exception as exc:
            return {"ok": False, "timed_out": False, "passed": 0, "total": max(1, len(tests)), "errs": [], "code_err": str(exc)[:200]}

        if not os.path.isfile(res_path):
            err_tail = ((proc.stderr or "")[:max_output_chars]).strip().splitlines()
            return {
                "ok": False,
                "timed_out": False,
                "passed": 0,
                "total": max(1, len(tests)),
                "errs": [],
                "code_err": err_tail[-1][:200] if err_tail else "missing_verifier_result",
            }
        try:
            data = json.loads(Path(res_path).read_text(encoding="utf-8"))
        except Exception:
            return {"ok": False, "timed_out": False, "passed": 0, "total": max(1, len(tests)), "errs": [], "code_err": "corrupt_verifier_result"}
        if data.get("nonce") != nonce:
            return {"ok": False, "timed_out": False, "passed": 0, "total": max(1, len(tests)), "errs": [], "code_err": "nonce_mismatch"}
        total_n = max(1, len(tests))
        passed_n = max(0, min(total_n, int(data.get("passed", 0))))
        code_err = str(data.get("code_err") or "")
        return {
            "ok": (not code_err and proc.returncode == 0),
            "timed_out": False,
            "passed": passed_n,
            "total": total_n,
            "errs": [str(x)[:200] for x in (data.get("errs") or [])],
            "code_err": code_err,
        }


class PythonUnitTestVerifier:
    """Isolated subprocess Python unit-test verifier with stripped env, nonce channel & hard timeout."""

    def __init__(self, *, timeout_s: float = 2.0) -> None:
        self.timeout_s = max(0.2, float(timeout_s))

    @staticmethod
    def extract_code(response: str) -> str:
        raw = str(response or "")
        m = _CODE_BLOCK_RE.search(raw)
        return m.group(1).strip() if m else raw.strip()

    def verify(self, response: str, meta: dict[str, Any]) -> VerificationResult:
        tests: Sequence[str] = meta.get("tests") or ()
        if not tests:
            raise ValueError("PythonUnitTestVerifier requires non-empty 'tests' list in task meta")
        code = self.extract_code(response)
        if not code:
            return VerificationResult(passed=False, reward=0.0, detail="empty_code")

        res = _run_python_tests_tamperproof(code, tests, timeout_s=self.timeout_s)
        if res["timed_out"]:
            return VerificationResult(passed=False, reward=0.0, detail="timeout")
        if res["code_err"] or not res["ok"]:
            return VerificationResult(
                passed=False,
                reward=0.0,
                detail=f"runtime_or_syntax_error:{res['code_err']}" if res["code_err"] else "runtime_or_syntax_error",
            )
        passed_n, total_n = int(res["passed"]), int(res["total"])
        return VerificationResult(
            passed=(passed_n == total_n),
            reward=float(passed_n) / float(total_n),
            detail=f"passed:{passed_n}/{total_n}",
        )


@dataclass
class RLVRTask:
    """Single verifiable reasoning problem for Dreaming GRPO / System-2 Search."""

    prompt_ids: list[int]
    verifier: ObjectiveVerifier
    meta: dict[str, Any] = field(default_factory=dict)
    prompt_text: str = ""


@dataclass
class CandidateTrace:
    token_ids: list[int]
    text: str
    logprob_mean: float
    value_score: float
    epistemic_uncertainty: float
    verifier_reward: float | None
    combined_score: float


@dataclass
class ReasoningSearchResult:
    best: CandidateTrace
    candidates: list[CandidateTrace]
    backtracks_triggered: int
    thought_steps: int
    latent_steps_used: int | None
    checkpoints_evaluated: int = 0


def _model_device(mod: Any) -> torch.device:
    return next(mod.parameters()).device


def _sharded(model: nn.Module) -> bool:
    return hasattr(model, "_fsdp_wrapped_module") and dist.is_initialized()


def _rank_max(value: int, device: torch.device, sync: bool) -> int:
    if not sync or not dist.is_initialized():
        return value
    count = torch.tensor(value, device=device, dtype=torch.int32)
    dist.all_reduce(count, op=dist.ReduceOp.MAX)
    return int(count.item())


def _check_task_count(count: int, device: torch.device) -> None:
    if dist.is_initialized():
        bounds = torch.tensor([count, -count], device=device)
        dist.all_reduce(bounds, op=dist.ReduceOp.MAX)
        if int(bounds.sum()) != 0:
            raise ValueError("FSDP requires an equal number of tasks per rank")


def _has_value_head(mod: Any) -> bool:
    raw = getattr(mod, "module", mod)
    return getattr(raw, "value_head", None) is not None


def _clone_kv_obj(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(_clone_kv_obj(item) for item in obj)
    if isinstance(obj, list):
        return [_clone_kv_obj(item) for item in obj]
    return obj


def _compute_step_value_targets(
    v_logits: torch.Tensor,
    terminal_reward: float,
    *,
    gamma: float = 0.99,
    td_lambda: float = 0.85,
    turn_spans: Sequence[tuple[int, int]] | None = None,
    turn_rewards: Sequence[float] | None = None,
) -> torch.Tensor:
    """Compute step-level TD(lambda) value targets in [0, 1] instead of flat terminal reward broadcast."""
    n = int(v_logits.numel())
    if n == 0:
        return torch.empty_like(v_logits, dtype=torch.float32)
    r_term = max(0.0, min(1.0, float(terminal_reward)))
    if n == 1:
        return torch.full_like(v_logits, r_term, dtype=torch.float32)

    v_pred = torch.sigmoid(v_logits.detach().float()).tolist()
    g_val = max(0.0, min(1.0, float(gamma)))
    lam = max(0.0, min(1.0, float(td_lambda)))

    boundary_rew: dict[int, float] = {}
    if turn_spans and turn_rewards:
        offset = 0
        for (s_p, e_p), tr in zip(turn_spans, turn_rewards):
            span_len = max(0, int(e_p) - int(s_p))
            if span_len > 0:
                end_local = offset + span_len - 1
                if end_local < n - 1:
                    boundary_rew[end_local] = max(0.0, min(1.0, float(tr)))
                offset += span_len

    targets = [0.0] * n
    targets[n - 1] = r_term
    g_next = r_term
    for t in range(n - 2, -1, -1):
        td_est = (1.0 - lam) * g_val * float(v_pred[t + 1]) + lam * g_val * g_next
        if t in boundary_rew:
            g_t = 0.35 * boundary_rew[t] + 0.65 * td_est
        else:
            g_t = td_est
        g_t = max(0.0, min(1.0, g_t))
        targets[t] = g_t
        g_next = g_t
    return torch.tensor(targets, device=v_logits.device, dtype=torch.float32).view_as(v_logits)


@torch.no_grad()
def _sample_single_trace(
    model: Any,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    n_thought_steps: int,
    latent_steps: int | None,
    latent_min_steps: int,
    stop_token_ids: set[int],
    backtrack_check_step: int | None = None,
    backtrack_check_steps: Sequence[int] | None = None,
    backtrack_threshold: float = 0.2,
    generator: torch.Generator | None = None,
) -> tuple[list[int], list[float], list[float], float, bool]:
    """Sample one response trace after optional continuous latent thinking, returning early if PRM prunes."""
    has_val = _has_value_head(model)
    pref = model(
        prompt_ids,
        continuous_thought_steps=n_thought_steps,
        use_live_memory=False,
        isolate_documents=False,
        latent_steps=latent_steps,
        latent_min_steps=latent_min_steps,
        return_values=has_val,
    )
    kv = pref["present_kv"]
    logits = pref["logits"][:, -1, :].float()  # (1, V)
    epistemic = float(pref.get("epistemic_uncertainty", 0.0))

    check_set: set[int] = set()
    if backtrack_check_steps:
        check_set.update(int(s) for s in backtrack_check_steps if int(s) >= 1)
    elif backtrack_check_step is not None:
        check_set.add(int(backtrack_check_step))

    gen_ids: list[int] = []
    gen_logps: list[float] = []
    val_scores: list[float] = []
    if has_val and "process_values" in pref:
        val_scores.append(float(pref["process_values"][0, -1].item()))
    pruned = False
    finished = False
    sync = _sharded(model)

    for step in range(max(1, int(max_new_tokens))):
        if temperature <= 1e-5:
            next_id = int(logits.argmax(dim=-1).item())
            log_probs = F.log_softmax(logits, dim=-1)
            tok_logp = float(log_probs[0, next_id].item())
        else:
            scaled = logits / float(temperature)
            if top_k > 0 and top_k < scaled.shape[-1]:
                top_vals, _ = torch.topk(scaled, k=int(top_k), dim=-1)
                cutoff = top_vals[:, -1:].expand_as(scaled)
                scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
            log_probs = F.log_softmax(scaled, dim=-1)
            probs = log_probs.exp()
            next_tok = torch.multinomial(probs, num_samples=1, generator=generator)
            next_id = int(next_tok.item())
            # Store true un-tempered policy log-prob for exact GRPO importance ratio
            raw_logp = F.log_softmax(logits, dim=-1)
            tok_logp = float(raw_logp[0, next_id].item())

        if not finished:
            gen_ids.append(next_id)
            gen_logps.append(tok_logp)
            finished = next_id in stop_token_ids
        if step + 1 >= max_new_tokens or not _rank_max(int(not finished), prompt_ids.device, sync):
            break

        next_inp = torch.tensor([[next_id]], device=prompt_ids.device, dtype=torch.long)
        st = model(
            next_inp,
            use_live_memory=False,
            past_kv=kv,
            isolate_documents=False,
            return_values=has_val,
            latent_steps=latent_steps,
            latent_min_steps=latent_min_steps,
        )
        kv = st["present_kv"]
        logits = st["logits"][:, -1, :].float()
        if not finished and has_val and "process_values" in st:
            v_now = float(st["process_values"][0, -1].item())
            val_scores.append(v_now)
            if (step + 1) in check_set and v_now < float(backtrack_threshold):
                pruned = True
                break

    return gen_ids, gen_logps, val_scores, epistemic, pruned


@torch.no_grad()
def _tree_beam_search(
    model: Any,
    prompt_ids: torch.Tensor,
    *,
    num_candidates: int,
    max_new_tokens: int,
    n_thought_steps: int,
    latent_steps: int | None,
    latent_min_steps: int,
    temperature: float,
    top_k: int,
    check_steps: list[int],
    backtrack_threshold: float,
    max_backtracks: int,
    branch_width: int,
    stop_token_ids: set[int],
    generator: torch.Generator | None = None,
) -> tuple[list[tuple[list[int], list[float], list[float], float]], int]:
    """Multi-checkpoint KV-forking tree beam search guided by ProcessValueHead scores."""
    has_val = _has_value_head(model)
    pref = model(
        prompt_ids,
        continuous_thought_steps=n_thought_steps,
        use_live_memory=False,
        isolate_documents=False,
        latent_steps=latent_steps,
        latent_min_steps=latent_min_steps,
        return_values=has_val,
    )
    init_kv = pref["present_kv"]
    init_logits = pref["logits"][:, -1, :].float()
    epistemic = float(pref.get("epistemic_uncertainty", 0.0))
    init_vals = [float(pref["process_values"][0, -1].item())] if (has_val and "process_values" in pref) else []

    n_target = max(1, int(num_candidates))
    b_width = max(1, int(branch_width))
    beam_cap = min(n_target * b_width, max(n_target, b_width * 2))
    device = prompt_ids.device

    branches: list[dict[str, Any]] = [
        {
            "kv": _clone_kv_obj(init_kv) if i > 0 else init_kv,
            "logits": init_logits.clone(),
            "toks": [],
            "logps": [],
            "vals": list(init_vals),
            "done": False,
        }
        for i in range(n_target)
    ]

    def _sample_step(branch: dict[str, Any], use_greedy: bool) -> None:
        logits = branch["logits"]
        if use_greedy or temperature <= 1e-5:
            next_id = int(logits.argmax(dim=-1).item())
            tok_logp = float(F.log_softmax(logits, dim=-1)[0, next_id].item())
        else:
            scaled = logits / float(temperature)
            if top_k > 0 and top_k < scaled.shape[-1]:
                top_vals, _ = torch.topk(scaled, k=int(top_k), dim=-1)
                scaled = scaled.masked_fill(scaled < top_vals[:, -1:].expand_as(scaled), float("-inf"))
            probs = F.softmax(scaled, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
            tok_logp = float(F.log_softmax(logits, dim=-1)[0, next_id].item())
        branch["toks"].append(next_id)
        branch["logps"].append(tok_logp)
        if next_id in stop_token_ids or len(branch["toks"]) >= max_new_tokens:
            branch["done"] = True
            return
        st = model(
            torch.tensor([[next_id]], device=device, dtype=torch.long),
            use_live_memory=False,
            past_kv=branch["kv"],
            isolate_documents=False,
            return_values=has_val,
            latent_steps=latent_steps,
            latent_min_steps=latent_min_steps,
        )
        branch["kv"] = st["present_kv"]
        branch["logits"] = st["logits"][:, -1, :].float()
        if has_val and "process_values" in st:
            branch["vals"].append(float(st["process_values"][0, -1].item()))

    def _branch_score(b: dict[str, Any]) -> float:
        v_cur = (sum(b["vals"]) / float(len(b["vals"]))) if b["vals"] else 0.5
        lp = (sum(b["logps"]) / float(len(b["logps"]))) if b["logps"] else 0.0
        return v_cur + 0.05 * lp

    boundaries = sorted({c for c in check_steps if 1 <= c < max_new_tokens}) + [max_new_tokens]
    cur_step = 0
    backtracks = 0
    for seg_end in boundaries:
        for step in range(cur_step, seg_end):
            for idx_b, br in enumerate(branches):
                if br["done"]:
                    continue
                _sample_step(br, use_greedy=(step == 0 and idx_b == 0))
        cur_step = seg_end
        if seg_end >= max_new_tokens or all(b["done"] for b in branches):
            break

        # Prune weak branches at checkpoint while always keeping at least one survivor
        survivors: list[dict[str, Any]] = []
        pruned_here: list[dict[str, Any]] = []
        for br in branches:
            v_last = float(br["vals"][-1]) if br["vals"] else 0.5
            if (not br["done"]) and has_val and v_last < float(backtrack_threshold) and backtracks < max_backtracks:
                pruned_here.append(br)
                backtracks += 1
            else:
                survivors.append(br)
        if not survivors:
            branches.sort(key=_branch_score, reverse=True)
            survivors = branches[:1]
            backtracks = max(0, backtracks - 1)
        survivors.sort(key=_branch_score, reverse=True)

        # Fork KV caches from top surviving branches to explore alternative continuations
        expanded = list(survivors)
        parent_idx = 0
        while len(expanded) < beam_cap:
            src = survivors[parent_idx % len(survivors)]
            parent_idx += 1
            if src["done"]:
                if all(s["done"] for s in survivors):
                    break
                continue
            expanded.append(
                {
                    "kv": _clone_kv_obj(src["kv"]),
                    "logits": src["logits"].clone(),
                    "toks": list(src["toks"]),
                    "logps": list(src["logps"]),
                    "vals": list(src["vals"]),
                    "done": False,
                }
            )
        expanded.sort(key=_branch_score, reverse=True)
        branches = expanded[:n_target]

    return [(b["toks"], b["logps"], b["vals"], epistemic) for b in branches], backtracks


@torch.no_grad()
def reason_with_search(
    model: Any,
    prompt_ids: Sequence[int] | torch.Tensor,
    *,
    decode_fn: Callable[[Sequence[int]], str] | None = None,
    num_candidates: int = 4,
    max_new_tokens: int = 32,
    n_thought_steps: int = 4,
    latent_steps: int | None = None,
    latent_min_steps: int = 1,
    temperature: float = 0.8,
    top_k: int = 32,
    backtrack_threshold: float = 0.25,
    max_backtracks: int = 2,
    num_checkpoints: int = 3,
    branch_width: int = 1,
    verifier: ObjectiveVerifier | None = None,
    task_meta: dict[str, Any] | None = None,
    stop_token_ids: Sequence[int] = (EOS_ID,),
    seed: int = 42,
) -> ReasoningSearchResult:
    """System-2 multi-candidate reasoning with continuous thought, multi-checkpoint PRM pruning, and KV-forking tree search."""
    was_train = model.training
    model.eval()
    device = _model_device(model)
    if isinstance(prompt_ids, torch.Tensor):
        p_t = prompt_ids.to(device=device, dtype=torch.long)
        if p_t.ndim == 1:
            p_t = p_t.unsqueeze(0)
    else:
        p_t = torch.tensor([list(prompt_ids)], device=device, dtype=torch.long)

    gen = torch.Generator(device=device).manual_seed(int(seed))
    stops = set(int(s) for s in stop_token_ids)
    n_ckpts = max(1, int(num_checkpoints))
    if _has_value_head(model) and max_backtracks > 0 and max_new_tokens >= 3:
        check_steps = sorted(
            {
                max(2, min(int(max_new_tokens) - 1, int(round(int(max_new_tokens) * (i + 1) / float(n_ckpts + 1)))))
                for i in range(n_ckpts)
            }
        )
    else:
        check_steps = []
    backtracks = 0
    candidates: list[CandidateTrace] = []

    def _build_candidate(toks: list[int], logps: list[float], vals: list[float], epis: float) -> CandidateTrace:
        text = decode_fn(toks) if decode_fn is not None else " ".join(str(t) for t in toks)
        lp_mean = sum(logps) / float(max(1, len(logps)))
        v_score = (sum(vals) / float(len(vals))) if vals else 0.5
        v_rew: float | None = None
        if verifier is not None:
            v_res = verifier.verify(text, dict(task_meta or {}))
            v_rew = float(v_res.reward)
            combined = 4.0 * v_rew + 0.5 * v_score - 0.25 * epis + 0.05 * lp_mean
        else:
            combined = 1.5 * v_score - 0.35 * epis + 0.10 * lp_mean
        return CandidateTrace(
            token_ids=toks,
            text=text,
            logprob_mean=round(lp_mean, 5),
            value_score=round(v_score, 5),
            epistemic_uncertainty=round(epis, 5),
            verifier_reward=v_rew,
            combined_score=round(combined, 5),
        )

    try:
        n_target = max(1, int(num_candidates))
        if int(branch_width) > 1 and int(max_new_tokens) >= 4:
            raw_traces, backtracks = _tree_beam_search(
                model,
                p_t,
                num_candidates=n_target,
                max_new_tokens=max_new_tokens,
                n_thought_steps=n_thought_steps,
                latent_steps=latent_steps,
                latent_min_steps=latent_min_steps,
                temperature=temperature,
                top_k=top_k,
                check_steps=check_steps,
                backtrack_threshold=backtrack_threshold,
                max_backtracks=max_backtracks,
                branch_width=branch_width,
                stop_token_ids=stops,
                generator=gen,
            )
            for toks, logps, vals, epis in raw_traces:
                candidates.append(_build_candidate(toks, logps, vals, epis))
        else:
            attempts = 0
            max_attempts = n_target + max(0, int(max_backtracks))
            while len(candidates) < n_target and attempts < max_attempts:
                attempts += 1
                eff_temp = 0.0 if (len(candidates) == 0 and attempts == 1) else float(temperature)
                allow_bt = (backtracks < max_backtracks) and (attempts < max_attempts)
                toks, logps, vals, epis, pruned = _sample_single_trace(
                    model,
                    p_t,
                    max_new_tokens=max_new_tokens,
                    temperature=eff_temp,
                    top_k=top_k,
                    n_thought_steps=n_thought_steps,
                    latent_steps=latent_steps,
                    latent_min_steps=latent_min_steps,
                    stop_token_ids=stops,
                    backtrack_check_steps=(check_steps if allow_bt else None),
                    backtrack_threshold=backtrack_threshold,
                    generator=gen,
                )
                if pruned and allow_bt:
                    backtracks += 1
                    continue
                candidates.append(_build_candidate(toks, logps, vals, epis))
    finally:
        if was_train:
            model.train()

    candidates.sort(key=lambda c: c.combined_score, reverse=True)
    return ReasoningSearchResult(
        best=candidates[0],
        candidates=candidates,
        backtracks_triggered=backtracks,
        thought_steps=int(n_thought_steps),
        latent_steps_used=latent_steps,
        checkpoints_evaluated=len(check_steps),
    )


def _expand_kv_obj(obj: Any, batch_size: int) -> Any:
    if isinstance(obj, torch.Tensor):
        if obj.ndim >= 3 and obj.shape[0] == 1:
            return obj.expand(batch_size, *obj.shape[1:]).contiguous()
        return obj
    if isinstance(obj, tuple):
        return tuple(_expand_kv_obj(item, batch_size) for item in obj)
    if isinstance(obj, list):
        return [_expand_kv_obj(item, batch_size) for item in obj]
    return obj


def _sample_group_traces_batched(
    model: Any,
    prompt_ids: torch.Tensor,
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    n_thought_steps: int,
    latent_steps: int | None,
    latent_min_steps: int,
    stop_token_ids: set[int],
    generator: torch.Generator | None = None,
    amp_dtype: torch.dtype | None = None,
) -> list[tuple[list[int], list[float]]]:
    """Run one shared prompt prefill and decode all G group rollouts in parallel."""
    g_n = max(1, int(group_size))
    device = prompt_ids.device
    with autocast_context(device, amp_dtype):
        pref = model(
            prompt_ids,
            continuous_thought_steps=n_thought_steps,
            use_live_memory=False,
            isolate_documents=False,
            latent_steps=latent_steps,
            latent_min_steps=latent_min_steps,
            return_values=False,
        )
    logits = pref["logits"][:, -1, :].float().expand(g_n, -1).contiguous()
    kv = _expand_kv_obj(pref["present_kv"], g_n)

    temps = torch.full((g_n, 1), max(0.05, float(temperature)), device=device, dtype=torch.float32)
    temps[0, 0] = max(0.25, float(temperature) * 0.5)

    gen_ids: list[list[int]] = [[] for _ in range(g_n)]
    gen_lps: list[list[float]] = [[] for _ in range(g_n)]
    finished = [False] * g_n
    max_steps = max(1, int(max_new_tokens))
    sync = _sharded(model)

    for step in range(max_steps):
        raw_logp = F.log_softmax(logits, dim=-1)
        scaled = logits / temps
        if top_k > 0 and top_k < scaled.shape[-1]:
            top_vals, _ = torch.topk(scaled, k=int(top_k), dim=-1)
            cutoff = top_vals[:, -1:].expand_as(scaled)
            scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
        probs = F.softmax(scaled, dim=-1)
        next_toks = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)  # (G,)
        tok_list = next_toks.tolist()
        lp_vals = raw_logp.gather(dim=-1, index=next_toks.unsqueeze(-1)).squeeze(-1).tolist()

        for g_i in range(g_n):
            if finished[g_i]:
                continue
            tid = int(tok_list[g_i])
            gen_ids[g_i].append(tid)
            gen_lps[g_i].append(float(lp_vals[g_i]))
            if tid in stop_token_ids:
                finished[g_i] = True

        if (step + 1) >= max_steps or not _rank_max(int(not all(finished)), device, sync):
            break

        next_inp = next_toks.unsqueeze(1)  # (G, 1)
        with autocast_context(device, amp_dtype):
            st = model(
                next_inp,
                use_live_memory=False,
                past_kv=kv,
                isolate_documents=False,
                latent_steps=latent_steps,
                latent_min_steps=latent_min_steps,
            )
        kv = st["present_kv"]
        logits = st["logits"][:, -1, :].float()

    return [(gen_ids[g_i], gen_lps[g_i]) for g_i in range(g_n)]


class DreamingGRPOTrainer:
    """Group Relative Policy Optimization (RLVR) with frozen ref-policy KL, PRM distillation & Sketch-ONSP.

    Trains the model purely from objective verifier outcomes (never needs ground-truth CoT
    demonstrations!), backpropagating policy gradients through optional Continuous Latent <MEM>
    thought steps and the Full-Block LatentRecurrentCore while anchoring KL against a frozen
    reference policy snapshot (CPU-offloaded by default for zero extra VRAM) and projecting
    updates orthogonal to prior capabilities via Sketch-ONSP when provided.
    """

    def __init__(
        self,
        model: Any,
        *,
        decode_fn: Callable[[Sequence[int]], str] | None = None,
        lr: float = 2e-4,
        group_size: int = 6,
        grpo_epochs: int = 2,
        clip_eps: float = 0.2,
        kl_beta: float = 0.04,
        entropy_coef: float = 0.005,
        value_loss_weight: float = 0.25,
        n_thought_steps: int = 2,
        latent_steps: int | None = None,
        latent_min_steps: int = 1,
        max_new_tokens: int = 16,
        temperature: float = 0.9,
        top_k: int = 32,
        grad_clip: float = 1.0,
        stop_token_ids: Sequence[int] = (EOS_ID,),
        onsp: OrthogonalNullSpaceProjector | None = None,
        params: Sequence[nn.Parameter] | None = None,
        sync_ddp: bool = False,
        is_fsdp: bool = False,
        value_gamma: float = 0.99,
        value_td_lambda: float = 0.85,
        ref_model: Any | None = None,
        use_ref_kl: bool = True,
        amp_dtype: torch.dtype | None = None,
    ) -> None:
        self.model = model
        self._raw_model = getattr(model, "module", model)
        self.decode_fn = decode_fn
        self.group_size = max(2, int(group_size))
        self.grpo_epochs = max(1, int(grpo_epochs))
        self.clip_eps = max(0.01, float(clip_eps))
        self.kl_beta = max(0.0, float(kl_beta))
        self.entropy_coef = max(0.0, float(entropy_coef))
        self.value_loss_weight = max(0.0, float(value_loss_weight))
        self.value_gamma = max(0.0, min(1.0, float(value_gamma)))
        self.value_td_lambda = max(0.0, min(1.0, float(value_td_lambda)))
        self.n_thought_steps = max(0, int(n_thought_steps))
        self.latent_steps = latent_steps
        self.latent_min_steps = max(1, int(latent_min_steps))
        self.max_new_tokens = max(1, int(max_new_tokens))
        self.temperature = max(0.05, float(temperature))
        self.top_k = int(top_k)
        self.grad_clip = max(0.1, float(grad_clip))
        self.stop_token_ids = set(int(s) for s in stop_token_ids)
        self.onsp = onsp
        self.sync_ddp = bool(sync_ddp)
        self.is_fsdp = bool(is_fsdp)
        self.ref_model = ref_model
        self.use_ref_kl = bool(use_ref_kl)
        self.amp_dtype = amp_dtype
        self._ref_state_cpu: dict[str, torch.Tensor] | None = None
        if self.kl_beta > 0.0 and self.use_ref_kl and self.ref_model is None and not self.is_fsdp:
            self.update_reference_policy()

        opt_params = list(params) if params is not None else [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(opt_params, lr=float(lr), weight_decay=0.0)
        self._opt_params = opt_params

    def update_reference_policy(self) -> None:
        """Snapshot current model parameters on CPU as the frozen reference policy pi_ref."""
        self._ref_state_cpu = {
            k: v.detach().to(device="cpu", copy=True) for k, v in self.model.state_dict().items()
        }

    def _run_with_ref_model(self, fn: Callable[[Any], Any]) -> Any:
        if self.ref_model is not None:
            was_ref_train = self.ref_model.training
            self.ref_model.eval()
            try:
                with torch.no_grad():
                    return fn(self.ref_model)
            finally:
                if was_ref_train:
                    self.ref_model.train()
        if self._ref_state_cpu is None:
            return None
        live_cpu = {k: v.detach().to(device="cpu", copy=True) for k, v in self.model.state_dict().items()}
        was_train = self.model.training
        self.model.eval()
        try:
            self.model.load_state_dict(self._ref_state_cpu, strict=True)
            with torch.no_grad():
                return fn(self.model)
        finally:
            self.model.load_state_dict(live_cpu, strict=True)
            if was_train:
                self.model.train()

    def _ddp_sync_and_step(self, local_has_grad: bool, device: torch.device) -> bool:
        """Synchronize gradients across DDP ranks (or step directly under FSDP) cleanly."""
        if self.is_fsdp:
            if not local_has_grad:
                return False
            if hasattr(self.model, "clip_grad_norm_"):
                self.model.clip_grad_norm_(self.grad_clip)
            else:
                nn.utils.clip_grad_norm_(self._opt_params, self.grad_clip)
            self.optimizer.step()
            update_router_bias(self.model)
            return True
        use_dist = self.sync_ddp and dist.is_available() and dist.is_initialized()
        if not use_dist:
            if not local_has_grad:
                return False
            if self.onsp is not None and self.onsp.is_fitted:
                self.onsp.project_gradients(self.model)
            nn.utils.clip_grad_norm_(self._opt_params, self.grad_clip)
            self.optimizer.step()
            update_router_bias(self.model)
            return True

        active_t = torch.tensor([1 if local_has_grad else 0], device=device, dtype=torch.int32)
        dist.all_reduce(active_t, op=dist.ReduceOp.SUM)
        active_ranks = int(active_t.item())
        if active_ranks == 0:
            return False
        inv_ranks = 1.0 / float(active_ranks)
        for p in self._opt_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.mul_(inv_ranks)
        if self.onsp is not None and self.onsp.is_fitted:
            self.onsp.project_gradients(self.model)
        nn.utils.clip_grad_norm_(self._opt_params, self.grad_clip)
        self.optimizer.step()
        update_router_bias(self.model)
        return True

    def _score_group_with_shared_prefill(
        self,
        prompt_ids: torch.Tensor,
        group_toks: list[list[int]],
        *,
        target_model: Any | None = None,
        need_values: bool = True,
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
        """Run continuous-thought prompt prefill ONCE per group, then score all G rollouts."""
        mod = target_model if target_model is not None else self.model
        has_val = bool(need_values) and _has_value_head(mod)
        device = prompt_ids.device
        with autocast_context(device, self.amp_dtype):
            pref = mod(
                prompt_ids,
                continuous_thought_steps=self.n_thought_steps,
                use_live_memory=False,
                isolate_documents=False,
                latent_steps=self.latent_steps,
                latent_min_steps=self.latent_min_steps,
                return_values=has_val,
            )
        first_logit = pref["logits"][:, -1:, :].float()  # (1, 1, V)
        first_v = pref["process_value_logits"][:, -1:] if (has_val and "process_value_logits" in pref) else None
        results: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []

        for gen_ids in group_toks:
            gen_t = torch.tensor([gen_ids], device=device, dtype=torch.long)  # (1, K)
            v_logits_list: list[torch.Tensor] = [first_v] if first_v is not None else []
            if len(gen_ids) > 1 or self.is_fsdp:
                # Keep the same FSDP forward/backward graph for one-token and longer responses.
                # Slicing to zero length below keeps the dummy call connected with zero gradient.
                tail = max(0, len(gen_ids) - 1)
                with autocast_context(device, self.amp_dtype):
                    rest_out = mod(
                        gen_t[:, :max(1, tail)],
                        use_live_memory=False,
                        past_kv=pref["present_kv"],
                        isolate_documents=False,
                        return_values=has_val,
                        latent_steps=self.latent_steps,
                        latent_min_steps=self.latent_min_steps,
                    )
                all_logits = torch.cat([first_logit, rest_out["logits"][:, :tail].float()], dim=1)
                if has_val and "process_value_logits" in rest_out:
                    v_logits_list.append(rest_out["process_value_logits"][:, :tail])
            else:
                all_logits = first_logit

            log_probs = F.log_softmax(all_logits, dim=-1)
            probs = log_probs.exp()
            entropy = -(probs * log_probs).sum(dim=-1).mean()
            tok_logps = log_probs.gather(dim=-1, index=gen_t.unsqueeze(-1)).squeeze(-1).squeeze(0)
            v_logits = torch.cat(v_logits_list, dim=1).squeeze(0) if v_logits_list else None
            results.append((tok_logps, entropy, v_logits))
        return results

    def dreaming_step(
        self,
        tasks: Sequence[RLVRTask],
        *,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run one full Dreaming GRPO step over a batch of verifiable tasks with frozen ref KL."""
        if self.is_fsdp:
            _check_task_count(len(tasks), _model_device(self.model))
        if not tasks:
            return {"tasks": 0, "rollouts": 0, "mean_reward": 0.0, "pass_rate": 0.0, "updated": False}

        device = _model_device(self.model)
        gen = torch.Generator(device=device).manual_seed(int(seed))
        was_train = self.model.training

        # Phase 1: Batched group rollout sampling & objective verification under no_grad
        self.model.eval()
        rollout_groups: list[
            tuple[torch.Tensor, list[list[int]], list[torch.Tensor], list[torch.Tensor], list[float], list[bool]]
        ] = []
        all_rewards: list[float] = []
        all_passes: list[bool] = []
        with torch.no_grad():
            for task in tasks:
                p_t = torch.tensor([list(task.prompt_ids)], device=device, dtype=torch.long)
                g_toks: list[list[int]] = []
                g_old_lps: list[torch.Tensor] = []
                g_rews: list[float] = []
                g_pass: list[bool] = []
                traces = _sample_group_traces_batched(
                    self.model,
                    p_t,
                    group_size=self.group_size,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    top_k=self.top_k,
                    n_thought_steps=self.n_thought_steps,
                    latent_steps=self.latent_steps,
                    latent_min_steps=self.latent_min_steps,
                    stop_token_ids=self.stop_token_ids,
                    generator=gen,
                    amp_dtype=self.amp_dtype,
                )
                for toks, old_lps in traces:
                    if not toks:
                        continue
                    text = self.decode_fn(toks) if self.decode_fn is not None else " ".join(str(t) for t in toks)
                    vres = task.verifier.verify(text, task.meta)
                    g_toks.append(toks)
                    g_old_lps.append(torch.tensor(old_lps, device=device, dtype=torch.float32))
                    g_rews.append(float(vres.reward))
                    g_pass.append(bool(vres.passed))
                    all_rewards.append(float(vres.reward))
                    all_passes.append(bool(vres.passed))
                if g_toks:
                    rollout_groups.append((p_t, g_toks, g_old_lps, list(g_old_lps), g_rews, g_pass))

        # Score frozen reference policy pi_ref logprobs once per group for true non-drifting KL anchor
        if self.kl_beta > 0.0 and self.use_ref_kl and rollout_groups:
            ref_scored = self._run_with_ref_model(
                lambda rmod: [
                    [lp.detach() for lp, _, _ in self._score_group_with_shared_prefill(p_t, g_toks, target_model=rmod, need_values=False)]
                    for p_t, g_toks, _, _, _, _ in rollout_groups
                ]
            )
            if ref_scored is not None:
                rollout_groups = [
                    (p_t, g_toks, g_old_lps, r_lps, g_rews, g_pass)
                    for (p_t, g_toks, g_old_lps, _, g_rews, g_pass), r_lps in zip(rollout_groups, ref_scored)
                ]

        # Phase 2: Multi-epoch PPO-clipped GRPO policy updates + PRM value_head distillation + Sketch-ONSP
        self.model.train()
        updated = False
        total_loss_val = 0.0
        pol_loss_val = 0.0
        val_loss_val = 0.0
        kl_val = 0.0
        active_groups = 0

        for _epoch in range(self.grpo_epochs):
            use_onsp = (self.onsp is not None and self.onsp.is_fitted and not self.is_fsdp)
            before_weights = self.onsp.capture_fitted_weights(self.model) if use_onsp else None
            policy_losses: list[torch.Tensor] = []
            kl_terms: list[torch.Tensor] = []
            ent_terms: list[torch.Tensor] = []
            val_losses: list[torch.Tensor] = []
            ep_active = 0

            for p_t, g_toks, g_old_lps, g_ref_lps, g_rews, _g_pass in rollout_groups:
                r_t = torch.tensor(g_rews, device=device, dtype=torch.float32)
                r_mean = r_t.mean()
                r_std = r_t.std(unbiased=False)
                has_adv = bool(float(r_std.item()) > 1e-6)
                global_adv = bool(_rank_max(int(has_adv), device, self.is_fsdp))
                if has_adv:
                    advs = (r_t - r_mean) / (r_std + 1e-6)
                    ep_active += 1
                else:
                    if not global_adv and (not _has_value_head(self.model) or self.value_loss_weight <= 0.0):
                        continue
                    advs = torch.zeros_like(r_t)

                scored = self._score_group_with_shared_prefill(p_t, g_toks)
                for idx_g, ((new_lp, ent, v_logits), old_lp, ref_lp, rew_val) in enumerate(
                    zip(scored, g_old_lps, g_ref_lps, g_rews)
                ):
                    if global_adv:
                        log_ratio = (new_lp - old_lp.detach()).clamp(-10.0, 10.0)
                        ratio = torch.exp(log_ratio)
                        adv_i = advs[idx_g]
                        surr1 = ratio * adv_i
                        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_i
                        policy_losses.append(-torch.minimum(surr1, surr2).mean())
                        ref_lr = (ref_lp.detach() - new_lp).clamp(-10.0, 10.0)
                        kl_terms.append((torch.exp(ref_lr) - ref_lr - 1.0).mean() * float(has_adv))
                        ent_terms.append(ent * float(has_adv))
                    if v_logits is not None and self.value_loss_weight > 0.0:
                        tgt = _compute_step_value_targets(
                            v_logits,
                            rew_val,
                            gamma=self.value_gamma,
                            td_lambda=self.value_td_lambda,
                        )
                        val_losses.append(F.binary_cross_entropy_with_logits(v_logits, tgt))

            active_groups = ep_active
            if policy_losses or val_losses:
                total_loss = torch.zeros((), device=device, dtype=torch.float32)
                if policy_losses:
                    p_loss = torch.stack(policy_losses).mean()
                    pol_loss_val = float(p_loss.detach().item())
                    total_loss = total_loss + p_loss
                if kl_terms and self.kl_beta > 0.0:
                    k_loss = torch.stack(kl_terms).mean()
                    kl_val = float(k_loss.detach().item())
                    total_loss = total_loss + self.kl_beta * k_loss
                if ent_terms and self.entropy_coef > 0.0:
                    total_loss = total_loss - self.entropy_coef * torch.stack(ent_terms).mean()
                if val_losses and self.value_loss_weight > 0.0:
                    v_loss = torch.stack(val_losses).mean()
                    val_loss_val = float(v_loss.detach().item())
                    total_loss = total_loss + self.value_loss_weight * v_loss

                total_loss_val = float(total_loss.detach().item())
                self.optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                if self._ddp_sync_and_step(True, device):
                    if use_onsp and before_weights is not None:
                        self.onsp.project_parameter_deltas(self.model, before_weights)
                    updated = True
            elif self.sync_ddp and (not self.is_fsdp) and dist.is_available() and dist.is_initialized():
                self.optimizer.zero_grad(set_to_none=True)
                if self._ddp_sync_and_step(False, device):
                    if use_onsp and before_weights is not None:
                        self.onsp.project_parameter_deltas(self.model, before_weights)
                    updated = True

        if not was_train:
            self.model.eval()

        n_roll = max(1, len(all_rewards))
        return {
            "tasks": len(tasks),
            "rollouts": len(all_rewards),
            "active_groups": active_groups,
            "mean_reward": round(sum(all_rewards) / float(n_roll), 4),
            "pass_rate": round(sum(1 for p in all_passes if p) / float(n_roll), 4),
            "policy_loss": round(pol_loss_val, 5),
            "value_loss": round(val_loss_val, 5),
            "kl": round(kl_val, 5),
            "total_loss": round(total_loss_val, 5),
            "updated": updated,
        }

    def _score_multiturn_trace(
        self,
        full_ids: list[int],
        action_positions: list[int],
        *,
        turn_spans: Sequence[tuple[int, int]] = (),
        n_thought_steps: int = 0,
        target_model: Any | None = None,
        need_values: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Score a multi-turn interactive trajectory strictly on model-generated action token positions."""
        mod = target_model if target_model is not None else self.model
        device = _model_device(mod)
        has_val = bool(need_values) and _has_value_head(mod)
        n_th = max(0, int(n_thought_steps))
        if n_th > 0 and turn_spans:
            # Exact per-turn replay with continuous latent <MEM> thought matching agentic_reason_loop
            lp_parts: list[torch.Tensor] = []
            ent_parts: list[torch.Tensor] = []
            val_parts: list[torch.Tensor] = []
            n_turns = _rank_max(len(turn_spans), device, self.is_fsdp)
            for turn in range(n_turns):
                present = turn < len(turn_spans)
                start_p, end_p = turn_spans[turn] if present else turn_spans[-1]
                if end_p <= start_p or start_p < 1:
                    raise ValueError("empty or invalid turn span")
                pref_t = torch.tensor([full_ids[:start_p]], device=device, dtype=torch.long)
                act_ids = full_ids[start_p:end_p]
                act_t = torch.tensor([act_ids], device=device, dtype=torch.long)
                with autocast_context(device, self.amp_dtype):
                    pref = mod(
                        pref_t,
                        continuous_thought_steps=n_th,
                        use_live_memory=False,
                        isolate_documents=False,
                        latent_steps=self.latent_steps,
                        latent_min_steps=self.latent_min_steps,
                        return_values=has_val,
                    )
                first_logit = pref["logits"][:, -1:, :].float()
                v_list = (
                    [pref["process_value_logits"][:, -1:]]
                    if (has_val and "process_value_logits" in pref)
                    else []
                )
                if len(act_ids) > 1 or self.is_fsdp:
                    tail = len(act_ids) - 1
                    with autocast_context(device, self.amp_dtype):
                        rest = mod(
                            act_t[:, :max(1, tail)],
                            use_live_memory=False,
                            past_kv=pref["present_kv"],
                            isolate_documents=False,
                            return_values=has_val,
                            latent_steps=self.latent_steps,
                            latent_min_steps=self.latent_min_steps,
                        )
                    logits_t = torch.cat([first_logit, rest["logits"][:, :tail].float()], dim=1)
                    if has_val and "process_value_logits" in rest:
                        v_list.append(rest["process_value_logits"][:, :tail])
                else:
                    logits_t = first_logit
                log_probs = F.log_softmax(logits_t, dim=-1)
                probs = log_probs.exp()
                real_len = len(act_ids) if present else 0
                ent_parts.append(-(probs * log_probs).sum(dim=-1).mean() * float(present))
                lp = log_probs.gather(dim=-1, index=act_t.unsqueeze(-1)).squeeze(-1).squeeze(0)
                lp_parts.append(lp[:real_len])
                if v_list:
                    val_parts.append(torch.cat(v_list, dim=1).squeeze(0)[:real_len])
            if lp_parts:
                tok_logps = torch.cat(lp_parts, dim=0)
                entropy = torch.stack(ent_parts).sum() / len(turn_spans)
                v_logits = torch.cat(val_parts, dim=0) if val_parts else None
                return tok_logps, entropy, v_logits

        seq = torch.tensor([full_ids], device=device, dtype=torch.long)  # (1, L)
        with autocast_context(device, self.amp_dtype):
            out = mod(
                seq[:, :-1],
                use_live_memory=False,
                isolate_documents=False,
                return_values=has_val,
                latent_steps=self.latent_steps,
                latent_min_steps=self.latent_min_steps,
            )
        logits = out["logits"][0].float()  # (L-1, V)
        targets = seq[0, 1:]  # (L-1,)
        pos_idx = torch.tensor([p - 1 for p in action_positions if 1 <= p < len(full_ids)], device=device, dtype=torch.long)
        sel_logits = logits.index_select(0, pos_idx)
        sel_targets = targets.index_select(0, pos_idx)
        log_probs = F.log_softmax(sel_logits, dim=-1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1).mean()
        tok_logps = log_probs.gather(dim=-1, index=sel_targets.unsqueeze(-1)).squeeze(-1)
        v_logits = None
        if has_val and "process_value_logits" in out:
            v_logits = out["process_value_logits"][0].index_select(0, pos_idx)
        return tok_logps, entropy, v_logits

    def agentic_dreaming_step(
        self,
        tasks: Sequence[tuple[list[int], InteractiveToolEnv, dict[str, Any]] | RLVRTask],
        *,
        encode_fn: Callable[[str], list[int]],
        max_turns: int = 3,
        use_continuous_thought: bool = False,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Multi-turn tool-interactive Agentic GRPO: strictly masks environment observation tokens."""
        if self.is_fsdp:
            _check_task_count(len(tasks), _model_device(self.model))
        if not tasks:
            return {"tasks": 0, "rollouts": 0, "mean_reward": 0.0, "pass_rate": 0.0, "updated": False}

        norm_tasks: list[tuple[list[int], InteractiveToolEnv, dict[str, Any]]] = [
            task_to_agentic_tuple(item) if isinstance(item, RLVRTask) else item for item in tasks
        ]
        eff_thought = self.n_thought_steps if bool(use_continuous_thought) else 0
        device = _model_device(self.model)
        was_train = self.model.training
        self.model.eval()

        rollout_groups: list[
            tuple[
                list[list[int]],
                list[list[int]],
                list[list[tuple[int, int]]],
                list[list[float]],
                list[torch.Tensor],
                list[torch.Tensor],
                list[float],
                list[bool],
            ]
        ] = []
        all_rewards: list[float] = []
        all_passes: list[bool] = []
        total_turns = 0

        with torch.no_grad():
            for t_idx, (prompt_ids, env, meta) in enumerate(norm_tasks):
                g_full: list[list[int]] = []
                g_pos: list[list[int]] = []
                g_spans: list[list[tuple[int, int]]] = []
                g_trews: list[list[float]] = []
                g_old_lps: list[torch.Tensor] = []
                g_rews: list[float] = []
                g_pass: list[bool] = []
                for g_i in range(self.group_size):
                    eff_t = max(0.25, self.temperature * 0.5) if g_i == 0 else self.temperature
                    trace = agentic_reason_loop(
                        self.model,
                        env,
                        prompt_ids,
                        encode_fn=encode_fn,
                        decode_fn=self.decode_fn,
                        task_meta=meta,
                        max_turns=max_turns,
                        max_new_tokens_per_turn=self.max_new_tokens,
                        n_thought_steps=eff_thought,
                        latent_steps=self.latent_steps,
                        latent_min_steps=self.latent_min_steps,
                        temperature=eff_t,
                        top_k=self.top_k,
                        stop_token_ids=tuple(self.stop_token_ids),
                        seed=int(seed) + t_idx * 1009 + g_i * 37,
                    )
                    if not trace.action_positions:
                        continue
                    eff_rew = float(trace.final_reward)
                    if trace.passed and max_turns > 1:
                        eff_rew = min(1.0, eff_rew + 0.05 * (1.0 - float(trace.turns_used - 1) / float(max_turns)))
                    g_full.append(trace.full_token_ids)
                    g_pos.append(trace.action_positions)
                    g_spans.append(trace.turn_action_spans)
                    g_trews.append(list(trace.turn_rewards))
                    g_old_lps.append(torch.tensor(trace.action_old_logprobs, device=device, dtype=torch.float32))
                    g_rews.append(eff_rew)
                    g_pass.append(bool(trace.passed))
                    all_rewards.append(eff_rew)
                    all_passes.append(bool(trace.passed))
                    total_turns += int(trace.turns_used)
                if g_full:
                    rollout_groups.append((g_full, g_pos, g_spans, g_trews, g_old_lps, list(g_old_lps), g_rews, g_pass))

        if self.kl_beta > 0.0 and self.use_ref_kl and rollout_groups:
            ref_scored = self._run_with_ref_model(
                lambda rmod: [
                    [
                        self._score_multiturn_trace(
                            full_ids,
                            act_pos,
                            turn_spans=t_spans,
                            n_thought_steps=eff_thought,
                            target_model=rmod,
                            need_values=False,
                        )[0].detach()
                        for full_ids, act_pos, t_spans in zip(g_full, g_pos, g_spans)
                    ]
                    for g_full, g_pos, g_spans, _, _, _, _, _ in rollout_groups
                ]
            )
            if ref_scored is not None:
                rollout_groups = [
                    (g_full, g_pos, g_spans, g_trews, g_old_lps, r_lps, g_rews, g_pass)
                    for (g_full, g_pos, g_spans, g_trews, g_old_lps, _, g_rews, g_pass), r_lps in zip(
                        rollout_groups, ref_scored
                    )
                ]

        self.model.train()
        updated = False
        active_groups = 0
        pol_loss_val = 0.0
        val_loss_val = 0.0
        kl_val = 0.0

        for _epoch in range(self.grpo_epochs):
            use_onsp = (self.onsp is not None and self.onsp.is_fitted and not self.is_fsdp)
            before_weights = self.onsp.capture_fitted_weights(self.model) if use_onsp else None
            policy_losses: list[torch.Tensor] = []
            kl_terms: list[torch.Tensor] = []
            ent_terms: list[torch.Tensor] = []
            val_losses: list[torch.Tensor] = []
            ep_active = 0

            for g_full, g_pos, g_spans, g_trews, g_old_lps, g_ref_lps, g_rews, _g_pass in rollout_groups:
                r_t = torch.tensor(g_rews, device=device, dtype=torch.float32)
                r_mean = r_t.mean()
                r_std = r_t.std(unbiased=False)
                has_adv = bool(float(r_std.item()) > 1e-6)
                global_adv = bool(_rank_max(int(has_adv), device, self.is_fsdp))
                if has_adv:
                    advs = (r_t - r_mean) / (r_std + 1e-6)
                    ep_active += 1
                else:
                    if not global_adv and (not _has_value_head(self.model) or self.value_loss_weight <= 0.0):
                        continue
                    advs = torch.zeros_like(r_t)

                for idx_g, (full_ids, act_pos, t_spans, t_rews, old_lp, ref_lp, rew_val) in enumerate(
                    zip(g_full, g_pos, g_spans, g_trews, g_old_lps, g_ref_lps, g_rews)
                ):
                    new_lp, ent, v_logits = self._score_multiturn_trace(
                        full_ids, act_pos, turn_spans=t_spans, n_thought_steps=eff_thought
                    )
                    n_cmp = min(int(new_lp.numel()), int(old_lp.numel()), int(ref_lp.numel()))
                    if n_cmp == 0:
                        continue
                    if global_adv:
                        log_ratio = (new_lp[:n_cmp] - old_lp[:n_cmp].detach()).clamp(-10.0, 10.0)
                        ratio = torch.exp(log_ratio)
                        adv_i = advs[idx_g]
                        surr1 = ratio * adv_i
                        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_i
                        policy_losses.append(-torch.minimum(surr1, surr2).mean())
                        ref_lr = (ref_lp[:n_cmp].detach() - new_lp[:n_cmp]).clamp(-10.0, 10.0)
                        kl_terms.append((torch.exp(ref_lr) - ref_lr - 1.0).mean() * float(has_adv))
                        ent_terms.append(ent * float(has_adv))
                    if v_logits is not None and self.value_loss_weight > 0.0:
                        tgt = _compute_step_value_targets(
                            v_logits,
                            rew_val,
                            gamma=self.value_gamma,
                            td_lambda=self.value_td_lambda,
                            turn_spans=t_spans,
                            turn_rewards=t_rews,
                        )
                        val_losses.append(F.binary_cross_entropy_with_logits(v_logits, tgt))

            active_groups = ep_active
            if policy_losses or val_losses:
                total_loss = torch.zeros((), device=device, dtype=torch.float32)
                if policy_losses:
                    p_loss = torch.stack(policy_losses).mean()
                    pol_loss_val = float(p_loss.detach().item())
                    total_loss = total_loss + p_loss
                if kl_terms and self.kl_beta > 0.0:
                    k_loss = torch.stack(kl_terms).mean()
                    kl_val = float(k_loss.detach().item())
                    total_loss = total_loss + self.kl_beta * k_loss
                if ent_terms and self.entropy_coef > 0.0:
                    total_loss = total_loss - self.entropy_coef * torch.stack(ent_terms).mean()
                if val_losses and self.value_loss_weight > 0.0:
                    v_loss = torch.stack(val_losses).mean()
                    val_loss_val = float(v_loss.detach().item())
                    total_loss = total_loss + self.value_loss_weight * v_loss

                self.optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                if self._ddp_sync_and_step(True, device):
                    if use_onsp and before_weights is not None:
                        self.onsp.project_parameter_deltas(self.model, before_weights)
                    updated = True
            elif self.sync_ddp and (not self.is_fsdp) and dist.is_available() and dist.is_initialized():
                self.optimizer.zero_grad(set_to_none=True)
                if self._ddp_sync_and_step(False, device):
                    if use_onsp and before_weights is not None:
                        self.onsp.project_parameter_deltas(self.model, before_weights)
                    updated = True

        if not was_train:
            self.model.eval()
        n_roll = max(1, len(all_rewards))
        return {
            "tasks": len(tasks),
            "rollouts": len(all_rewards),
            "active_groups": active_groups,
            "mean_turns": round(total_turns / float(n_roll), 3),
            "mean_reward": round(sum(all_rewards) / float(n_roll), 4),
            "pass_rate": round(sum(1 for p in all_passes if p) / float(n_roll), 4),
            "policy_loss": round(pol_loss_val, 5),
            "value_loss": round(val_loss_val, 5),
            "kl": round(kl_val, 5),
            "updated": updated,
        }


# ---------------------------------------------------------------------------
# Multi-Turn Interactive Tool Environments & Adaptive Self-Play Curriculum
# ---------------------------------------------------------------------------


@dataclass
class ToolStepObservation:
    done: bool
    passed: bool
    reward: float
    observation: str


class InteractiveToolEnv(Protocol):
    def step(self, action_text: str, meta: dict[str, Any], turn: int) -> ToolStepObservation:
        ...


_CALC_CMD_RE = re.compile(r"CALC:\s*([^\n;]+)", re.IGNORECASE)


class MathScratchpadToolEnv:
    """Multi-turn arithmetic reasoning environment supporting intermediate CALC: tool calls & error feedback."""

    def __init__(self, *, tol: float = 1e-4) -> None:
        self.verifier = ExactMathVerifier(tol=tol, partial_step_reward=0.0)

    def step(self, action_text: str, meta: dict[str, Any], turn: int) -> ToolStepObservation:
        _ = turn
        raw = str(action_text or "").strip()
        m_calc = _CALC_CMD_RE.search(raw)
        if m_calc and "####" not in raw:
            expr = m_calc.group(1).strip()
            try:
                val = safe_eval_arithmetic(expr)
                val_str = str(int(val)) if abs(val - round(val)) < 1e-9 else f"{val:.4f}"
                return ToolStepObservation(
                    done=False,
                    passed=False,
                    reward=0.1,
                    observation=f"\n[OBS] CALC({expr}) = {val_str}. Continue to final #### answer.\n",
                )
            except Exception as exc:
                return ToolStepObservation(
                    done=False,
                    passed=False,
                    reward=0.0,
                    observation=f"\n[OBS] CALC error ({exc}). Fix expression and retry.\n",
                )

        res = self.verifier.verify(raw, meta)
        if res.passed:
            return ToolStepObservation(done=True, passed=True, reward=1.0, observation="\n[OBS] VERIFIED_OK\n")
        return ToolStepObservation(
            done=False,
            passed=False,
            reward=float(res.reward),
            observation=f"\n[OBS] VERIFY_FAIL ({res.detail}). Re-check arithmetic and retry.\n",
        )


class PythonREPLToolEnv:
    """Multi-turn sandboxed Python coding environment returning real unit-test pass/error feedback."""

    def __init__(self, *, timeout_s: float = 2.0) -> None:
        self.timeout_s = max(0.2, float(timeout_s))

    def step(self, action_text: str, meta: dict[str, Any], turn: int) -> ToolStepObservation:
        _ = turn
        tests: Sequence[str] = meta.get("tests") or ()
        if not tests:
            raise ValueError("PythonREPLToolEnv requires 'tests' list in meta")
        code = PythonUnitTestVerifier.extract_code(action_text)
        if not code:
            return ToolStepObservation(
                done=False, passed=False, reward=0.0, observation="\n[OBS] Empty code. Write Python solution.\n"
            )

        res = _run_python_tests_tamperproof(code, tests, timeout_s=self.timeout_s)
        if res["timed_out"]:
            return ToolStepObservation(
                done=False,
                passed=False,
                reward=0.0,
                observation="\n[OBS] TimeoutExpired: infinite loop or slow code. Optimize and retry.\n",
            )
        if res["code_err"] or not res["ok"]:
            msg = str(res["code_err"] or "syntax_or_runtime_error")[:200]
            return ToolStepObservation(
                done=False,
                passed=False,
                reward=0.0,
                observation=f"\n[OBS] RuntimeError: {msg}. Fix the code and retry.\n",
            )

        passed_n, total_n = int(res["passed"]), int(res["total"])
        err_summary = "; ".join(res["errs"][:2])[:220]
        rew = float(passed_n) / float(total_n)
        if passed_n == total_n:
            return ToolStepObservation(
                done=True,
                passed=True,
                reward=1.0,
                observation=f"\n[OBS] ALL_TESTS_PASSED ({passed_n}/{total_n})\n",
            )
        return ToolStepObservation(
            done=False,
            passed=False,
            reward=rew,
            observation=f"\n[OBS] Failed ({passed_n}/{total_n}): {err_summary}. Fix and retry.\n",
        )


@dataclass
class AgenticTrace:
    full_token_ids: list[int]
    action_positions: list[int]
    action_old_logprobs: list[float]
    turns_used: int
    passed: bool
    final_reward: float
    turn_logs: list[dict[str, Any]]
    turn_action_spans: list[tuple[int, int]] = field(default_factory=list)
    turn_rewards: list[float] = field(default_factory=list)


@torch.no_grad()
def agentic_reason_loop(
    model: Any,
    env: InteractiveToolEnv,
    prompt_ids: Sequence[int],
    *,
    encode_fn: Callable[[str], list[int]],
    decode_fn: Callable[[Sequence[int]], str] | None = None,
    task_meta: dict[str, Any] | None = None,
    max_turns: int = 4,
    max_new_tokens_per_turn: int = 32,
    n_thought_steps: int = 2,
    latent_steps: int | None = None,
    latent_min_steps: int = 1,
    temperature: float = 0.7,
    top_k: int = 32,
    stop_token_ids: Sequence[int] = (EOS_ID,),
    seed: int = 42,
) -> AgenticTrace:
    """Execute a multi-turn interactive think -> act -> observe -> self-correct reasoning trajectory."""
    was_train = model.training
    model.eval()
    device = _model_device(model)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    stops = set(int(s) for s in stop_token_ids)

    context_ids = list(int(t) for t in prompt_ids)
    action_positions: list[int] = []
    action_old_logps: list[float] = []
    turn_action_spans: list[tuple[int, int]] = []
    turn_rewards: list[float] = []
    turn_logs: list[dict[str, Any]] = []
    passed = False
    best_reward = 0.0
    turns_used = 0
    meta = dict(task_meta or {})

    try:
        sync = _sharded(model)
        done = False
        use_inc_kv = int(n_thought_steps) == 0 and not sync
        inc_kv: Any = None
        inc_logits: torch.Tensor | None = None
        pending_tokens: list[int] = []
        has_val = _has_value_head(model)

        for turn_i in range(1, max(1, int(max_turns)) + 1):
            if not done:
                turns_used = turn_i
            if use_inc_kv:
                if inc_kv is None:
                    p_t = torch.tensor([context_ids], device=device, dtype=torch.long)
                    pref = model(
                        p_t,
                        use_live_memory=False,
                        past_kv=None,
                        isolate_documents=False,
                        logits_tail=1,
                        return_values=has_val,
                        latent_steps=latent_steps,
                        latent_min_steps=latent_min_steps,
                    )
                    inc_kv = pref["present_kv"]
                    inc_logits = pref["logits"][:, -1, :].float()
                    epis = float(pref.get("epistemic_uncertainty", 0.0))
                elif pending_tokens:
                    adv_t = torch.tensor([pending_tokens], device=device, dtype=torch.long)
                    adv_out = model(
                        adv_t,
                        use_live_memory=False,
                        past_kv=inc_kv,
                        isolate_documents=False,
                        logits_tail=1,
                        return_values=has_val,
                        latent_steps=latent_steps,
                        latent_min_steps=latent_min_steps,
                    )
                    inc_kv = adv_out["present_kv"]
                    inc_logits = adv_out["logits"][:, -1, :].float()
                    epis = float(adv_out.get("epistemic_uncertainty", 0.0))
                    pending_tokens = []
                else:
                    epis = 0.0
                assert inc_logits is not None
                toks = []
                logps = []
                vals = []
                cur_logits = inc_logits
                for s_i in range(max(1, int(max_new_tokens_per_turn))):
                    if temperature <= 1e-5:
                        next_id = int(cur_logits.argmax(dim=-1).item())
                        tok_logp = float(F.log_softmax(cur_logits, dim=-1)[0, next_id].item())
                    else:
                        scaled = cur_logits / float(temperature)
                        if top_k > 0 and top_k < scaled.shape[-1]:
                            top_vals, _ = torch.topk(scaled, k=int(top_k), dim=-1)
                            scaled = scaled.masked_fill(scaled < top_vals[:, -1:].expand_as(scaled), float("-inf"))
                        probs = F.softmax(scaled, dim=-1)
                        next_id = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
                        tok_logp = float(F.log_softmax(cur_logits, dim=-1)[0, next_id].item())
                    toks.append(next_id)
                    logps.append(tok_logp)
                    if next_id in stops or (s_i + 1) >= max_new_tokens_per_turn:
                        pending_tokens = [next_id]
                        break
                    step_out = model(
                        torch.tensor([[next_id]], device=device, dtype=torch.long),
                        use_live_memory=False,
                        past_kv=inc_kv,
                        isolate_documents=False,
                        return_values=has_val,
                        latent_steps=latent_steps,
                        latent_min_steps=latent_min_steps,
                    )
                    inc_kv = step_out["present_kv"]
                    cur_logits = step_out["logits"][:, -1, :].float()
                    if has_val and "process_values" in step_out:
                        vals.append(float(step_out["process_values"][0, -1].item()))
                inc_logits = cur_logits
            else:
                p_t = torch.tensor([context_ids], device=device, dtype=torch.long)
                toks, logps, vals, epis, _pruned = _sample_single_trace(
                    model,
                    p_t,
                    max_new_tokens=max_new_tokens_per_turn,
                    temperature=temperature,
                    top_k=top_k,
                    n_thought_steps=n_thought_steps,
                    latent_steps=latent_steps,
                    latent_min_steps=latent_min_steps,
                    stop_token_ids=stops,
                    generator=gen,
                )
            if done:
                # Keep participating in collective forwards without re-running the environment.
                if not _rank_max(0, device, sync):
                    break
                continue
            start_pos = len(context_ids)
            for offset_i, (tid, lp) in enumerate(zip(toks, logps)):
                context_ids.append(int(tid))
                action_positions.append(start_pos + offset_i)
                action_old_logps.append(float(lp))
            if toks:
                turn_action_spans.append((start_pos, len(context_ids)))

            act_text = decode_fn(toks) if decode_fn is not None else " ".join(str(t) for t in toks)
            obs = env.step(act_text, meta, turn_i)
            if toks:
                turn_rewards.append(float(obs.reward))
            best_reward = max(best_reward, float(obs.reward))
            turn_logs.append(
                {
                    "turn": turn_i,
                    "action": act_text,
                    "observation": obs.observation.strip(),
                    "reward": float(obs.reward),
                    "passed": bool(obs.passed),
                    "value_mean": round(sum(vals) / float(len(vals)), 4) if vals else 0.5,
                    "epistemic": round(epis, 4),
                }
            )
            done = bool(obs.done or obs.passed)
            if done:
                passed = bool(obs.passed)
            if not _rank_max(int(not done), device, sync):
                break
            if done:
                continue
            if turn_i < max_turns and obs.observation:
                obs_ids = [int(t) for t in encode_fn(obs.observation)]
                context_ids.extend(obs_ids)
                if use_inc_kv:
                    pending_tokens.extend(obs_ids)
    finally:
        if was_train:
            model.train()

    return AgenticTrace(
        full_token_ids=context_ids,
        action_positions=action_positions,
        action_old_logprobs=action_old_logps,
        turns_used=turns_used,
        passed=passed,
        final_reward=1.0 if passed else best_reward,
        turn_logs=turn_logs,
        turn_action_spans=turn_action_spans,
        turn_rewards=turn_rewards,
    )


class AdaptiveCurriculumProposer:
    """Zone-of-Proximal-Development (ZPD) self-play curriculum generator across 5 verifiable difficulty levels.

    Levels:
      1: single-step exact arithmetic (a + b, a * b)
      2: two-step parenthesized arithmetic ((a * b) + c)
      3: three-step nested modular arithmetic (((a * b) - c) % d)
      4: multi-hop symbolic variable substitution (x = a + b; y = x * c - d; y = ?)
      5: Python function synthesis with multi-assert sandbox unit tests
    Automatically promotes difficulty when rolling EMA pass rate >= promote_threshold
    and mixes scaffolding tasks when ema_pass < demote_threshold.
    """

    def __init__(
        self,
        *,
        start_level: int = 1,
        max_level: int = 5,
        promote_threshold: float = 0.75,
        demote_threshold: float = 0.20,
        ema_alpha: float = 0.35,
        seed: int = 2026,
    ) -> None:
        self.level = max(1, min(int(max_level), int(start_level)))
        self.max_level = max(1, min(5, int(max_level)))
        self.promote_threshold = float(promote_threshold)
        self.demote_threshold = float(demote_threshold)
        self.ema_alpha = max(0.05, min(1.0, float(ema_alpha)))
        self.ema_pass: float = 0.5
        self.total_proposed: int = 0
        self.promotions: int = 0
        self.rng = random.Random(int(seed))
        self._math_verifier = ExactMathVerifier(partial_step_reward=0.0)
        self._py_verifier = PythonUnitTestVerifier(timeout_s=1.5)

    def record_outcome(self, pass_rate: float) -> dict[str, Any]:
        """Update rolling EMA pass rate and adapt difficulty level automatically."""
        r = max(0.0, min(1.0, float(pass_rate)))
        self.ema_pass = (1.0 - self.ema_alpha) * self.ema_pass + self.ema_alpha * r
        action = "hold"
        if self.ema_pass >= self.promote_threshold and self.level < self.max_level:
            self.level += 1
            self.promotions += 1
            self.ema_pass = 0.5
            action = "promote"
        elif self.ema_pass < self.demote_threshold and self.level > 1:
            self.level -= 1
            self.ema_pass = 0.5
            action = "scaffold"
        return {
            "action": action,
            "level": self.level,
            "ema_pass": round(self.ema_pass, 4),
            "promotions": self.promotions,
        }

    def arithmetic_task(
        self, encode_fn: Callable[[str], list[int]], *, operation: str | None = None,
    ) -> RLVRTask:
        """Generate a task for the same operation as an observed knowledge gap."""
        if operation is not None and operation not in {"+", "-", "*"}:
            raise ValueError("unsupported practice operation")
        self.total_proposed += 1
        a, b = self.rng.randint(2, 29), self.rng.randint(2, 19)
        op = operation or self.rng.choice(["+", "-", "*"])
        expr = f"{a} {op} {b}"
        prompt = f"Solve: {expr} = #### "
        return RLVRTask(
            prompt_ids=encode_fn(prompt),
            verifier=self._math_verifier,
            meta={"expression": expr, "level": 1},
            prompt_text=prompt,
        )

    def _make_level_task(self, level: int, encode_fn: Callable[[str], list[int]]) -> RLVRTask:
        lvl = max(1, min(5, int(level)))
        if lvl == 1:
            return self.arithmetic_task(encode_fn)
        self.total_proposed += 1
        if lvl == 2:
            a, b, c = self.rng.randint(2, 15), self.rng.randint(2, 12), self.rng.randint(1, 25)
            expr = f"({a} * {b}) + {c}" if self.rng.random() < 0.5 else f"({a} + {b}) * {c}"
            prompt = f"Compute step by step: {expr}. Final: #### "
            return RLVRTask(
                prompt_ids=encode_fn(prompt),
                verifier=self._math_verifier,
                meta={"expression": expr, "level": 2},
                prompt_text=prompt,
            )
        if lvl == 3:
            a, b, c = self.rng.randint(3, 18), self.rng.randint(2, 11), self.rng.randint(1, 15)
            d = self.rng.randint(3, 11)
            expr = f"(({a} * {b}) - {c}) % {d}"
            prompt = f"Evaluate modular arithmetic: {expr}. Final: #### "
            return RLVRTask(
                prompt_ids=encode_fn(prompt),
                verifier=self._math_verifier,
                meta={"expression": expr, "level": 3},
                prompt_text=prompt,
            )
        if lvl == 4:
            a, b = self.rng.randint(2, 12), self.rng.randint(2, 12)
            c, d = self.rng.randint(2, 7), self.rng.randint(1, 15)
            x_val = a + b
            y_val = x_val * c - d
            prompt = f"Given x = {a} + {b}, y = x * {c} - {d}. Find y. Final: #### "
            return RLVRTask(
                prompt_ids=encode_fn(prompt),
                verifier=self._math_verifier,
                meta={"answer": y_val, "level": 4},
                prompt_text=prompt,
            )
        # Level 5: verifiable Python function synthesis with multi-assert unit tests
        k = self.rng.randint(2, 6)
        b_off = self.rng.randint(1, 9)
        templates = [
            (
                f"Write Python `def f(x):` returning {k}*x + {b_off}.\n```python\n",
                [f"assert f(0) == {b_off}", f"assert f(3) == {k * 3 + b_off}", f"assert f(-2) == {k * (-2) + b_off}"],
            ),
            (
                f"Write Python `def f(a, b):` returning a*a + {k}*b.\n```python\n",
                [f"assert f(2, 3) == {4 + 3 * k}", f"assert f(0, 5) == {5 * k}", f"assert f(-3, 1) == {9 + k}"],
            ),
            (
                f"Write Python `def f(xs):` returning sum of elements > {k}.\n```python\n",
                [
                    f"assert f([1, {k}, {k + 2}, {k + 5}]) == {2 * k + 7}",
                    f"assert f([0, -1]) == 0",
                ],
            ),
        ]
        prompt, tests = self.rng.choice(templates)
        return RLVRTask(
            prompt_ids=encode_fn(prompt),
            verifier=self._py_verifier,
            meta={"tests": tests, "level": 5},
            prompt_text=prompt,
        )

    def sample_batch(self, batch_size: int, encode_fn: Callable[[str], list[int]]) -> list[RLVRTask]:
        """Sample a ZPD-balanced batch centered on current difficulty level."""
        out: list[RLVRTask] = []
        for i in range(max(1, int(batch_size))):
            if i == 0 and self.level > 1 and self.ema_pass < 0.4:
                lvl = self.level - 1
            else:
                lvl = self.level
            out.append(self._make_level_task(lvl, encode_fn))
        return out


class VerifierToolEnv:
    """Wrap any ObjectiveVerifier as a multi-turn self-correction interactive environment."""

    def __init__(self, verifier: ObjectiveVerifier) -> None:
        self.verifier = verifier

    def step(self, action_text: str, meta: dict[str, Any], turn: int) -> ToolStepObservation:
        _ = turn
        res = self.verifier.verify(action_text, meta)
        if res.passed:
            return ToolStepObservation(done=True, passed=True, reward=1.0, observation="\n[OBS] VERIFIED_OK\n")
        return ToolStepObservation(
            done=False,
            passed=False,
            reward=float(res.reward),
            observation=f"\n[OBS] VERIFY_FAIL ({res.detail}). Re-examine reasoning and retry.\n",
        )


def task_to_agentic_tuple(
    task: RLVRTask,
    *,
    math_env: MathScratchpadToolEnv | None = None,
    py_env: PythonREPLToolEnv | None = None,
) -> tuple[list[int], InteractiveToolEnv, dict[str, Any]]:
    """Map any RLVRTask to its matching multi-turn InteractiveToolEnv."""
    t_type = str(task.meta.get("task_type", "")).lower()
    if t_type == "python_tests" or "tests" in task.meta:
        env: InteractiveToolEnv = py_env or PythonREPLToolEnv(timeout_s=2.0)
    elif t_type == "math" or "expression" in task.meta or "answer" in task.meta:
        env = math_env or MathScratchpadToolEnv()
    else:
        env = VerifierToolEnv(task.verifier)
    return list(task.prompt_ids), env, dict(task.meta)


class RLVRTaskDataset:
    """Open-ended verifiable RLVR task dataset loaded from JSONL files or directories.

    Breaks the 5-level synthetic template ceiling by supporting arbitrary math, competition
    algebra, unit-tested Python engineering, exact-string, and regex verifiable tasks with
    DDP rank sharding and optional level filtering.

    Supported JSONL record schema:
      - {"prompt": "...", "type": "math", "answer": 42}  (or "expression": "(7*8)-14")
      - {"prompt": "...", "type": "python_tests", "tests": ["assert f(2)==4", ...]}
      - {"prompt": "...", "type": "exact", "expected": "B"}  (or "answers": ["B", "(B)"])
      - {"prompt": "...", "type": "regex", "pattern": "\\\\b42\\\\b"}
      Optional keys: "level" (int >= 1), "mode" ("single"|"agentic"), "id" (str)
    """

    def __init__(self, records: Sequence[dict[str, Any]], *, timeout_s: float = 2.0) -> None:
        self.records = list(records)
        self._math_verifier = ExactMathVerifier(partial_step_reward=0.0)
        self._py_verifier = PythonUnitTestVerifier(timeout_s=timeout_s)
        self._str_verifier = ExactStringVerifier(case_sensitive=False)
        self._math_env = MathScratchpadToolEnv()
        self._py_env = PythonREPLToolEnv(timeout_s=timeout_s)

    def __len__(self) -> int:
        return len(self.records)

    @property
    def levels(self) -> list[int]:
        return sorted({int(r.get("level", 1)) for r in self.records})

    @classmethod
    def from_paths(cls, paths: Sequence[str | Path], *, timeout_s: float = 2.0) -> RLVRTaskDataset:
        files: list[Path] = []
        for raw in paths:
            p = Path(raw)
            if p.is_dir():
                files.extend(sorted(p.rglob("*.jsonl")))
            elif p.is_file():
                files.append(p)
        records: list[dict[str, Any]] = []
        for fp in files:
            with fp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    obj = json.loads(s)
                    if isinstance(obj, dict) and str(obj.get("prompt", "")).strip():
                        records.append(obj)
        if not records:
            raise ValueError(f"no valid RLVR JSONL records found in {[str(p) for p in paths]}")
        return cls(records, timeout_s=timeout_s)

    def _build_task(self, rec: dict[str, Any], encode_fn: Callable[[str], list[int]]) -> RLVRTask:
        prompt = str(rec["prompt"])
        raw_type = str(rec.get("type", "")).strip().lower()
        if not raw_type:
            if "tests" in rec:
                raw_type = "python_tests"
            elif "answer" in rec or "expression" in rec:
                raw_type = "math"
            elif "pattern" in rec:
                raw_type = "regex"
            else:
                raw_type = "exact"

        meta: dict[str, Any] = {
            "task_type": raw_type,
            "level": int(rec.get("level", 1)),
            "mode": str(rec.get("mode", "")).strip().lower(),
        }
        if "id" in rec:
            meta["id"] = str(rec["id"])

        if raw_type == "math":
            if "answer" in rec and rec["answer"] is not None:
                meta["answer"] = float(rec["answer"])
            if "expression" in rec:
                meta["expression"] = str(rec["expression"])
            verifier: ObjectiveVerifier = self._math_verifier
        elif raw_type == "python_tests":
            meta["tests"] = [str(t) for t in (rec.get("tests") or ())]
            verifier = self._py_verifier
        elif raw_type in ("exact", "regex"):
            if "expected" in rec:
                meta["expected"] = rec["expected"]
            elif "answer" in rec and rec["answer"] is not None:
                meta["expected"] = str(rec["answer"])
            if "answers" in rec:
                meta["answers"] = rec["answers"]
            if "pattern" in rec:
                meta["pattern"] = str(rec["pattern"])
            verifier = self._str_verifier
        else:
            raise ValueError(f"unsupported RLVR task type {raw_type!r}")

        return RLVRTask(
            prompt_ids=encode_fn(prompt),
            verifier=verifier,
            meta=meta,
            prompt_text=prompt,
        )

    def sample_batch(
        self,
        batch_size: int,
        encode_fn: Callable[[str], list[int]],
        *,
        rng: random.Random | None = None,
        seed: int | None = None,
        rank: int = 0,
        world_size: int = 1,
        max_level: int | None = None,
    ) -> list[RLVRTask]:
        pool = (
            [r for r in self.records if int(r.get("level", 1)) <= int(max_level)]
            if max_level is not None
            else self.records
        )
        if not pool:
            pool = self.records
        ws = max(1, int(world_size))
        rk = max(0, int(rank)) % ws
        shard = pool[rk::ws] if len(pool) >= ws else pool
        rgen = rng if rng is not None else (random.Random(int(seed)) if seed is not None else random.Random())
        chosen = [shard[rgen.randrange(len(shard))] for _ in range(max(1, int(batch_size)))]
        return [self._build_task(rec, encode_fn) for rec in chosen]

    def to_agentic_batch(
        self, tasks: Sequence[RLVRTask]
    ) -> list[tuple[list[int], InteractiveToolEnv, dict[str, Any]]]:
        return [task_to_agentic_tuple(t, math_env=self._math_env, py_env=self._py_env) for t in tasks]


def load_rlvr_tasks_from_jsonl(paths: Sequence[str | Path], *, timeout_s: float = 2.0) -> RLVRTaskDataset:
    """Convenience loader returning an open-ended RLVRTaskDataset from JSONL files or folders."""
    return RLVRTaskDataset.from_paths(paths, timeout_s=timeout_s)
