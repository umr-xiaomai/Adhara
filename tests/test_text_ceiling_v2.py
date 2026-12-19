"""Verification suite for Adhara2.5 Plan A Pure-Text Ceiling v2 upgrades.

Covers:
1. Bounded O(L * W) LatentRecurrentCore sliding-window attention (0.0 cross-doc leakage, exact ring-KV
   equivalence when seq_len > window_size, gradient checkpointing, accurate KV-cache accounting).
2. QK-Norm, LM head z-loss, NSA++ 4-token strictly causal anchor + dynamic branch_gate_proj, and
   grow_d_model birth invariance with all three enabled.
3. Hardened GRPO/RLVR: tamper-proof nonce Python verifier blocking stdout/sys.exit spoofing,
   anti-hacking ExactMathVerifier (default binary 0/1 + operand-grounded partial step guard),
   frozen pi_ref KL drift tracking, batched group rollouts, and incremental-KV agentic_reason_loop.
4. Versioned ByteBPETokenizer v2 (single-digit [0-9], space-attached English/code, uncut CJK) with
   100% legacy v1 backward compatibility.
5. Clean auxiliary signals & resume: zero cross-doc bleed in Context-Dropout (including split across
   <BOS>), zero-overlap single-doc InfoNCE, <BOS>-isolated Coconut prompt sampling, sidecar
   trainer_state.pt resume, and FSDP FP32 buffer preservation.
6. Causal bias-corrected EMA micro-expert routing (exact prefill/decode KV equivalence & faster topic
   adaptation than global cumulative mean).
7. serve.py System-2 chat wiring (latent_steps, continuous_thought_steps, search_candidates) and
   cross-vocab GICSB v2 Write-ABI alignment.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from neural.config import AI_ID, BOS_ID, EOS_ID, MEM_ID, NeuralBrainConfig
from neural.growth import grow_d_model
from neural.model import AdharaNeuralBrain, SwiGLU
from neural.rlvr import (
    DreamingGRPOTrainer,
    ExactMathVerifier,
    PythonREPLToolEnv,
    PythonUnitTestVerifier,
    RLVRTask,
    SymbolicRuleVerifier,
    VerificationResult,
    _sample_group_traces_batched,
    _sample_single_trace,
    agentic_reason_loop,
)
from neural.serve import NeuralSoulSession
from neural.soul_bus import align_soul_bus_cross_gen
from neural.sparse_modules import block_sparse_gqa_attention
from neural.tokenizer import ByteBPETokenizer
from neural.trainer import (
    _load_trainer_state,
    _sample_coconut_batch_np,
    _save_trainer_state,
    train_from_scratch,
)


def test_latent_core_sliding_window_isolation_ring_kv_ckpt_and_kv_accounting() -> None:
    torch.manual_seed(11)
    cfg = NeuralBrainConfig.from_preset(
        "adhara25_reasoner_tiny",
        vocab_size=288,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        linear_attn_ratio=1,
        delta_n_heads=4,
        delta_head_dim=16,
        local_window_size=12,
        latent_recur_steps=3,
        latent_recur_mixer=True,
        latent_recur_window=12,
        qk_norm=True,
        affect_dim=0,
    )
    # 1. KV accounting includes bounded latent recurrent steps
    cfg_no_lc = NeuralBrainConfig.from_dict({**cfg.to_dict(), "latent_recur_steps": 0})
    kv_with_lc = cfg.kv_cache_bytes_for_context(1024)
    kv_without_lc = cfg_no_lc.kv_cache_bytes_for_context(1024)
    expected_lc_bytes = 3 * 12 * (2 * 2 * 16 * 2)
    assert kv_with_lc - kv_without_lc == expected_lc_bytes

    model = AdharaNeuralBrain(cfg)
    assert model.latent_core is not None
    assert model.latent_core.window_size == 12
    assert model.latent_core.q_norm_weight is not None and model.latent_core.k_norm_weight is not None

    # 2. Gradient checkpointing runs through LatentRecurrentCore and delivers finite non-zero grads
    model.train()
    model.gradient_checkpointing = True
    x = torch.randint(8, 250, (2, 28), dtype=torch.long)
    y = torch.randint(8, 250, (2, 28), dtype=torch.long)
    out = model(x, targets=y, use_live_memory=False)
    out["loss"].backward()
    for name, p in model.latent_core.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on latent_core.{name}"
    assert float(model.latent_core.q_norm_weight.grad.abs().sum().item()) > 0.0
    model.gradient_checkpointing = False

    # 3. Strict 0.0 cross-document isolation across sliding window (seq_len=32 > window=12)
    model.eval()
    seq_a = torch.randint(8, 250, (1, 32), dtype=torch.long)
    seq_a[0, 0] = BOS_ID
    seq_a[0, 16] = BOS_ID
    seq_b = seq_a.clone()
    seq_b[0, 1:16] = torch.randint(8, 250, (15,), dtype=torch.long)
    with torch.no_grad():
        la = model(seq_a, use_live_memory=False, isolate_documents=True)["logits"]
        lb = model(seq_b, use_live_memory=False, isolate_documents=True)["logits"]
    assert float((la[:, 16:, :] - lb[:, 16:, :]).abs().max().item()) < 1e-5

    # 4. Exact prefill vs ring-truncated KV-cache decode equivalence when seq_len=28 > window=12
    single = torch.randint(8, 250, (1, 28), dtype=torch.long)
    with torch.no_grad():
        full_lo = model(single, use_live_memory=False, isolate_documents=False)["logits"]
        pref = model(single[:, :18], use_live_memory=False, isolate_documents=False)
        kv = pref["present_kv"]
        lc_entry = kv[-1]
        assert lc_entry[0] == "latent_core"
        assert int(lc_entry[1][0][0].shape[2]) == 12  # truncated to bounded window_size=12
        parts = [pref["logits"]]
        for t in range(18, 28):
            st = model(single[:, t : t + 1], use_live_memory=False, past_kv=kv, isolate_documents=False)
            kv = st["present_kv"]
            parts.append(st["logits"])
        stream_lo = torch.cat(parts, dim=1)
    assert float((full_lo - stream_lo).abs().max().item()) < 1e-4


def test_qk_norm_z_loss_nsa_causal_anchor_branch_gate_and_growth() -> None:
    torch.manual_seed(22)
    # 1. Standalone NSA++ 4-token strictly causal anchor + learnable branch_alpha future leakage == 0.0
    bsz, n_heads, seq_len, head_dim = 2, 4, 96, 16
    q = torch.randn(bsz, n_heads, seq_len, head_dim)
    k = torch.randn(bsz, n_heads, seq_len, head_dim)
    v = torch.randn(bsz, n_heads, seq_len, head_dim)
    doc_ids = torch.zeros((bsz, seq_len), dtype=torch.long)
    doc_ids[:, 48:] = 1
    scorer = torch.nn.Parameter(torch.randn(n_heads, head_dim) * 0.2)
    alpha = torch.sigmoid(torch.randn(bsz, n_heads, seq_len, 1))

    q_fut, k_fut, v_fut, alpha_fut = q.clone(), k.clone(), v.clone(), alpha.clone()
    q_fut[:, :, 60:, :] = torch.randn_like(q_fut[:, :, 60:, :]) * 4.0
    k_fut[:, :, 60:, :] = torch.randn_like(k_fut[:, :, 60:, :]) * 4.0
    v_fut[:, :, 60:, :] = torch.randn_like(v_fut[:, :, 60:, :]) * 4.0
    alpha_fut[:, :, 60:, :] = torch.sigmoid(torch.randn_like(alpha_fut[:, :, 60:, :]) * 3.0)

    o1 = block_sparse_gqa_attention(
        q, k, v, block_size=8, local_window=16, top_k_blocks=2, doc_ids=doc_ids, block_scorer=scorer, sub_tile=8, branch_alpha=alpha
    )
    o2 = block_sparse_gqa_attention(
        q_fut, k_fut, v_fut, block_size=8, local_window=16, top_k_blocks=2, doc_ids=doc_ids, block_scorer=scorer, sub_tile=8, branch_alpha=alpha_fut
    )
    assert float((o1[:, :, :60, :] - o2[:, :, :60, :]).abs().max().item()) == 0.0

    # 2. Full model QK-Norm + z-loss + branch_gate_proj gradients + grow_d_model birth invariance
    cfg = NeuralBrainConfig.from_preset(
        "adhara25_tiny",
        vocab_size=288,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=4,
        linear_attn_ratio=3,
        delta_n_heads=4,
        delta_head_dim=16,
        local_window_size=16,
        sparse_attn_block_size=8,
        sparse_attn_top_k=2,
        sparse_attn_learned_compress=True,
        sparse_attn_branch_gate=True,
        sparse_attn_sub_tile=8,
        latent_recur_steps=2,
        latent_recur_mixer=True,
        qk_norm=True,
        z_loss_weight=1e-4,
        affect_dim=0,
    )
    model = AdharaNeuralBrain(cfg)
    attn = model.blocks[-1].attn
    assert attn is not None and attn.q_norm_weight is not None and attn.branch_gate_proj is not None

    x = torch.randint(8, 250, (2, 72), dtype=torch.long)
    y = torch.randint(8, 250, (2, 72), dtype=torch.long)
    out = model(x, targets=y, use_live_memory=False)
    assert "z_loss" in out and float(out["z_loss"].item()) > 0.0
    out["loss"].backward()
    assert float(attn.q_norm_weight.grad.abs().sum().item()) > 0.0
    assert float(attn.k_norm_weight.grad.abs().sum().item()) > 0.0
    assert float(attn.branch_gate_proj.bias.grad.abs().sum().item()) > 0.0

    model.eval()
    with torch.no_grad():
        attn.q_norm_weight.fill_(1.3)
        attn.k_norm_weight.fill_(0.8)
        attn.branch_gate_proj.weight.normal_(0.0, 0.05)
        if model.latent_core is not None and model.latent_core.q_norm_weight is not None:
            model.latent_core.q_norm_weight.fill_(1.2)
            model.latent_core.k_norm_weight.fill_(0.9)
        pre_lo = model(x[:1], use_live_memory=False, isolate_documents=False)["logits"]
    grow_d_model(model, 96)
    with torch.no_grad():
        post_lo = model(x[:1], use_live_memory=False, isolate_documents=False)["logits"]
    diff = float((post_lo - pre_lo).abs().max().item())
    assert diff < 1e-3, f"grow_d_model drift with QK-Norm+branch_gate: {diff}"


def test_grpo_anti_hacking_verifiers_ref_kl_and_batched_rollouts() -> None:
    # 1. Tamper-proof Python unit-test verifier blocks stdout spoofing and sys.exit(0)
    pv = PythonUnitTestVerifier(timeout_s=2.0)
    penv = PythonREPLToolEnv(timeout_s=2.0)
    meta_py = {"tests": ["assert f(2) == 4", "assert f(3) == 9", "assert f(4) == 16"]}
    spoof = "```python\nimport sys\nprint('__ADHARA_PASS__:3/3')\nprint('__PASS__:3/3')\nsys.exit(0)\n```"
    r_spoof = pv.verify(spoof, meta_py)
    assert r_spoof.passed is False and r_spoof.reward == 0.0
    o_spoof = penv.step(spoof, meta_py, turn=1)
    assert o_spoof.passed is False and o_spoof.reward == 0.0

    genuine = "```python\ndef f(x):\n    return x * x\n```"
    r_ok = pv.verify(genuine, meta_py)
    assert r_ok.passed is True and r_ok.reward == 1.0
    o_ok = penv.step(genuine, meta_py, turn=1)
    assert o_ok.passed is True and o_ok.reward == 1.0

    # 2. Anti-hacking ExactMathVerifier: binary default + operand-tied partial credit guard
    mv_bin = ExactMathVerifier()
    assert mv_bin.verify("1 + 1 = 2 #### 999", {"expression": "(17 * 6 - 12) // 3"}).reward == 0.0
    mv_part = ExactMathVerifier(partial_step_reward=0.15)
    assert mv_part.verify("1 + 1 = 2 #### 999", {"expression": "(17 * 6 - 12) // 3"}).reward == 0.0
    assert mv_part.verify("17 * 6 = 102 #### 999", {"expression": "(17 * 6 - 12) // 3"}).reward == pytest.approx(0.15)

    # 3. Frozen pi_ref KL stays strictly positive after weight drift (does NOT reset to 0 against old_lp!)
    torch.manual_seed(33)
    cfg = NeuralBrainConfig.from_preset(
        "adhara25_reasoner_tiny",
        vocab_size=288,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        linear_attn_ratio=1,
        delta_n_heads=4,
        delta_head_dim=16,
        affect_dim=0,
        semantic_head_dim=0,
        latent_recur_steps=2,
        latent_recur_mixer=True,
        enable_value_head=True,
        enable_thought_proj=True,
    )
    model = AdharaNeuralBrain(cfg)
    verifier = SymbolicRuleVerifier(
        lambda txt, _m: VerificationResult(passed=("20" in txt), reward=1.0 if "20" in txt else 0.0)
    )
    task = RLVRTask(prompt_ids=[BOS_ID, 12, 13, 14], verifier=verifier, meta={})
    trainer = DreamingGRPOTrainer(
        model,
        decode_fn=lambda ids: " ".join(str(i) for i in ids),
        lr=5e-3,
        group_size=4,
        grpo_epochs=1,
        kl_beta=0.1,
        n_thought_steps=1,
        max_new_tokens=3,
        temperature=1.0,
        top_k=16,
        use_ref_kl=True,
    )
    # Perturb live weights away from frozen pi_ref snapshot -> KL MUST become strictly > 0!
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.add_(torch.randn_like(p) * 0.03)
    rep = trainer.dreaming_step([task], seed=7)
    assert rep["rollouts"] == 4
    if rep["active_groups"] > 0:
        assert rep["kl"] > 1e-4, f"expected non-zero KL against frozen pi_ref after drift, got {rep['kl']}"

    # 4. Batched rollout helper returns G valid traces + incremental-KV agentic loop matches length
    p_t = torch.tensor([[BOS_ID, 12, 13, 14]], dtype=torch.long)
    traces = _sample_group_traces_batched(
        model,
        p_t,
        group_size=4,
        max_new_tokens=4,
        temperature=1.0,
        top_k=16,
        n_thought_steps=1,
        latent_steps=2,
        latent_min_steps=1,
        stop_token_ids={EOS_ID},
        generator=torch.Generator().manual_seed(9),
    )
    assert len(traces) == 4 and all(len(t[0]) >= 1 and len(t[0]) == len(t[1]) for t in traces)

    class _TwoTurnEnv:
        def step(self, action_text: str, meta: dict, turn: int):
            from neural.rlvr import ToolStepObservation

            if turn >= 2:
                return ToolStepObservation(done=True, passed=True, reward=1.0, observation="")
            return ToolStepObservation(done=False, passed=False, reward=0.0, observation="NEXT")

    ag_trace = agentic_reason_loop(
        model,
        _TwoTurnEnv(),
        [BOS_ID, 12, 13, 14],
        encode_fn=lambda _s: [200, 201],
        n_thought_steps=0,
        max_turns=2,
        max_new_tokens_per_turn=3,
        seed=5,
    )
    assert ag_trace.turns_used == 2 and ag_trace.passed is True
    assert len(ag_trace.action_positions) == len(ag_trace.action_old_logprobs)
    assert ag_trace.full_token_ids.count(200) == 1 and 200 not in [ag_trace.full_token_ids[i] for i in ag_trace.action_positions]


def test_tokenizer_v2_single_digits_space_attached_and_v1_compat() -> None:
    corpus = [
        "123456 987654 123456 987654 hello world hello world python code python code",
        "这是一段非常长而且连续的中文文本用于测试不会被十二字硬边界切断的完整分词效果。",
    ] * 10
    tok_v2 = ByteBPETokenizer.train_from_texts(corpus, vocab_size=360, min_frequency=2, regex_version="v2")
    assert tok_v2.regex_version == "v2"
    # Single-digit invariant: "123456" MUST encode to 6 distinct single-byte digit tokens!
    digit_ids = tok_v2.encode("123456", allow_special=False)
    assert len(digit_ids) == 6
    assert tok_v2.decode(digit_ids) == "123456"
    # Leading-space-attached English/code merges into fewer tokens than v1
    tok_v1 = ByteBPETokenizer.train_from_texts(corpus, vocab_size=360, min_frequency=2, regex_version="v1")
    en_text = " hello world hello world"
    assert len(tok_v2.encode(en_text, allow_special=False)) <= len(tok_v1.encode(en_text, allow_special=False))

    # Legacy tokenizer JSON without regex_version key MUST load cleanly as v1
    d_v1 = tok_v1.to_dict()
    d_v1.pop("regex_version", None)
    loaded_legacy = ByteBPETokenizer.from_dict(d_v1)
    assert loaded_legacy.regex_version == "v1"
    assert loaded_legacy.encode("123456") == tok_v1.encode("123456")


def test_clean_context_dropout_coconut_doc_isolation_and_sidecar_resume(tmp_path: Path) -> None:
    torch.manual_seed(44)
    # 1. Context-Dropout resets carried DeltaNet state when split_idx crosses a <BOS> boundary!
    cfg = NeuralBrainConfig.from_preset(
        "adhara25_tiny",
        vocab_size=288,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        linear_attn_ratio=1,
        delta_n_heads=4,
        delta_head_dim=16,
        affect_dim=0,
    )
    model = AdharaNeuralBrain(cfg).eval()
    seq_a = torch.randint(8, 250, (1, 32), dtype=torch.long)
    seq_a[0, 0] = BOS_ID
    seq_a[0, 16] = BOS_ID  # Exact document boundary at split_idx=16
    seq_b = seq_a.clone()
    seq_b[0, 1:16] = torch.randint(8, 250, (15,), dtype=torch.long)
    with torch.no_grad():
        out_a = model.forward_context_dropout(seq_a, targets=seq_a, split_idx=16, isolate_documents=True)["logits"]
        out_b = model.forward_context_dropout(seq_b, targets=seq_b, split_idx=16, isolate_documents=True)["logits"]
    assert float((out_a - out_b).abs().max().item()) < 1e-5

    # 2. Coconut <MEM> sampler never leaks tokens before the current document's <BOS>
    doc0 = [BOS_ID, 90, 91, 92, 93, 94, 95, 96, 97, EOS_ID]
    doc1 = [BOS_ID, 10, 11, 12, 13, 14, MEM_ID, 50, 51, 52, AI_ID, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, EOS_ID]
    stream = np.asarray((doc0 + doc1) * 4, dtype=np.int64)
    anchors = np.flatnonzero(stream == MEM_ID)
    prompt_t, ans_in_t, ans_tgt_t, _aff, used_mem = _sample_coconut_batch_np(
        stream,
        anchors,
        batch_size=2,
        seq_len=24,
        replace_frac=0.5,
        device=torch.device("cpu"),
        rng=np.random.default_rng(3),
        affect_dim=0,
    )
    assert used_mem is True
    assert 90 not in prompt_t.tolist()[0] and 95 not in prompt_t.tolist()[0]
    assert prompt_t.shape[1] >= 4 and ans_in_t.shape[1] + 1 == ans_tgt_t.shape[1]

    # 3. Sidecar trainer_state.pt saves and restores optimizer state + RNG cleanly
    soul_dir = tmp_path / "resume_soul"
    soul_dir.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(8, 250, (2, 16), dtype=torch.long)
    model.train()
    loss = model(x, targets=x, use_live_memory=False)["loss"]
    opt.zero_grad()
    loss.backward()
    opt.step()
    rng_save = np.random.default_rng(123)
    _ = rng_save.integers(0, 100, size=5)
    _save_trainer_state(soul_dir, opt, None, rng_save, 1)
    expected_next = rng_save.integers(0, 100, size=5)

    opt_fresh = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng_fresh = np.random.default_rng(999)
    assert _load_trainer_state(soul_dir, opt_fresh, None, rng_fresh) is True
    assert np.array_equal(rng_fresh.integers(0, 100, size=5), expected_next)
    assert len(opt_fresh.state) > 0

    # End-to-end train_from_scratch produces v2 tokenizer + trainer_state.pt
    corpus = tmp_path / "mini.jsonl"
    corpus.write_text(
        "\n".join(json.dumps({"text": f"Sample {i}: compute 12345 + 67890 = 80235 hello world"}) for i in range(20)),
        encoding="utf-8",
    )
    s2 = tmp_path / "scratch_v2"
    train_from_scratch(
        corpus_paths=[corpus],
        soul_dir=s2,
        preset="adhara25_tiny",
        vocab_size=300,
        steps=2,
        batch_size=2,
        grad_accum=1,
        seq_len=32,
        save_every=0,
        log_every=2,
        device="cpu",
        dtype="fp32",
        verbose=False,
    )
    assert (s2 / "trainer_state.pt").is_file()
    assert ByteBPETokenizer.load(s2 / "tokenizer.json").regex_version == "v2"


def test_ema_micro_expert_routing_kv_equiv_and_topic_adaptation() -> None:
    torch.manual_seed(55)
    # 1. Bias-corrected EMA exact prefill vs step-by-step decode equivalence
    x = torch.randn(2, 24, 32)
    full_m, _ = SwiGLU._causal_prefix_mean(x, decay=0.85)
    pref_m, pref_st = SwiGLU._causal_prefix_mean(x[:, :14], decay=0.85)
    parts = [pref_m]
    st = pref_st
    for t in range(14, 24):
        step_m, st = SwiGLU._causal_prefix_mean(x[:, t : t + 1], prefix_state=st, decay=0.85)
        parts.append(step_m)
    cat_m = torch.cat(parts, dim=1)
    assert float((full_m - cat_m).abs().max().item()) < 1e-5

    # 2. Topic switch: after 80 tokens of topic A and 10 tokens of topic B, EMA tracks B far closer than global mean
    a = torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 4).expand(1, 80, 4)
    b = torch.tensor([0.0, 1.0, 0.0, 0.0]).view(1, 1, 4).expand(1, 10, 4)
    seq = torch.cat([a, b], dim=1)
    glob_m, _ = SwiGLU._causal_prefix_mean(seq, decay=1.0)
    ema_m, _ = SwiGLU._causal_prefix_mean(seq, decay=0.85)
    assert float(ema_m[0, -1, 1].item()) > float(glob_m[0, -1, 1].item()) * 5.0


def test_serve_system2_wiring_and_cross_vocab_soul_bus_alignment(tmp_path: Path) -> None:
    torch.manual_seed(66)
    cfg = NeuralBrainConfig.from_preset(
        "adhara25_reasoner_tiny",
        vocab_size=288,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        linear_attn_ratio=1,
        delta_n_heads=4,
        delta_head_dim=16,
        affect_dim=0,
        semantic_head_dim=0,
        latent_recur_steps=2,
        latent_recur_mixer=True,
        enable_value_head=True,
        enable_thought_proj=True,
    )
    model = AdharaNeuralBrain(cfg)
    tok = ByteBPETokenizer()
    soul_dir = tmp_path / "svc_soul"
    model.save_soul(soul_dir, tokenizer=tok)

    svc = NeuralSoulSession(soul_dir, device="cpu", auto_learn_every=0, auto_sleep_every=0, auto_save_every=0)
    r_ct = svc.chat(
        "Compute 12 + 8.",
        think="never",
        max_new_tokens=6,
        memorize=False,
        latent_steps=4,
        continuous_thought_steps=2,
    )
    assert r_ct["tokens_generated"] >= 1 and r_ct["search"] is None

    r_s = svc.chat(
        "Compute 12 + 8.",
        think="never",
        max_new_tokens=6,
        memorize=False,
        latent_steps=3,
        continuous_thought_steps=1,
        search_candidates=2,
    )
    assert r_s["search"] is not None and r_s["search"]["candidates"] == 2
    assert r_s["stopped_reason"] == "search_best"

    # Cross-vocab GICSB v2 Write-ABI alignment (288 -> 352 vocab size)
    cfg_a = NeuralBrainConfig.from_preset(
        "adhara25_tiny",
        vocab_size=288,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=4,
        linear_attn_ratio=3,
        delta_n_heads=4,
        delta_head_dim=16,
        affect_dim=0,
        soul_bus_dim=32,
        soul_bus_slots=2,
    )
    cfg_b = NeuralBrainConfig.from_dict({**cfg_a.to_dict(), "vocab_size": 352, "d_model": 96, "n_heads": 6, "n_kv_heads": 2, "delta_n_heads": 6})
    teacher = AdharaNeuralBrain(cfg_a).eval()
    student = AdharaNeuralBrain(cfg_b).eval()
    calib = [torch.randint(8, 250, (2, 16), dtype=torch.long) for _ in range(2)]
    rep = align_soul_bus_cross_gen(teacher, student, calib, steps=8, lr=1e-2)
    assert rep["vocab_aligned_dim"] == 288
    assert np.isfinite(rep["write_loss_after"])
