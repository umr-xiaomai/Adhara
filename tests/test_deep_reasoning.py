"""End-to-end verification of Adhara2.5 Deep Reasoning Core (4 Frontier Reasoning Pillars):

1. Full-Block Input-Injected LatentRecurrentCore (causal RoPE attention re-scanning + anchor gate):
   - Finite non-zero gradients on every parameter, 0.0 future-token leakage, exact prefill vs
     incremental KV-cache decode equivalence (<1e-4), arbitrary Test-Time Depth Scaling
     (trained max_steps=4 -> test-time latent_steps=10), Context-Dropout compat, strict save/load.
2. Continuous Latent <MEM> Thought (Coconut-style dense superposition) + Native PRM Value Head:
   - End-to-end differentiability through M continuous thought steps into thought_proj & latent_core.
   - System-2 reason_with_search() with real PRM value_head dead-end backtracking.
3. Plug-in Safe Objective Verifiers:
   - ExactMathVerifier (AST-sandboxed, injection-proof, partial step credit) & PythonUnitTestVerifier
     (isolated subprocess, partial pass ratio, timeout protection).
4. Dreaming GRPO / RLVR Self-Play + Sketch-ONSP Zero-Forgetting:
   - Learns verifiable symbolic reasoning purely from 0/1 objective verifier outcomes (ZERO ground-truth
     supervised labels!) with continuous latent thinking + PRM value distillation + ONSP protection.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from neural.config import BOS_ID, NeuralBrainConfig
from neural.model import AdharaNeuralBrain
from neural.neurogenic import OrthogonalNullSpaceProjector
from neural.rlvr import (
    DreamingGRPOTrainer,
    ExactMathVerifier,
    PythonUnitTestVerifier,
    RLVRTask,
    SymbolicRuleVerifier,
    VerificationResult,
    safe_eval_arithmetic,
)
from neural.sleep_replay import ReplayEpisode, SleepConsolidator, SurpriseReplayBuffer
from neural.tokenizer import ByteBPETokenizer


def test_full_block_latent_recursion_causality_kv_and_test_time_depth_scaling(tmp_path: Path) -> None:
    torch.manual_seed(41)
    cfg = NeuralBrainConfig.from_preset("adhara25_reasoner_tiny")
    assert cfg.latent_recur_mixer is True
    assert cfg.enable_value_head is True
    assert cfg.enable_thought_proj is True
    model = AdharaNeuralBrain(cfg)
    assert model.latent_core is not None and model.latent_core.use_mixer is True
    assert model.value_head is not None
    assert model.thought_proj is not None

    x = torch.randint(8, cfg.vocab_size, (2, 24), dtype=torch.long)
    y = torch.randint(8, cfg.vocab_size, (2, 24), dtype=torch.long)

    # 1. Training forward + backward: every latent_core + value_head param receives finite non-zero grad
    out = model(x, targets=y, return_values=True)
    assert "process_values" in out and out["process_values"].shape == (2, 24)
    assert out["latent_recur_stats"]["mixer_enabled"] == 1.0
    v_loss = F.binary_cross_entropy_with_logits(out["process_value_logits"], torch.full((2, 24), 0.7))
    (out["loss"] + 0.2 * v_loss).backward()
    for pname, param in model.latent_core.named_parameters():
        assert param.grad is not None, f"missing grad on latent_core.{pname}"
        assert torch.isfinite(param.grad).all()
        assert float(param.grad.abs().sum().item()) > 0.0
    for pname, param in model.value_head.named_parameters():
        assert param.grad is not None and float(param.grad.abs().sum().item()) > 0.0

    # 2. Checkpointed Context-Dropout compatibility with full-block latent mixer
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing = True
    out_cd = model.forward_context_dropout(x, targets=y, split_idx=12)
    out_cd["loss"].backward()
    assert model.latent_core.qkv_proj.weight.grad is not None
    assert float(model.latent_core.qkv_proj.weight.grad.abs().sum().item()) > 0.0
    model.gradient_checkpointing = False

    # 3. Strict causality (0.0 future leakage) & exact prefill vs KV-decode equivalence
    model.eval()
    with torch.no_grad():
        lo1 = model(x[:1], use_live_memory=False)["logits"]
        x_mut = x[:1].clone()
        x_mut[:, 12:] = torch.randint(8, cfg.vocab_size, (1, 12), dtype=torch.long)
        lo2 = model(x_mut, use_live_memory=False)["logits"]
        assert float((lo1[:, :12] - lo2[:, :12]).abs().max().item()) == 0.0

        pref = model(x[:1, :14], use_live_memory=False)
        kv = pref["present_kv"]
        parts = [pref["logits"]]
        for t in range(14, 24):
            st = model(x[:1, t : t + 1], use_live_memory=False, past_kv=kv)
            kv = st["present_kv"]
            parts.append(st["logits"])
        stream_lo = torch.cat(parts, dim=1)
        kv_diff = float((lo1 - stream_lo).abs().max().item())
        assert kv_diff < 1e-4, f"full-block latent mixer KV-decode drift {kv_diff}"

    # 4. Arbitrary Test-Time Depth Scaling: model trained with max_steps=4 runs smoothly at latent_steps=10!
    with torch.no_grad():
        out_shallow = model(x[:1], use_live_memory=False, latent_steps=2, latent_min_steps=2)
        out_deep = model(x[:1], use_live_memory=False, latent_steps=10, latent_min_steps=8)
    assert out_deep["latent_recur_stats"]["max_steps"] == 10.0
    assert out_deep["latent_recur_stats"]["mean_steps"] >= 8.0
    assert torch.isfinite(out_deep["logits"]).all()
    depth_delta = float((out_deep["logits"] - out_shallow["logits"]).abs().mean().item())
    assert depth_delta > 1e-4, f"expected deeper test-time recursion to refine logits, got delta={depth_delta}"

    # 5. Strict save_soul -> load_soul bit-for-bit round-trip
    tok = ByteBPETokenizer()
    soul_dir = tmp_path / "reasoner_soul"
    model.save_soul(soul_dir, tokenizer=tok)
    loaded, _, _ = AdharaNeuralBrain.load_soul(soul_dir, device="cpu")
    loaded.eval()
    with torch.no_grad():
        lo_loaded = loaded(x[:1], use_live_memory=False)["logits"]
        assert float((lo_loaded - lo1).abs().max().item()) == 0.0


def test_continuous_latent_thought_gradients_and_prm_backtracking() -> None:
    torch.manual_seed(52)
    cfg = NeuralBrainConfig.from_preset("adhara25_reasoner_tiny")
    model = AdharaNeuralBrain(cfg)
    prompt = torch.randint(8, cfg.vocab_size, (2, 10), dtype=torch.long)
    target = torch.randint(8, cfg.vocab_size, (2,), dtype=torch.long)

    # 1. End-to-end differentiable Continuous Latent <MEM> Thinking (4 continuous steps)
    out = model.forward_with_continuous_thought(
        prompt, n_thought_steps=4, latent_steps=4, return_values=True
    )
    assert out["thought_steps"] == 4
    assert len(out["thought_values"]) == 5  # prompt + 4 continuous thought steps
    loss = F.cross_entropy(out["logits"][:, -1, :].float(), target)
    loss.backward()

    assert model.thought_proj is not None
    # fc2 is zero-init so fc2.weight gets grad immediately (and out_scale + norm_weight + latent_core get grad)
    assert model.thought_proj.fc2.weight.grad is not None
    assert float(model.thought_proj.fc2.weight.grad.abs().sum().item()) > 0.0
    assert model.thought_proj.out_scale.grad is not None
    assert float(model.thought_proj.out_scale.grad.abs().sum().item()) > 0.0
    assert model.latent_core is not None and float(model.latent_core.qkv_proj.weight.grad.abs().sum().item()) > 0.0

    # 2. System-2 reason_with_search with PRM value_head dead-end backtracking
    model.eval()
    assert model.value_head is not None
    with torch.no_grad():
        # Force low process value (<0.25) so PRM triggers backtracking up to max_backtracks
        model.value_head.fc2.bias.fill_(-4.0)
    res = model.reason_with_search(
        prompt[0],
        num_candidates=3,
        max_new_tokens=6,
        n_thought_steps=2,
        latent_steps=6,
        backtrack_threshold=0.25,
        max_backtracks=2,
        seed=7,
    )
    assert res.backtracks_triggered == 2
    assert len(res.candidates) == 3
    assert res.thought_steps == 2
    assert res.latent_steps_used == 6
    assert res.best.combined_score >= res.candidates[-1].combined_score


def test_objective_verifiers_math_symbolic_and_python_sandbox() -> None:
    # 1. Safe AST arithmetic verifier (exact match, partial step credit, injection blocked)
    assert safe_eval_arithmetic("(17 * 6 - 12) // 3") == 30.0
    with pytest.raises(ValueError):
        safe_eval_arithmetic("__import__('os').system('echo pwned')")

    mv = ExactMathVerifier(partial_step_reward=0.15)
    r_ok = mv.verify("Step 1: 17 * 6 = 102. Step 2: 102 - 12 = 90. #### 30", {"expression": "(17 * 6 - 12) // 3"})
    assert r_ok.passed is True and r_ok.reward == 1.0

    r_part = mv.verify("17 * 6 = 102, so Answer: 99", {"expression": "(17 * 6 - 12) // 3"})
    assert r_part.passed is False and r_part.reward == pytest.approx(0.15)

    r_bad = mv.verify("Answer: 999", {"answer": 30})
    assert r_bad.passed is False and r_bad.reward == 0.0

    # 2. Isolated subprocess Python unit-test verifier (pass, partial pass, syntax error, timeout)
    pv = PythonUnitTestVerifier(timeout_s=1.0)
    tests = ["assert add_sq(2, 3) == 13", "assert add_sq(-1, 4) == 17"]
    good_code = "```python\ndef add_sq(a, b):\n    return a * a + b * b\n```"
    half_code = "def add_sq(a, b):\n    return 13"
    loop_code = "def add_sq(a, b):\n    while True:\n        pass"

    res_good = pv.verify(good_code, {"tests": tests})
    assert res_good.passed is True and res_good.reward == 1.0

    res_half = pv.verify(half_code, {"tests": tests})
    assert res_half.passed is False and res_half.reward == pytest.approx(0.5)

    res_loop = pv.verify(loop_code, {"tests": tests})
    assert res_loop.passed is False and res_loop.reward == 0.0 and res_loop.detail == "timeout"


def test_dreaming_grpo_self_play_reasoning_and_onsp_zero_forgetting() -> None:
    """Dreaming GRPO learns verifiable symbolic reasoning purely from 0/1 rewards (zero ground-truth labels!)
    while distilling PRM value_head and preserving prior language anchors via Sketch-ONSP.
    """
    torch.manual_seed(77)
    vocab_size = 288
    cfg = NeuralBrainConfig.from_preset(
        "adhara25_reasoner_tiny",
        vocab_size=vocab_size,
        d_model=96,
        n_heads=4,
        n_kv_heads=2,
        n_layers=3,
        linear_attn_ratio=2,
        delta_n_heads=4,
        delta_head_dim=24,
        affect_dim=0,
        semantic_head_dim=0,
        latent_recur_steps=3,
        latent_recur_mixer=True,
        enable_value_head=True,
        enable_thought_proj=True,
    )
    model = AdharaNeuralBrain(cfg)

    # 4 verifiable reasoning tasks over candidate answer tokens {20, 21, 22, 23} (random baseline = 25%):
    # Each prompt encodes (a, b) and objective verifier checks exact modular rule: answer_tok == 20 + (a + b) % 4.
    # Model is NEVER shown supervised targets; it learns purely by trial-and-error 0/1 verifier feedback!
    answer_pool = [20, 21, 22, 23]

    def _rule_oracle(resp: str, meta: dict) -> VerificationResult:
        tok_id = int(resp.strip().split()[0]) if resp.strip() else -1
        ok = tok_id == int(meta["expected_tok"])
        return VerificationResult(passed=ok, reward=(1.0 if ok else 0.0), detail=f"got={tok_id}")

    verifier = SymbolicRuleVerifier(_rule_oracle)
    tasks: list[RLVRTask] = []
    pairs = [(1, 0), (1, 1), (2, 1), (2, 2)]  # expected_toks = 21, 22, 23, 20
    for idx, (a, b) in enumerate(pairs):
        prompt_ids = [BOS_ID, 40 + a * 5, 80 + b * 5, 120 + idx * 3, 150]
        tasks.append(
            RLVRTask(
                prompt_ids=prompt_ids,
                verifier=verifier,
                meta={"expected_tok": 20 + ((a + b) % 4)},
            )
        )

    # Uniform 4-way format warmup ONLY (exact 25% uniform prior over answer_pool; ZERO rule/label leakage!)
    # Mimics a base pretrained model that knows the valid output alphabet {20, 21, 22, 23} but NOT the rule.
    model.train()
    fmt_opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    uniform_tgt = torch.zeros(vocab_size, dtype=torch.float32)
    uniform_tgt[answer_pool] = 0.25
    prompt_batch = torch.tensor([t.prompt_ids for t in tasks], dtype=torch.long)
    for _ in range(18):
        out_f = model.forward_with_continuous_thought(prompt_batch, n_thought_steps=2, latent_steps=3)
        logp = F.log_softmax(out_f["logits"][:, -1, :].float(), dim=-1)
        fmt_loss = -(uniform_tgt.unsqueeze(0) * logp).sum(dim=-1).mean()
        fmt_opt.zero_grad(set_to_none=True)
        fmt_loss.backward()
        fmt_opt.step()
    model.eval()

    anchor_seq = torch.tensor([[BOS_ID, 180, 185, 190, 195, 200, 205, 210]], dtype=torch.long)
    ep_anchor = ReplayEpisode(
        token_ids=anchor_seq[0].tolist(), affect=[], surprise=1.0, reward=1.0, source="anchor"
    )
    cons_plain = SleepConsolidator(model, SurpriseReplayBuffer(max_episodes=4))

    model_onsp = copy.deepcopy(model)
    onsp = OrthogonalNullSpaceProjector(max_rank=16, ridge=1e-4, strength=1.0, sketch_dim_threshold=64)
    onsp.fit_from_episodes(model_onsp, [ep_anchor], cons_plain._collate, torch.device("cpu"))

    def _eval_greedy_pass_rate(m: AdharaNeuralBrain) -> float:
        m.eval()
        hits = 0
        with torch.no_grad():
            for t in tasks:
                p_t = torch.tensor([t.prompt_ids], dtype=torch.long)
                out = m.forward_with_continuous_thought(p_t, n_thought_steps=2, latent_steps=3)
                pred_tok = int(out["logits"][0, -1, :].argmax().item())
                if pred_tok == int(t.meta["expected_tok"]):
                    hits += 1
        return hits / float(len(tasks))

    with torch.no_grad():
        anchor_logits_before_plain = model(anchor_seq, use_live_memory=False, isolate_documents=False)["logits"].clone()
        anchor_logits_before_onsp = model_onsp(anchor_seq, use_live_memory=False, isolate_documents=False)["logits"].clone()

    pass_before_plain = _eval_greedy_pass_rate(model)
    pass_before_onsp = _eval_greedy_pass_rate(model_onsp)

    # Four prompts and binary rewards make small groups prone to noisy late
    # updates. Keep the two arms identical except for the projector, with
    # more rollouts and smaller steps for the same greedy and drift checks.
    trainer_plain = DreamingGRPOTrainer(
        model,
        lr=1e-3,
        group_size=16,
        grpo_epochs=2,
        n_thought_steps=2,
        latent_steps=3,
        max_new_tokens=1,
        temperature=1.1,
        top_k=4,
        kl_beta=0.04,
        entropy_coef=0.005,
        value_loss_weight=0.4,
    )
    trainer_onsp = DreamingGRPOTrainer(
        model_onsp,
        lr=1e-3,
        group_size=16,
        grpo_epochs=2,
        n_thought_steps=2,
        latent_steps=3,
        max_new_tokens=1,
        temperature=1.1,
        top_k=4,
        kl_beta=0.04,
        entropy_coef=0.005,
        value_loss_weight=0.4,
        onsp=onsp,
    )

    thought_before = model_onsp.thought_proj.fc2.weight.detach().clone()
    last_rep_plain = {}
    last_rep_onsp = {}
    for step_i in range(40):
        last_rep_plain = trainer_plain.dreaming_step(tasks, seed=100 + step_i)
        last_rep_onsp = trainer_onsp.dreaming_step(tasks, seed=100 + step_i)

    pass_after_plain = _eval_greedy_pass_rate(model)
    pass_after_onsp = _eval_greedy_pass_rate(model_onsp)

    with torch.no_grad():
        anchor_drift_plain = float(
            (model(anchor_seq, use_live_memory=False, isolate_documents=False)["logits"] - anchor_logits_before_plain)
            .abs()
            .mean()
            .item()
        )
        anchor_drift_onsp = float(
            (model_onsp(anchor_seq, use_live_memory=False, isolate_documents=False)["logits"] - anchor_logits_before_onsp)
            .abs()
            .mean()
            .item()
        )
        thought_delta = float((model_onsp.thought_proj.fc2.weight.detach() - thought_before).abs().max().item())

    print(
        f"\n[Dreaming GRPO Self-Play] "
        f"Plain pass: {pass_before_plain*100:.1f}% -> {pass_after_plain*100:.1f}% (anchor_drift={anchor_drift_plain:.4f}) | "
        f"ONSP pass: {pass_before_onsp*100:.1f}% -> {pass_after_onsp*100:.1f}% (anchor_drift={anchor_drift_onsp:.4f}) | "
        f"thought_proj_delta={thought_delta:.5f} | last_onsp={last_rep_onsp}"
    )

    assert pass_after_plain >= 0.75, f"expected plain GRPO self-play >=75%, got {pass_after_plain}"
    assert pass_after_onsp >= 0.75, f"expected ONSP GRPO self-play >=75%, got {pass_after_onsp}"
    assert thought_delta > 0.0, "expected RLVR gradients to flow back through continuous latent thought steps!"
    assert anchor_drift_onsp < anchor_drift_plain, (
        f"expected Sketch-ONSP to reduce anchor drift during RLVR: onsp={anchor_drift_onsp:.4f} vs plain={anchor_drift_plain:.4f}"
    )
    assert last_rep_plain["updated"] or last_rep_onsp["updated"]
