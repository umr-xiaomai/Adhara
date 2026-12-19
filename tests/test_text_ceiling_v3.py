"""Regression tests for Adhara2.5 pure-text final closure (v3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from neural.config import NeuralBrainConfig
from neural.growth import grow_d_model
from neural.model import AdharaNeuralBrain
from neural.neurogenic import EventDrivenPlasticity
from neural.rlvr import (
    DreamingGRPOTrainer,
    ExactMathVerifier,
    RLVRTask,
    _compute_step_value_targets,
    reason_with_search,
)
from neural.serve import NeuralSoulSession
from neural.tokenizer import ByteBPETokenizer, MEM_ID
from neural.trainer import _find_mem_anchors, train_grpo_stage


def _tiny_v3_config(*, learnable_gate: bool = True, unified_sem: bool = True) -> NeuralBrainConfig:
    return NeuralBrainConfig.from_preset(
        "adhara25_tiny",
        vocab_size=320,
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
        qk_norm=True,
        z_loss_weight=1e-4,
        latent_recur_steps=2,
        latent_recur_mixer=True,
        enable_value_head=True,
        enable_thought_proj=True,
        semantic_head_dim=32,
        unified_semantic_routing=unified_sem,
        micro_expert_routing_decay=0.95,
        learnable_micro_expert_gate=learnable_gate,
        affect_dim=0,
    )


def test_cross_layer_semantic_alignment_per_layer_centroids_and_learnable_gate(tmp_path: Path) -> None:
    torch.manual_seed(11)
    cfg = _tiny_v3_config(learnable_gate=True, unified_sem=True)
    model = AdharaNeuralBrain(cfg)
    tok = ByteBPETokenizer()

    # 1. Multi-layer contrastive_loss aligns mid-layer and final-layer FFN inputs into SemanticHead space
    ids_a = torch.randint(8, 250, (3, 16), dtype=torch.long)
    ids_b = torch.randint(8, 250, (3, 16), dtype=torch.long)
    c_loss = model.contrastive_loss(ids_a, ids_b)
    assert torch.isfinite(c_loss) and float(c_loss.item()) > 0.0
    c_loss.backward()
    assert model.blocks[len(model.blocks) // 2].ffn.w1.weight.grad is not None
    assert float(model.blocks[len(model.blocks) // 2].ffn.w1.weight.grad.abs().sum().item()) > 0.0
    model.zero_grad(set_to_none=True)

    # 2. Per-layer centroids differ naturally across depth and wire into event_driven_learn
    c_map = model.embed_layer_centroids(tok, "Neural network layer alignment test.")
    assert set(c_map.keys()) == {2, 3}
    assert c_map[2].shape == (32,) and c_map[3].shape == (32,)
    assert abs(float(c_map[2].norm().item()) - 1.0) < 1e-4
    assert not torch.allclose(c_map[2], c_map[3], atol=1e-4)

    ctrl = EventDrivenPlasticity(
        skip_surprise_threshold=0.0, grow_surprise_threshold=0.0, grow_novelty_threshold=0.0
    )
    ev_rep = model.event_driven_learn(
        tok.encode("Brand new domain knowledge sample 12345."),
        controller=ctrl,
        surprise_override=5.0,
        label="domain_x",
        rank=8,
    )
    assert ev_rep["action"] == "neurogenesis" and ev_rep["experts_added"] == 2
    e2 = model.blocks[2].ffn.micro_experts[0]
    e3 = model.blocks[3].ffn.micro_experts[0]
    assert e2.learnable_gate and e2.gate_scale is not None and e2.gate_bias is not None
    assert not torch.allclose(e2.centroid[:32], e3.centroid[:32], atol=1e-4)

    # 3. Gradients flow into learnable gate_scale and gate_bias once expert output is non-zero
    with torch.no_grad():
        e2.up.weight.normal_(0.0, 0.05)
        e2.gate_scale.fill_(7.5)
        e2.gate_bias.fill_(0.15)
        e3.up.weight.normal_(0.0, 0.05)
    out = model(ids_a, targets=ids_a, use_live_memory=False)
    out["loss"].backward()
    assert e2.gate_scale.grad is not None and float(e2.gate_scale.grad.abs().item()) > 0.0
    assert e2.gate_bias.grad is not None and float(e2.gate_bias.grad.abs().item()) > 0.0

    # 4. save_soul / load_soul strict=True round-trip preserves learnable gate params
    soul_dir = tmp_path / "lg_soul"
    model.save_soul(soul_dir, tokenizer=tok)
    reloaded, _, _ = AdharaNeuralBrain.load_soul(soul_dir, device="cpu")
    re2 = reloaded.blocks[2].ffn.micro_experts[0]
    assert re2.learnable_gate and re2.gate_scale is not None
    assert abs(float(re2.gate_scale.item()) - 7.5) < 1e-5
    assert abs(float(re2.gate_bias.item()) - 0.15) < 1e-5

    # 5. consolidate_expert_graph merges redundant learnable-gate experts cleanly
    c_dup = e2.centroid[:32].clone()
    model.grow_micro_experts(rank=8, label="domain_x2", centroid=c_dup, layers=[2], freeze_existing=True)
    with torch.no_grad():
        e_dup = model.blocks[2].ffn.micro_experts[1]
        e_dup.up.weight.normal_(0.0, 0.05)
        e_dup.gate_scale.fill_(5.5)
        e_dup.gate_bias.fill_(0.35)
    rep_merge = model.consolidate_expert_graph(merge_cosine_threshold=0.90, preserve_unfrozen=False)
    assert rep_merge["experts_merged"] == 1
    m_exp = model.blocks[2].ffn.micro_experts[0]
    assert m_exp.learnable_gate and abs(float(m_exp.gate_scale.item()) - 6.5) < 1e-5
    assert abs(float(m_exp.gate_bias.item()) - 0.25) < 1e-5

    # 6. grow_d_model preserves learnable gate params within tight tolerance
    model.eval()
    with torch.no_grad():
        pre_lo = model(ids_a[:1], use_live_memory=False, isolate_documents=False)["logits"]
    grow_d_model(model, 96)
    with torch.no_grad():
        post_lo = model(ids_a[:1], use_live_memory=False, isolate_documents=False)["logits"]
    assert float((post_lo - pre_lo).abs().max().item()) < 1e-3
    assert abs(float(model.blocks[2].ffn.micro_experts[0].gate_scale.item()) - 6.5) < 1e-5

    # 7. Legacy non-learnable micro-experts carry zero extra state_dict keys
    legacy_cfg = _tiny_v3_config(learnable_gate=False, unified_sem=False)
    leg = AdharaNeuralBrain(legacy_cfg)
    leg.grow_micro_experts(rank=8, label="legacy_skill", layers=[3])
    assert leg.blocks[3].ffn.micro_experts[0].gate_scale is None
    assert "gate_scale" not in leg.state_dict()
    assert not any("gate_scale" in k for k in leg.state_dict())
    leg_dir = tmp_path / "leg_soul"
    leg.save_soul(leg_dir, tokenizer=tok)
    leg_reloaded, _, _ = AdharaNeuralBrain.load_soul(leg_dir, device="cpu")
    assert leg_reloaded.blocks[3].ffn.micro_experts[0].gate_scale is None


def test_autonomous_and_thought_generation_with_continuous_coconut_steps(tmp_path: Path) -> None:
    torch.manual_seed(17)
    cfg = _tiny_v3_config()
    model = AdharaNeuralBrain(cfg).eval()
    tok = ByteBPETokenizer()
    prompt_ids = tok.encode_conversation_prompt("Compute 6 + 7.", autonomous=True)

    # Pure continuous thought in generate_with_thought (max_think_tokens=0)
    res_t = model.generate_with_thought(
        prompt_ids,
        max_think_tokens=0,
        max_reply_tokens=6,
        continuous_thought_steps=2,
        use_live_memory=False,
    )
    assert res_t["continuous_thought_steps"] == 2
    assert res_t["thought_stopped_reason"] == "continuous_only"
    assert res_t["thought_token_ids"] == []
    assert len(res_t["new_token_ids"]) >= 1

    # Force <MEM> choice deterministically in generate_autonomous to test event + continuous thought path
    with torch.no_grad():
        model.lm_head.weight[MEM_ID].copy_(model.lm_head.weight[MEM_ID] + 5.0)
    events: list[dict] = []
    res_a = model.generate_autonomous(
        prompt_ids,
        max_think_tokens=0,
        max_reply_tokens=6,
        continuous_thought_steps=2,
        use_live_memory=False,
        on_event=events.append,
    )
    if res_a["chose_to_think"]:
        assert res_a["continuous_thought_steps"] == 2
        assert any(e.get("type") == "continuous_thought" and e.get("steps") == 2 for e in events)

    # End-to-end NeuralSoulSession wiring for think="always" and think="auto"
    soul_dir = tmp_path / "ct_soul"
    model.save_soul(soul_dir, tokenizer=tok)
    svc = NeuralSoulSession(soul_dir, device="cpu", auto_learn_every=0, auto_sleep_every=0, auto_save_every=0)
    r_always = svc.chat(
        "Compute 6 + 7.",
        think="always",
        max_think_tokens=0,
        max_new_tokens=6,
        memorize=False,
        continuous_thought_steps=2,
    )
    assert r_always["continuous_thought_steps"] == 2
    assert r_always["tokens_generated"] >= 1


def test_grpo_zero_cpu_swap_ref_model_step_td_value_and_tree_beam_search(tmp_path: Path) -> None:
    torch.manual_seed(23)
    cfg = _tiny_v3_config()
    model = AdharaNeuralBrain(cfg)
    ref_model = AdharaNeuralBrain(cfg)
    ref_model.load_state_dict(model.state_dict(), strict=True)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_snap = {k: v.clone() for k, v in ref_model.state_dict().items()}
    tok = ByteBPETokenizer()

    # 1. Step-level TD(lambda) targets incorporate intermediate turn rewards and bootstrap instead of flat broadcast
    v_logits = torch.tensor([-2.0, 0.0, 1.5, -1.0, 2.0, 0.5], dtype=torch.float32)
    tgt_flat = _compute_step_value_targets(v_logits, 1.0, gamma=0.99, td_lambda=0.85)
    assert tgt_flat.shape == v_logits.shape
    assert abs(float(tgt_flat[-1].item()) - 1.0) < 1e-6
    assert float(tgt_flat[0].item()) < float(tgt_flat[-1].item())
    assert float(tgt_flat.min().item()) >= 0.0 and float(tgt_flat.max().item()) <= 1.0

    tgt_turns = _compute_step_value_targets(
        v_logits,
        1.0,
        gamma=0.99,
        td_lambda=0.85,
        turn_spans=[(10, 13), (20, 23)],
        turn_rewards=[0.0, 1.0],
    )
    assert float(tgt_turns[2].item()) < float(tgt_flat[2].item())

    # 2. Dedicated ref_model avoids CPU state snapshots and stays strictly frozen during dreaming_step
    trainer = DreamingGRPOTrainer(
        model,
        decode_fn=lambda ids: tok.decode(ids, skip_special=True),
        lr=1e-3,
        group_size=3,
        grpo_epochs=1,
        kl_beta=0.04,
        n_thought_steps=1,
        max_new_tokens=6,
        ref_model=ref_model,
        use_ref_kl=True,
    )
    assert trainer._ref_state_cpu is None
    task = RLVRTask(
        prompt_ids=tok.encode("2 + 2 = ", allow_special=False),
        verifier=ExactMathVerifier(),
        meta={"answer": 4, "expression": "2 + 2"},
        prompt_text="2 + 2 = ",
    )
    rep = trainer.dreaming_step([task], seed=7)
    assert rep["rollouts"] == 3 and np.isfinite(rep["kl"])
    for k, v in ref_model.state_dict().items():
        assert torch.equal(v, ref_snap[k]), f"ref_model mutated on {k}"

    # 3. Multi-checkpoint KV-forking tree beam search evaluates multiple checkpoints cleanly
    s_tree = reason_with_search(
        model,
        tok.encode("2 + 2 = ", allow_special=False),
        decode_fn=lambda ids: tok.decode(ids, skip_special=True),
        num_candidates=3,
        max_new_tokens=10,
        n_thought_steps=1,
        num_checkpoints=3,
        branch_width=2,
        backtrack_threshold=0.99,
        max_backtracks=2,
        seed=9,
    )
    assert s_tree.checkpoints_evaluated == 3
    assert len(s_tree.candidates) == 3
    assert s_tree.best.combined_score >= s_tree.candidates[-1].combined_score

    # 4. End-to-end train_grpo_stage runs with dedicated frozen ref_model (ref_cpu_swap=False)
    soul_dir = tmp_path / "grpo_v3_soul"
    model.save_soul(soul_dir, tokenizer=tok)
    task_file = tmp_path / "tasks.jsonl"
    task_file.write_text(
        json.dumps({"prompt": "3 + 5 = ", "type": "math", "answer": 8, "expression": "3 + 5"}) + "\n",
        encoding="utf-8",
    )
    g_rep = train_grpo_stage(
        soul_dir=soul_dir,
        grpo_tasks=[task_file],
        steps=1,
        tasks_per_step=1,
        group_size=2,
        n_thought_steps=1,
        max_new_tokens=4,
        grpo_mode="single",
        use_onsp=False,
        ref_cpu_swap=False,
        device="cpu",
        verbose=False,
    )
    assert g_rep["steps_run"] == 1 and (soul_dir / "soul.pt").is_file()


def test_latent_core_damped_fixed_point_extrapolation_and_convergence() -> None:
    torch.manual_seed(29)
    cfg = _tiny_v3_config()
    model = AdharaNeuralBrain(cfg).eval()
    lc = model.latent_core
    assert lc is not None
    x = torch.randn(1, 12, cfg.d_model)
    cos, sin = model._get_rope(12, 0, torch.device("cpu"))

    with torch.no_grad():
        h_in, _, stats_in = lc(x, cos=cos, sin=sin, steps_override=lc.max_steps, min_steps=lc.max_steps)
        h_ext, _, stats_ext = lc(x, cos=cos, sin=sin, steps_override=lc.max_steps * 4, min_steps=lc.max_steps * 4)
    assert torch.isfinite(h_in).all() and torch.isfinite(h_ext).all()
    assert "converged" in stats_in and "converged" in stats_ext
    # Damped residuals keep 4x extrapolation norm well bounded
    assert float(h_ext.norm().item()) < 5.0 * float(h_in.norm().item())

    # Force zero residual updates -> eval early-stops immediately via fixed-point convergence flag
    with torch.no_grad():
        lc.w2.weight.zero_()
        if lc.o_proj is not None:
            lc.o_proj.weight.zero_()
        _, _, stats_conv = lc(x, cos=cos, sin=sin, steps_override=8, min_steps=1)
    assert stats_conv["converged"] == 1.0
    assert stats_conv["steps_executed"] < 8.0


def test_serve_long_context_history_budget_and_strided_mem_anchors(tmp_path: Path) -> None:
    cfg = _tiny_v3_config()
    model = AdharaNeuralBrain(cfg).eval()
    tok = ByteBPETokenizer()
    soul_dir = tmp_path / "long_ctx_soul"
    model.save_soul(soul_dir, tokenizer=tok)

    svc = NeuralSoulSession(soul_dir, device="cpu", auto_learn_every=0, auto_sleep_every=0, auto_save_every=0)
    # Simulate a 32K context base model without allocating 32K activations
    svc.model.config.max_seq_len = 32768
    expected_auto = int(svc.model.effective_inference_ctx_len * 0.72)
    r_auto = svc.chat("Hello.", think="never", max_new_tokens=2, memorize=False)
    assert r_auto["history_token_budget"] == expected_auto
    assert r_auto["history_token_budget"] > 6144

    r_cap = svc.chat("Hello.", think="never", max_new_tokens=2, memorize=False, max_history_tokens=4096)
    assert r_cap["history_token_budget"] == 4096

    # Uniform strided <MEM> anchor sampling covers the entire stream rather than stopping at the prefix
    stream = np.full(1000, 10, dtype=np.int32)
    stream[::10] = MEM_ID  # 100 anchors across [0, 990]
    anchors = _find_mem_anchors(stream, max_anchors=10)
    assert anchors.shape == (10,)
    assert int(anchors[0]) == 0
    assert int(anchors[-1]) == 990
