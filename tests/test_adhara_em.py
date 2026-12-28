"""CPU unit tests for Adhara-EM using a synthetic tiny MoE backbone (zero external LLM deps)."""

from __future__ import annotations

import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from adhara_em import (
    AdharaEMGraft,
    EMConfig,
    calibrate_joint_threshold,
    compute_conflict_score,
)
from scripts import gen_em_data


class _TinyExpert(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden, inter, bias=False)
        self.up = nn.Linear(hidden, inter, bias=False)
        self.down = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _TinyMoELayer(nn.Module):
    def __init__(self, hidden: int, inter: int, n_experts: int = 4) -> None:
        super().__init__()
        self.router = nn.Linear(hidden, n_experts, bias=False)
        self.experts = nn.ModuleList([_TinyExpert(hidden, inter) for _ in range(n_experts)])

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, None]:
        scores = F.softmax(self.router(h), dim=-1)
        out = torch.zeros_like(h)
        for i, exp in enumerate(self.experts):
            out = out + scores[..., i : i + 1] * exp(h)
        return h + out, None


class _TinyFusedMLP(nn.Module):
    """Tuple-returning fused MoE MLP block matching modern HF SparseMoeBlock outputs."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.proj(x), x.mean(dim=-1)


class _TinyMoEInner(nn.Module):
    def __init__(self, vocab: int, hidden: int, layers: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_TinyMoELayer(hidden, hidden) for _ in range(layers)])

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids)
        for layer in self.layers:
            h, _ = layer(h)
        return h


class _TinyMoELM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32, layers: int = 4) -> None:
        super().__init__()
        self.model = _TinyMoEInner(vocab, hidden, layers)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.model(input_ids))


def test_em_zero_step_identity_and_brain_pack_roundtrip(tmp_path):
    torch.manual_seed(11)
    base = _TinyMoELM()
    cfg = EMConfig.from_preset("tiny_test", memory_read_mode="latent")
    graft = AdharaEMGraft(base, cfg)
    ids = torch.randint(0, 64, (2, 10))

    assert graft.verify_zero_step_identity(ids) == 0.0
    graft.attach_bifurcation("model.layers.2.experts.0", torch.randn(32), threshold=-1.0)
    assert graft.verify_zero_step_identity(ids) == 0.0

    with torch.no_grad():
        graft.memory.layer_scales.fill_(0.25)
        graft.memory.values_down[:2].normal_(std=0.2)
        graft.memory.slot_occupied[:2] = True
        graft.bifurcations["model.layers.2.experts.0"].branches[0].down_proj.weight.normal_(std=0.1)
    expected = graft(ids)
    pack_dir = graft.save_brain_pack(tmp_path / "brain_pack")
    assert (pack_dir / "config.json").is_file() and (pack_dir / "brain.pt").is_file()

    torch.manual_seed(11)
    fresh_base = _TinyMoELM()
    fresh_graft = AdharaEMGraft(fresh_base, EMConfig.load(pack_dir / "config.json"))
    fresh_graft.load_brain_pack(pack_dir)
    assert torch.equal(expected, fresh_graft(ids))
    assert fresh_graft.brain_param_count() == graft.brain_param_count()
    graft.remove_hooks()
    fresh_graft.remove_hooks()


def test_em_cross_layer_multihop_and_user_only_write():
    torch.manual_seed(22)
    base = _TinyMoELM()
    cfg = EMConfig.from_preset("tiny_test", write_gate_threshold=0.0, memory_read_mode="latent")
    graft = AdharaEMGraft(base, cfg)
    ids = torch.randint(0, 64, (1, 8))

    obs = graft.observe_user_turn(ids, allow_write=True, commit=True)
    assert obs["wrote"] and obs["committed"] > 0
    assert bool(graft.memory.slot_occupied[: cfg.writable_slots].any())
    moved = graft.memory.consolidate_to_locked()
    assert moved == obs["committed"]
    assert not bool(graft.memory.slot_occupied[: cfg.writable_slots].any())
    assert int(graft.memory.slot_occupied[cfg.writable_slots :].sum().item()) == moved

    with torch.no_grad():
        graft.memory.values_down.normal_(std=0.3)
        graft.memory.slot_occupied[cfg.writable_slots] = True
        graft.memory.layer_scales.copy_(torch.tensor([0.0, 0.5]))
    out_tap1_only = graft(ids)
    with torch.no_grad():
        graft.memory.layer_scales.copy_(torch.tensor([0.5, 0.5]))
    out_both_taps = graft(ids)
    assert not torch.equal(out_tap1_only, out_both_taps)
    graft.remove_hooks()


def test_em_differentiable_write_head_receives_grads_and_learns():
    torch.manual_seed(27)
    base = _TinyMoELM()
    cfg = EMConfig.from_preset("tiny_test")
    graft = AdharaEMGraft(base, cfg)
    graft.memory.train()
    graft.write_head.train()

    pos_teach = torch.tensor([[5, 6, 7, 8, 9]], dtype=torch.long)
    neg_teach = torch.tensor([[40, 41, 42, 43, 44]], dtype=torch.long)
    query_ids = torch.tensor([[10, 11, 12]], dtype=torch.long)
    target_tok = torch.tensor([15], dtype=torch.long)

    params = list(graft.memory.parameters()) + list(graft.write_head.parameters())
    opt = torch.optim.AdamW(params, lr=2e-2)
    pos_losses: list[float] = []
    neg_betas: list[float] = []

    for step in range(18):
        opt.zero_grad(set_to_none=True)
        obs_pos = graft.observe_user_turn(pos_teach, allow_write=True, differentiable=True)
        logits = graft(query_ids, slot_overrides=obs_pos["overrides"])
        qa_loss = F.cross_entropy(logits[:, -1, :].float(), target_tok)
        pos_gate = F.binary_cross_entropy(obs_pos["slot_betas"].amax(dim=-1).clamp(1e-6, 1.0 - 1e-6), torch.ones(1))

        obs_neg = graft.observe_user_turn(neg_teach, allow_write=True, differentiable=True)
        neg_peak = obs_neg["slot_betas"].amax(dim=-1).clamp(1e-6, 1.0 - 1e-6)
        neg_gate = F.binary_cross_entropy(neg_peak, torch.zeros(1)) + obs_neg["slot_betas"].pow(2).mean()

        loss = qa_loss + pos_gate + neg_gate
        loss.backward()
        if step == 0:
            # Verify no 0*0 saddle point: step-1 grads reach write_head and memory immediately.
            assert graft.write_head.val_proj.weight.grad is not None and bool(graft.write_head.val_proj.weight.grad.count_nonzero())
            assert graft.write_head.key_proj.weight.grad is not None and bool(graft.write_head.key_proj.weight.grad.count_nonzero())
            assert graft.write_head.beta_proj.weight.grad is not None and bool(graft.write_head.beta_proj.weight.grad.count_nonzero())
            assert graft.memory.q_proj.weight.grad is not None and bool(graft.memory.q_proj.weight.grad.count_nonzero())
            assert graft.memory.layer_scales.grad is not None and bool(graft.memory.layer_scales.grad.count_nonzero())
        opt.step()
        pos_losses.append(float(qa_loss.detach().item()))
        neg_betas.append(float(neg_peak.detach().item()))

    assert pos_losses[-1] < pos_losses[0]
    assert neg_betas[-1] < neg_betas[0]
    # Static background storage slots must never receive grads when training via slot_overrides.
    assert graft.memory.values_down.grad is None
    assert graft.memory.keys.grad is None
    assert graft.memory.null_logit.grad is not None
    assert graft.write_head.val_skip.weight.grad is not None
    graft.remove_hooks()


def test_em_strict_occupied_mask_train_eval_parity_and_qwen4_hooks():
    torch.manual_seed(41)
    base = _TinyMoELM()
    cfg = EMConfig.from_preset("tiny_test")
    graft = AdharaEMGraft(base, cfg)
    graft.memory.eval()
    graft.write_head.eval()

    # Poison all unoccupied slots with huge garbage; reading with only slot 0 occupied must ignore slots 1..15.
    with torch.no_grad():
        graft.memory.keys[1:].normal_(std=1.0)
        graft.memory.values_down[1:].fill_(99.0)
        graft.memory.slot_occupied[:] = False
        k0 = F.normalize(torch.randn(1, 1, cfg.memory_key_dim), dim=-1)
        v0 = torch.randn(1, 1, cfg.memory_value_rank) * 0.5
        h = torch.randn(1, 5, cfg.hidden_size)
        # Verify exact mathematical parity across non-unit beta values (0.5, 0.75, 1.0).
        for beta_val in (0.5, 0.75, 1.0):
            b0 = torch.full((1, 1), beta_val)
            graft.memory.commit_candidate({0: (k0[0, 0], v0[0, 0] * beta_val, beta_val)})
            out_eval = graft.memory.read(h, 0)
            out_train = graft.memory.read(h, 0, slot_overrides=(k0, v0, b0))
            assert torch.allclose(out_eval, out_train, atol=1e-6)

    # Zeroing unoccupied garbage produces exact bit-identical eval output (zero unoccupied leakage).
    with torch.no_grad():
        graft.memory.values_down[1:].zero_()
    out_clean = graft.memory.read(h, 0)
    assert torch.equal(out_eval, out_clean)

    # Null sink suppresses orthogonal unrelated queries even when only 1 slot is occupied.
    with torch.no_grad():
        graft.memory.null_logit.fill_(4.0)
        k_unit = torch.zeros(1, 1, cfg.memory_key_dim)
        k_unit[0, 0, 0] = 1.0
        graft.memory.commit_candidate({0: (k_unit[0, 0], torch.ones(cfg.memory_value_rank))})
        q_orth = torch.zeros(1, 1, cfg.hidden_size)
        graft.memory.q_proj.weight.zero_()
        graft.memory.q_proj.weight[1, 0] = 1.0
        q_orth[0, 0, 0] = 1.0
        out_orth = graft.memory.read(q_orth, 0)
        graft.memory.q_proj.weight.zero_()
        graft.memory.q_proj.weight[0, 0] = 1.0
        out_match = graft.memory.read(q_orth, 0)
    assert float(out_orth.abs().max().item()) < 0.1 * float(out_match.abs().max().item())
    graft.remove_hooks()

    # Synthetic Qwen4 4-stream (4*hidden output, hidden .mlp input/output) + lm_head capture + bifurcation hook preservation
    class _Qwen4Layer(nn.Module):
        def __init__(self, hidden: int) -> None:
            super().__init__()
            self.pre = nn.Linear(hidden * 4, hidden, bias=False)
            self.mlp = _TinyFusedMLP(hidden)
            self.post = nn.Linear(hidden, hidden * 4, bias=False)

        def forward(self, x4: torch.Tensor) -> torch.Tensor:
            h_in = self.pre(x4)
            mlp_out, _ = self.mlp(h_in)
            return x4 + self.post(mlp_out)

    class _Qwen4Inner(nn.Module):
        def __init__(self, vocab: int, hidden: int) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden * 4)
            self.layers = nn.ModuleList([_Qwen4Layer(hidden) for _ in range(4)])
            self.collapse = nn.Linear(hidden * 4, hidden, bias=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            x4 = self.emb(ids)
            for layer in self.layers:
                x4 = layer(x4)
            return self.collapse(x4)

    class _Qwen4Config:
        model_type = "qwen4_moe"

    class _Qwen4LM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _Qwen4Config()
            self.model = _Qwen4Inner(64, 32)
            self.lm_head = nn.Linear(32, 64, bias=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.model(ids))

    q4 = _Qwen4LM()
    q4_graft = AdharaEMGraft(q4, EMConfig.from_preset("tiny_test", write_gate_threshold=0.0))
    ids = torch.randint(0, 64, (1, 6))
    assert q4_graft.verify_zero_step_identity(ids) == 0.0
    obs = q4_graft.observe_user_turn(ids, allow_write=True, commit=True)
    assert obs["committed"] > 0
    q4_graft.attach_bifurcation("model.layers.3.mlp", torch.randn(32), threshold=0.0)
    assert q4_graft(ids).shape == (1, 6, 64)
    q4_graft.remove_hooks()


def test_em_v3_pure_base_observe_and_paged_span_recall_and_v2_compat(tmp_path):
    torch.manual_seed(55)
    base = _TinyMoELM()
    cfg = EMConfig.from_preset(
        "tiny_test",
        memory_read_mode="span",
        write_gate_threshold=0.0,
        span_retrieve_min_weight=0.1,
        span_retrieve_min_cosine=-1.0,
    )
    graft = AdharaEMGraft(base, cfg)
    graft.memory.eval()
    graft.write_head.eval()

    teach_ids = torch.tensor([[7, 8, 9, 10]], dtype=torch.long)
    query_ids = torch.tensor([[11, 12, 13]], dtype=torch.long)

    # 1. Pure-base isolation: neither skill bifurcations nor committed memory can perturb observe_user_turn().
    obs_clean = graft.observe_user_turn(query_ids, allow_write=True, commit=False)
    base_betas = obs_clean["slot_betas"].clone()

    adapter = graft.attach_bifurcation("model.layers.2.experts.0", torch.randn(32), threshold=-2.0)
    with torch.no_grad():
        adapter.branches[0].down_proj.weight.normal_(std=5.0)
        graft.memory.values_down[:2].normal_(std=5.0)
        graft.memory.slot_occupied[:2] = True
    obs_after_skill_and_mem = graft.observe_user_turn(query_ids, allow_write=True, commit=False)
    assert torch.equal(base_betas, obs_after_skill_and_mem["slot_betas"])

    # 2. Paged verbatim span commit, atomic overwrite, neural retrieval, and brain pack roundtrip.
    graft.memory.clear_writable_slots()
    obs_teach = graft.observe_user_turn(teach_ids, allow_write=True, commit=True)
    assert obs_teach["committed"] > 0
    committed_slots = sorted(graft.memory.slot_spans.keys())
    assert committed_slots and graft.memory.slot_spans[committed_slots[0]] == [7, 8, 9, 10]

    # Point query projection directly onto the committed key so retrieval deterministically recalls it.
    sid0 = committed_slots[0]
    with torch.no_grad():
        graft.memory.null_logit.fill_(-4.0)
        graft.memory.keys[sid0].copy_(F.normalize(torch.ones(cfg.memory_key_dim), dim=-1))
        graft.memory.q_proj.weight.fill_(0.25)

    aug_ids, recalled = graft.build_memory_augmented_ids(query_ids, sep_ids=[63])
    assert recalled and recalled[0]["slot_id"] == sid0
    assert recalled[0]["token_ids"] == [7, 8, 9, 10]
    assert aug_ids[0].tolist()[:5] == [7, 8, 9, 10, 63]
    assert aug_ids[0].tolist()[-3:] == [11, 12, 13]

    # Overwrite the same slot cleanly replaces its verbatim span.
    graft.memory.commit_candidate({sid0: (graft.memory.keys[sid0].clone(), torch.zeros(cfg.memory_value_rank), 0.99)}, span_token_ids=[21, 22, 23])
    recalled_after = graft.retrieve_memory_spans(query_ids)
    assert recalled_after and recalled_after[0]["token_ids"] == [21, 22, 23]

    # Consolidate promotes span to locked slots and preserves verbatim recall.
    moved = graft.memory.consolidate_to_locked()
    assert moved >= 1
    assert all(sid >= cfg.writable_slots for sid in graft.memory.slot_spans)
    recalled_locked = graft.retrieve_memory_spans(query_ids)
    assert any(item["token_ids"] == [21, 22, 23] for item in recalled_locked)

    # Save & load preserves slot_spans, and V2 checkpoint (without slot_betas/slot_spans) loads cleanly.
    pack_dir = graft.save_brain_pack(tmp_path / "v3_pack")
    payload = torch.load(pack_dir / "brain.pt", map_location="cpu", weights_only=True)
    assert payload["slot_spans"]

    torch.manual_seed(55)
    fresh_v3 = AdharaEMGraft(_TinyMoELM(), EMConfig.load(pack_dir / "config.json"))
    fresh_v3.load_brain_pack(pack_dir)
    assert fresh_v3.memory.slot_spans == graft.memory.slot_spans

    # Strip V3/V3.4-only keys to simulate a V2 brain.pt checkpoint and verify seamless backward-compatible loading.
    v2_payload = dict(payload)
    v2_payload["memory"] = {
        k: v for k, v in payload["memory"].items() if k not in ("slot_betas", "query_attn.weight", "query_attn.bias")
    }
    v2_payload["write_head"] = {
        k: v for k, v in payload["write_head"].items() if k not in ("update_proj.weight", "update_proj.bias")
    }
    v2_payload.pop("slot_spans", None)
    v2_dir = tmp_path / "v2_compat_pack"
    v2_dir.mkdir()
    EMConfig.load(pack_dir / "config.json").save(v2_dir / "config.json")
    torch.save(v2_payload, v2_dir / "brain.pt")
    torch.manual_seed(55)
    compat_graft = AdharaEMGraft(_TinyMoELM(), EMConfig.load(v2_dir / "config.json"))
    compat_graft.load_brain_pack(v2_dir)
    assert compat_graft.memory.slot_spans == {}
    assert torch.allclose(compat_graft.memory.slot_betas, torch.ones_like(compat_graft.memory.slot_betas))
    assert float(compat_graft.write_head.update_proj.bias.item()) == 4.0

    graft.remove_hooks()
    fresh_v3.remove_hooks()
    compat_graft.remove_hooks()


def test_em_v31_span_router_contrastive_multifact_and_null_rejection(tmp_path):
    from scripts.train_adhara_em import _train_span_router

    class _CharTok:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            ids = [1 + (ord(ch) % 60) for ch in text[:16]]
            return ([62] + ids) if add_special_tokens else ids

    torch.manual_seed(77)
    base = _TinyMoELM()
    cfg = EMConfig.from_preset(
        "tiny_test",
        memory_read_mode="span",
        span_query_source="final",
        span_retrieve_min_weight=0.25,
        span_retrieve_min_cosine=0.20,
    )
    graft = AdharaEMGraft(base, cfg)
    tok = _CharTok()

    # Two distinct fact pairs (with overwrite phrasing sharing the same query) + negatives + unrelated anchors.
    episodes = [
        {"teach": "cat_name_alpha_1", "query": "ask_cat_q1", "answer": "alpha", "should_write": True, "topic": "people"},
        {"teach": "cat_rename_beta_2", "query": "ask_cat_q1", "answer": "beta", "should_write": True, "topic": "correction"},
        {"teach": "proj_code_star_3", "query": "ask_proj_q2", "answer": "star", "should_write": True, "topic": "project"},
        {"teach": "city_home_oslo_4", "query": "ask_city_q3", "answer": "oslo", "should_write": True, "topic": "schedule"},
        {"teach": "food_like_pear_5", "query": "ask_food_q4", "answer": "pear", "should_write": True, "topic": "preference"},
        {"teach": "neg_chitchat_h6", "query": "", "answer": "", "should_write": False, "topic": "neg_chitchat"},
        {"teach": "neg_question_w7", "query": "", "answer": "", "should_write": False, "topic": "neg_followup"},
        {"teach": "neg_hypo_maybe8", "query": "", "answer": "", "should_write": False, "topic": "neg_hypothetical"},
        {"teach": "neg_world_pari9", "query": "", "answer": "", "should_write": False, "topic": "neg_world_fact"},
    ]
    anchors = [
        {"prompt": "anchor_capital_u", "answer": "paris"},
        {"prompt": "anchor_python_v", "answer": "length"},
    ]

    cache_file = tmp_path / "span_cache.pt"
    stats = _train_span_router(
        graft,
        tok,
        episodes,
        anchors,
        torch.device("cpu"),
        epochs=60,
        batch_size=8,
        lr=1e-2,
        gate_weight=1.0,
        dropout=0.0,
        max_null_logit=2.4,
        feature_cache=cache_file,
        seed=77,
    )
    assert cache_file.is_file() and not stats["cache_loaded"]
    assert stats["optimizer_steps"] > 0 and stats["final_loss"] < stats["initial_loss"]
    assert stats["span_query_source"] == "final"
    assert all(abs(s - 0.5) < 1e-4 for s in stats["layer_scales"])
    assert 0.5 <= stats["null_logit"] <= 2.4 + 1e-4

    # Verify disk feature cache reload works cleanly without re-extracting.
    stats_reloaded = _train_span_router(
        graft,
        tok,
        episodes,
        anchors,
        torch.device("cpu"),
        epochs=2,
        batch_size=8,
        lr=1e-3,
        gate_weight=1.0,
        dropout=0.0,
        max_null_logit=2.4,
        feature_cache=cache_file,
        seed=77,
    )
    assert stats_reloaded["cache_loaded"]

    # Commit two distinct facts into separate slots and verify clean selective retrieval + unrelated rejection.
    graft.memory.clear_writable_slots()
    t_cat = torch.tensor([tok.encode("cat_name_alpha_1")], dtype=torch.long)
    t_proj = torch.tensor([tok.encode("proj_code_star_3")], dtype=torch.long)
    t_neg = torch.tensor([tok.encode("neg_chitchat_h6")], dtype=torch.long)

    o_cat = graft.observe_user_turn(t_cat, allow_write=True, commit=True)
    o_proj = graft.observe_user_turn(t_proj, allow_write=True, commit=True)
    o_neg = graft.observe_user_turn(t_neg, allow_write=True, commit=True)
    assert o_cat["committed"] >= 1 and o_proj["committed"] >= 1 and o_neg["committed"] == 0

    q_cat = torch.tensor([tok.encode("ask_cat_q1")], dtype=torch.long)
    q_proj = torch.tensor([tok.encode("ask_proj_q2")], dtype=torch.long)
    q_unrel = torch.tensor([tok.encode("anchor_capital_u")], dtype=torch.long)

    rec_cat = graft.retrieve_memory_spans(q_cat)
    rec_proj = graft.retrieve_memory_spans(q_proj)
    rec_unrel = graft.retrieve_memory_spans(q_unrel)
    assert len(rec_cat) == 1 and rec_cat[0]["token_ids"] == t_cat[0].tolist()
    assert len(rec_proj) == 1 and rec_proj[0]["token_ids"] == t_proj[0].tolist()
    assert rec_unrel == []

    # Same-query overwrite phrase must classify as update, write, and replace the cat slot cleanly.
    t_cat2 = torch.tensor([tok.encode("cat_rename_beta_2")], dtype=torch.long)
    o_cat2 = graft.observe_user_turn(t_cat2, allow_write=True, commit=True)
    assert o_cat2["committed"] >= 1
    assert o_cat2["update_beta"] >= 0.5 and o_cat["update_beta"] < 0.5
    rec_cat_after = graft.retrieve_memory_spans(q_cat)
    assert len(rec_cat_after) == 1 and rec_cat_after[0]["token_ids"] == t_cat2[0].tolist()

    # Dual-gate overwrite safeguard: two distinct new facts with 0.88 cosine must NOT collide, while an update DOES.
    graft.memory.clear_writable_slots()
    k0 = torch.zeros(cfg.memory_key_dim)
    k0[0] = 1.0
    k_sim = torch.zeros(cfg.memory_key_dim)
    k_sim[0] = 0.88
    k_sim[1] = (1.0 - 0.88**2) ** 0.5
    v_dummy = torch.ones(cfg.memory_value_rank)
    graft.memory.commit_candidate({0: (k0, v_dummy, 0.99)}, span_token_ids=[1, 2])
    cand_new = graft.write_head.build_candidate(
        {
            "slot_keys": k_sim.view(1, 1, -1),
            "slot_values": v_dummy.view(1, 1, -1),
            "slot_betas": torch.tensor([[0.95]]),
            "slot_updates": torch.tensor([[0.10]]),
        },
        graft.memory,
        threshold=0.5,
    )
    assert list(cand_new.keys()) == [1]
    cand_upd = graft.write_head.build_candidate(
        {
            "slot_keys": k_sim.view(1, 1, -1),
            "slot_values": v_dummy.view(1, 1, -1),
            "slot_betas": torch.tensor([[0.95]]),
            "slot_updates": torch.tensor([[0.90]]),
        },
        graft.memory,
        threshold=0.5,
    )
    assert list(cand_upd.keys()) == [0]
    graft.remove_hooks()


def test_em_conflict_calibration_and_causal_audits():
    g = torch.tensor([1.0, 2.0, -1.0])
    assert compute_conflict_score(g, g) == 0.0
    assert compute_conflict_score(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])) == 0.0
    assert compute_conflict_score(g, -g) > 0.0

    torch.manual_seed(33)
    anchor_h = torch.randn(200, 32)
    direction = torch.randn(32)
    thr = calibrate_joint_threshold(anchor_h, direction, delta=0.05)
    h_hat = F.normalize(anchor_h, dim=-1)
    d_hat = F.normalize(direction, dim=-1)
    act_rate = float(((h_hat @ d_hat) > thr).float().mean().item())
    assert act_rate <= 0.06

    # Tuple-returning fused MoE MLP block wrapped in ResidualBifurcationAdapter
    from adhara_em import ResidualBifurcationAdapter

    fused = _TinyFusedMLP(32)
    for p in fused.parameters():
        p.requires_grad_(False)
    fused_adapter = ResidualBifurcationAdapter(fused, 32)
    x_tup = torch.randn(2, 5, 32)
    base_h, base_aux = fused(x_tup)
    fused_adapter.add_child(torch.randn(32), threshold=-2.0, rank=4)
    ad_h, ad_aux = fused_adapter(x_tup)
    assert torch.equal(base_h, ad_h) and torch.equal(base_aux, ad_aux)

    # Train residual bifurcation on a distinct skill vector while keeping anchor outputs strictly unchanged
    base = _TinyMoELM()
    cfg = EMConfig.from_preset("tiny_test")
    graft = AdharaEMGraft(base, cfg)
    ids = torch.randint(0, 64, (2, 6))
    base_logits = graft(ids).detach()

    anchor_x = torch.randn(128, 32)
    skill_x = torch.randn(16, 32) * 0.2
    skill_x[:, 0] += 2.5
    skill_dir = F.normalize(skill_x.mean(dim=0) - anchor_x.mean(dim=0), dim=-1)
    thr_sep = calibrate_joint_threshold(anchor_x, skill_dir, delta=0.05)

    adapter = graft.attach_bifurcation("model.layers.2.experts.0", skill_dir, threshold=thr_sep)
    anchor_ref = adapter(anchor_x).detach()
    opt = torch.optim.AdamW(adapter.branches[0].parameters(), lr=5e-2)
    target = torch.ones_like(skill_x) * 0.5
    loss0 = float(F.mse_loss(adapter(skill_x), target).item())
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(adapter(skill_x), target)
        loss.backward()
        opt.step()
    loss_end = float(F.mse_loss(adapter(skill_x), target).item())
    assert loss_end < loss0
    # Unactivated anchors remain strictly identical (even within a mixed batch)
    act_mask = (F.normalize(anchor_x, dim=-1) @ F.normalize(skill_dir, dim=-1)) > thr_sep
    assert float(act_mask.float().mean().item()) <= 0.05
    assert torch.equal(adapter(anchor_x)[~act_mask], anchor_ref[~act_mask])

    before_shuffle = adapter(skill_x).detach()
    adapter.shuffle_directions(seed=99)
    after_shuffle = adapter(skill_x).detach()
    assert not torch.equal(before_shuffle, after_shuffle)
    adapter.revert()
    assert torch.equal(graft(ids), base_logits)
    graft.remove_hooks()


def test_gen_em_data_disjoint_and_anti_shortcut(tmp_path):
    rc = gen_em_data.main(["--out-dir", str(tmp_path), "--train-count", "80", "--eval-count", "24", "--skill-count", "16"])
    assert rc == 0
    train_rows = [json.loads(line) for line in (tmp_path / "train_episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    eval_rows = [json.loads(line) for line in (tmp_path / "eval_episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    skills = [json.loads(line) for line in (tmp_path / "skills.jsonl").read_text(encoding="utf-8").splitlines()]
    anchors = [json.loads(line) for line in (tmp_path / "anchors.jsonl").read_text(encoding="utf-8").splitlines()]

    assert len(train_rows) == 80 and len(eval_rows) == 24 and len(skills) == 16 and len(anchors) >= 8
    train_pos_ans = {r["answer"] for r in train_rows if r["should_write"]}
    eval_pos_ans = {r["answer"] for r in eval_rows if r["should_write"]}
    assert train_pos_ans and eval_pos_ans and train_pos_ans.isdisjoint(eval_pos_ans)
    # Anti-shortcut checks: positives include punctuation-free lines; negatives include period-ended lines
    assert any(not r["teach"].endswith(("。", ".")) for r in train_rows if r["should_write"])
    assert any(r["teach"].endswith(("。", ".")) for r in train_rows if not r["should_write"])


def test_em_qwen3_4b_preset_generic_lm_head_and_update_only(tmp_path):
    from pathlib import Path
    from adhara_em import list_backbones, resolve_backbone
    from scripts.train_adhara_em import _candidate_expert_paths, _train_span_router

    cfg4 = EMConfig.from_preset("4b_qwen3")
    assert cfg4.em_name == "Adhara-EM-4B-Qwen3"
    assert cfg4.base_model_id == "Qwen/Qwen3-4B-Instruct-2507"
    assert cfg4.hidden_size == 2560 and cfg4.num_layers == 36
    assert cfg4.tap_layers == (11, 15, 19, 23, 27, 31) and cfg4.load_in_4bit is False

    # Verify JSON presets load cleanly and backbone plugin registry resolves properly
    repo_root = Path(__file__).resolve().parents[1]
    cfg_35b_json = EMConfig.load(repo_root / "config" / "em_presets" / "35b_a3b_qwen4.json")
    cfg_4b_json = EMConfig.load(repo_root / "config" / "em_presets" / "4b_qwen3_1k_mem.json")
    cfg_4b35_json = EMConfig.load(repo_root / "config" / "em_presets" / "4b_qwen35_1k_mem.json")
    assert cfg_35b_json.writable_slots == 128 and cfg_35b_json.memory_key_dim == 256
    assert cfg_35b_json.span_hybrid_lexical_weight == 0.0 and cfg_35b_json.span_candidate_top_k == 0
    assert cfg_4b_json.writable_slots == 1024 and cfg_4b_json.memory_slots == 2048
    assert cfg_4b_json.memory_key_dim == 512 and cfg_4b_json.span_candidate_top_k == 16
    assert cfg_4b_json.span_hybrid_lexical_weight == 0.25
    assert cfg_4b35_json.base_model_id == "Qwen/Qwen3.5-4B" and cfg_4b35_json.num_layers == 32
    assert cfg_4b35_json.writable_slots == 1024 and cfg_4b35_json.memory_key_dim == 512
    assert "qwen4_moe" in list_backbones() and "generic_causal_lm" in list_backbones()

    # Synthetic dense Qwen3-like CausalLM with final norm before lm_head (non-qwen4 model_type)
    class _DenseLayer(nn.Module):
        def __init__(self, hidden: int) -> None:
            super().__init__()
            self.mlp = _TinyExpert(hidden, hidden)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return h + self.mlp(h)

    class _Qwen3Inner(nn.Module):
        def __init__(self, vocab: int, hidden: int, layers: int) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden)
            self.layers = nn.ModuleList([_DenseLayer(hidden) for _ in range(layers)])
            self.norm = nn.LayerNorm(hidden)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.emb(ids)
            for layer in self.layers:
                h = layer(h)
            return self.norm(h)

    class _Qwen3Cfg:
        model_type = "qwen3"

    class _Qwen3LM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _Qwen3Cfg()
            self.model = _Qwen3Inner(64, 32, 4)
            self.lm_head = nn.Linear(32, 64, bias=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.model(ids))

    torch.manual_seed(91)
    q3 = _Qwen3LM()
    assert resolve_backbone(q3).name == "generic_causal_lm"
    cfg = EMConfig.from_preset("tiny_test", tap_layers=(1, 2))
    graft = AdharaEMGraft(q3, cfg)
    ids = torch.randint(0, 64, (1, 5))
    assert graft.verify_zero_step_identity(ids) == 0.0

    # Verify _capture_lm_input captures the EXACT post-norm final hidden state, NOT intermediate tap layer 2.
    graft._capture_hidden = None
    graft._should_capture = True
    try:
        with graft._pure_base_mode(), torch.no_grad():
            _ = graft._forward_logits(ids)
        captured = graft._capture_hidden
    finally:
        graft._should_capture = False
        graft._capture_hidden = None
    with torch.no_grad():
        expected_final = q3.model(ids)
    assert captured is not None and torch.equal(captured, expected_final)

    # Verify dense .mlp candidate discovery via BackboneAdapter
    cands = _candidate_expert_paths(q3, cfg.tap_layers)
    assert cands == ["model.layers.1.mlp", "model.layers.2.mlp"]

    # Verify Update-Only span-router with FIFO historical key queue (queue_size=16, repel_weight=0.0)
    class _Tok:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [1 + (ord(ch) % 60) for ch in text[:12]]

    eps = [
        {"teach": "alpha_one_1", "query": "q_one", "answer": "a1", "should_write": True, "topic": "people"},
        {"teach": "alpha_fix_2", "query": "q_one", "answer": "a2", "should_write": True, "topic": "correction"},
        {"teach": "beta_two_3", "query": "q_two", "answer": "b1", "should_write": True, "topic": "project"},
        {"teach": "gamma_three_4", "query": "q_three", "answer": "g1", "should_write": True, "topic": "schedule"},
        {"teach": "chitchat_5", "query": "", "answer": "", "should_write": False, "topic": "neg_chitchat"},
    ]
    anc = [{"prompt": "capital_q", "answer": "paris"}]
    stats = _train_span_router(
        graft, _Tok(), eps, anc, torch.device("cpu"),
        epochs=12, batch_size=2, lr=5e-3, gate_weight=1.0, repel_weight=0.0, update_weight=0.6,
        queue_size=16, dropout=0.0, feature_cache=tmp_path / "q3_cache.pt", seed=91,
    )
    assert stats["optimizer_steps"] > 0 and stats["final_loss"] < stats["initial_loss"]
    graft.remove_hooks()


def test_em_coarse_to_fine_hybrid_rerank_boosts_dense_bank_and_keeps_null_abstention():
    from adhara_em import SharedPagedMemoryBank

    cfg_pure = EMConfig.from_preset(
        "tiny_test",
        memory_slots=32,
        writable_slots=16,
        memory_top_k=4,
        span_candidate_top_k=0,
        span_hybrid_lexical_weight=0.0,
    )
    cfg_hyb = EMConfig.from_preset(
        "tiny_test",
        memory_slots=32,
        writable_slots=16,
        memory_top_k=4,
        span_candidate_top_k=16,
        span_hybrid_lexical_weight=0.30,
    )

    def _populate(bank: SharedPagedMemoryBank) -> torch.Tensor:
        with torch.no_grad():
            bank.null_logit.fill_(2.0)
            q_vec = torch.zeros(bank.key_dim)
            q_vec[0] = 1.0
            v_zero = torch.zeros(bank.value_rank)
            # 5 distractors at higher neural cosine 0.36 sharing only common stopword token [1]
            for sid in range(5):
                k = torch.zeros(bank.key_dim)
                k[0] = 0.36
                k[1 + sid] = (1.0 - 0.36**2) ** 0.5
                bank.commit_candidate({sid: (k, v_zero, 0.99)}, span_token_ids=[1, 100 + sid, 200 + sid])
            # Gold slot at neural rank #6 (cosine 0.28) sharing rare entity tokens [77, 88]
            k_gold = torch.zeros(bank.key_dim)
            k_gold[0] = 0.28
            k_gold[10] = (1.0 - 0.28**2) ** 0.5
            bank.commit_candidate({5: (k_gold, v_zero, 0.99)}, span_token_ids=[1, 77, 88, 99])
        return q_vec

    bank_pure = SharedPagedMemoryBank(cfg_pure)
    q_vec = _populate(bank_pure)
    pure_res = bank_pure.retrieve_from_vector(q_vec, query_token_ids=[1, 77, 88])
    assert all(r["slot_id"] != 5 for r in pure_res)

    bank_hyb = SharedPagedMemoryBank(cfg_hyb)
    q_vec_h = _populate(bank_hyb)
    hyb_res = bank_hyb.retrieve_from_vector(q_vec_h, query_token_ids=[1, 77, 88])
    assert hyb_res and hyb_res[0]["slot_id"] == 5 and hyb_res[0]["lexical"] > 0.5

    # Orthogonal unrelated query (cosine 0.0 < min_cosine 0.20) MUST still abstain even if it shares tokens!
    q_unrel = torch.zeros(bank_hyb.key_dim)
    q_unrel[15] = 1.0
    assert bank_hyb.retrieve_from_vector(q_unrel, query_token_ids=[1, 77, 88]) == []

    # Mild-cosine semantic paraphrase (cos=0.14) with strong rare entity overlap is rescued by hybrid scoring.
    q_para = torch.zeros(bank_hyb.key_dim)
    q_para[0] = 0.14
    q_para[10] = (1.0 - 0.14**2) ** 0.5
    # Verify dot product with k_gold (0.28 on dim0, sqrt(1-0.28^2) on dim10) -> let's use exact cos=0.14 directly.
    k_g = bank_hyb.keys[5].clone()
    q_para = 0.14 * k_g + (1.0 - 0.14**2) ** 0.5 * q_unrel
    q_para = F.normalize(q_para, dim=-1)
    rescued = bank_hyb.retrieve_from_vector(q_para, query_token_ids=[1, 77, 88])
    assert rescued and rescued[0]["slot_id"] == 5 and rescued[0]["hybrid_score"] >= 0.20


def test_em_v44_query_as_negative_and_svd_anchor_training(tmp_path):
    from scripts.train_adhara_em import _compute_centered_svd_basis, _train_span_router

    torch.manual_seed(123)
    base = _TinyMoELM(vocab=64, hidden=32, layers=4)
    cfg = EMConfig.from_preset("tiny_test", memory_read_mode="span", span_query_source="final", memory_key_dim=8)
    graft = AdharaEMGraft(base, cfg)

    class _Tok:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [((ord(ch) * 7 + i * 3) % 60) + 1 for i, ch in enumerate(text[:16])]

    eps = [
        {"teach": "remember_cat_mochi", "query": "cat_name_q1", "group_key": "g_cat", "answer": "mochi", "should_write": True},
        {"teach": "remember_cat_mochi", "query": "what_pets_q2", "group_key": "g_cat", "answer": "mochi", "should_write": True},
        {"teach": "allergy_peanuts_fact", "query": "diet_q1", "group_key": "g_diet", "answer": "peanut", "should_write": True},
        {"teach": "project_code_star", "query": "proj_q1", "group_key": "g_proj", "answer": "star", "should_write": True},
        {"teach": "chitchat_weather", "query": "", "answer": "", "should_write": False},
    ]
    anc = [{"prompt": "capital_france", "answer": "paris"}]

    basis_res = _compute_centered_svd_basis([torch.randn(5, 32) + 3.0 for _ in range(16)], 8, torch.device("cpu"))
    assert basis_res is not None
    mu, basis = basis_res
    assert basis.shape == (8, 32)
    # Every SVD basis row must be orthogonal to mu so q_proj(h) == q_proj(h - mu) without a bias term.
    assert float((basis @ F.normalize(mu, dim=-1)).abs().max().item()) < 1e-4

    stats = _train_span_router(
        graft,
        _Tok(),
        eps,
        anc,
        torch.device("cpu"),
        epochs=18,
        batch_size=4,
        lr=8e-3,
        gate_weight=1.0,
        repel_weight=0.0,
        update_weight=0.0,
        query_neg_weight=1.0,
        self_align_weight=0.3,
        sem_preserve_weight=0.2,
        svd_init=True,
        dropout=0.0,
        feature_cache=tmp_path / "v44_cache.pt",
        seed=42,
    )
    assert stats["optimizer_steps"] > 0 and stats["final_loss"] < stats["initial_loss"]
    tok = _Tok()
    q_ids = torch.tensor([tok.encode("cat_name_q1")], dtype=torch.long)
    t_ids = torch.tensor([tok.encode("remember_cat_mochi")], dtype=torch.long)
    q_obs = graft.observe_user_turn(q_ids, allow_write=True, commit=False)
    t_obs = graft.observe_user_turn(t_ids, allow_write=True, commit=False)
    assert t_obs["max_beta"] > 0.5 and q_obs["max_beta"] < 0.5
    graft.remove_hooks()
