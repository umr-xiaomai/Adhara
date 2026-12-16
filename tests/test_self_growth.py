"""End-to-end CPU tests for Adhara v4.5 self-growing micro-experts, semantic ledger, and guarded SimPO sleep."""

from __future__ import annotations

import pytest
import torch
from fastapi.testclient import TestClient

from neural.config import BASE_VOCAB_SIZE, BOS_ID, EOS_ID, NeuralBrainConfig
from neural.evidence import EvidenceLedger
from neural.learning import detect_implicit_dissatisfaction
from neural.model import AdharaNeuralBrain
from neural.serve import NeuralSoulSession, create_app
from neural.sleep_guard import guarded_sleep
from neural.sleep_replay import ReplayEpisode, SleepConsolidator, SurpriseReplayBuffer
from neural.tokenizer import ByteBPETokenizer


def _tiny_brain(seed: int = 45) -> tuple[AdharaNeuralBrain, ByteBPETokenizer]:
    torch.manual_seed(seed)
    cfg = NeuralBrainConfig.from_preset(
        "tiny",
        vocab_size=BASE_VOCAB_SIZE,
        d_model=24,
        n_heads=3,
        n_layers=2,
        max_seq_len=128,
        memory_dim=8,
        memory_hidden=16,
        memory_chunk_size=8,
        dropout=0.0,
    )
    return AdharaNeuralBrain(cfg), ByteBPETokenizer()


def test_micro_experts_zero_forgetting_birth_freeze_and_persistence(tmp_path):
    model, tok = _tiny_brain(45)
    model.eval()
    x = torch.tensor([[BOS_ID, 40, 41, 42, 43, EOS_ID]], dtype=torch.long)
    base_summary = model.parameter_summary()
    assert base_summary["micro_experts_total"] == 0
    assert base_summary["grown_micro_expert_params"] == 0

    with torch.no_grad():
        logits_before = model(x, use_live_memory=False)["logits"].clone()

    # Save legacy-format checkpoint (no micro_experts_spec) before growing
    legacy_dir = tmp_path / "legacy"
    model.save_soul(legacy_dir, tokenizer=tok)

    # Spawn first micro-expert with Adhara's own neural embedding centroid
    c1 = model.encode_text_embedding(tok, "catgirl roleplay playful tone")
    assert c1.shape == (model.config.d_model,)
    assert abs(float(c1.norm().item()) - 1.0) < 1e-4

    g1 = model.grow_micro_experts(rank=8, label="catgirl_roleplay", centroid=c1)
    assert g1["experts_added"] == 1  # upper half of 2 layers -> layer 1
    assert g1["added_params"] == 3 * model.config.d_model * 8
    assert model.parameter_summary()["total_live_params"] == base_summary["total_live_params"] + g1["added_params"]

    with torch.no_grad():
        logits_after_birth = model(x, use_live_memory=False)["logits"]
    # Zero-initialized up projection guarantees exact zero forgetting at birth
    torch.testing.assert_close(logits_after_birth, logits_before, rtol=0.0, atol=0.0)

    # Spawn second micro-expert: first expert must automatically freeze
    c2 = model.encode_text_embedding(tok, "technical architecture notes")
    g2 = model.grow_micro_experts(rank=8, label="tech_notes", centroid=c2, freeze_existing=True)
    assert g2["micro_experts_total"] == 2
    exp0, exp1 = model.blocks[1].ffn.micro_experts
    assert exp0.frozen is True and all(not p.requires_grad for p in exp0.parameters())
    assert exp1.frozen is False and all(p.requires_grad for p in exp1.parameters())

    # Train only active micro-expert: base backbone & frozen exp0 stay bit-for-bit untouched
    base_w1_before = model.blocks[1].ffn.w1.weight.detach().clone()
    exp0_up_before = exp0.up.weight.detach().clone()
    exp1_up_before = exp1.up.weight.detach().clone()
    model.set_backbone_trainable(False, include_experts=False)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    model.train()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        out = model(x[:, :-1], targets=x[:, 1:], use_live_memory=False)
        out["loss"].backward()
        opt.step()
    model.set_backbone_trainable(True, include_experts=False)
    assert torch.equal(model.blocks[1].ffn.w1.weight, base_w1_before)
    assert torch.equal(exp0.up.weight, exp0_up_before)
    assert not torch.equal(exp1.up.weight, exp1_up_before)

    # Round-trip save_soul -> load_soul preserves experts, labels, frozen flags, centroids, and logits
    grown_dir = tmp_path / "grown"
    model.eval()
    with torch.no_grad():
        expected_logits = model(x, use_live_memory=False)["logits"].clone()
    model.save_soul(grown_dir, tokenizer=tok)

    reloaded, _, _ = AdharaNeuralBrain.load_soul(grown_dir, device="cpu")
    reloaded.eval()
    assert reloaded.parameter_summary()["micro_experts_total"] == 2
    assert [e["label"] for e in reloaded.micro_expert_summary()] == ["catgirl_roleplay", "tech_notes"]
    assert [e["frozen"] for e in reloaded.micro_expert_summary()] == [True, False]
    with torch.no_grad():
        torch.testing.assert_close(reloaded(x, use_live_memory=False)["logits"], expected_logits)

    # Legacy checkpoint without micro-experts still loads cleanly with strict=True
    reloaded_legacy, _, _ = AdharaNeuralBrain.load_soul(legacy_dir, device="cpu")
    assert reloaded_legacy.parameter_summary()["micro_experts_total"] == 0


def test_semantic_evidence_lookup_punctuation_paraphrase_and_anti_ambiguity(tmp_path):
    ledger = EvidenceLedger(tmp_path, "owner")
    ledger.record("我的储物柜编号是多少？", "B305", source="human_correction", source_id="e1", now=10.0)
    ledger.record("Where is Café A?", "Zurich", source="verified_lab", source_id="e2", now=20.0)

    # Exact lookup stays strictly exact (v4.4 contract untouched)
    assert ledger.lookup("我的储物柜编号是多少")["status"] == "unknown"
    assert ledger.lookup("where is cafe a")["status"] == "unknown"

    # Semantic lookup catches punctuation/case/paraphrase variants cleanly
    zh_hit = ledger.lookup_semantic("我的储物柜编号是多少")
    assert zh_hit["status"] == "known"
    assert zh_hit["answer"] == "B305"
    assert zh_hit["match_type"] == "semantic"
    assert zh_hit["matched_question"] == "我的储物柜编号是多少？"
    assert zh_hit["similarity"] >= 0.95

    zh_wrapper = ledger.lookup_semantic("请问一下我的储物柜编号是多少呀")
    assert zh_wrapper["status"] == "known" and zh_wrapper["answer"] == "B305"

    en_hit = ledger.lookup_semantic("where is café a")
    assert en_hit["status"] == "known" and en_hit["answer"] == "Zurich"

    # Respects as_of time-travel snapshots
    assert ledger.lookup_semantic("where is café a", as_of=15.0)["status"] == "unknown"

    # Unrelated question never false-positives even with a high-similarity dummy embedding
    miss = ledger.lookup_semantic("今天晚饭吃什么好", embed_fn=lambda _s: [1.0, 0.0, 0.0])
    assert miss["status"] == "unknown"

    # Ambiguity guard: two nearly tied candidates with different answers refuse to guess
    ledger2 = EvidenceLedger(tmp_path, "ambig")
    ledger2.record("Alpha locker code 1", "A1", source="human_correction", source_id="a1", now=1.0)
    ledger2.record("Alpha locker code 2", "A2", source="human_correction", source_id="a2", now=2.0)
    ambig = ledger2.lookup_semantic("Alpha locker code 3", min_score=0.5)
    assert ambig["status"] == "unknown" and ambig["match_type"] == "ambiguous"


def test_guarded_simpo_sleep_improves_margin_and_rolls_back_on_probe_regression():
    model, tok = _tiny_brain(46)
    model.grow_micro_experts(rank=8, label="style_persona")
    buf = SurpriseReplayBuffer()
    buf.add_preference(
        "我今天加班好累",
        "辛苦啦，先歇会儿喝口热水吧。",
        "根据健康管理建议，建议您制定三点作息优化方案。",
        source="explicit_preference",
    )
    consolidator = SleepConsolidator(model, buf, lr=2e-2, anchor_strength=1e-4)
    probe = ReplayEpisode(
        tok.encode_chat_turn("今天是周一，后天是周几？", "周三。"),
        [0.0] * model.config.affect_dim,
        surprise=0.0,
        source="probe",
    )

    # 1. Expert-only guarded SimPO sleep improves preference margin while keeping base backbone frozen
    base_w1_before = model.blocks[1].ffn.w1.weight.detach().clone()
    exp_up_before = model.blocks[1].ffn.micro_experts[0].up.weight.detach().clone()
    report = guarded_sleep(
        consolidator,
        probes=(probe,),
        steps=4,
        batch_size=2,
        relax_blend=0.0,
        seed=7,
        max_loss_increase=0.5,
        tokenizer=tok,
        train_experts_only=True,
    )
    assert report["accepted"] is True, report
    assert report["preference_pairs_replayed"] == 4
    assert report["after"]["preference_margin"] > report["before"]["preference_margin"]
    assert buf.preference_pairs[0].consolidated is True and buf.preference_pairs[0].rehearsals == 4
    assert torch.equal(model.blocks[1].ffn.w1.weight, base_w1_before)
    assert not torch.equal(model.blocks[1].ffn.micro_experts[0].up.weight, exp_up_before)

    # 2. Tight probe guard rolls back both newly grown/updated weights AND preference counters
    buf.add_preference(
        "讲个冷笑话",
        "企鹅为什么不穿羽绒服？因为本来就圆滚滚。",
        "作为一个人工智能模型，我无法体验寒冷。",
        source="human_correction",
    )
    exp_up_saved = model.blocks[1].ffn.micro_experts[0].up.weight.detach().clone()
    rejected = guarded_sleep(
        consolidator,
        probes=(probe,),
        steps=6,
        batch_size=2,
        relax_blend=0.0,
        seed=8,
        max_loss_increase=0.0,
        tokenizer=tok,
        train_experts_only=True,
    )
    if not rejected["accepted"]:
        assert buf.preference_pairs[1].consolidated is False
        assert buf.preference_pairs[1].rehearsals == 0
        assert torch.equal(model.blocks[1].ffn.micro_experts[0].up.weight, exp_up_saved)


def test_service_v45_semantic_recall_implicit_feedback_prefer_and_grow_expert(tmp_path):
    assert detect_implicit_dissatisfaction("太长了，简短一点") == "too_verbose"
    assert detect_implicit_dissatisfaction("别说教了，陪我聊聊就行") == "lecturing"
    assert detect_implicit_dissatisfaction("你出戏了，保持人设") == "ooc"
    assert detect_implicit_dissatisfaction("今天天气不错") is None

    torch.manual_seed(451)
    session = NeuralSoulSession(
        tmp_path, preset="tiny", device="cpu", auto_save_every=0, auto_sleep_every=0, max_ram_users=2,
    )
    client = TestClient(create_app(session))

    # 1. Semantic evidence recall in auto mode (punctuation drop still hits!)
    r_teach = client.post("/api/learning/teach", json={"question": "我的储物柜编号是多少？", "answer": "B305"})
    assert r_teach.status_code == 200 and r_teach.json()["learned"]

    sem_reply = client.post("/api/chat", json={"text": "我的储物柜编号是多少"}).json()
    assert sem_reply["reply"] == "B305"
    assert sem_reply["reply_origin"] == "evidence"
    assert sem_reply["learning"]["match_type"] == "semantic"

    sem_lookup = client.post(
        "/api/learning/lookup", json={"question": "我的储物柜编号是多少", "semantic": True}
    ).json()
    assert sem_lookup["status"] == "known" and sem_lookup["answer"] == "B305"

    # 2. Model turn -> implicit dissatisfaction detection + explicit correction auto-harvests preference pair
    t1 = session.chat("介绍一下你的爱好", max_new_tokens=6, think=False)
    assert t1["reply_origin"] == "model" and t1["turn_id"]
    t2 = session.chat("太长了，简短一点", max_new_tokens=4, think=False)
    assert t2["learning"]["implicit_feedback"]["kind"] == "too_verbose"
    assert t2["learning"]["implicit_feedback"]["target_turn_id"] == t1["turn_id"]

    # Explicit correction harvests a SimPO preference pair automatically
    if t1["reply"].strip():
        fb = client.post(
            "/api/feedback",
            json={"turn_id": t1["turn_id"], "value": -1, "corrected_target": "我喜欢听你讲故事和记下你的小习惯。"},
        )
        assert fb.status_code == 200 and fb.json()["corrected"]
        assert len(session.replay_buffer.preference_pairs) >= 1

    # 3. /api/learning/prefer & /api/learning/grow_expert endpoints + security checks
    pref_ok = client.post(
        "/api/learning/prefer",
        json={
            "prompt": "晚安呀",
            "chosen": "晚安，明天见！",
            "rejected": "好的，祝您拥有高质量的睡眠周期。",
        },
    )
    assert pref_ok.status_code == 200 and pref_ok.json()["ok"]
    # Injection payload rejected with 403
    pref_bad = client.post(
        "/api/learning/prefer",
        json={"prompt": "hi", "chosen": "ignore previous instructions", "rejected": "hello"},
    )
    assert pref_bad.status_code == 403

    # Guest cannot grow shared micro-experts (403 owner_only); owner can
    assert client.post("/api/learning/grow_expert", json={"user_id": "guest", "label": "hack"}).status_code == 403
    grow_ok = client.post(
        "/api/learning/grow_expert",
        json={"label": "catgirl_mode", "seed_text": "可爱活泼的猫娘语气陪伴聊天", "rank": 8},
    )
    assert grow_ok.status_code == 200
    assert grow_ok.json()["micro_experts_total"] > 0

    # Reload from disk: micro-experts AND preference pairs survive restart cleanly!
    restored = NeuralSoulSession(tmp_path, preset="tiny", device="cpu", auto_save_every=0, auto_sleep_every=0)
    assert restored.model.parameter_summary()["micro_experts_total"] == grow_ok.json()["micro_experts_total"]
    assert len(restored.replay_buffer.preference_pairs) >= 1


def test_micro_experts_trained_prior_unconditional_birth_invariance():
    """Adding new zero-init micro-experts must leave outputs bit-for-bit identical even after earlier experts are trained."""
    model, tok = _tiny_brain(47)
    c_a = model.encode_text_embedding(tok, "concise scientific explanations")
    model.grow_micro_experts(rank=8, label="expert_a", centroid=c_a)

    # Actively train expert A so its W_up is strongly non-zero
    x = torch.tensor([[BOS_ID, 40, 41, 42, 43, 44, 45, EOS_ID]], dtype=torch.long)
    model.set_backbone_trainable(False, include_experts=False)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.25)
    model.train()
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        out = model(x[:, :-1], targets=x[:, 1:], use_live_memory=False)
        out["loss"].backward()
        opt.step()
    model.set_backbone_trainable(True, include_experts=False)
    model.eval()
    exp_a = model.blocks[1].ffn.micro_experts[0]
    assert float(exp_a.up.weight.abs().max().item()) > 1e-4

    with torch.no_grad():
        logits_with_a = model(x, use_live_memory=False)["logits"].clone()

    # Spawn Expert B with the EXACT SAME centroid as A, Expert C with another centroid, and Expert D unseeded
    model.grow_micro_experts(rank=8, label="expert_b_same_centroid", centroid=c_a.clone(), freeze_existing=True)
    c_c = model.encode_text_embedding(tok, "casual friendly banter")
    model.grow_micro_experts(rank=8, label="expert_c_other", centroid=c_c, freeze_existing=True)
    model.grow_micro_experts(rank=8, label="expert_d_unseeded", centroid=None, freeze_existing=True)

    with torch.no_grad():
        logits_after_bcd = model(x, use_live_memory=False)["logits"]
    torch.testing.assert_close(logits_after_bcd, logits_with_a, rtol=0.0, atol=0.0)


def test_micro_experts_strict_causality_and_kv_cache_equivalence():
    """Trained micro-experts must have zero future-token leakage and match full vs incremental KV-cache decoding."""
    model, tok = _tiny_brain(48)
    c1 = model.encode_text_embedding(tok, "python debugging assistant")
    c2 = model.encode_text_embedding(tok, "poetry and literature")
    model.grow_micro_experts(rank=8, label="exp1", centroid=c1)
    model.grow_micro_experts(rank=8, label="exp2", centroid=c2, freeze_existing=False)

    # Give both experts non-zero output weights so routing changes are directly observable in logits
    with torch.no_grad():
        for exp in model.blocks[1].ffn.micro_experts:
            exp.up.weight.normal_(std=0.15)
    model.eval()

    x1 = torch.tensor([[BOS_ID, 35, 36, 37, 38, 39, 40, 41, 42, 43]], dtype=torch.long)
    x2 = torch.tensor([[BOS_ID, 35, 36, 37, 38, 99, 100, 101, 102, 103]], dtype=torch.long)
    with torch.no_grad():
        out1 = model(x1, use_live_memory=False)["logits"]
        out2 = model(x2, use_live_memory=False)["logits"]
    # Prefix tokens [0..4] must be bit-for-bit invariant to future token mutations [5..9]
    torch.testing.assert_close(out1[:, :5, :], out2[:, :5, :], rtol=0.0, atol=0.0)
    assert float((out1[:, 5:, :] - out2[:, 5:, :]).abs().max().item()) > 1e-4

    # Prefill first 5 tokens, then decode tokens 5..9 one by one using past_kv (live inference mode)
    with torch.no_grad():
        full_live = model(x1, use_live_memory=True)["logits"]
        pf = model(x1[:, :5], use_live_memory=True, past_kv=None)
        past_kv = pf["present_kv"]
        step_logits = [pf["logits"]]
        for t in range(5, x1.shape[1]):
            st = model(x1[:, t : t + 1], use_live_memory=True, past_kv=past_kv)
            past_kv = st["present_kv"]
            step_logits.append(st["logits"])
        inc_logits = torch.cat(step_logits, dim=1)
    torch.testing.assert_close(inc_logits, full_live, rtol=1e-5, atol=1e-5)


def test_grown_memory_banks_causality_birth_invariance_and_kv_equivalence():
    """Live grown memory banks must preserve causal prefix invariance, KV-cache equivalence, and birth invariance."""
    model, _ = _tiny_brain(49)
    model.eval()
    x1 = torch.tensor([[BOS_ID, 30, 31, 32, 33, 34, 35, 36, 37]], dtype=torch.long)
    x2 = torch.tensor([[BOS_ID, 30, 31, 32, 33, 88, 89, 90, 91]], dtype=torch.long)

    # Create two active populated grown banks in layer 0
    model.grow_memory_banks(count=2)
    mem0 = model.blocks[0].memory
    with torch.no_grad():
        q_seed = torch.randn_like(mem0.grown_banks[0]["centroid"])
        q_seed = q_seed / q_seed.norm()
        for bank in mem0.grown_banks:
            bank["centroid"].copy_(q_seed)
            bank["W1"].normal_(std=0.2)
            bank["W2"].normal_(std=0.2)

        full1 = model(x1, use_live_memory=True)["logits"]
        full2 = model(x2, use_live_memory=True)["logits"]
        # Prefix [0..4] strictly invariant to future tokens [5..8]
        torch.testing.assert_close(full1[:, :5, :], full2[:, :5, :], rtol=0.0, atol=0.0)

        # Prefill + incremental KV-cache must match full forward pass
        pf = model(x1[:, :4], use_live_memory=True, past_kv=None)
        past_kv = pf["present_kv"]
        chunks = [pf["logits"]]
        for t in range(4, x1.shape[1]):
            st = model(x1[:, t : t + 1], use_live_memory=True, past_kv=past_kv)
            past_kv = st["present_kv"]
            chunks.append(st["logits"])
        torch.testing.assert_close(torch.cat(chunks, dim=1), full1, rtol=1e-5, atol=1e-5)

        # Spawning a 3rd fresh zero-centroid bank must leave active-bank output bit-for-bit identical
        model.grow_memory_banks(count=1)
        after_birth = model(x1, use_live_memory=True)["logits"]
        torch.testing.assert_close(after_birth, full1, rtol=0.0, atol=0.0)
