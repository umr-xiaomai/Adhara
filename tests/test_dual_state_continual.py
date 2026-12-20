"""End-to-end Dual-State writable-slot updates, OfflineConsolidator anti-resurfacing, and cold-process tests."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from fastapi.testclient import TestClient

from neural.audit import cold_subprocess_eval
from neural.config import BOS_ID, EOS_ID, SRGConfig
from neural.consolidator import OfflineConsolidator
from neural.model import AdharaSRG
from neural.serve import SRGRuntime, create_app
from neural.tokenizer import ByteBPETokenizer
from neural.trainer import (
    EpisodicMetaSample,
    ExpansionTrainConfig,
    train_episodic_correction_meta,
    train_with_expansion,
)


def test_dual_state_zero_write_bit_exact_and_no_reply_leak():
    """Verify allow_write=False leaves writable slots bit-exact and reply() never writes model output."""
    torch.manual_seed(201)
    cfg = SRGConfig.from_preset("tiny", n_steps=4, page_size=32, init_pages=2, writable_slots=8)
    tok = ByteBPETokenizer(regex_version="v2")
    model = AdharaSRG(cfg)
    model.eval()

    snap_before = model.unit_pool.snapshot_writable_slots()
    ids = torch.tensor([[BOS_ID, *tok.encode("Just a hypothetical thought.", allow_special=False)]], dtype=torch.long)
    obs_off = model.observe_user_turn(ids, allow_write=False, commit=True)
    assert not obs_off["wrote"]
    snap_after = model.unit_pool.snapshot_writable_slots()
    for gid in snap_before:
        assert torch.equal(snap_before[gid]["V"], snap_after[gid]["V"])
        assert torch.equal(snap_before[gid]["E"], snap_after[gid]["E"])
        assert torch.equal(snap_before[gid]["k"], snap_after[gid]["k"])

    torch.manual_seed(1)
    res1 = model.reply(tok, "Blue badge enters west gate.", max_new_tokens=6, temperature=1.0, allow_write=True)
    snap_1 = model.unit_pool.snapshot_writable_slots()

    model.unit_pool.restore_writable_slots(snap_before)
    torch.manual_seed(999)
    res2 = model.reply(tok, "Blue badge enters west gate.", max_new_tokens=6, temperature=1.0, allow_write=True)
    snap_2 = model.unit_pool.snapshot_writable_slots()

    assert res1["wrote_slots"] == res2["wrote_slots"]
    for gid in snap_1:
        assert torch.equal(snap_1[gid]["V"], snap_2[gid]["V"])
        assert torch.equal(snap_1[gid]["E"], snap_2[gid]["E"])


def test_dual_state_differentiable_counterfactual_meta_learning():
    """Verify end-to-end meta-training steers history-free answers via single-turn writable-slot updates."""
    torch.manual_seed(211)
    corpus = [
        "fact blue east",
        "fact blue west",
        "guess blue west",
        "ask blue",
        "east",
        "west",
    ] * 8
    tok = ByteBPETokenizer.train_from_texts(corpus, vocab_size=300, min_frequency=2, regex_version="v2")
    cfg = SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size, n_steps=4, page_size=32, init_pages=2, writable_slots=12)
    model = AdharaSRG(cfg)

    teach_east = [BOS_ID, *tok.encode("fact blue east", allow_special=False)]
    teach_west = [BOS_ID, *tok.encode("fact blue west", allow_special=False)]
    teach_hyp = [BOS_ID, *tok.encode("guess blue west", allow_special=False)]
    query_blue = tok.encode_chat_turn("ask blue", ai_text=None, add_bos=True, add_eos=False)
    ans_east = tok.encode("east", allow_special=False) + [EOS_ID]
    ans_west = tok.encode("west", allow_special=False) + [EOS_ID]

    samples = [
        EpisodicMetaSample(teach_east, query_blue, ans_east, distractor_answer_ids=ans_west, should_write=True),
        EpisodicMetaSample(teach_west, query_blue, ans_west, distractor_answer_ids=ans_east, should_write=True),
        EpisodicMetaSample(teach_hyp, query_blue, ans_east, distractor_answer_ids=None, should_write=False),
    ]

    report = train_episodic_correction_meta(
        model,
        samples,
        steps=55,
        batch_size=3,
        lr=4e-3,
        margin_weight=1.0,
        no_write_penalty=2.0,
        seed=7,
        device_arg="cpu",
    )
    assert report["final_loss"] < report["initial_loss"]

    model.eval()
    base_snap = model.unit_pool.snapshot_writable_slots()
    q_tensor = torch.tensor([query_blue], dtype=torch.long)

    def _score_first_token(teach_seq: list[int]) -> tuple[float, float, float]:
        model.unit_pool.restore_writable_slots(base_snap)
        t_in = torch.tensor([teach_seq], dtype=torch.long)
        obs = model.observe_user_turn(t_in, allow_write=True, differentiable=False, commit=True)
        with torch.no_grad():
            logp = F.log_softmax(model(q_tensor, update_stats=False)["logits"][0, -1].float(), dim=-1)
        return float(logp[ans_east[0]].item()), float(logp[ans_west[0]].item()), float(obs["max_beta"])

    e_east, e_west, beta_fact = _score_first_token(teach_east)
    w_east, w_west, _ = _score_first_token(teach_west)
    _, _, beta_hyp = _score_first_token(teach_hyp)

    assert e_east > e_west, f"east branch failed: east={e_east}, west={e_west}"
    assert w_west > w_east, f"west branch failed: east={w_east}, west={w_west}"
    assert beta_hyp < beta_fact


def test_offline_consolidation_anti_resurfacing_and_cold_subprocess(tmp_path: Path):
    """Full continual-correction proof: chat correction -> OfflineConsolidator -> isolated cold subprocess."""
    torch.manual_seed(223)
    tok = ByteBPETokenizer(regex_version="v2")
    cfg = SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size, n_steps=4, page_size=32, init_pages=2, max_pages=5, writable_slots=8)
    model = AdharaSRG(cfg)

    prior_turns = [
        ("blue gate", "east"),
        ("lin gate", "east"),
        ("yellow gate", "south"),
    ]
    prior_stream_ids: list[int] = []
    for q, a in prior_turns * 6:
        prior_stream_ids.extend(tok.encode_chat_turn(q, a, add_bos=True, add_eos=True))
    stream = torch.tensor(prior_stream_ids, dtype=torch.long)

    train_with_expansion(
        model,
        stream,
        ExpansionTrainConfig(steps=60, batch_size=2, seq_len=36, lr=5e-3, warmup_steps=5, device="cpu", dtype="fp32", seed=5),
    )

    model.eval()
    assert "east" in model.reply(tok, "blue gate", max_new_tokens=8, temperature=0.0, allow_write=False)["reply"]
    assert "east" in model.reply(tok, "lin gate", max_new_tokens=8, temperature=0.0, allow_write=False)["reply"]
    assert "south" in model.reply(tok, "yellow gate", max_new_tokens=8, temperature=0.0, allow_write=False)["reply"]

    baseline_slot_snap = model.unit_pool.snapshot_writable_slots()
    chat_obs = model.observe_user_turn(
        torch.tensor([[BOS_ID, *tok.encode("Correction: blue gate is now west, not east.", allow_special=False)]], dtype=torch.long),
        allow_write=True,
        differentiable=False,
        commit=True,
        force_write_scale=2.0,
    )
    touched_ids = list(chat_obs["candidate"].keys())
    assert touched_ids

    p0_v_before = model.unit_pool.pages[0].V.detach().clone()

    correction_pairs = [
        (tok.encode_chat_turn("blue gate", ai_text=None, add_bos=True, add_eos=False), tok.encode("west", allow_special=False) + [EOS_ID]),
        (tok.encode_chat_turn("lin gate", ai_text=None, add_bos=True, add_eos=False), tok.encode("west", allow_special=False) + [EOS_ID]),
    ]
    retention_pairs = [
        (tok.encode_chat_turn("yellow gate", ai_text=None, add_bos=True, add_eos=False), tok.encode("south", allow_special=False) + [EOS_ID]),
    ]
    consolidator = OfflineConsolidator(
        lr=1e-2,
        steps=80,
        target_correction_loss=0.05,
        retention_weight=1.0,
        max_retention_degradation=0.15,
        split_top_locked=None,
    )
    crep = consolidator.consolidate(
        model,
        correction_pairs,
        retention_pairs=retention_pairs,
        baseline_slot_snap=baseline_slot_snap,
        touched_slot_ids=touched_ids,
        promote_slots=True,
        replenish_slots=True,
    )
    assert crep.accepted, crep
    assert crep.post_correction_loss < crep.pre_correction_loss
    assert len(crep.promoted_slots) >= 1
    assert len(crep.replenished_slots) == len(crep.promoted_slots)
    assert len(crep.split_children) >= 1

    p0_v_after = model.unit_pool.pages[0].V.detach()
    unchanged = int(((p0_v_before - p0_v_after).abs().amax(dim=(1, 2)) == 0.0).sum().item())
    assert unchanged == cfg.page_size

    # Zero out ALL remaining fresh writable slots (anti-resurfacing stress test)
    with torch.no_grad():
        for gid in model.unit_pool.writable_slot_ids().tolist():
            p_i, l_i = divmod(gid, cfg.page_size)
            pg = model.unit_pool.pages[p_i]
            if pg.V is not None and pg.E is not None:
                pg.V.data[l_i].zero_()
                pg.E.data[l_i].zero_()

    export_dir = model.save_checkpoint(tmp_path / "srg_portable", tok)
    assert sorted(p.name for p in export_dir.iterdir()) == ["config.json", "model.pt", "tokenizer.json"]

    cold_results = cold_subprocess_eval(export_dir, ["blue gate", "lin gate", "yellow gate"], max_new_tokens=8)
    by_prompt = {item["prompt"]: item["reply"] for item in cold_results}
    assert "west" in by_prompt["blue gate"] and "east" not in by_prompt["blue gate"], by_prompt
    assert "west" in by_prompt["lin gate"] and "east" not in by_prompt["lin gate"], by_prompt
    assert "south" in by_prompt["yellow gate"], by_prompt


def test_retention_guard_atomic_rollback():
    """Verify OfflineConsolidator atomically rolls back all weights and page count if RetentionGuard triggers."""
    torch.manual_seed(229)
    tok = ByteBPETokenizer(regex_version="v2")
    cfg = SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size, n_steps=4, page_size=32, init_pages=2, writable_slots=8)
    model = AdharaSRG(cfg)
    model.eval()

    x_probe = torch.tensor([tok.encode("probe", add_bos=True)], dtype=torch.long)
    with torch.no_grad():
        pre_logits = model(x_probe, update_stats=False)["logits"].clone()
    pre_pages = model.unit_pool.num_pages

    corr = [(tok.encode_chat_turn("a", ai_text=None), tok.encode("x") + [EOS_ID])]
    ret = [(tok.encode_chat_turn("b", ai_text=None), tok.encode("y") + [EOS_ID])]

    consolidator = OfflineConsolidator(
        lr=5e-3,
        steps=5,
        retention_weight=0.0,
        max_retention_degradation=-1e6,
        split_top_locked=4,
    )
    crep = consolidator.consolidate(model, corr, retention_pairs=ret)
    assert not crep.accepted
    assert "rollback" in crep.reason
    assert model.unit_pool.num_pages == pre_pages
    with torch.no_grad():
        post_logits = model(x_probe, update_stats=False)["logits"]
    assert torch.equal(pre_logits, post_logits)


def test_runtime_fastapi_and_tokenizer_roundtrip(tmp_path: Path):
    """Verify scratch ByteBPETokenizer lossless UTF-8 roundtrip and history-free FastAPI runtime."""
    texts = [
        "Adhara-SRG learns without regex or lookup tables.",
        "def fib(n): return n if n < 2 else fib(n - 1) + fib(n - 2)",
    ] * 6
    tok = ByteBPETokenizer.train_from_texts(texts, vocab_size=340, min_frequency=2, regex_version="v2")
    for sample in [
        "Hello Adhara-SRG! 1234567890",
        "Bonjour! \u4f60\u597d\u4e16\u754c \U0001f680",
        "def add(x, y): return x + y",
    ]:
        assert tok.decode(tok.encode(sample)) == sample

    cfg = SRGConfig.from_preset("tiny", vocab_size=tok.vocab_size, n_steps=4)
    model = AdharaSRG(cfg)
    save_dir = model.save_checkpoint(tmp_path / "serve_srg", tok)
    runtime = SRGRuntime.from_dir(save_dir, device="cpu")
    client = TestClient(create_app(runtime))

    st = client.get("/api/status")
    assert st.status_code == 200
    assert st.json()["anatomy"]["passed"] is True

    ch = client.post("/api/chat", json={"message": "hello", "max_new_tokens": 6, "allow_write": False})
    assert ch.status_code == 200
    assert "reply" in ch.json()
