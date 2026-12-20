"""End-to-end Dual-State writable-slot updates, OfflineUpdater anti-resurfacing, and cold-process tests."""

from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
from fastapi.testclient import TestClient

from adhara_core.audit import cold_subprocess_eval
from adhara_core.config import BOS_ID, EOS_ID, SRGConfig
from adhara_core.updater import OfflineUpdater
from adhara_core.model import AdharaSRG
from adhara_core.serve import ChatRequest, SRGRuntime, create_app
from adhara_core import updater as update_module
from adhara_core.tokenizer import ByteBPETokenizer
from adhara_core.trainer import (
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
    assert model.online_write_trained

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


def test_offline_update_anti_resurfacing_and_cold_subprocess(tmp_path: Path):
    """Supervised two-answer edit and cold reload. Neither edited prompt tests transfer."""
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
    protection = [
        (tok.encode_chat_turn("yellow pass gate", ai_text=None), tok.encode("south", allow_special=False) + [EOS_ID]),
    ]
    updater = OfflineUpdater(
        lr=1e-2,
        steps=80,
        target_correction_loss=0.05,
        retention_weight=1.0,
        max_retention_degradation=0.15,
        split_top_locked=None,
    )
    urep = updater.update(
        model,
        correction_pairs,
        retention_train_pairs=protection,
        retention_val_pairs=retention_pairs,
        baseline_slot_snap=baseline_slot_snap,
        touched_slot_ids=touched_ids,
        promote_slots=True,
        replenish_slots=True,
    )
    assert urep.accepted, urep
    assert urep.post_correction_loss < urep.pre_correction_loss
    assert len(urep.promoted_slots) >= 1
    assert len(urep.replenished_slots) == len(urep.promoted_slots)
    assert len(urep.split_children) >= 1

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
    """Verify OfflineUpdater atomically rolls back all weights and page count if RetentionGuard triggers."""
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

    updater = OfflineUpdater(
        lr=5e-3,
        steps=5,
        retention_weight=0.0,
        max_retention_degradation=-1e6,
        split_top_locked=4,
    )
    urep = updater.update(model, corr, retention_pairs=ret)
    assert not urep.accepted
    assert "rollback" in urep.reason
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


def _update_case():
    torch.manual_seed(555)
    model = AdharaSRG(SRGConfig.from_preset("tiny", n_steps=2))
    model.sequence_ops.op_keys.requires_grad_(False)
    model.eval()
    return model, [([1, 23, 4], [34, 2])], [([1, 24, 4], [35, 2])]


def _assert_restored(model, before):
    assert before.keys() == model.state_dict().keys()
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert not model.training
    assert not model.sequence_ops.op_keys.requires_grad
    assert model.unit_pool.pages[0].k_in.requires_grad
    assert not any(p._backward_hooks for p in model.parameters())


@pytest.mark.parametrize("legacy", [True, False])
def test_validation_is_never_optimized(monkeypatch, legacy):
    model, corr, val = _update_case()
    train = [([1, 25, 4], [36, 2])]
    calls = []
    original = update_module._sequence_loss

    def record(m, pairs, device):
        calls.append((pairs, torch.is_grad_enabled()))
        return original(m, pairs, device)

    monkeypatch.setattr(update_module, "_sequence_loss", record)
    kwargs = {"retention_pairs": val} if legacy else {"retention_val_pairs": val, "retention_train_pairs": train}
    updater = OfflineUpdater(steps=1)
    updater.update(model, corr, **kwargs)
    assert calls.count((val, False)) == 3
    assert (val, True) not in calls
    assert (corr, True) in calls
    assert ((train, True) in calls) == (not legacy)
    with pytest.raises(ValueError):
        updater.update(model, corr, retention_train_pairs=val, retention_val_pairs=val)


def test_no_improvement_fully_rolls_back():
    model, corr, _ = _update_case()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    report = OfflineUpdater(steps=2, min_correction_improvement=100).update(model, corr)
    assert not report.accepted and report.reason == "no_correction_improvement_rollback"
    _assert_restored(model, before)


@pytest.mark.parametrize("live_conflict", ["correction", "validation"])
@pytest.mark.parametrize("promote", [True, False])
def test_restoring_remaining_writes_requires_live_acceptance(monkeypatch, live_conflict, promote):
    model, corr, val = _update_case()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    seen = []

    def measured(m, pairs, device):
        slots = m.unit_pool.snapshot_writable_slots()
        muted = all(not bool(w["V"].count_nonzero()) for w in slots.values())
        seen.append(muted)
        if len(seen) <= 2:
            return 2.0
        if not muted and (pairs == corr) == (live_conflict == "correction"):
            return 3.0
        return 1.0

    monkeypatch.setattr(update_module, "_eval_sequence_loss", measured)
    result = OfflineUpdater(steps=1).update(model, corr, retention_val_pairs=val, promote_slots=promote)
    assert seen == [False, False, True, True, False, False]
    assert not result.accepted
    assert result.reason == ("no_correction_improvement_rollback" if live_conflict == "correction"
                             else "retention_guard_rollback")
    _assert_restored(model, before)


def test_exception_after_optimizer_step_restores_everything(monkeypatch):
    model, corr, _ = _update_case()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    step = torch.optim.AdamW.step

    def crash(opt, *args, **kwargs):
        step(opt, *args, **kwargs)
        assert model.unit_pool.num_pages > model.config.init_pages
        raise RuntimeError("injected optimizer failure")

    monkeypatch.setattr(torch.optim.AdamW, "step", crash)
    with pytest.raises(RuntimeError) as exc:
        OfflineUpdater(steps=2).update(model, corr)
    assert "injected" in str(exc.value)
    assert model.unit_pool.num_pages == model.config.init_pages
    _assert_restored(model, before)


def test_runtime_untrained_write_guard_and_legacy_metadata(tmp_path, capsys):
    model, _, _ = _update_case()
    tok = ByteBPETokenizer()
    path = model.save_checkpoint(tmp_path / "model", tok)
    runtime = SRGRuntime.from_dir(path, device="cpu")
    request = ChatRequest(message="A new message.", allow_write=True, max_new_tokens=1)
    assert not runtime.status()["online_write_enabled"]
    assert runtime.chat(request)["wrote_slots"] == 0
    assert "--force-online-write" in capsys.readouterr().err
    assert model.reply(tok, request.message, max_new_tokens=1)["wrote_slots"] == 0
    forced = SRGRuntime.from_dir(path, device="cpu", force_online_write=True)
    assert forced.chat(request)["wrote_slots"] > 0
    request.allow_write = False
    assert forced.chat(request)["wrote_slots"] == 0
    payload = torch.load(path / "model.pt", weights_only=True)
    assert payload.pop("online_write_trained") is False
    torch.save(payload, path / "model.pt")
    assert not SRGRuntime.from_dir(path, device="cpu").online_write_enabled
    payload["num_pages"] = model.config.max_pages + 1
    torch.save(payload, path / "model.pt")
    with pytest.raises(ValueError):
        AdharaSRG.load_checkpoint(path)


def test_main_two_stage_smoke(tmp_path):
    corpus = tmp_path / "training.txt"
    corpus.write_text("Earth has one moon.\n\nMars has two moons.", encoding="utf-8")
    path = tmp_path / "model"
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_srg.py"
    run = subprocess.run([
        sys.executable, "-B", str(script), "--corpus", str(corpus), "--preset", "tiny",
        "--steps", "2", "--meta-steps", "2", "--seq-len", "16", "--batch-size", "2",
        "--grad-ckpt", "--device", "cpu", "--out-dir", str(path),
    ], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    summary = json.loads(run.stdout)
    assert summary["stage"] == "all" and summary["meta"]["write_head_steps"] > 0
    assert summary["online_write_trained"] and "final_loss" in summary
    runtime = SRGRuntime.from_dir(path, device="cpu")
    assert runtime.model.online_write_trained and runtime.online_write_enabled
    assert runtime.chat(ChatRequest(message="Earth", max_new_tokens=1))["wrote_slots"] > 0
    assert sorted(p.name for p in path.iterdir()) == ["config.json", "model.pt", "tokenizer.json"]


def test_separate_meta_entry_and_invalid_training_guard(tmp_path, capsys):
    from scripts.train_srg import main

    corpus = tmp_path / "input.txt"
    corpus.write_text("A new project.\n\nAnother example.", encoding="utf-8")
    episodes = tmp_path / "episodes.jsonl"
    episodes.write_text(json.dumps(dict(teach="A label is Q", query="Label?", answer="Q")) + "\n",
                        encoding="utf-8")
    base, updated = tmp_path / "base", tmp_path / "updated"
    main(["--preset", "tiny", "--stage", "pretrain", "--corpus", str(corpus), "--out-dir", str(base),
          "--steps", "1", "--batch-size", "1", "--seq-len", "12", "--device", "cpu"])
    assert not json.loads(capsys.readouterr().out)["online_write_trained"]
    previous, _ = AdharaSRG.load_checkpoint(base)
    assert not previous.online_write_trained
    with pytest.raises(ValueError):
        train_episodic_correction_meta(previous, [EpisodicMetaSample([1, 23], [1, 4], [34, 2])], steps=0)
    assert not previous.online_write_trained
    main(["--stage", "meta", "--model-dir", str(base), "--out-dir", str(updated),
          "--meta-file", str(episodes), "--meta-steps", "2", "--batch-size", "1", "--device", "cpu"])
    summary = json.loads(capsys.readouterr().out)
    assert summary["meta_source"] == "explicit_episodes"
    current, _ = AdharaSRG.load_checkpoint(updated)
    assert current.online_write_trained
    assert not torch.equal(current.write_head.value_proj.weight, previous.write_head.value_proj.weight)


@pytest.mark.parametrize("operation", ["promotion", "recycling"])
def test_exception_outside_optimizer_restores_state(monkeypatch, operation):
    model, corr, _ = _update_case()
    model.train()
    model.sequence_ops.eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    method = "promote_slots" if operation == "promotion" else "recycle_unused_units"
    original = getattr(model.unit_pool, method)

    def crash(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("interrupted update")

    monkeypatch.setattr(model.unit_pool, method, crash)
    with pytest.raises(RuntimeError):
        OfflineUpdater(steps=1, enable_recycling=True).update(model, corr)
    assert model.training and not model.sequence_ops.training
    assert model.state_dict().keys() == before.keys()
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
