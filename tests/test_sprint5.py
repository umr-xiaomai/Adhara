"""Invariant checks for inference, editing, joint evaluation and held-out skills."""
import copy
from dataclasses import replace

import pytest
import torch

from adhara_core import AdharaSRG, OfflineUpdater, SRGConfig
from adhara_core.sequence_ops import LatentAttnOp, build_text_pos_coords
from scripts.bench_collisions import compress
from scripts.bench_skill_learning import curriculum, cycles, run
from scripts.bench_span_index import benchmark
from scripts.multi_rel import clear_slots
from scripts.summarize_joint import compare, gates


def paged(vocab_size=512):
    torch.manual_seed(12)
    model = AdharaSRG(SRGConfig.from_preset(
        "tiny", vocab_size=vocab_size, n_steps=2, unit_rank=4, init_pages=1, page_size=16, writable_slots=2,
        top_k_units=4, contextual_routing=True, gated_context=True, span_content_dim=64, span_top_k=2))
    clear_slots(model)
    return model.eval()


def test_zero_initial_paged_logits():
    model = paged()
    x = torch.randint(0, 100, (2, 31))
    reference = copy.deepcopy(model)
    reference.contextual = None
    actual = model(x, targets=x)
    torch.testing.assert_close(actual["logits"], reference(x)["logits"], rtol=0, atol=0)
    actual["loss"].backward()
    assert model.contextual.mix.grad[2].abs() > 0


@pytest.mark.parametrize("width", [16, 23])
def test_content_pool_deterministic_backward(width):
    from adhara_core.contextual import pool_content
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(2, 5, 64, requires_grad=True)
    ref = torch.nn.functional.adaptive_avg_pool1d(x, width)
    ref.sum().backward()
    y = x.detach().to(device).requires_grad_()
    old = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        out = pool_content(y, width)
        out.sum().backward()
        torch.testing.assert_close(out.cpu(), ref)
        torch.testing.assert_close(y.grad.cpu(), x.grad)
    finally:
        torch.use_deterministic_algorithms(old)


def test_competitive_read_is_neutral_when_silent_and_limits_competing_logits():
    model = paged()
    model.config.competitive_read = True
    logits = torch.randn(2, model.vocab_size)
    silent = torch.zeros(2, model.d_model)
    assert torch.equal(model._merge_span_logits(logits, silent), logits)
    fixed = silent.clone()
    fixed[:, 0] = 18.
    assert torch.equal(model._merge_span_logits(logits, fixed), model._merge_span_logits(-logits, fixed))


def test_context_variation_updates_only_the_writer():
    from adhara_core import EpisodicMetaSample, train_episodic_correction_meta
    model = paged()
    old = copy.deepcopy(model.state_dict())
    samples = [EpisodicMetaSample([1, 21, 22], [1, 41], [20, 22, 2], category="claim", boundary_token=21),
               EpisodicMetaSample([1, 11], [1, 41], [20, 22, 2], should_write=False, category="question")]
    report = train_episodic_correction_meta(
        model, samples, steps=3, batch_size=2, lr=0.002, writer_only=True,
        device_arg="cpu", boundary_pairs=[(21, 20), (23, 24)], vary_context=True)
    assert report["write_head_steps"] == 3 and model.online_write_trained
    changed = [name for name, t in model.state_dict().items() if not torch.equal(t, old[name])]
    assert changed and all(name.startswith("write_head.") for name in changed)


def test_reject_continuation_drift(monkeypatch):
    model = paged()
    model.online_write_trained = True
    pool = model.unit_pool
    key = pool.pages[0].span.keys[0, 0].detach()
    target = torch.randn(model.config.span_width, model.d_model)
    pool.commit_slot_candidate(pool.span_candidate(key, target))
    snapshot = copy.deepcopy(model.state_dict())
    calls = iter((1, 2))
    updater = OfflineUpdater()
    monkeypatch.setattr(updater, "_slot_continuation", lambda m, a: torch.tensor([next(calls)]))
    assert updater.consolidate_slots(model)["reason"] == "continuation_mismatch"
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in snapshot.items())


def test_page_budget_tracks_growth_and_reload(tmp_path):
    from adhara_core import ByteBPETokenizer
    cfg = SRGConfig.from_preset("verify_0.1b", unit_rank=12, n_steps=8, top_k_units=158,
                                contextual_routing=True, span_top_k=2, span_content_dim=64, balance_key_budget=True)
    assert (cfg.seats_for_pages(3), cfg.seats_for_pages(11)) == (158, 130)
    tok = ByteBPETokenizer(regex_version="v2")
    model = paged(tok.vocab_size)
    model.config.balance_key_budget = True
    model.unit_pool.grow_page(n_split=2)
    assert model.unit_pool.top_k < model.config.top_k_units
    model.save_checkpoint(tmp_path, tok)
    restored, _ = AdharaSRG.load_checkpoint(tmp_path)
    assert restored.unit_pool.top_k == model.unit_pool.top_k


def test_dense_collisions():
    model = paged()
    stats = compress(model, 8)
    assert stats["initial"] == 56 and stats["effective"] == 32 and stats["merged"]
    assert not model.unit_pool.pages[0].span.keys[8:].count_nonzero()


def test_index_recall():
    report = benchmark(64, 42, "cpu", queries=12, repeats=1)
    assert report["novel"]["topk"] >= 44 and report["nearby"]["top1"] == 12


def test_joint_thresholds_and_mismatched_hash(tmp_path):
    rows = [dict(seed=s, ppl=40., static=40., degradation=0, active_delta=0.01,
                 immediate_all=11, autonomous_all=10, explicit=49, implicit=50) for s in (42, 43, 44)]
    assert gates(rows)["passed"]
    rows[0].update(ppl=41., degradation=0.025)
    assert not gates(rows)["passed"]
    (tmp_path / "model.pt").write_bytes(b"other")
    (tmp_path / "tokenizer.json").write_text("{}")
    with pytest.raises(ValueError):
        compare(dict(checkpoint="wrong"), {}, {}, {}, tmp_path)


def test_joint_rejects_same_model_different_configuration(tmp_path):
    from scripts.bench_paged import artifact_digest, digest
    for name in ("model.pt", "config.json", "tokenizer.json"):
        (tmp_path / name).write_bytes(b"first")
    current = dict(seed=42, checkpoint=digest(tmp_path), artifact=artifact_digest(tmp_path))
    (tmp_path / "config.json").write_bytes(b"second")
    assert digest(tmp_path) == current["checkpoint"]
    with pytest.raises(ValueError) as error:
        compare(current, {}, current, current, tmp_path)
    assert "configuration" in str(error.value)


@pytest.mark.parametrize("summary", [0, 4])
def test_local_attention_causal_reset_and_cache(summary):
    torch.manual_seed(24)
    cfg = SRGConfig.from_preset("tiny", attention_window=8, summary_block=summary)
    op = LatentAttnOp(cfg, 0)
    x = torch.randn(2, 43, cfg.d_model)
    z = torch.randn(2, 43, cfg.d_kv_latent)
    pos = build_text_pos_coords(2, 43, device=x.device)
    docs = torch.arange(43).expand(2, -1) // 17
    y, _ = op(x, z, pos, pos, docs, docs)
    for t in (0, 12, 21, 33, 42):
        a, b = slice(t, t+1), slice(0, t+1)
        out, _ = op(x[:, a], z[:, b], pos[:, a], pos[:, b], docs[:, a], docs[:, b])
        torch.testing.assert_close(out, y[:, a], atol=1e-5, rtol=1e-5)
    z[:, :17] += 10
    z[:, 32:] += 10
    altered, _ = op(x, z, pos, pos, docs, docs)
    torch.testing.assert_close(altered[:, 17:32], y[:, 17:32], atol=1e-6, rtol=0)


def test_grouped_and_reference_gradients():
    torch.manual_seed(29)
    cfg = SRGConfig.from_preset("tiny", n_steps=2, init_pages=2, page_size=8, writable_slots=2, top_k_units=5)
    a = AdharaSRG(cfg)
    b = AdharaSRG(replace(cfg, fast_dispatch=True))
    b.load_state_dict(a.state_dict())
    x = torch.randint(0, 120, (2, 75))
    x[:, 41] = 1
    outputs = [m(x, targets=x, update_stats=False) for m in (a, b)]
    torch.testing.assert_close(outputs[0]["logits"], outputs[1]["logits"], atol=1e-5, rtol=1e-5)
    for out in outputs:
        out["loss"].backward()
    for p, q in zip(a.parameters(), b.parameters()):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)


def test_compact_indexed_span_reads_and_gradients():
    torch.manual_seed(81)
    cfg = SRGConfig.from_preset(
        "tiny", init_pages=2, page_size=32, writable_slots=4, top_k_units=3, unit_rank=8,
        contextual_routing=True, span_search_bands=1, span_top_k=2, span_content_dim=48)
    a = AdharaSRG(cfg)
    b = copy.deepcopy(a)
    b.config.fast_dispatch = True
    address = torch.randn(2, 40, cfg.span_dim)
    xs = [address.clone().requires_grad_() for _ in range(2)]
    outputs = [m.unit_pool.read_spans(x) for m, x in zip((a, b), xs)]
    torch.testing.assert_close(*outputs, atol=1e-6, rtol=1e-5)
    for out in outputs:
        out.square().sum().backward()
    torch.testing.assert_close(xs[0].grad, xs[1].grad, atol=1e-5, rtol=1e-5)
    for page_a, page_b in zip(a.unit_pool.pages, b.unit_pool.pages):
        for p, q in zip(page_a.span.parameters(), page_b.span.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-5)


def test_skill_split_and_smoke():
    a, b, c = curriculum(42)
    assert len(b) == 50 and len(c) >= 2
    for first, second in ((a, b), (a, c), (b, c)):
        assert {cycles(r["permutation"]) for r in first}.isdisjoint(cycles(r["permutation"]) for r in second)
    inputs = [q.split(" to ")[1] for r in a+b+c for q, _ in r["examples"]]
    assert len(set(inputs)) == len(inputs)
    report = run(42, "cpu", steps=2, updates=1, milestones=(0,), shots=(1,), test_size=2)
    trials = report["milestones"][0]["trials"]
    assert len(trials) == 4 and len({t["blind"]["pid"] for t in trials}) == 4


def test_conditional_programs_are_disjoint():
    splits = curriculum(42, "conditional")
    assert list(map(len, splits)) == [30, 50, 8]
    cases = [row for group in splits for row in group]
    assert len({row["name"] for row in cases}) == len(cases)
    digits = [q.split(" for ")[1] for row in cases for q, _ in row["examples"]]
    assert len(digits) == len(set(digits))


def test_shifted_residual_cache_and_boundaries():
    torch.manual_seed(11)
    cfg = SRGConfig.from_preset("tiny", n_steps=2, sequential_residual=True, residual_shift=True, attention_decay=True,
                                n_attn_ops=1, n_delta_ops=1, top_k_seq_ops=2)
    model = AdharaSRG(cfg).eval()
    x = torch.randint(8, 100, (2, 13))
    x[:, 6] = 1
    y = model(x)["logits"]
    pre = model(x[:, :5], use_cache=True)
    nxt = model(x[:, 5:], kv_cache=pre["kv_cache"], use_cache=True)
    torch.testing.assert_close(nxt["logits"], y[:, 5:], rtol=0, atol=1e-5)
    x[:, :6] = 17
    torch.testing.assert_close(model(x)["logits"][:, 6:], y[:, 6:], atol=1e-5, rtol=0)


def test_fast_statistics_cover_frozen_and_empty_pages():
    cfg = SRGConfig.from_preset("tiny", n_steps=2, init_pages=3, page_size=8,
                                top_k_units=4, writable_slots=2)
    model = AdharaSRG(cfg)
    model.unit_pool.pages[0].freeze_page_int8()
    model.unit_pool.pages[1].active_mask.zero_()
    other = copy.deepcopy(model)
    other.config.fast_dispatch = True
    x = torch.randint(8, 110, (2, 13))
    for item in (model, other):
        item.gradient_checkpointing = True
        item(x, targets=x)["loss"].backward()
        item._flush_pending_ckpt_stats()
    for a, b in zip(model.unit_pool.pages, other.unit_pool.pages):
        for field in ("usage_ema", "balance_bias", "variance_axis", "variance_ema"):
            torch.testing.assert_close(getattr(a, field), getattr(b, field), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("with_boundary", [False, True])
def test_short_window_bypass_and_delta_group_parity(with_boundary):
    torch.manual_seed(55)
    cfg = SRGConfig.from_preset(
        "tiny",
        n_steps=2,
        n_attn_ops=2,
        n_delta_ops=4,
        top_k_seq_ops=1,
        init_pages=3,
        page_size=8,
        writable_slots=2,
        top_k_units=8,
        attention_window=64,
        summary_block=8,
        delta_chunk_size=16,
        fast_dispatch=False,
    )
    ref = AdharaSRG(cfg)
    fast = AdharaSRG(replace(cfg, fast_dispatch=True))
    fast.load_state_dict(ref.state_dict())

    x = torch.randint(8, 120, (2, 40))
    if with_boundary:
        x[:, 19] = 1
    out_ref = ref(x, targets=x, update_stats=False)
    out_fast = fast(x, targets=x, update_stats=False)
    torch.testing.assert_close(out_ref["logits"], out_fast["logits"], atol=1e-5, rtol=1e-5)

    out_ref["loss"].backward()
    out_fast["loss"].backward()
    for p, q in zip(ref.parameters(), fast.parameters()):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)

    # Also verify prefill + cached decode equivalence under fast_dispatch (_delta_group prefill cache)
    ref.eval()
    fast.eval()
    with torch.no_grad():
        pre_r = ref(x[:, :24], use_cache=True)
        nxt_r = ref(x[:, 24:], kv_cache=pre_r["kv_cache"], use_cache=True)
        pre_f = fast(x[:, :24], use_cache=True)
        nxt_f = fast(x[:, 24:], kv_cache=pre_f["kv_cache"], use_cache=True)
        torch.testing.assert_close(pre_r["logits"], pre_f["logits"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(nxt_r["logits"], nxt_f["logits"], atol=1e-5, rtol=1e-5)

