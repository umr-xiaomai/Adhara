"""Numerics, mutation boundaries and serving invariants of the paged path."""
import copy

import pytest
import torch
from fastapi.testclient import TestClient
from torch.nn import functional as F

from adhara_core import AdharaSRG, ByteBPETokenizer, OfflineUpdater, SRGConfig
from adhara_core import updater as edits
from adhara_core.contextual import prefix_pool, unit
from adhara_core.serve import ChatRequest, SRGRuntime, create_app
from scripts.bench_paged import calibration
from scripts.multi_rel import clear_slots, families
from scripts.transfer_eval import clean_load


def paged(**args):
    torch.manual_seed(901)
    cfg = dict(vocab_size=ByteBPETokenizer().vocab_size, contextual_routing=True, n_steps=2, unit_rank=4,
               init_pages=1, page_size=16, writable_slots=2, span_top_k=2, n_attn_ops=1,
               n_delta_ops=1, top_k_seq_ops=2, top_k_units=4)
    cfg.update(args)
    model = AdharaSRG(SRGConfig.from_preset("tiny", **cfg))
    clear_slots(model)
    return model.eval()


def reference(scores, features, docs):
    valid = (docs[:, :, None] == docs[:, None, :]).tril()
    logits = scores.squeeze(-1)[:, None, :].masked_fill(~valid, -torch.inf)
    return unit(logits.softmax(-1) @ features)


@pytest.mark.parametrize("length", [1, 2, 17, 64, 129])
def test_segmented_prefix_values_gradients_and_continuation(length):
    torch.manual_seed(991)
    x = torch.randn(3, length, 21, requires_grad=True)
    s = (7 * torch.randn(3, length, 1)).requires_grad_()
    docs = (torch.rand(3, length) < 0.1).long().cumsum(1)
    actual, _ = prefix_pool(s, x, docs)
    expected = reference(s, x, docs)
    assert (actual - expected).abs().max() < 1e-5
    scale = torch.randn_like(actual)
    # The singleton scan returns x directly, so the score's derivative is zero.
    left = torch.autograd.grad((actual * scale).sum(), (s, x), materialize_grads=True)
    right = torch.autograd.grad((expected * scale).sum(), (s, x))
    for a, b in zip(left, right):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=2e-5)
    pieces, state = [], None
    for start in range(0, length, 7):
        block = slice(start, start + 7)
        y, state = prefix_pool(s[:, block], x[:, block], docs[:, block], state)
        assert all(t.shape[1] == 1 for t in state)
        pieces.append(y)
    assert (torch.cat(pieces, 1) - expected).abs().max() < 1e-5


def test_paged_only_gradients_and_checkpoint(tmp_path):
    model = paged()
    assert model.contextual.transition is None
    assert model.parameter_report()["total_params"] == sum(t.numel() for t in model.parameters())
    ids = torch.tensor([[1, 20, 33, 6, 97]])
    out = model(ids, targets=ids, record_trace=True)
    assert out["trace"]["span_unit_tensor"].shape == (2, 1, 5, 2)
    out["loss"].backward()
    span = model.unit_pool.pages[0].span
    assert all(w.grad is not None and w.grad.abs().sum() > 0 for w in (span.keys, span.values))
    assert any(p.grad is not None and p.grad.abs().sum() for p in model.sequence_ops.parameters())
    assert model.unit_pool.grow_page(n_split=2)["num_pages"] == 2
    pool = model.unit_pool
    pool.pages[0].freeze_page_int8()
    model.bfloat16()
    assert span.scales.dtype == torch.float32
    model.float()
    model.save_checkpoint(tmp_path, ByteBPETokenizer())
    cold, _ = clean_load(tmp_path)
    assert cold.unit_pool.pages[0].span.values is None
    torch.testing.assert_close(cold(ids)["logits"], model(ids)["logits"])
    pool.pages[0].unfreeze_page()
    assert span.values is not None


def test_bounded_key_search_page_growth_and_cache_invalidation():
    m = paged(init_pages=3, page_size=64, span_search_bands=4)
    pool = m.unit_pool
    assert pool.span_probe_count == 512 + 2 * pool.unit_rank
    keys = torch.stack([p.span.keys[0, 0].detach() for p in pool.pages])
    ids, h = pool.span_features(keys)
    assert ids[:, 0].tolist() == [0, 64, 128]
    torch.testing.assert_close(h.sum((1, 2)), torch.ones(3))
    pool.read_spans(keys).sum().backward()
    assert all(p.span.keys.grad is not None for p in pool.pages)
    assert pool.grow_page(n_split=1)["num_pages"] == 4
    assert pool.span_probe_count == 520
    with torch.no_grad():
        for page in pool.pages:
            page.span.keys.zero_()
    assert pool.read_spans(keys).count_nonzero() == 0
    candidate = pool.span_candidate(keys[0], torch.ones(m.config.span_width, m.d_model))
    assert pool.commit_slot_candidate(candidate) == 1
    assert pool.read_spans(keys[:1]).sum() > 0
    assert pool.read_spans(keys[:1], locked_only=True).count_nonzero() == 0
    with pytest.raises(ValueError):
        pool.pages[2].freeze_page_int8()


def test_training_only_calibration_and_blocks(monkeypatch):
    m, tok = paged(), ByteBPETokenizer()
    train, held = families(47, 50)
    blocks = OfflineUpdater.estimate_span_precision(m, [[1, 27], [1, 20, 30]], batch_size=1)
    assert blocks.shape == (16, 4, 4)
    assert torch.linalg.eigvalsh(blocks).min() > 0
    assert not any("precision" in k for k in m.state_dict())
    monkeypatch.setattr(OfflineUpdater, "estimate_span_precision", lambda model, prompts: prompts)
    assert calibration(m, tok, train, held) == [tok.encode_chat_turn(q) for f in train for q, _ in f.premises()]
    with pytest.raises(ValueError):
        calibration(m, tok, train + held[:1], held)
    m.unit_pool.grow_page(n_split=1)
    features = torch.zeros(1, 32, 4)
    features[0, 16, 0] = 1
    change = torch.randn(1, 5, m.d_model)
    new = m.unit_pool.pages[1].span.values
    before = new.detach().clone()
    OfflineUpdater(span_precision=blocks)._apply_blocks(m, features, change)
    torch.testing.assert_close((new - before)[0, 0], change.flatten(), atol=1e-4, rtol=1e-4)
    snap = copy.deepcopy(m.state_dict())
    with pytest.raises(ValueError):
        OfflineUpdater(span_precision=blocks[0]).update(m, [([1, 22], [8, 2])])
    assert all(torch.equal(v, snap[k]) for k, v in m.state_dict().items())


def test_individual_probe_blocks_cancellation(monkeypatch):
    m = paged()
    snap = copy.deepcopy(m.state_dict())
    losses = iter((1., 0.2, 0.2))
    probes = iter(([1., 1.], [1.4, 0.6], [1.4, 0.6]))
    monkeypatch.setattr(edits, "_eval_sequence_loss", lambda *args: next(losses))
    monkeypatch.setattr(edits, "_guard_losses", lambda *args: (1., torch.tensor(next(probes))))
    report = OfflineUpdater(max_single_probe_degradation=0.25).update(
        m, [([1, 22], [8, 2])], retention_val_pairs=[([1, 23], [9]), ([1, 24], [7])])
    assert not report.accepted and report.reason == "single_probe_guard_rollback"
    assert report.retention_delta == 0 and report.worst_probe_delta == pytest.approx(0.4)
    assert all(torch.equal(v, snap[k]) for k, v in m.state_dict().items())


def test_session_carries_only_recurrent_state_no_parameter_update():
    m = paged()
    rt = SRGRuntime(m, ByteBPETokenizer(), session_capacity=2)
    snap = copy.deepcopy(m.state_dict())

    def turn(name, text, reset=False):
        rt.reply(ChatRequest(message=text, session_id=name, reset_session=reset,
                             allow_write=False, max_new_tokens=1))
        state = rt.sessions[name]
        assert list(state) == ["matrices"]
        matrices = [x for step in state["matrices"] for x in step]
        assert all(x.ndim == 4 and not x.requires_grad for x in matrices)
        return torch.cat([x.flatten() for x in matrices])

    turn("a", "One")
    fresh = turn("b", "Two")
    continued = turn("a", "Two")
    assert not torch.equal(fresh, continued) and fresh.numel() == continued.numel()
    torch.testing.assert_close(turn("a", "Two", True), fresh)
    turn("c", "Three")
    assert list(rt.sessions) == ["a", "c"]
    assert all(torch.equal(v, snap[k]) for k, v in m.state_dict().items())
    assert rt.offline.buffer.counts() == {"candidates": 0, "confirmed": 0}


def test_autonomous_publication_is_weight_only_and_clears_session(tmp_path):
    m, tok = paged(), ByteBPETokenizer()
    m.online_write_trained = True
    pool = m.unit_pool
    path = tmp_path / "out"
    runtime = SRGRuntime(m, tok, session_capacity=1, checkpoint_dir=path)
    runtime.reply(ChatRequest(message="Hello", allow_write=False, session_id="test", max_new_tokens=1))
    with TestClient(create_app(runtime)) as client:
        endpoint = "/v1/update/run?autonomous=true"
        assert client.post(endpoint).json()["reason"] == "no_slot_proposals"
        key = pool.pages[0].span.keys[1, 2].detach().clone()
        target = F.normalize(torch.randn(5, m.d_model), dim=-1)
        pool.commit_slot_candidate(pool.span_candidate(key, target))
        snapshot = pool.snapshot_writable_slots()
        pool.clear_span_slots()
        pool.restore_writable_slots(snapshot)
        result = client.post(endpoint).json()
        assert result["accepted"] and not runtime.sessions
    cold, _ = clean_load(path)
    torch.testing.assert_close(cold.unit_pool.read_spans(key[None])[0], target, atol=1e-4, rtol=1e-4)
    assert runtime.offline.buffer.counts()["confirmed"] == 0


def test_idle_autonomous_publication_requires_opt_in(tmp_path, monkeypatch):
    import threading
    from adhara_core import serve

    m, tok = paged(), ByteBPETokenizer()
    with pytest.raises(ValueError):
        SRGRuntime(m, tok, auto_consolidate=True)
    m.online_write_trained = True
    pool = m.unit_pool
    path = tmp_path / "published"
    event = threading.Event()
    original = serve.publish

    def signal(*args):
        original(*args)
        event.set()

    monkeypatch.setattr(serve, "publish", signal)
    rt = SRGRuntime(m, tok, auto_consolidate=True, checkpoint_dir=path, auto_update_interval=0.05)
    key = pool.pages[0].span.keys[2, 1].detach().clone()
    target = F.normalize(torch.randn(5, m.d_model), dim=-1)
    pool.commit_slot_candidate(pool.span_candidate(key, target))
    with TestClient(create_app(rt)):
        assert event.wait(15)
    assert rt.offline.last_result["accepted"]
    cold, _ = clean_load(path)
    torch.testing.assert_close(cold.unit_pool.read_spans(key[None])[0], target, atol=1e-4, rtol=1e-4)


def test_empty_and_unaligned_proposals_never_modify_locked_weights():
    m = paged()
    update, pool = OfflineUpdater(), m.unit_pool
    m.online_write_trained = True
    key = F.normalize(torch.randn(m.config.span_dim), dim=0)
    proposal = pool.span_candidate(key, torch.randn(m.config.span_width, m.d_model))
    pool.commit_slot_candidate(proposal)
    before = copy.deepcopy(m.state_dict())
    assert update.consolidate_slots(m)["reason"] == "uncertain_slot_address"
    assert all(torch.equal(v, before[k]) for k, v in m.state_dict().items())


def test_wide_address_is_continuous_and_avoids_dense_binding():
    m = paged(d_model=256, role_rank=8)
    x = torch.tensor([[1, 8, 45, 98]])
    full = m(x, return_hidden=True, record_trace=True)
    assert full["addresses"].shape == (1, 4, 2, 136)
    cut = m(x, return_hidden=True, ablate_feedback=True)
    assert not cut["span_steps"][:, :, 1].count_nonzero()
    assert full["span_steps"][:, :, 1].count_nonzero()
    assert not torch.allclose(cut["logits"], full["logits"])
    with pytest.raises(ValueError):
        paged(span_top_k=16)
    with pytest.raises(ValueError):
        paged(span_interaction=1.)



def test_autonomous_guard_rejection_preserves_live_state(tmp_path, monkeypatch):
    from adhara_core import serve
    m = paged()
    m.online_write_trained = True
    path = tmp_path / "rejected"
    rt = SRGRuntime(m, ByteBPETokenizer(), checkpoint_dir=path,
                    retention=(serve.Feedback(question="Known?", answer="Yes"),))
    pool = m.unit_pool
    key = pool.pages[0].span.keys[1, 2].detach().clone()
    target = F.normalize(torch.randn(5, m.d_model), dim=-1)
    pool.commit_slot_candidate(pool.span_candidate(key, target))
    answers = iter((True, False))
    monkeypatch.setattr(serve, "_correct", lambda *args: next(answers))
    original = copy.deepcopy(m.state_dict())
    result = rt.offline.run(autonomous=True)
    assert result == {"accepted": False, "reason": "retention_decode_failed"}
    assert not path.exists() and rt.revision == 0
    assert all(torch.equal(v, original[k]) for k, v in rt.model.state_dict().items())


def test_long_prefix_and_paged_checkpoint_on_available_device(tmp_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    length = 2048
    s = torch.randn(1, length, 1, device=device)
    x = torch.randn(1, length, 16, device=device)
    docs = (torch.arange(length, device=device)[None] // 347)
    with torch.no_grad():
        y, cache = prefix_pool(s, x, docs)
        assert (y - reference(s, x, docs)).abs().max() < 1e-5
        assert sum(t.numel() for t in cache) == 18
        m = paged().to(device)
        ids = torch.tensor([[1, 33, 8, 11]], device=device)
        logits = m(ids)["logits"]
        m.save_checkpoint(tmp_path, ByteBPETokenizer())
        restored, _ = clean_load(tmp_path, device)
        torch.testing.assert_close(restored(ids)["logits"], logits)
