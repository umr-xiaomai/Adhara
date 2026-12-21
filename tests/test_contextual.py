"""Causality, parameter locality and supervision boundaries for contextual routing."""

import copy
import random

import pytest
import torch

from adhara_core import AdharaSRG, BOS_ID, ByteBPETokenizer, EOS_ID, OfflineUpdater, SRGConfig
from scripts import multi_rel as bench
from scripts.transfer_eval import decode


def make_model(**kwargs):
    torch.manual_seed(19)
    return AdharaSRG(SRGConfig.from_preset(
        "tiny", contextual_routing=True, n_steps=2, top_k_seq_ops=2, **kwargs,
    ))


@pytest.mark.parametrize("bad", [{"aligned_routing": True}, {"tie_embeddings": False},
                                 {"span_width": 0}, {"role_rank": 0}])
def test_incompatible_configuration(bad):
    with pytest.raises(ValueError):
        make_model(**bad)


def test_contextual_backprop_and_parameter_count():
    x = torch.tensor([[BOS_ID, 87, 30, 101, 9], [BOS_ID, 17, 26, 42, 4]])
    plain = make_model()
    checked = copy.deepcopy(plain)
    checked.gradient_checkpointing = True
    for m in (plain, checked):
        assert m.parameter_report()["total_params"] == sum(p.numel() for p in m.parameters())
        out = m(x, targets=x, update_stats=False, return_hidden=True)
        out["ce_loss"].backward()
        assert m.aligned is None
        for part in (m.tok_emb, m.contextual.energy, m.contextual.role, m.contextual.transition,
                     m.contextual.context, m.sequence_ops, m.unit_pool, m.residual_core):
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in part.parameters())
    for a, b in zip(plain.parameters(), checked.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad)


@torch.no_grad()
def test_no_future_or_document_leaks_and_cache_equivalence():
    model = make_model().eval()
    ids = torch.tensor([[1, 21, 33, 1, 88, 8, 77, 41, 63, 44, 10]])
    full = model(ids, return_hidden=True, use_cache=True)
    prefix = model(ids[:, :5], use_cache=True)
    suffix = model(ids[:, 5:], use_cache=True, kv_cache=prefix["kv_cache"])
    expected = full["logits"]
    torch.testing.assert_close(prefix["logits"], expected[:, :5], rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(suffix["logits"], expected[:, 5:], rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(model(ids[:, 3:])["logits"], expected[:, 3:], rtol=2e-4, atol=2e-4)
    assert torch.count_nonzero(full["span_weights"][0, 3, 1:]) == 0
    assert full["kv_cache"]["route"][1][0].size(1) == model.config.span_width - 1
    tok = ByteBPETokenizer()
    prompts = ["two", "one", "other"]
    actual = decode(model, tok, prompts, max_tokens=4)["replies"]
    assert actual == {q: model.reply(tok, q, max_new_tokens=4, allow_write=False)["reply"] for q in prompts}


@torch.no_grad()
def test_feedback_ablation_is_distinct_from_transition_ablation():
    model = make_model().eval()
    ids = torch.tensor([[BOS_ID, 11, 22, 33, 4]])
    args = dict(record_trace=True, return_hidden=True, update_stats=False)
    full = model(ids, **args)
    cut = model(ids, ablate_feedback=True, **args)
    zero = model(ids, ablate_transitions=True, **args)
    torch.testing.assert_close(full["span_steps"][:, :, 0], cut["span_steps"][:, :, 0])
    assert not cut["span_steps"][:, :, 1].count_nonzero()
    assert not zero["span_steps"].count_nonzero()
    assert not torch.allclose(full["trace"]["route_tensor"][1], cut["trace"]["route_tensor"][1])
    assert not torch.allclose(full["logits"], cut["logits"])
    assert not torch.allclose(cut["logits"], zero["logits"])


def test_multitoken_edit_is_bounded_and_guarded():
    m = make_model(span_width=3).eval()
    bench.clear_slots(m)
    with torch.no_grad():
        m.contextual.strength.bias.fill_(3)
        m.contextual.energy.bias[0] = 5
    pairs = [([1, 32, 54, 4], [22, 34, 45, 50, EOS_ID]), ([1, 88, 9, 4], [92, 82, EOS_ID])]
    initial = copy.deepcopy(m.state_dict())
    refused = OfflineUpdater(min_correction_improvement=500).update(m, pairs)
    assert not refused.accepted
    assert all(torch.equal(v, initial[k]) for k, v in m.state_dict().items())
    report = OfflineUpdater().update(m, pairs)
    assert report.accepted and report.span_rank_bound == 3 and report.span_delta_norm > 0
    assert not report.promoted_slots and not report.split_children
    assert report.num_pages_after == m.config.init_pages
    for name, value in m.state_dict().items():
        if name == "contextual.transition.weight":
            assert torch.linalg.matrix_rank(value - initial[name], atol=1e-5) <= 3
        else:
            assert torch.equal(value, initial[name]), name


@pytest.mark.parametrize("n", [1, 5, 25, 50, 100])
def test_multirel_isolation_and_distinct_revisions(n):
    train, held = bench.families(42, n)
    atomic, composed = bench.supervision(train, held)
    train_people = {f.person for f in train}
    assert not train_people.intersection(f.person for f in held)
    assert len({f.attribute for f in train + held}) == len(train + held)
    assert len({f.value for f in train + held}) == len(train + held)
    questions = {q for q, _ in atomic + composed}
    for step in (25, 70, 97):
        support, queries = bench.sample_world(train, held, composed, random.Random(42), step, 100)
        assert all(q in {p for p, _ in atomic} for q, _ in support)
        assert all(q in {p for p, _ in composed} for q, _ in queries)
        held_prompts = {p: a for f in held for p, a in f.premises()}
        assert all(a == held_prompts[q] for q, a in support if q in held_prompts)
        assert all(a not in {f.value for f in held} for _, a in queries)
    for i in range(0, len(held), 3):
        triple = held[i:i + 3]
        assert len({f.person for f in triple}) == 1
        assert len({f.relation for f in triple}) == len({f.result for f in triple}) == 3
    for f in held:
        assert set(f.premises()).issubset(atomic)
        assert not any(q.startswith(f.person + " ") or f.attribute in q for q, _ in composed)
        assert all(f.questions()[k] not in questions for k in ("inference", "paraphrase"))
    repeat, stream = bench.revisions(held, 42, n)
    assert len({i for i, _ in stream}) == n
    assert all(i == 0 for i, _ in repeat) and len({held[0].value, *(a for _, a in repeat)}) == 4
    for i, a in stream + repeat:
        assert a != held[i].value and a in {g.value for g in held if g.result == held[i].result}
        q = held[i].questions()["direct"]
        assert held[i].person not in q and "through" not in q


def test_versions_and_conditional_retention():
    held = bench.families(42, 50)[1][:6]
    before = {q: f.attribute if k == "binding" else f.value for f in held for k, q in f.questions().items()}
    versions = {0: [held[0].value, "b", "c", "d"]}
    after = before.copy()
    for k, a in zip(("direct", "inference", "paraphrase"), ("d", "b", "c")):
        after[held[0].questions()[k]] = a
    after[held[1].questions()["inference"]] = "other"
    before[held[2].questions()["inference"]] = "mistake"
    metrics = bench.measure(held, versions, before, after)
    assert metrics["old_answer_rate"] == bench.rate([True, True, False])
    assert [v["hits"] for v in metrics["by_version"]] == [0, 1, 1]
    assert metrics["crosstalk"] == bench.rate([True, False, False])
    assert metrics["same_person_change"] == bench.rate([True, True, False, False])
    assert metrics["first_edit_retention"]["rate"] is None
    assert metrics["control_retention"]["total"] == 20


def test_meta_and_cold_publication_with_trained_writer(tmp_path):
    from argparse import Namespace
    from scripts.writer_eval import train_writer, utterances
    from adhara_core import cold_subprocess_eval
    from adhara_core.serve import ChatRequest, Feedback, SRGRuntime

    train, held = bench.families(42, 50)
    train, held = train[:12], held[:6]
    args = Namespace(seed=42, steps=32, device="cpu", meta_steps=6)
    model, tok, _ = bench.fit(args, train, held)
    assert tok.regex_version == "v2" and model.tok_emb.weight.requires_grad
    for page in model.unit_pool.pages:
        if page.writable_mask.any():
            for matrix in (page.U, page.G):
                assert matrix[page.writable_mask].abs().sum() > 0
    before = copy.deepcopy(model.state_dict())
    meta = train_writer(model, tok, train, args)
    assert meta["write_head_steps"] > 0 and model.online_write_trained
    assert meta["categories"] == dict.fromkeys(("statement", "correction", "hypothetical", "chat"), len(train))
    for k, v in model.state_dict().items():
        if not k.startswith("write_head."):
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)
    # Exercise the actual service from a cold portable checkpoint.
    model.save_checkpoint(tmp_path / "source", tok)
    probes = [f.premises()[1] for f in held[:2]]
    (q, old), (other, kept) = probes
    next_value = held[3].value
    rt = SRGRuntime.from_dir(tmp_path / "source", device="cpu", checkpoint_dir=tmp_path / "out",
                             retention=(Feedback(question=other, answer=kept),))
    assert rt.online_write_enabled and not rt.force_online_write
    for prompt, answer in ((q, old), (other, kept)):
        assert rt.reply(ChatRequest(message=prompt, max_new_tokens=6, allow_write=False))["reply"] == answer
    rt.chat(ChatRequest(message=utterances(held[0], next_value, 3)["correction"], max_new_tokens=2))
    assert rt.offline.buffer.counts()["confirmed"] == 0
    rt.feedback(Feedback(question=q, answer=next_value))
    result = rt.offline.run()
    assert result["accepted"], result
    cold = cold_subprocess_eval(tmp_path / "out", [q, other], max_new_tokens=6)
    assert [r["reply"] for r in cold] == [next_value, kept]


def test_blind_tracks_use_only_atomic_validation_and_count_rejections(tmp_path, monkeypatch):
    from adhara_core import UpdateReport

    _, held = bench.families(42, 50)
    plan = bench.revisions(held, 42, 5)[1]
    pairs = [(held[i].questions()["direct"], value) for i, value in plan]
    tok = ByteBPETokenizer()
    model = make_model()
    before = {q: "" for f in held for q in f.questions().values()}

    for track in ("A", "B"):
        history = dict(p for f in held for p in f.premises())
        calls = []

        def update(self, model, corrections, *, retention_val_pairs):
            question, value = pairs[len(calls)]
            assert corrections == [bench.pair_ids(tok, question, value)]
            if track == "A":
                assert retention_val_pairs is None
            else:
                assert retention_val_pairs == [bench.pair_ids(tok, q, a) for q, a in history.items() if q != question]
            accepted = len(calls) != 1
            if accepted:
                history[question] = value
            calls.append(accepted)
            return UpdateReport(accepted, "test", 1, 0, 0, 0, 0, [], [], [], 0, 2, 0)

        def cold(folder, prompts, trace):
            assert set(prompts) == set(before)
            assert set(p.name for p in folder.iterdir()) == {"config.json", "tokenizer.json", "model.pt"}
            restored, _ = AdharaSRG.load_checkpoint(folder)
            for page in restored.unit_pool.pages:
                for weight in (page.k_in, page.U, page.G, page.V, page.E):
                    assert not weight[page.writable_mask].count_nonzero()
            return dict(replies=before, routes={})

        monkeypatch.setattr(OfflineUpdater, "update", update)
        rows = bench.edit_track(model, tok, held, track, plan, before, tmp_path / track, cold, 3)
        assert len(rows) == 5 and sum(calls) == 4
        assert rows[-1]["metrics"]["edited_direct"]["total"] == 5


def test_preconditioner_uses_aggregate_only_and_preserves_state():
    model = make_model(role_rank=2, span_interaction=1.5)
    before = copy.deepcopy(model.state_dict())
    prompts = [[1, 21, 33, 4], [1, 43, 4], [1, 11, 23, 4]]
    precision = OfflineUpdater.estimate_span_precision(model, iter(prompts), batch_size=2)
    assert model.training
    assert precision.shape == (256, 256)
    assert torch.allclose(precision, precision.T, atol=1e-6)
    assert torch.linalg.eigvalsh(precision).min() > 0
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert not precision.requires_grad
    with pytest.raises(ValueError):
        OfflineUpdater.estimate_span_precision(model, [])
    with pytest.raises(ValueError):
        OfflineUpdater(span_precision=torch.eye(3)).update(model, [(prompts[0], [17, 18, EOS_ID])])
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    model.eval()
    with torch.no_grad():
        model.contextual.energy.bias[0] = 6
        model.contextual.strength.bias.fill_(4)
    precision = OfflineUpdater.estimate_span_precision(model, prompts)
    update = OfflineUpdater(span_precision=precision)
    result = update.update(model, [(prompts[0], [17, 18, EOS_ID])])
    assert result.accepted and result.span_rank_bound == 1
    assert result.num_pages_after == model.config.init_pages


def test_context_gate_padding_and_current_turn_gradients():
    model = make_model(write_context_gate=True)
    ids = torch.tensor([[BOS_ID, 37, 54, 18, 19, 20]])
    mask = torch.tensor([[True, True, True, False, False, False]])
    a = model.observe_user_turn(ids, differentiable=True, token_mask=mask)
    a["slot_betas"].sum().backward()
    assert model.write_head.context_logit.weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.write_head.context_logit.weight.fill_(0.1)
    b = model.observe_user_turn(ids, differentiable=True, token_mask=mask)
    c = model.observe_user_turn(ids[:, :3], differentiable=True)
    torch.testing.assert_close(b["slot_betas"], c["slot_betas"], atol=1e-5, rtol=1e-5)


def test_gated_context_matches_initial_backbone_then_learns():
    ctx = make_model(gated_context=True, span_interaction=1.5)
    torch.manual_seed(19)
    plain = AdharaSRG(SRGConfig.from_preset("tiny", n_steps=2, top_k_seq_ops=2))
    ids = torch.tensor([[BOS_ID, 17, 98, 3, 10, 4]])
    out = ctx(ids, targets=ids, update_stats=False)
    torch.testing.assert_close(out["logits"], plain(ids, update_stats=False)["logits"])
    out["loss"].backward()
    assert ctx.contextual.mix.grad.count_nonzero() == 3


def test_contextual_trace_records_actual_dispatch(monkeypatch):
    model = make_model(span_interaction=1.5)
    ids = torch.tensor([[BOS_ID, 12, 23, 34, 45]])
    selections = []
    step = model.unit_pool.forward_step

    def capture(x, state, *args, **kwargs):
        selections.append(state.detach().clone())
        return step(x, state, *args, **kwargs)

    monkeypatch.setattr(model.unit_pool, "forward_step", capture)
    out = model(ids, return_hidden=True, record_trace=True, update_stats=False)
    torch.testing.assert_close(out["trace"]["route_tensor"], torch.stack(selections))
    selections.clear()
    model.gradient_checkpointing = True
    out = model(ids, targets=ids, update_stats=True)
    assert len(model._pending_ckpt_stats) == model.config.n_steps
    for (route, _, _), dispatch in zip(model._pending_ckpt_stats, selections, strict=True):
        torch.testing.assert_close(route, dispatch)
    out["loss"].backward()
    assert len(model._pending_ckpt_stats) == model.config.n_steps
    model._flush_pending_ckpt_stats()
    assert not model._pending_ckpt_stats


def test_identity_feedback_intervention_preserves_cold_answers():
    from scripts.probe_transition import intervene

    model = make_model().eval()
    tok = ByteBPETokenizer()
    prompts = ["one", "another phrase", "two"]
    baseline = decode(model, tok, prompts)["replies"]
    assert intervene(model, tok, list(zip(prompts, prompts))) == baseline
    assert "step" not in vars(model.contextual)
    assert decode(model, tok, prompts)["replies"] == baseline


def test_transfer_protocol_defaults_and_calibration(monkeypatch, tmp_path):
    import os
    from scripts import bench_transfer

    class Parsed(Exception):
        pass

    def capture(args):
        raise Parsed(args)

    def parse(*args):
        with pytest.raises(Parsed) as error:
            bench_transfer.main(list(args))
        return error.value.args[0]

    monkeypatch.setattr(bench_transfer, "run", capture)
    monkeypatch.setattr(bench_transfer.torch, "set_num_threads", lambda _: None)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    base = parse()
    assert base.protocol == "multi_rel_v3" and base.variant is None and not base.precondition
    assert parse("--protocol", "compositional_v2").variant == "aligned"
    assert parse("--mode", "multi-edit").protocol == "premises_only_v1"
    full = parse("--precondition")
    separate = parse("--precondition", "disjoint")
    assert full.precondition == "all" and separate.precondition == "disjoint"
    assert len({separate.out_dir, base.out_dir, full.out_dir}) == 3
    with pytest.raises(SystemExit):
        bench_transfer.main(["--variant", "aligned"])
    with pytest.raises(SystemExit):
        bench_transfer.main(["--reuse-fit", str(tmp_path), "--out-dir", str(tmp_path)])


def test_implicit_training_never_uses_held_people_or_test_paraphrases():
    from scripts.bench_implicit import ImplicitLink, training_sets

    train, held = bench.families(42, 50)
    implicit, explicit, atomic = training_sets(train)
    assert len(implicit) == len(explicit) == 144 and len(atomic) == 288
    inputs = {q for q, _ in implicit + explicit + atomic}
    for f in train + held:
        alternate = ImplicitLink(**vars(f))
        assert alternate.premises() == f.premises()
        assert alternate.questions()["paraphrase"] not in inputs
        assert f.relation not in alternate.questions()["inference"].split()
        if f in held:
            assert not inputs.intersection(alternate.questions().values())
            assert not inputs.intersection(f.questions().values())
        else:
            assert (alternate.questions()["inference"], f.value) in implicit


def test_implicit_adaptation_clears_all_writable_parameters():
    from scripts.bench_implicit import adapt

    train, _ = bench.families(43, 50)
    train = train[:24]
    tok = ByteBPETokenizer.train_from_texts(
        (text for f in train for pair in f.premises() for text in pair),
        vocab_size=1024, min_frequency=1, regex_version="v2",
    )
    model = make_model(vocab_size=tok.vocab_size)
    embedding = model.tok_emb.weight.detach().clone()
    assert len(adapt(model, tok, train, 1, 43)) == 1
    assert not torch.equal(model.tok_emb.weight, embedding)
    for page in model.unit_pool.pages:
        for matrix in (page.k_in, page.U, page.G, page.V, page.E):
            assert not matrix[page.writable_mask].count_nonzero()



