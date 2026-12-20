"""Cold composition protocol, trace and local update invariants."""

import copy
from argparse import Namespace

import pytest
import torch

from adhara_core import AdharaSRG, EOS_ID, OfflineUpdater, SRGConfig
from scripts import bench_transfer as bench
from scripts.transfer_eval import decode


@pytest.mark.parametrize("edits", [1, 5, 25, 100])
def test_families_and_supervision_boundaries(edits):
    train, held = bench.compositional_families(42, edits)
    assert len(train) == 48 and len(held) >= edits + 10
    names = [s for f in train + held for s in (f.person, f.badge, f.gate)]
    assert len(set(names)) == len(names)
    atoms, compositions = bench.pretraining_pairs(train, held)
    questions = {q for q, _ in atoms + compositions}
    assert len(set(f.new_gate for f in held[:edits])) == edits
    for f in held:
        assert set(f.premises()).issubset(atoms)
        assert not any(f.person in q or f.badge in q or f.gate == a for q, a in compositions)
        assert all(f.probes()[k] not in questions for k in ("inference", "paraphrase"))
        if f.new_gate:
            q, a = f.edit()
            assert q == f.premises()[1][0] and a in {g.gate for g in held} and a != f.gate
            assert all(g.person not in q for g in held + train)
            assert "use" not in q and "enter" not in q
    assert all(f.probes()["paraphrase"] not in questions for f in train)
    if edits <= 25:
        assert [f.edit() for f in held[:edits]] == [f.edit() for f in bench.compositional_families(42, 25)[1][:edits]]


def test_hard_gate_and_validation_isolation(tmp_path, monkeypatch):
    args = Namespace(protocol="compositional_v2", variant="aligned", update_rule="local", edits=5,
                     out_dir=tmp_path, device="cpu", steps=1, edit_steps=1, seed=42, threads=1, track="both")
    _, held = bench.compositional_families(args.seed, args.edits)
    results = []
    reads = []
    pass_gate = False

    def cold(directory, prompts, trace):
        reads.append(directory)
        model, _ = AdharaSRG.load_checkpoint(directory)
        for page in model.unit_pool.pages:
            assert all(not p[page.writable_mask].count_nonzero() for p in (page.k_in, page.U, page.G, page.V, page.E))
        assert len(prompts) == 4 * len(held)
        return {"replies": dict.fromkeys(prompts, ""), "routes": {}, "zero_E": {"replies": dict.fromkeys(prompts, "")}}

    def diag(raw, families):
        return {"normal": {"inference": bench._rate([True]), "paraphrase": bench._rate([pass_gate])}}

    def update(self, model, pairs, *, retention_val_pairs):
        from adhara_core import UpdateReport
        tok = bench.ByteBPETokenizer.load(tmp_path / "before" / "tokenizer.json")
        i = len(results) % args.edits
        assert pairs == [bench.encode_pair(tok, held[i].edit())]
        if len(results) < args.edits:
            assert retention_val_pairs is None
        else:
            expected = [pair for j, f in enumerate(held)
                        for pair in (f.premises()[0], f.edit() if j < i else f.premises()[1])
                        if pair[0] != held[i].edit()[0]]
            assert retention_val_pairs == [bench.encode_pair(tok, p) for p in expected]
        results.append(i)
        return UpdateReport(True, "ok", 1, 0, 0, 0, 0, [], [], [], 0, 2, 0)

    monkeypatch.setattr(bench, "cold_read", cold)
    monkeypatch.setattr(bench, "geometry", lambda *a: {})
    monkeypatch.setattr(bench, "diagnostic", diag)
    monkeypatch.setattr(OfflineUpdater, "update", update)
    assert not bench.run(args)["tracks"] and not results
    pass_gate = True
    report = bench.run(args)
    assert len(reads) == 12 and len(results) == 10
    for track in ("A", "B"):
        assert report["tracks"][track]["rounds"][-1]["metrics"]["edited_inference"]["total"] == args.edits


def make_model():
    torch.manual_seed(90)
    return AdharaSRG(SRGConfig.from_preset("tiny", d_routing=128, aligned_routing=True,
                                          n_steps=2, checkpoint_steps_per_segment=1))


def test_aligned_cache_boundary_gradients_and_greedy():
    model = make_model()
    ids = torch.tensor([[1, 55, 84, 1, 17, 4]])
    model.gradient_checkpointing = True
    model(ids, targets=ids, update_stats=False)["loss"].backward()
    assert model.aligned.depth.weight.grad.abs().sum() > 0
    assert sum(page.E.grad.abs().sum() for page in model.unit_pool.pages) > 0
    model.eval()
    with torch.no_grad():
        prefix = model(ids[:, :-1], use_cache=True)
        step = model(ids[:, -1:], kv_cache=prefix["kv_cache"], use_cache=True)
        expected = model(ids)["logits"][:, -1]
        torch.testing.assert_close(step["logits"][:, -1], expected, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(model(ids[:, 3:])["logits"][:, -1], expected, atol=1e-4, rtol=1e-4)
    tok = bench.ByteBPETokenizer()
    prompts = ["q", "r", "other"]
    answers = decode(model, tok, prompts, max_tokens=3)["replies"]
    assert answers == {q: model.reply(tok, q, max_new_tokens=3, allow_write=False)["reply"] for q in prompts}


def test_rank_one_locality_and_rejection():
    model = make_model()
    bench.zero_writable(model)
    prompt = [1, 8, 9, 4]
    model.eval()
    with torch.no_grad():
        model.aligned.read.bias.fill_(6)
        model.aligned.depth.bias[0] = 6
    old = copy.deepcopy(model.state_dict())
    pairs = [(prompt, [123, EOS_ID])]
    refused = OfflineUpdater(min_correction_improvement=500).update(model, pairs)
    assert not refused.accepted and all(torch.equal(t, old[k]) for k, t in model.state_dict().items())
    report = OfflineUpdater().update(model, pairs)
    assert report.accepted and report.edited_transitions
    assert not report.split_children and not report.promoted_slots
    assert len(report.edited_transitions) <= model.config.top_k_units - model.config.top_k_writable
    for key, value in model.state_dict().items():
        if not key.endswith(".E"):
            assert torch.equal(value, old[key]), key
        else:
            for row in value - old[key]:
                assert torch.linalg.matrix_rank(row, atol=1e-6) <= 1


def test_zero_feedback_keeps_first_emission_intact():
    model = make_model().eval()
    ids = torch.tensor([[1, 8, 9, 4], [1, 15, 19, 4]])
    with torch.no_grad():
        full = model(ids, return_hidden=True, record_trace=True)
        cut = model(ids, return_hidden=True, record_trace=True, ablate_feedback=True)
    torch.testing.assert_close(full["emissions"][:, :, 0], cut["emissions"][:, :, 0])
    assert not torch.allclose(full["trace"]["route_tensor"][1], cut["trace"]["route_tensor"][1])
    torch.testing.assert_close(cut["trace"]["route_tensor"][1, 0], cut["trace"]["route_tensor"][1, 1])


def test_route_overlap_excludes_shared_writable_rows():
    held = bench.compositional_families(42, 1)[1][:2]
    routes = {}
    for i, family in enumerate(held):
        for key in ("direct", "inference"):
            routes[family.probes()[key]] = {
                "states": [[1.0, 0.0]],
                "units": [[i, 9]],
                "locked": [[True, False]],
            }
    data = bench.geometry(routes, held)
    assert data["matched"]["locked_total_per_direct_step"] == [2]
    assert data["matched"]["locked_hits"] == [[2]]
    assert data["mismatched"]["shared_fraction"] == [[0.5]]
    assert data["mismatched"]["locked_hits"] == [[0]]
