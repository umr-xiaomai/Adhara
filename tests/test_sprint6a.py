"""Local topology, independent release gates and protocol controls."""
from __future__ import annotations

import copy
from dataclasses import replace
import json
import os

import pytest
import torch

from adhara_core import (AdharaSRG, ByteBPETokenizer, OfflineUpdater, SRGConfig,
                         SkillData, SkillOptions, measured_active_params)
from adhara_core import skill_training
from adhara_core.skill_eval import cold_request
from adhara_core.skill_location import balanced, divergence_actions
from adhara_core.training_state import rebuild_after_bifurcation, wrap
from adhara_core.trainer import ExpansionTrainConfig, train_with_expansion
from scripts import bench_reasoning_diag as diag
from scripts import bench_sprint6a as core
from scripts.reasoning_common import anchors, arguments, digest, format_warmup, references
from scripts.reasoning_tasks import SPLITS, coverage, generate, score, transport, verify


def carrier(fast=False, **changes):
    torch.manual_seed(5)
    tok = ByteBPETokenizer(regex_version="v2")
    cfg = SRGConfig.from_preset("tiny", max_bifurcation_children=6, max_bifurcation_depth=3,
                                d_model=32, unit_rank=4, n_steps=3, d_routing=16, d_kv_latent=16,
                                vocab_size=tok.vocab_size, n_attn_ops=1, n_delta_ops=1, top_k_seq_ops=2,
                                page_size=8, init_pages=1, writable_slots=1, top_k_units=5,
                                top_k_writable=0, fast_dispatch=fast)
    return AdharaSRG(replace(cfg, **changes)).eval(), tok


def data():
    def rows(i):
        return [([1, j, j+2], [j+1, 2]) for j in range(i, i+4)]
    return SkillData(rows(10), rows(20), [(q, [125,2]) for q, _ in rows(20)],
                     rows(40), rows(53), rows(70), rows(85), rows(95), rows(110))


def state_equal(m, snap):
    actual = m.state_dict()
    assert list(actual) == list(snap)
    for key, t in snap.items():
        assert torch.equal(actual[key], t), key


@torch.no_grad()
@pytest.mark.parametrize("fast", [False, True])
def test_recursive_split_copies_current_member_and_undo(fast, tmp_path):
    m, tok = carrier(fast)
    x = torch.arange(8, 36).reshape(2,14)
    pool = m.unit_pool
    def output():
        return m(x, record_trace=True, update_stats=False)
    baseline = output()
    group = int(baseline["trace"]["unit_tensor"][0,0,0,0])
    old_keys = pool.pages[0].k_in.clone()
    child = pool.split_bifurcation(group, torch.randn(16), -2)
    first = output()
    assert (first["trace"]["member_tensor"] == child).any()
    assert torch.equal(baseline["trace"]["unit_tensor"], first["trace"]["unit_tensor"])
    if fast:
        assert (first["logits"]-baseline["logits"]).abs().max() < 1e-4
    else:
        assert torch.equal(first["logits"], baseline["logits"])
    pool.bifurcation_children.V[0].add_(.3)
    trained = output()
    assert not torch.equal(trained["logits"], first["logits"])
    # A new sibling cannot intercept an input that already belongs to C1.
    pool.split_bifurcation(group, torch.randn(16), -2)
    assert not (output()["trace"]["member_tensor"] == -2).any()
    for _ in range(2):
        child = pool.split_bifurcation(child, torch.randn(16), -2)
        result = output()
        assert (result["trace"]["member_tensor"] == child).any()
        assert torch.equal(trained["trace"]["unit_tensor"], result["trace"]["unit_tensor"])
        if fast:
            assert (result["logits"]-trained["logits"]).abs().max() < 1e-4
        else:
            assert torch.equal(result["logits"], trained["logits"])
    assert torch.equal(old_keys, pool.pages[0].k_in)
    with pytest.raises(ValueError):
        pool.split_bifurcation(child, torch.randn(16), 0)
    info = measured_active_params(m, x)
    assert info["local_dot_flops_per_token_per_step"] > 0
    assert info["mean_executed_members"] >= info["mean_parent_groups"]
    m.save_checkpoint(tmp_path, tok)
    loaded, _ = AdharaSRG.load_checkpoint(tmp_path)
    state_equal(loaded, m.state_dict())
    cold = cold_request(tmp_path, identity=x[0].tolist(), limit=3)
    assert cold["pid"] != os.getpid()
    assert child in torch.tensor(cold["reference"]["members"]).unique()
    prev = pool.bifurcation_children.direction.clone()
    pool.shuffle_bifurcation_directions(seed=223)
    assert not torch.equal(prev, pool.bifurcation_children.direction)
    pool.revert_bifurcation_children()
    assert torch.equal(baseline["logits"], output()["logits"])


def test_legacy_v3_empty_strict_load(tmp_path):
    m, tok = carrier(max_bifurcation_children=0)
    m.save_checkpoint(tmp_path, tok)
    payload = torch.load(tmp_path/"model.pt", weights_only=True)
    assert payload["format"] == "adhara_srg_v3"
    assert not any("bifurcation" in k for k in payload["state_dict"])
    payload.pop("num_children")
    torch.save(payload, tmp_path/"model.pt")
    cfg = m.config.to_dict()
    cfg.pop("max_bifurcation_children")
    cfg.pop("max_bifurcation_depth")
    (tmp_path/"config.json").write_text(json.dumps(cfg))
    loaded, _ = AdharaSRG.load_checkpoint(tmp_path)
    assert not len(loaded.unit_pool.bifurcation_children)
    state_equal(loaded, m.state_dict())
    with pytest.raises(ValueError):
        loaded.unit_pool.split_bifurcation(0, torch.randn(16), 0)


def test_invalid_ancestry_and_capacity(tmp_path):
    m, tok = carrier(max_bifurcation_children=1)
    m.unit_pool.split_bifurcation(2, torch.randn(16), 0.)
    with pytest.raises(ValueError):
        m.unit_pool.split_bifurcation(2, torch.randn(16), 0.)
    m.save_checkpoint(tmp_path, tok)
    state = torch.load(tmp_path/"model.pt", weights_only=True)
    state["state_dict"]["unit_pool.bifurcation_children.source_member_id"][0] = -1
    torch.save(state, tmp_path/"model.pt")
    with pytest.raises(ValueError):
        AdharaSRG.load_checkpoint(tmp_path)


@torch.no_grad()
def test_many_pages_grouped_and_reference():
    m, _ = carrier(True, init_pages=3)
    pool = m.unit_pool
    pool.pages[1].freeze_page_int8()
    for uid in (0, 9, 17):
        pool.split_bifurcation(uid, torch.randn(16), -.1)
    pool.bifurcation_children.V.add_(.01)
    x = torch.arange(20,120).view(4,25)
    a = m(x, record_trace=True)
    m.config.fast_dispatch = False
    b = m(x, record_trace=True)
    assert torch.equal(a["trace"]["member_tensor"], b["trace"]["member_tensor"])
    torch.testing.assert_close(a["logits"], b["logits"], atol=1e-5, rtol=1e-5)
    assert pool.recycle_unused_units(keep_min_active=0) == 0


@pytest.mark.parametrize("fast", [True, False])
def test_activation_checkpoint_member_replay(fast):
    m, _ = carrier(fast, checkpoint_steps_per_segment=2)
    m.unit_pool.split_bifurcation(0, torch.randn(16), -.1)
    x = torch.arange(8, 56).reshape(2,24)
    other = copy.deepcopy(m)
    for enabled, model in enumerate((m, other)):
        model.train()
        model.gradient_checkpointing = bool(enabled)
        model(x, targets=x, update_stats=False)["loss"].backward()
    assert m.unit_pool.bifurcation_children.U.grad.abs().sum() > 0
    for p, q in zip(m.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-6)


def test_frozen_and_incremental_routing():
    m, _ = carrier(True, init_pages=2)
    p = m.unit_pool
    p.pages[0].freeze_page_int8()
    ids = torch.arange(10,30)[None]
    before = m(ids)["logits"]
    p.split_bifurcation(0, torch.randn(16), -1.)
    assert p.pages[0].U is None
    torch.testing.assert_close(m(ids)["logits"], before, rtol=1e-4, atol=1e-5)
    assert m.generate(ids, max_new_tokens=5) == m.generate(ids, max_new_tokens=5, use_cache=False)
    plan = OfflineUpdater().locate_skill(m, data())
    assert plan.metrics["isolated_int8_pages"] == 1
    assert all(c.source >= 8 for c in plan.chosen)


@pytest.mark.parametrize("mode", [0,.25,.5,"only"])
def test_dual_gradients_and_partition_isolation(mode):
    m, _ = carrier()
    d = data()
    updater = OfflineUpdater(lr=.001)
    options = SkillOptions(margin_weight=mode, count=2)
    plan = updater.locate_skill(m, d, options)
    assert plan.metrics["anchor_norm_quantiles"][-1] > 0
    assert plan.metrics["margin_positions"] == 4
    assert plan.chosen and len(plan.chosen) == len(plan.random)
    assert all(c.leakage <= .05 and c.risk > 0 for c in plan.chosen)
    assert all(p.grad is None for p in m.parameters())
    # Release probes are strictly peripheral to selection. Full preflight still
    # rejects collisions before any update can be attempted.
    without_guard = replace(d, guard_language=None, guard_skills=None)
    assert updater.locate_skill(m, without_guard, options).metrics == plan.metrics
    with pytest.raises(ValueError):
        replace(d, guard_language=d.calibration).validate()
    assert divergence_actions([([1,10],[20,21,2])], [([1,10],[20,23,2])]) == [(2,23)]
    weighted = balanced([([1], [2]), ([1], [2]), ([1], [3]), ([1], [4]), ([2], [5])])
    assert [w for _, _, w in weighted] == [.25,.25,.5]


def test_guarded_cold_update_and_kl_targets():
    m, tok = carrier()
    base = copy.deepcopy(m)
    history = copy.deepcopy(m)
    with torch.no_grad():
        base.tok_emb.weight.mul_(2)
        history.tok_emb.weight.mul_(3)
    # Distinct snapshots yield distinct KL values even before the first step.
    d = data()
    report = OfflineUpdater(steps=2, lr=.001).evolve_skill(
        m, d, tok, base=base, skill_snapshot=history, options=SkillOptions(count=2), strategy="local")
    assert report.metrics["actual"] == 2
    first = report.metrics["history"][0]
    assert abs(first["step_kl"]) < 1e-6 and first["language_kl"] > 0 and first["history_kl"] > 0
    assert first["language_kl"] != first["history_kl"]
    assert all(pid != os.getpid() for pid in report.metrics["guard_pids"])
    assert report.accepted or report.reason == "cumulative_ppl_rollback"


def test_microbatch_and_insufficient_evidence():
    m, tok = carrier(True)
    d = data()
    updater = OfflineUpdater(steps=1, lr=.001)
    plans = [updater.locate_skill(m, d, SkillOptions(batch_size=k)) for k in (1,4)]
    assert plans[0].metrics["parents"] == plans[1].metrics["parents"]
    assert plans[0].metrics["anchor_norm_quantiles"] == pytest.approx(
        plans[1].metrics["anchor_norm_quantiles"], rel=1e-4)
    assert plans[0].metrics["selected_risks"] == pytest.approx(plans[1].metrics["selected_risks"], rel=1e-4)
    snap = copy.deepcopy(m)
    result = updater.evolve_skill(m, replace(d, failures=[]), tok, base=snap, skill_snapshot=snap,
                                  options=SkillOptions(margin_weight="only"), strategy="local")
    assert result.reason == "no_verified_divergence"
    state_equal(m, snap.state_dict())


def test_reuse_first_never_retries_release_failure(monkeypatch):
    m, tok = carrier()
    d = data()
    base = copy.deepcopy(m)
    updater = OfflineUpdater(steps=1, lr=.001)
    plan = updater.locate_skill(m, d)
    assert plan.reuse and plan.chosen
    calls = iter((5., 5., 5.02))
    def reject(model, tokenizer, language, skills, device):
        assert not len(model.unit_pool.bifurcation_children)
        return dict(nll=next(calls), pid=1, logp=[torch.zeros(2,1) for _ in skills],
                    outputs=[[a] for _,a in skills])
    monkeypatch.setattr(skill_training, "cold_guard", reject)
    trial = iter((1., .9))
    monkeypatch.setattr(skill_training, "training_nll",
                        lambda *args: dict(skill=next(trial), language=1., history=1.))
    result = updater.evolve_skill(m, d, tok, base=base, skill_snapshot=base, plan=plan)
    assert result.reason == "round_ppl_rollback"
    state_equal(m, base.state_dict())


@pytest.mark.parametrize("values,expected", [((5,5,5.011),"round_ppl_rollback"),
                                            ((5.029,5,5.031),"cumulative_ppl_rollback"),
                                            ((5,5,5),"old_skill_rollback")])
def test_guard_rollback_all_tensors(values, expected, monkeypatch):
    m, tok = carrier()
    d = data()
    snap = copy.deepcopy(m.state_dict())
    it = iter(values)
    def guard(model, tokenizer, language, skills, device):
        return dict(nll=next(it), pid=1, logp=[torch.zeros(2,1) for _ in skills],
                    outputs=[[a if not len(model.unit_pool.bifurcation_children) else [2]] for _, a in skills])
    monkeypatch.setattr(skill_training, "cold_guard", guard)
    base = copy.deepcopy(m)
    result = OfflineUpdater(steps=2, lr=.001).evolve_skill(
        m, d, tok, base=base, skill_snapshot=base, strategy="local")
    assert not result.accepted and result.reason == expected
    assert not len(m.unit_pool.bifurcation_children)
    state_equal(m, snap)


def test_exception_after_split_preserves_previous_topology(monkeypatch):
    m, tok = carrier()
    updater = OfflineUpdater(steps=1, lr=.001)
    d = data()
    m.unit_pool.split_bifurcation(5, torch.randn(16), .2)
    base = copy.deepcopy(m)
    def fail(*args):
        assert len(m.unit_pool.bifurcation_children) > 1
        raise ArithmeticError("trial aborted")
    monkeypatch.setattr(skill_training, "cold_guard", lambda *args: {})
    monkeypatch.setattr(skill_training, "optimize", fail)
    with pytest.raises(ArithmeticError):
        updater.evolve_skill(m, d, tok, base=base, skill_snapshot=base, strategy="local", adapter="both")
    state_equal(m, base.state_dict())


def test_parameter_matched_arms_and_masks():
    base, tok = carrier(True)
    d, opts = data(), SkillOptions(count=2)
    updater = OfflineUpdater(steps=2, lr=.001)
    plan = updater.locate_skill(base, d, opts)
    arms = {}
    for name, kwargs in core.ARMS.items():
        model = copy.deepcopy(base)
        report = updater.evolve_skill(model, d, tok, base=base, skill_snapshot=base, plan=plan,
                                      options=opts, **kwargs)
        assert report.accepted, (name,report)
        assert all(pid != os.getpid() for pid in report.metrics["guard_pids"])
        assert report.metrics["old_kl_prefixes"] >= len(d.guard_skills)
        arms[name] = vars(report)
        if name == "A4":
            for k, v in base.state_dict().items():
                assert torch.equal(model.state_dict()[k], v)
            assert len(model.unit_pool.bifurcation_children) == report.metrics["actual"]
        assert not any("parametrizations" in key for key in model.state_dict())
    assert core.validate_budget(arms) == "matched"
    assert arms["A5"]["metrics"]["trainable"] > arms["A4"]["metrics"]["trainable"]


def test_topology_resume_optimizer(tmp_path):
    x = torch.arange(1,200)
    m, _ = carrier()
    m.unit_pool.split_bifurcation(4, torch.randn(16), -1.)
    config = ExpansionTrainConfig(steps=4, device="cpu", dtype="fp32", batch_size=2, seq_len=8)
    path = str(tmp_path/"resume.pt")
    continuous = copy.deepcopy(m)
    ref = train_with_expansion(continuous, x, config)
    train_with_expansion(m, x, replace(config, stop_after=2, checkpoint_path=path))
    fresh, _ = carrier()
    resumed = train_with_expansion(fresh, x, replace(config, resume_from=path))
    assert resumed.loss_history == ref.loss_history
    state_equal(fresh, continuous.state_dict())


def _distributed(rank, folder):
    import torch.distributed as dist
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=(folder/"init").as_uri())
    try:
        m, _ = carrier()
        m.train()
        opt = torch.optim.AdamW(m.parameters())
        ddp = wrap(m, torch.device("cpu"))
        for source in (0, -1):
            del ddp
            splits = [(source, torch.randn(16), -2.)] if rank == 0 else []
            ddp = rebuild_after_bifurcation(m, opt, splits)
            x = torch.arange(10+rank, 28+rank)[None]
            opt.zero_grad(set_to_none=True)
            ddp(x, targets=x, update_stats=False)["loss"].backward()
            opt.step()
            child = m.unit_pool.bifurcation_children.V
            assert child in opt.state and opt.state[child]["exp_avg"].shape == child.shape
            for t in m.state_dict().values():
                if t.numel():
                    other = t.clone()
                    dist.broadcast(other, 0)
                    assert torch.equal(other, t)
    finally:
        dist.destroy_process_group()


def test_local_ddp_rebuild(tmp_path):
    if not torch.distributed.is_gloo_available():
        pytest.skip("requires Gloo")
    torch.multiprocessing.spawn(_distributed, (tmp_path,), nprocs=2, join=True)


def test_generation_isolation_and_counterfactual_scoring():
    tok = ByteBPETokenizer(regex_version="v2")
    prompts = set()
    for task in ("T1","T3"):
        for level in range(7):
            for split in SPLITS:
                for p in generate(task, level, split, 4, 42):
                    for q, a in zip(p.prompts,p.answers):
                        assert q not in prompts
                        prompts.add(q)
                        assert verify(tok.encode(a)+[2], a, tok)
                        assert not verify(tok.encode(a), a, tok)
                    if task == "T3":
                        assert p.prompts[0].replace("flag=0.", "flag=1.") == p.prompts[1]
                        assert p.answers[0] != p.answers[1]
    p = generate("T3", 2, "Training", 1, 42)[0]
    yes = [tok.encode(a)+[2] for a in p.answers]
    out = [[[2], yes[0]], [yes[1], [2]]]
    assert score([p], out, tok, True)[0]["pass@1"] == 0
    assert not score([p], out, tok, True)[1]
    with pytest.raises(ValueError):
        score([replace(p,split="Final Blind")], out, tok, True)
    assert p.guess < .001
    for gap in (16,64,256):
        trial, = transport("distance", gap, "Training", 1, 42, tok)
        prefix = f"Keep v={trial.answers[0]}."
        assert len(tok.encode(trial.prompts[0]))-len(tok.encode(prefix))-len(tok.encode(" What is v?")) == gap


def test_bilingual_anchor_partitions(tmp_path):
    tok = ByteBPETokenizer(regex_version="v2")
    path = tmp_path/"language.txt"
    records = [f"Record {i} from an English article on local history." for i in range(8)]
    records += [f"{i} \u6d4b\u8bd5\u65b0\u95fb" for i in range(8)]
    path.write_text("\n".join([records[0], *records]), encoding="utf-8")
    args = arguments("anchor test", ["--language-file",str(path),"--out-dir",str(tmp_path),
                                     "--model-dir",str(tmp_path),"--anchor-count","4"])
    groups = anchors(args,tok)
    seen = set()
    for group in ("language","calibration","check","guard_language"):
        assert len(groups[group]) == 4
        for q, _ in groups[group]:
            assert tuple(q) not in seen
            seen.add(tuple(q))
        assert sum("Record" in tok.decode(q+a) for q,a in groups[group]) == 2
    with pytest.raises(SystemExit):
        arguments("split test", ["--smoke","--out-dir",str(tmp_path),"--stage","final"], core=True)


def test_format_only_and_separate_history(tmp_path):
    m, tok = carrier(True)
    base = m.save_checkpoint(tmp_path/"base", tok)
    history = copy.deepcopy(m)
    with torch.no_grad():
        history.tok_emb.weight.mul_(1.5)
    hist = history.save_checkpoint(tmp_path/"history", tok)
    args = arguments("references", ["--model-dir", str(base), "--language-file", str(tmp_path/"input"),
                                     "--old-skills",str(tmp_path/"verified"), "--skill-snapshot",str(hist),
                                     "--out-dir",str(tmp_path)])
    info = dict(warmup_steps=2, source_sha256=digest(base))
    format_warmup(m, tok, args, info["warmup_steps"])
    original, historical = references(args, m, info)
    state_equal(historical, history.state_dict())
    changed = torch.where((m.tok_emb.weight != original.tok_emb.weight).any(1))[0].tolist()
    assert changed == [2, tok.encode(",")[0]]
    assert all(torch.equal(original.state_dict()[key], v)
               for key,v in m.state_dict().items() if key != "tok_emb.weight")
    assert info["skill_snapshot_sha256"]["model.pt"] != info["source_sha256"]["model.pt"]


def test_base_resampling_control():
    result = coverage([[0],[0],[1]], [[0],[1],[1]], [[1],[1],[0]])
    assert result["net_count"] == 1 and result["delta_coverage"] == .5 and result["lost"] == 1
    assert coverage([[1]],[[1]],[[0]])["delta_coverage"] is None


def test_diag_smoke(tmp_path):
    row, = diag.main(["--smoke","--out-dir",str(tmp_path)])
    assert row["reward"]["pid"] != os.getpid()
    assert len(row["reward"]["levels"]) == 13
    assert set(row["transport"]) == {1,2}
    for k in (1,2):
        assert len(row["transport"][k]["tasks"]) == 6
        for r in row["transport"][k]["tasks"].values():
            assert set(r["arms"]) == set(diag.SCOPES)


def test_core_smoke(tmp_path):
    result, = core.main(["--smoke","--out-dir",str(tmp_path)])
    assert result["identity"]["passed"]
    for row in result["identity"]["splits"]:
        assert row["reference"]["decoded_equal"]
        if not row["reference"]["complete"]:
            assert row["reference"]["answer_consistency"] is None
    assert result["status"] == "no_verified_training_signal"
    assert set(result["arms"]) == {"A0", *core.ARMS}
    assert result["arms"]["A0"]["first"]["pid"] != result["arms"]["A0"]["second"]["pid"]
    assert result["budget_status"] == "insufficient_signal"
