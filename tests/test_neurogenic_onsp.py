"""Verification and controlled ablation suite for Adhara's original continual-learning core:

1. Event-Driven Plasticity (skip / local_overwrite / neurogenesis) replacing fixed-clock HOPE schedules.
2. Orthogonal Null-Space Plasticity (ONSP) pre-update gradient & step-delta projection strictly
   reducing worst-case old-probe regression and unlocking guarded sleep acceptance.
3. Neurogenic Sparse Expert Graph consolidation: exact additive rank fusion of redundant experts
   and synaptic pruning of inert zero-output experts.
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from neural.config import NeuralBrainConfig
from neural.model import AdharaNeuralBrain
from neural.neurogenic import EventDrivenPlasticity, OrthogonalNullSpaceProjector
from neural.sleep_guard import guarded_sleep
from neural.sleep_replay import ReplayEpisode, SleepConsolidator, SurpriseReplayBuffer
from neural.tokenizer import ByteBPETokenizer


def test_event_driven_plasticity_three_way_triage():
    """Verify surprise x novelty routes cleanly to skip (0 write), neurogenesis (grow), and local_overwrite."""
    torch.manual_seed(123)
    cfg = NeuralBrainConfig.from_preset("adhara25_tiny")
    model = AdharaNeuralBrain(cfg).eval()
    tok = ByteBPETokenizer()
    ctrl = EventDrivenPlasticity(
        skip_surprise_threshold=0.50,
        grow_surprise_threshold=1.20,
        grow_novelty_threshold=0.40,
        min_turns_between_growth=0,
    )

    ids_a = tok.encode_chat_turn("Quantum optics laser cavity tuning", "Adjust mirror alignment.")
    s_before = model.blocks[0].memory.live_S.clone()

    # 1. Low surprise -> SKIP (zero weight writes, zero expert growth)
    r_skip = model.event_driven_learn(ids_a, controller=ctrl, surprise_override=0.20)
    assert r_skip["action"] == "skip"
    assert r_skip["weight_delta"] == 0.0
    assert r_skip["experts_added"] == 0
    assert torch.equal(model.blocks[0].memory.live_S, s_before)

    # 2. High surprise + novel domain (no experts yet -> novelty=1.0) -> NEUROGENESIS
    r_grow = model.event_driven_learn(ids_a, controller=ctrl, label="optics", surprise_override=2.50)
    assert r_grow["action"] == "neurogenesis"
    assert r_grow["experts_added"] == cfg.n_layers - (cfg.n_layers // 2)
    assert r_grow["weight_delta"] > 0.0
    assert not torch.equal(model.blocks[0].memory.live_S, s_before)
    exp_count_after_first = len(model.blocks[-1].ffn.micro_experts)
    assert exp_count_after_first == 1

    # 3. Same domain again with high surprise -> familiar centroid (novelty ~0) -> LOCAL_OVERWRITE (no duplicate grow!)
    r_upd = model.event_driven_learn(ids_a, controller=ctrl, surprise_override=2.20)
    assert r_upd["action"] == "local_overwrite"
    assert r_upd["experts_added"] == 0
    assert r_upd["weight_delta"] > 0.0
    assert len(model.blocks[-1].ffn.micro_experts) == exp_count_after_first
    assert ctrl.counts == {"skip": 1, "local_overwrite": 1, "neurogenesis": 1}


def test_onsp_projector_eliminates_first_order_old_activation_interference():
    """Direct linear-algebra proof: projecting step deltas into old-probe null space yields near-zero y_old shift."""
    torch.manual_seed(7)
    lin = torch.nn.Linear(64, 32, bias=False)
    # Old probe activations live in a 6-dimensional subspace of R^64
    basis = torch.randn(64, 6)
    x_old = torch.randn(128, 6) @ basis.T  # (128, 64)
    y_old_before = lin(x_old).detach().clone()

    # Construct ONSP projector directly on this linear layer's input covariance
    proj = OrthogonalNullSpaceProjector(max_rank=8, ridge=1e-4, strength=1.0)
    cov = (x_old.T @ x_old) / x_old.shape[0]
    eigvals, eigvecs = torch.linalg.eigh(0.5 * (cov + cov.T))
    top_vals = eigvals[-8:].clamp(min=0.0)
    top_vecs = eigvecs[:, -8:]
    coeffs = top_vals / (top_vals + 1e-4 * top_vals.mean())
    proj._bases[id(lin.weight)] = (top_vecs, coeffs)

    # Apply a large random gradient step WITH vs WITHOUT ONSP
    lin_plain = copy.deepcopy(lin)
    grad = torch.randn_like(lin.weight)

    lin_plain.weight.grad = grad.clone()
    with torch.no_grad():
        lin_plain.weight.sub_(0.1 * lin_plain.weight.grad)
    drift_plain = float((lin_plain(x_old) - y_old_before).abs().max().item())

    before_w = proj.capture_fitted_weights(lin)
    lin.weight.grad = grad.clone()
    removed_grad = proj.project_gradients(lin)
    with torch.no_grad():
        lin.weight.sub_(0.1 * lin.weight.grad)
    _ = proj.project_parameter_deltas(lin, before_w)
    drift_onsp = float((lin(x_old) - y_old_before).abs().max().item())

    assert removed_grad > 0.1
    assert drift_plain > 0.5
    assert drift_onsp < drift_plain * 0.02  # >50x reduction in old-activation interference!


def test_onsp_controlled_guarded_sleep_ablation():
    """Side-by-side guarded_sleep ablation: ONSP strictly cuts worst-case probe regression vs plain AdamW."""
    torch.manual_seed(42)
    cfg = NeuralBrainConfig.from_preset("adhara25_tiny", affect_dim=0)
    tok = ByteBPETokenizer()

    # Pre-shape model slightly on old anchor probes so anchor loss is well-defined
    base_model = AdharaNeuralBrain(cfg)
    probe_texts = [
        ("What is the capital of France?", "The capital of France is Paris."),
        ("Define gravity briefly.", "Gravity attracts masses toward each other."),
        ("How many bits are in a byte?", "There are eight bits in one byte."),
        ("What color is clear sky?", "The clear sky appears blue."),
    ]
    probes = [
        ReplayEpisode(token_ids=tok.encode_chat_turn(q, a), affect=[], surprise=1.0, reward=1.0, source="verified_lab")
        for q, a in probe_texts
    ]
    opt = torch.optim.AdamW(base_model.parameters(), lr=2e-3)
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        loss = torch.zeros(())
        for ep in probes:
            ids = torch.tensor([ep.token_ids], dtype=torch.long)
            loss = loss + base_model(ids[:, :-1], targets=ids[:, 1:])["loss"]
        (loss / len(probes)).backward()
        opt.step()

    new_ep_ids = tok.encode_chat_turn(
        "Remember the new server vault code.", "The new server vault code is VLT-9421."
    )

    def _run(use_onsp: bool) -> dict:
        m = copy.deepcopy(base_model)
        buf = SurpriseReplayBuffer(max_episodes=16)
        buf.episodes.append(
            ReplayEpisode(token_ids=list(new_ep_ids), affect=[], surprise=2.5, reward=1.0, source="human_teaching")
        )
        cons = SleepConsolidator(m, buf, lr=1.5e-3, anchor_strength=0.0)
        return guarded_sleep(
            cons,
            probes=probes,
            steps=6,
            batch_size=1,
            relax_blend=0.0,
            seed=7,
            max_loss_increase=0.50,
            orthogonal_nullspace=use_onsp,
            nullspace_rank=32,
            nullspace_ridge=1e-3,
            nullspace_strength=0.95,
        )

    rep_plain = _run(use_onsp=False)
    rep_onsp = _run(use_onsp=True)

    assert rep_onsp["onsp_enabled"] is True
    assert rep_onsp["onsp_layers_fitted"] > 0
    assert rep_onsp["onsp_grad_removed_ratio"] > 0.05
    # ONSP must strictly reduce worst-case probe regression compared to unprojected AdamW
    assert rep_onsp["max_probe_loss_increase"] < rep_plain["max_probe_loss_increase"]
    # And ONSP still meaningfully learns the new episode!
    new_gain_onsp = rep_onsp["before"]["new_loss"] - rep_onsp["after"]["new_loss"]
    assert new_gain_onsp > 0.1


def test_neurogenic_expert_graph_exact_merge_and_prune():
    """Redundant frozen experts fuse with exact functional equivalence; inert zero-norm frozen experts prune."""
    torch.manual_seed(99)
    cfg = NeuralBrainConfig.from_preset("adhara25_tiny")
    model = AdharaNeuralBrain(cfg).eval()

    c_main = F.normalize(torch.randn(cfg.d_model), p=2.0, dim=0)
    c_near = F.normalize(c_main + 0.15 * F.normalize(torch.randn(cfg.d_model), p=2.0, dim=0), p=2.0, dim=0)  # cos ~0.99
    c_orth = F.normalize(torch.randn(cfg.d_model), p=2.0, dim=0)
    c_orth = F.normalize(c_orth - torch.dot(c_orth, c_main) * c_main, p=2.0, dim=0)

    # Spawn 3 experts: e0 (trained), e1 (redundant near e0, trained), e2 (inert zero-output frozen), e3 (active unfrozen)
    model.grow_micro_experts(rank=6, label="math_a", centroid=c_main, freeze_existing=True)
    model.grow_micro_experts(rank=6, label="math_b", centroid=c_near, freeze_existing=True)
    model.grow_micro_experts(rank=6, label="dead_node", centroid=c_orth, freeze_existing=True)
    model.grow_micro_experts(rank=6, label="active_new", centroid=c_orth, freeze_existing=True)

    # Populate non-zero output weights on e0 and e1; keep e2 at exact zero (inert) and e3 unfrozen
    for blk in model.blocks:
        if len(blk.ffn.micro_experts) == 4:
            with torch.no_grad():
                blk.ffn.micro_experts[0].up.weight.normal_(std=0.05)
                blk.ffn.micro_experts[1].up.weight.normal_(std=0.05)

    # Verify exact sum equivalence f_0(x) + f_1(x) == f_merged(x)
    x_probe = torch.randn(2, 10, cfg.d_model)
    last_exps = model.blocks[-1].ffn.micro_experts
    sum_before = last_exps[0](x_probe) + last_exps[1](x_probe)

    graph_before = model.expert_graph_summary(edge_threshold=0.80)
    assert graph_before["node_count"] == 4
    assert graph_before["edge_count"] >= 1

    rep = model.consolidate_expert_graph(merge_cosine_threshold=0.90, prune_up_norm_threshold=1e-6)
    n_upper = cfg.n_layers - (cfg.n_layers // 2)
    assert rep["experts_pruned"] == n_upper  # dead_node pruned on every upper layer
    assert rep["experts_merged"] == n_upper  # math_a + math_b fused on every upper layer
    # Remaining per upper layer: 1 merged (math_a+math_b, rank=12) + 1 preserved active_new (unfrozen)
    assert len(model.blocks[-1].ffn.micro_experts) == 2

    merged_exp = model.blocks[-1].ffn.micro_experts[0]
    assert merged_exp.rank == 12
    assert "math_a+math_b" in merged_exp.label
    assert float((merged_exp(x_probe) - sum_before).abs().max().item()) < 1e-5
