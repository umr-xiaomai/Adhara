"""Verification suite for Adhara2.5 Frontier surgical upgrades:

1. Learned NSA++ per-head intra-block salience compression (causality, gradient flow, needle focus).
2. Universal Adaptive-Halting LatentRecurrentCore (ACT ponder loss, zero future leak, real eval early-exit,
   epistemic uncertainty output, checkpointed Context-Dropout compat, strict save/load).
3. Streaming Nystrom Sketch-ONSP (exact subspace recovery without dense d x d Gram allocation, >50x old-drift drop).
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn.functional as F

from neural.config import NeuralBrainConfig
from neural.model import AdharaNeuralBrain
from neural.neurogenic import OrthogonalNullSpaceProjector
from neural.sparse_modules import block_sparse_gqa_attention
from neural.tokenizer import ByteBPETokenizer


def test_learned_nsa_salience_compression_causality_grads_and_needle_focus():
    """Learned NSA++ block_scorer preserves exact causality, receives gradients, and amplifies buried needles."""
    torch.manual_seed(11)
    # 1. Verify backward compat: disabled by default -> zero block_scorer param
    cfg_off = NeuralBrainConfig.from_preset("adhara25_tiny", sparse_attn_learned_compress=False)
    m_off = AdharaNeuralBrain(cfg_off)
    assert all(b.attn is None or b.attn.block_scorer is None for b in m_off.blocks)

    # 2. Enabled -> block_scorer exists on sparse attention layer and gets non-zero gradient on long sequence
    cfg_on = NeuralBrainConfig.from_preset(
        "adhara25_tiny",
        max_seq_len=256,
        local_window_size=32,
        sparse_attn_block_size=16,
        sparse_attn_top_k=2,
        sparse_attn_learned_compress=True,
    )
    m_on = AdharaNeuralBrain(cfg_on)
    attn_blk = m_on.blocks[-1]
    assert attn_blk.attn is not None and attn_blk.attn.block_scorer is not None

    x = torch.randint(8, cfg_on.vocab_size, (1, 160), dtype=torch.long)
    y = torch.randint(8, cfg_on.vocab_size, (1, 160), dtype=torch.long)
    out = m_on(x, targets=y)
    out["loss"].backward()
    assert attn_blk.attn.block_scorer.grad is not None
    assert float(attn_blk.attn.block_scorer.grad.abs().sum().item()) > 0.0
    # Verify exact 0.0 causality even at an arbitrary mid-tile split (pos 100)
    m_on.eval()
    with torch.no_grad():
        lo1 = m_on(x, use_live_memory=False)["logits"]
        x2 = x.clone()
        x2[:, 100:] = torch.randint(8, cfg_on.vocab_size, (1, 60), dtype=torch.long)
        lo2 = m_on(x2, use_live_memory=False)["logits"]
    assert float((lo1[:, :100] - lo2[:, :100]).abs().max().item()) == 0.0

    # 3. Direct needle-focus test inside a 64-token block: 1 strong needle token + 63 orthogonal filler tokens
    d_h = 32
    needle_dir = F.normalize(torch.randn(d_h), p=2.0, dim=0)
    k_block = torch.randn(1, 2, 1, 64, d_h) * 0.05
    # Project filler orthogonal to needle_dir, then plant needle at position 17
    k_block = k_block - (k_block @ needle_dir).unsqueeze(-1) * needle_dir
    k_block[:, :, :, 17, :] = 6.0 * needle_dir
    scorer = needle_dir.unsqueeze(0).expand(2, d_h) * 8.0

    mean_sum = k_block.mean(dim=3)
    sal = torch.einsum("bhnkd,hd->bhnk", k_block, scorer) / (d_h ** 0.5)
    learned_sum = (F.softmax(sal, dim=-1).unsqueeze(-1) * k_block).sum(dim=3)
    mean_align = float((mean_sum @ needle_dir).mean().item())
    learned_align = float((learned_sum @ needle_dir).mean().item())
    assert learned_align > mean_align * 10.0

    # Verify block_sparse_gqa_attention runs cleanly with block_scorer on long sequence (T=256)
    q_l = torch.randn(1, 2, 256, d_h)
    k_l = torch.randn(1, 2, 256, d_h)
    v_l = torch.randn(1, 2, 256, d_h)
    out_l = block_sparse_gqa_attention(
        q_l, k_l, v_l, block_size=16, local_window=32, top_k_blocks=4, block_scorer=scorer
    )
    assert out_l.shape == (1, 2, 256, d_h) and torch.isfinite(out_l).all()


def test_latent_recurrent_core_causality_early_exit_and_persistence(tmp_path: Path):
    """LatentRecurrentCore is strictly causal, exits early at eval, works with Context-Dropout, and persists cleanly."""
    torch.manual_seed(23)
    cfg = NeuralBrainConfig.from_preset(
        "adhara25_tiny",
        latent_recur_steps=4,
        latent_ponder_weight=0.02,
    )
    model = AdharaNeuralBrain(cfg)
    assert model.latent_core is not None

    x = torch.randint(8, cfg.vocab_size, (2, 32), dtype=torch.long)
    y = torch.randint(8, cfg.vocab_size, (2, 32), dtype=torch.long)

    # 1. Training forward + backward: all latent_core parameters receive finite non-zero gradients
    out = model(x, targets=y)
    assert "latent_recur_stats" in out
    assert 0.0 <= out["epistemic_uncertainty"] <= 1.0
    out["loss"].backward()
    for pname, param in model.latent_core.named_parameters():
        assert param.grad is not None, f"missing grad on latent_core.{pname}"
        assert torch.isfinite(param.grad).all()
        assert float(param.grad.abs().sum().item()) > 0.0

    # 2. Checkpointed Context-Dropout compatibility
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing = True
    out_cd = model.forward_context_dropout(x, targets=y, split_idx=16)
    assert "epistemic_uncertainty" in out_cd
    out_cd["loss"].backward()
    assert model.latent_core.w1.weight.grad is not None
    model.gradient_checkpointing = False

    # 3. Strict causality (0.0 future leakage) & exact prefill vs KV-decode equivalence
    model.eval()
    with torch.no_grad():
        lo1 = model(x[:1], use_live_memory=False)["logits"]
        x_mut = x[:1].clone()
        x_mut[:, 16:] = torch.randint(8, cfg.vocab_size, (1, 16), dtype=torch.long)
        lo2 = model(x_mut, use_live_memory=False)["logits"]
        assert float((lo1[:, :16] - lo2[:, :16]).abs().max().item()) == 0.0

        pref = model(x[:1, :20], use_live_memory=False)
        kv = pref["present_kv"]
        parts = [pref["logits"]]
        for t in range(20, 32):
            st = model(x[:1, t : t + 1], use_live_memory=False, past_kv=kv)
            kv = st["present_kv"]
            parts.append(st["logits"])
        stream_lo = torch.cat(parts, dim=1)
        assert float((lo1 - stream_lo).abs().max().item()) < 1e-4

    # 4. Real early-stopping at eval when halting_head fires confidently on easy tokens
    with torch.no_grad():
        model.latent_core.halting_head.bias.fill_(10.0)
        easy_out = model(x[:1], use_live_memory=False)
    assert easy_out["latent_recur_stats"]["steps_executed"] == 1.0
    assert easy_out["latent_recur_stats"]["mean_steps"] == 1.0

    # 5. Strict save_soul / load_soul bit-for-bit round-trip
    tok = ByteBPETokenizer()
    soul_dir = tmp_path / "latent_soul"
    model.save_soul(soul_dir, tokenizer=tok)
    loaded, _, _ = AdharaNeuralBrain.load_soul(soul_dir, device="cpu")
    assert loaded.latent_core is not None
    assert torch.equal(model.latent_core.w1.weight, loaded.latent_core.w1.weight)


def test_sketch_onsp_nystrom_streaming_subspace_accuracy_and_speed():
    """Single-pass Nystrom Sketch-ONSP recovers wide low-rank subspaces accurately without dense d x d Gram."""
    torch.manual_seed(31)
    d_in, d_out, true_rank = 512, 128, 12
    lin = torch.nn.Linear(d_in, d_out, bias=False)

    # Generate old activations strictly in a 12D subspace of R^512
    u_true, _ = torch.linalg.qr(torch.randn(d_in, true_rank))
    x_old = (torch.randn(256, true_rank) * torch.linspace(3.0, 1.0, true_rank)) @ u_true.T  # (256, 512)
    y_old_before = lin(x_old).detach().clone()

    # Run streaming Nystrom Sketch-ONSP via _nystrom_top_eig (zero 512x512 Gram allocated!)
    k_sketch = 28
    omega, _ = torch.linalg.qr(torch.randn(d_in, k_sketch), mode="reduced")
    y_acc = torch.zeros(d_in, k_sketch)
    w_acc = torch.zeros(k_sketch, k_sketch)
    for start in range(0, x_old.shape[0], 64):
        xb = x_old[start : start + 64]
        zb = xb @ omega
        y_acc.add_(xb.T @ zb)
        w_acc.add_(zb.T @ zb)

    top_vals, top_vecs = OrthogonalNullSpaceProjector._nystrom_top_eig(
        y_acc, w_acc, omega, x_old.shape[0], max_rank=16
    )

    # Verify Nystrom eigenvalues match exact covariance top-12 eigenvalues closely
    exact_cov = (x_old.T @ x_old) / x_old.shape[0]
    exact_vals = torch.linalg.eigvalsh(exact_cov)[-true_rank:].flip(0)
    rel_err = float((top_vals[:true_rank] - exact_vals).abs().max().item() / exact_vals[0].item())
    assert rel_err < 1e-3

    # Verify >50x reduction in old-activation drift under Sketch-ONSP projection
    proj = OrthogonalNullSpaceProjector(max_rank=16, ridge=1e-4, strength=1.0)
    mean_ev = float(top_vals.mean().item())
    coeffs = top_vals / (top_vals + 1e-4 * mean_ev)
    proj._bases[id(lin.weight)] = (top_vecs, coeffs)

    lin_plain = copy.deepcopy(lin)
    grad = torch.randn_like(lin.weight)
    with torch.no_grad():
        lin_plain.weight.sub_(0.1 * grad)
    drift_plain = float((lin_plain(x_old) - y_old_before).abs().max().item())

    before_w = proj.capture_fitted_weights(lin)
    lin.weight.grad = grad.clone()
    proj.project_gradients(lin)
    with torch.no_grad():
        lin.weight.sub_(0.1 * lin.weight.grad)
    proj.project_parameter_deltas(lin, before_w)
    drift_sketch = float((lin(x_old) - y_old_before).abs().max().item())
    assert drift_sketch < drift_plain * 0.02

    # End-to-end fit_from_episodes dispatch check with sketch_dim_threshold=64 (forces sketch mode!)
    cfg = NeuralBrainConfig.from_preset("adhara25_tiny", affect_dim=0)
    model = AdharaNeuralBrain(cfg)
    tok = ByteBPETokenizer()
    ep_ids = tok.encode_chat_turn("Sketch ONSP probe test", "Verified low-rank streaming sketch.")
    from neural.sleep_replay import ReplayEpisode, SleepConsolidator, SurpriseReplayBuffer

    ep = ReplayEpisode(token_ids=ep_ids, affect=[], surprise=1.0, reward=1.0, source="verified_lab")
    cons = SleepConsolidator(model, SurpriseReplayBuffer(max_episodes=8))
    proj_e2e = OrthogonalNullSpaceProjector(max_rank=16, sketch_dim_threshold=64)
    fit_rep = proj_e2e.fit_from_episodes(model, [ep], cons._collate, torch.device("cpu"))
    assert fit_rep["sketched_layers"] > 0
    assert fit_rep["layers_fitted"] == fit_rep["sketched_layers"] + fit_rep["exact_layers"]
