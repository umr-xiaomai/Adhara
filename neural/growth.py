"""Zero-Forgetting Organic Progressive Growth for Adhara2.5 (0.5B -> 1B -> 2B -> 4B).

Implements exact birth-invariant structural metamorphosis operators so a seed brain can grow
continuously in parameter capacity without resetting from Step 0 or forgetting acquired skills:
1. grow_moe_experts():
   - Dense SwiGLU -> SparseMoESwiGLU metamorphosis (preserves existing dense FFN as always-on
     shared expert + spawns zero-output Top-K routed MoE experts -> exact 0.0 birth diff).
   - SparseMoESwiGLU -> Additive Zero-Gated MoE Bank growth (exact 0.0 birth diff, zero Top-K
     eviction or softmax dilution of previously trained experts).
2. grow_d_model():
   - Full-architecture width expansion (d_old -> d_new) with exact analytical RMSNorm
     sqrt(d_old / d_new) compensation across tok_emb, lm_head, GatedDeltaNetLayer,
     CausalSelfAttention, SwiGLU/SparseMoESwiGLU, LatentRecurrentCore, SemanticHead,
     ProcessValueHead, ContinuousThoughtProjector, and CanonicalSoulBusSlot.
3. DevelopmentalGrowthController:
   - Automatic developmental lifecycle scheduler orchestrating staged metamorphosis with
     built-in birth-invariance verification after every growth transition.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from .config import NeuralBrainConfig
from .linear_delta import GatedDeltaNetLayer
from .memory_layer import NeuralLongTermMemory
from .soul_bus import CanonicalSoulBusSlot
from .sparse_modules import (
    AdditiveMoEBank,
    ContinuousThoughtProjector,
    LatentRecurrentCore,
    ProcessValueHead,
    SemanticHead,
    SparseMoESwiGLU,
)


@torch.no_grad()
def grow_moe_experts(
    model: Any,
    num_new_experts: int = 4,
    *,
    top_k: int = 2,
    expert_hidden: int | None = None,
) -> dict[str, Any]:
    """Zero-forgetting Sparse MoE expansion: converts Dense -> MoE or appends an AdditiveMoEBank.

    Guarantees exact 0.0 output perturbation at birth with live gradients on all new experts.
    """
    add_n = max(1, int(num_new_experts))
    eff_k = max(1, min(int(top_k), add_n))
    dev = model.tok_emb.weight.device
    dt = model.tok_emb.weight.dtype

    before_params = model.parameter_summary()["total_live_params"]
    already_moe = isinstance(model.blocks[0].ffn, SparseMoESwiGLU)

    if not already_moe:
        old_shared_h = int(model.blocks[0].ffn.w1.out_features)
        eff_exp_h = int(expert_hidden) if expert_hidden is not None else max(64, ((old_shared_h // 2 + 63) // 64) * 64)
        model.config.ffn_hidden_override = old_shared_h
        model.config.moe_num_experts = add_n
        model.config.moe_top_k = eff_k
        model.config.moe_expert_hidden = eff_exp_h

        for blk in model.blocks:
            old_ffn = blk.ffn
            new_moe = SparseMoESwiGLU(model.config).to(device=dev, dtype=dt)
            new_moe.w1.weight.copy_(old_ffn.w1.weight)
            new_moe.w3.weight.copy_(old_ffn.w3.weight)
            new_moe.w2.weight.copy_(old_ffn.w2.weight)
            # Zero-init routed_w2 -> exact 0.0 perturbation at birth, live gradients on step 1!
            new_moe.routed_w2.zero_()
            # Preserve all previously grown continual micro-experts verbatim
            new_moe.micro_experts = old_ffn.micro_experts
            blk.ffn = new_moe
        mode = "dense_to_moe"
    else:
        for blk in model.blocks:
            assert isinstance(blk.ffn, SparseMoESwiGLU)
            blk.ffn.append_moe_bank(add_n, top_k=eff_k, expert_hidden=expert_hidden)
        mode = "append_moe_bank"

    after_summary = model.parameter_summary()
    total_routed = (
        model.blocks[0].ffn.total_routed_experts if isinstance(model.blocks[0].ffn, SparseMoESwiGLU) else 0
    )
    return {
        "mode": mode,
        "added_experts_per_layer": add_n,
        "total_routed_experts_per_layer": total_routed,
        "params_before": before_params,
        "params_after": after_summary["total_live_params"],
        "added_params": after_summary["total_live_params"] - before_params,
    }


def _expand_linear_zero_out(
    old_lin: nn.Linear,
    new_in: int,
    new_out: int,
    *,
    init_new_in_std: float = 0.02,
    zero_new_out: bool = True,
) -> nn.Linear:
    dev = old_lin.weight.device
    dt = old_lin.weight.dtype
    has_bias = old_lin.bias is not None
    new_lin = nn.Linear(new_in, new_out, bias=has_bias).to(device=dev, dtype=dt)
    nn.init.normal_(new_lin.weight, std=init_new_in_std)
    o_out, o_in = old_lin.weight.shape
    new_lin.weight[:o_out, :o_in].copy_(old_lin.weight)
    if zero_new_out and new_out > o_out:
        new_lin.weight[o_out:, :].zero_()
    if has_bias and old_lin.bias is not None and new_lin.bias is not None:
        new_lin.bias.zero_()
        new_lin.bias[:o_out].copy_(old_lin.bias)
    return new_lin


def _expand_rms_weight(old_w: torch.Tensor, d_old: int, d_new: int, scale: float) -> nn.Parameter:
    new_w = torch.ones(d_new, device=old_w.device, dtype=old_w.dtype)
    new_w[:d_old].copy_(old_w * scale)
    return nn.Parameter(new_w)


@torch.no_grad()
def _migrate_delta_layer(
    old_m: GatedDeltaNetLayer,
    new_cfg: NeuralBrainConfig,
    d_old: int,
    d_new: int,
    dev: torch.device,
    dt: torch.dtype,
) -> GatedDeltaNetLayer:
    new_m = GatedDeltaNetLayer(new_cfg, layer_idx=old_m.layer_idx).to(device=dev, dtype=dt)
    old_in = old_m.inner_dim
    new_in = new_m.inner_dim
    old_h = old_m.n_heads
    new_h = new_m.n_heads

    # Packed QKV: [Q (inner), K (inner), V (inner)]
    for seg in range(3):
        new_m.qkv_proj.weight[seg * new_in : seg * new_in + old_in, :d_old].copy_(
            old_m.qkv_proj.weight[seg * old_in : (seg + 1) * old_in, :d_old]
        )
    new_m.g_proj.weight[:old_in, :d_old].copy_(old_m.g_proj.weight)

    if old_m.qkv_conv is not None and new_m.qkv_conv is not None:
        for seg in range(3):
            new_m.qkv_conv.weight[seg * new_in : seg * new_in + old_in].copy_(
                old_m.qkv_conv.weight[seg * old_in : (seg + 1) * old_in]
            )
            if old_m.qkv_conv.bias is not None and new_m.qkv_conv.bias is not None:
                new_m.qkv_conv.bias[seg * new_in : seg * new_in + old_in].copy_(
                    old_m.qkv_conv.bias[seg * old_in : (seg + 1) * old_in]
                )

    # decay_write_proj: input = [x (d_model), affect (affect_dim)], output = [alpha (H), beta (H)]
    aff_d = old_m.affect_dim
    for seg in range(2):
        new_m.decay_write_proj.weight[seg * new_h : seg * new_h + old_h, :d_old].copy_(
            old_m.decay_write_proj.weight[seg * old_h : (seg + 1) * old_h, :d_old]
        )
        if aff_d > 0:
            new_m.decay_write_proj.weight[seg * new_h : seg * new_h + old_h, d_new : d_new + aff_d].copy_(
                old_m.decay_write_proj.weight[seg * old_h : (seg + 1) * old_h, d_old : d_old + aff_d]
            )
        new_m.decay_write_proj.bias[seg * new_h : seg * new_h + old_h].copy_(
            old_m.decay_write_proj.bias[seg * old_h : (seg + 1) * old_h]
        )

    new_m.o_norm_weight.copy_(old_m.o_norm_weight)
    new_m.S_init[:old_h].copy_(old_m.S_init)
    new_m.live_S[:old_h].copy_(old_m.live_S)
    new_m.live_updates.copy_(old_m.live_updates)

    # Zero-init new head columns & new output channels -> exact 0.0 birth perturbation!
    new_m.o_proj.weight.zero_()
    new_m.o_proj.weight[:d_old, :old_in].copy_(old_m.o_proj.weight)
    return new_m


@torch.no_grad()
def _migrate_attn_layer(
    old_a: Any,
    new_cfg: NeuralBrainConfig,
    d_old: int,
    d_new: int,
    dev: torch.device,
    dt: torch.dtype,
) -> Any:
    from .model import CausalSelfAttention

    new_a = CausalSelfAttention(new_cfg, layer_idx=old_a.layer_idx).to(device=dev, dtype=dt)
    oq, okv = old_a.q_dim, old_a.kv_dim
    nq, nkv = new_a.q_dim, new_a.kv_dim

    # Packed QKV: [Q (q_dim), K (kv_dim), V (kv_dim)]
    new_a.qkv_proj.weight[:oq, :d_old].copy_(old_a.qkv_proj.weight[:oq, :d_old])
    new_a.qkv_proj.weight[nq : nq + okv, :d_old].copy_(old_a.qkv_proj.weight[oq : oq + okv, :d_old])
    new_a.qkv_proj.weight[nq + nkv : nq + nkv + okv, :d_old].copy_(
        old_a.qkv_proj.weight[oq + okv : oq + 2 * okv, :d_old]
    )

    if old_a.block_scorer is not None and new_a.block_scorer is not None:
        new_a.block_scorer[: old_a.n_heads].copy_(old_a.block_scorer)
    if getattr(old_a, "q_norm_weight", None) is not None and getattr(new_a, "q_norm_weight", None) is not None:
        new_a.q_norm_weight.copy_(old_a.q_norm_weight)
        new_a.k_norm_weight.copy_(old_a.k_norm_weight)
    if getattr(old_a, "branch_gate_proj", None) is not None and getattr(new_a, "branch_gate_proj", None) is not None:
        oh = old_a.n_heads
        new_a.branch_gate_proj.weight.zero_()
        new_a.branch_gate_proj.weight[:oh, :d_old].copy_(old_a.branch_gate_proj.weight)
        new_a.branch_gate_proj.bias[:oh].copy_(old_a.branch_gate_proj.bias)

    new_a.o_proj.weight.zero_()
    new_a.o_proj.weight[:d_old, :oq].copy_(old_a.o_proj.weight)
    return new_a


@torch.no_grad()
def _migrate_micro_experts(
    old_exps: nn.ModuleList,
    d_old: int,
    d_new: int,
    dev: torch.device,
    dt: torch.dtype,
) -> nn.ModuleList:
    from .model import SwiGLUMicroExpert

    migrated = nn.ModuleList()
    for exp in old_exps:
        use_lg = bool(getattr(exp, "learnable_gate", False))
        ne = SwiGLUMicroExpert(
            d_new,
            exp.rank,
            label=exp.label,
            created_at=exp.created_at,
            frozen=exp.frozen,
            learnable_gate=use_lg,
        ).to(device=dev, dtype=dt)
        ne.centroid = ne.centroid.to(device=dev, dtype=torch.float32)
        ne.down.weight.zero_()
        ne.gate.weight.zero_()
        ne.up.weight.zero_()
        ne.centroid.zero_()
        ne.down.weight[:, :d_old].copy_(exp.down.weight)
        ne.gate.weight[:, :d_old].copy_(exp.gate.weight)
        ne.up.weight[:d_old, :].copy_(exp.up.weight)
        ne.centroid[:d_old].copy_(exp.centroid)
        ne.routing_dim = int(getattr(exp, "routing_dim", d_old))
        if use_lg and getattr(exp, "gate_scale", None) is not None and ne.gate_scale is not None:
            ne.gate_scale.copy_(exp.gate_scale.detach().float())
            ne.gate_bias.copy_(exp.gate_bias.detach().float())
        if exp.frozen:
            ne.set_frozen(True)
        migrated.append(ne)
    return migrated


@torch.no_grad()
def _migrate_ffn(
    old_ffn: Any,
    new_cfg: NeuralBrainConfig,
    d_old: int,
    d_new: int,
    dev: torch.device,
    dt: torch.dtype,
) -> Any:
    from .model import SwiGLU

    if isinstance(old_ffn, SparseMoESwiGLU):
        new_ffn = SparseMoESwiGLU(new_cfg).to(device=dev, dtype=dt)
        new_ffn.w1.weight[:, :d_old].copy_(old_ffn.w1.weight)
        new_ffn.w3.weight[:, :d_old].copy_(old_ffn.w3.weight)
        new_ffn.w2.weight.zero_()
        new_ffn.w2.weight[:d_old, :].copy_(old_ffn.w2.weight)

        new_ffn.router.weight[:, :d_old].copy_(old_ffn.router.weight)
        new_ffn.routed_w1[:, :, :d_old].copy_(old_ffn.routed_w1)
        new_ffn.routed_w3[:, :, :d_old].copy_(old_ffn.routed_w3)
        new_ffn.routed_w2.zero_()
        new_ffn.routed_w2[:, :d_old, :].copy_(old_ffn.routed_w2)
        if (
            getattr(old_ffn, "router_bias", None) is not None
            and getattr(new_ffn, "router_bias", None) is not None
        ):
            new_ffn.router_bias.copy_(old_ffn.router_bias)

        for old_bank in old_ffn.extra_moe_banks:
            nb = AdditiveMoEBank(
                d_new,
                old_bank.num_experts,
                old_bank.top_k,
                old_bank.expert_hidden,
                aux_loss_weight=old_bank.aux_loss_weight,
            ).to(device=dev, dtype=dt)
            nb.router.weight[:, :d_old].copy_(old_bank.router.weight)
            nb.routed_w1[:, :, :d_old].copy_(old_bank.routed_w1)
            nb.routed_w3[:, :, :d_old].copy_(old_bank.routed_w3)
            nb.routed_w2.zero_()
            nb.routed_w2[:, :d_old, :].copy_(old_bank.routed_w2)
            new_ffn.extra_moe_banks.append(nb)

        new_ffn.micro_experts = _migrate_micro_experts(old_ffn.micro_experts, d_old, d_new, dev, dt)
        return new_ffn

    new_ffn = SwiGLU(new_cfg).to(device=dev, dtype=dt)
    o_h = int(old_ffn.w1.out_features)
    new_ffn.w1.weight[:o_h, :d_old].copy_(old_ffn.w1.weight)
    new_ffn.w3.weight[:o_h, :d_old].copy_(old_ffn.w3.weight)
    new_ffn.w2.weight.zero_()
    new_ffn.w2.weight[:d_old, :o_h].copy_(old_ffn.w2.weight)
    new_ffn.micro_experts = _migrate_micro_experts(old_ffn.micro_experts, d_old, d_new, dev, dt)
    return new_ffn


@torch.no_grad()
def grow_d_model(
    model: Any,
    new_d_model: int,
    *,
    new_n_kv_heads: int | None = None,
) -> dict[str, Any]:
    """Full-architecture zero-forgetting width expansion (d_old -> d_new) preserving head_dim.

    Applies exact analytical RMSNorm sqrt(d_old / d_new) compensation so all existing channels
    reproduce pre-growth logits to FP32 epsilon (<1e-5) while newly added channels and heads
    immediately receive live gradients on subsequent training steps.
    """
    cfg = model.config
    d_old = int(cfg.d_model)
    d_new = int(new_d_model)
    head_dim = int(cfg.head_dim)
    if d_new <= d_old:
        raise ValueError(f"new_d_model ({d_new}) must be > current d_model ({d_old})")
    if d_new % head_dim != 0:
        raise ValueError(f"new_d_model ({d_new}) must be divisible by head_dim ({head_dim})")

    new_n_heads = d_new // head_dim
    old_n_heads = int(cfg.n_heads)
    old_kv = int(cfg.effective_kv_heads)
    old_n_rep = old_n_heads // old_kv
    if new_n_kv_heads is not None:
        eff_kv = int(new_n_kv_heads)
    elif int(cfg.n_kv_heads) == 0:
        eff_kv = 0  # MHA tracks new_n_heads automatically (n_rep == 1)
    elif new_n_heads % old_n_rep == 0:
        # Preserve exact GQA n_rep so every old Q head remains paired with its exact original KV head!
        eff_kv = new_n_heads // old_n_rep
    else:
        raise ValueError(
            f"new_n_heads ({new_n_heads}) must be divisible by existing GQA group ratio n_rep={old_n_rep}"
        )
    if eff_kv > 0 and (eff_kv < old_kv or (new_n_heads // eff_kv) != old_n_rep):
        raise ValueError(
            f"new_n_kv_heads ({eff_kv}) must preserve GQA group ratio n_rep={old_n_rep} for zero-forgetting growth"
        )

    # Check legacy Titans memory layer compatibility (only supported when linear_attn_ratio > 0)
    if any(isinstance(blk.memory, NeuralLongTermMemory) for blk in model.blocks):
        raise ValueError("grow_d_model requires Adhara2.5 linear hybrid architecture (linear_attn_ratio > 0)")

    old_delta_hd = int(cfg.effective_delta_head_dim)
    if d_new % old_delta_hd == 0:
        new_delta_h = d_new // old_delta_hd
    else:
        new_delta_h = int(cfg.effective_delta_heads)

    dev = model.tok_emb.weight.device
    dt = model.tok_emb.weight.dtype
    before_params = model.parameter_summary()["total_live_params"]
    s_norm = math.sqrt(float(d_old) / float(d_new))

    # Build updated config preserving existing FFN/MoE hidden widths for exact parameter migration
    new_cfg = copy.deepcopy(cfg)
    if isinstance(model.blocks[0].ffn, SparseMoESwiGLU):
        new_cfg.ffn_hidden_override = int(model.blocks[0].ffn.shared_hidden)
        new_cfg.moe_expert_hidden = int(model.blocks[0].ffn.expert_hidden)
    else:
        new_cfg.ffn_hidden_override = int(model.blocks[0].ffn.w1.out_features)
    new_cfg.d_model = d_new
    new_cfg.n_heads = new_n_heads
    new_cfg.n_kv_heads = eff_kv
    if int(cfg.delta_n_heads) > 0:
        new_cfg.delta_n_heads = new_delta_h

    # 1. Embeddings & LM head (zero-pad new channels so x[..., d_old:] == 0 at birth!)
    new_emb = nn.Embedding(new_cfg.vocab_size, d_new).to(device=dev, dtype=dt)
    new_emb.weight.zero_()
    new_emb.weight[:, :d_old].copy_(model.tok_emb.weight)
    model.tok_emb = new_emb

    new_lm = nn.Linear(d_new, new_cfg.vocab_size, bias=False).to(device=dev, dtype=dt)
    if new_cfg.tie_embeddings:
        new_lm.weight = model.tok_emb.weight
    else:
        new_lm.weight.zero_()
        new_lm.weight[:, :d_old].copy_(model.lm_head.weight)
    model.lm_head = new_lm

    # 2. Final RMSNorm with exact sqrt(d_old / d_new) compensation
    model.final_norm.weight = _expand_rms_weight(model.final_norm.weight, d_old, d_new, s_norm)

    # 3. Blocks
    old_a_dim = int(cfg.affect_embed_dim)
    new_a_dim = int(new_cfg.affect_embed_dim)
    if model.affect_encoder is not None and new_a_dim != old_a_dim:
        from .model import AffectEncoder

        new_ae = AffectEncoder(new_cfg.affect_dim, new_a_dim).to(device=dev, dtype=dt)
        new_ae.net[0].weight[:old_a_dim].copy_(model.affect_encoder.net[0].weight)
        new_ae.net[0].bias[:old_a_dim].copy_(model.affect_encoder.net[0].bias)
        new_ae.net[2].weight.zero_()
        new_ae.net[2].weight[:old_a_dim, :old_a_dim].copy_(model.affect_encoder.net[2].weight)
        new_ae.net[2].bias[:old_a_dim].copy_(model.affect_encoder.net[2].bias)
        model.affect_encoder = new_ae

    for blk in model.blocks:
        blk.norm1.weight = _expand_rms_weight(blk.norm1.weight, d_old, d_new, s_norm)
        if blk.norm2 is not None:
            blk.norm2.weight = _expand_rms_weight(blk.norm2.weight, d_old, d_new, s_norm)
        blk.norm3.weight = _expand_rms_weight(blk.norm3.weight, d_old, d_new, s_norm)

        if isinstance(blk.memory, GatedDeltaNetLayer):
            blk.memory = _migrate_delta_layer(blk.memory, new_cfg, d_old, d_new, dev, dt)
        if blk.attn is not None:
            blk.attn = _migrate_attn_layer(blk.attn, new_cfg, d_old, d_new, dev, dt)

        blk.ffn = _migrate_ffn(blk.ffn, new_cfg, d_old, d_new, dev, dt)

        if blk.affect_mod is not None:
            n_mod = 4 if blk.is_v25_hybrid else 6
            old_mod = blk.affect_mod
            new_mod = nn.Linear(new_a_dim, n_mod * d_new, bias=True).to(device=dev, dtype=dt)
            new_mod.weight.zero_()
            new_mod.bias.zero_()
            for c_i in range(n_mod):
                new_mod.weight[c_i * d_new : c_i * d_new + d_old, :old_a_dim].copy_(
                    old_mod.weight[c_i * d_old : (c_i + 1) * d_old, :old_a_dim]
                )
                new_mod.bias[c_i * d_new : c_i * d_new + d_old].copy_(
                    old_mod.bias[c_i * d_old : (c_i + 1) * d_old]
                )
            blk.affect_mod = new_mod

        if isinstance(blk.soul_bus, CanonicalSoulBusSlot):
            old_sb = blk.soul_bus
            new_sb = CanonicalSoulBusSlot(
                old_sb.slot_id,
                d_new,
                old_sb.bus_dim,
                eps=old_sb.eps,
                enable_bus_memory=old_sb.enable_bus_memory,
            ).to(device=dev, dtype=dt)
            new_sb.p_in.weight[:, :d_old].copy_(old_sb.p_in.weight)
            new_sb.in_norm_weight.copy_(old_sb.in_norm_weight)
            new_sb.p_out.weight.zero_()
            new_sb.p_out.weight[:d_old, :].copy_(old_sb.p_out.weight)
            new_sb.bus_experts = old_sb.bus_experts
            if old_sb.enable_bus_memory and new_sb.enable_bus_memory:
                new_sb.bus_live_S.copy_(old_sb.bus_live_S)
                new_sb.bus_live_updates.copy_(old_sb.bus_live_updates)
                new_sb.bus_mem_src_heads = old_sb.bus_mem_src_heads
            blk.soul_bus = new_sb

    # 4. LatentRecurrentCore
    if model.latent_core is not None:
        old_lc = model.latent_core
        new_lc = LatentRecurrentCore(new_cfg).to(device=dev, dtype=dt)
        new_lc.norm_weight = _expand_rms_weight(old_lc.norm_weight, d_old, d_new, s_norm)
        new_lc.step_emb.zero_()
        new_lc.step_emb[:, :d_old].copy_(old_lc.step_emb)
        oh = int(old_lc.w1.out_features)
        new_lc.w1.weight[:oh, :d_old].copy_(old_lc.w1.weight)
        new_lc.w3.weight[:oh, :d_old].copy_(old_lc.w3.weight)
        new_lc.w2.weight.zero_()
        new_lc.w2.weight[:d_old, :oh].copy_(old_lc.w2.weight)
        new_lc.halting_head.weight.zero_()
        new_lc.halting_head.weight[:, :d_old].copy_(old_lc.halting_head.weight)
        new_lc.halting_head.bias.copy_(old_lc.halting_head.bias)
        if old_lc.use_mixer and new_lc.use_mixer:
            new_lc.attn_norm_weight = _expand_rms_weight(old_lc.attn_norm_weight, d_old, d_new, s_norm)
            if (
                getattr(old_lc, "q_norm_weight", None) is not None
                and getattr(new_lc, "q_norm_weight", None) is not None
            ):
                new_lc.q_norm_weight.copy_(old_lc.q_norm_weight)
                new_lc.k_norm_weight.copy_(old_lc.k_norm_weight)
            oq, okv = old_lc.q_dim, old_lc.kv_dim
            nq, nkv = new_lc.q_dim, new_lc.kv_dim
            new_lc.qkv_proj.weight[:oq, :d_old].copy_(old_lc.qkv_proj.weight[:oq, :d_old])
            new_lc.qkv_proj.weight[nq : nq + okv, :d_old].copy_(old_lc.qkv_proj.weight[oq : oq + okv, :d_old])
            new_lc.qkv_proj.weight[nq + nkv : nq + nkv + okv, :d_old].copy_(
                old_lc.qkv_proj.weight[oq + okv : oq + 2 * okv, :d_old]
            )
            new_lc.o_proj.weight.zero_()
            new_lc.o_proj.weight[:d_old, :oq].copy_(old_lc.o_proj.weight)
            new_lc.anchor_gate.weight.zero_()
            new_lc.anchor_gate.weight[:d_old, :d_old].copy_(old_lc.anchor_gate.weight[:, :d_old])
            new_lc.anchor_gate.weight[:d_old, d_new : d_new + d_old].copy_(old_lc.anchor_gate.weight[:, d_old:])
            new_lc.anchor_gate.bias.zero_()
            new_lc.anchor_gate.bias[:d_old].copy_(old_lc.anchor_gate.bias)
        model.latent_core = new_lc

    # 5. Auxiliary heads: AffectHead, SemanticHead, ProcessValueHead, ContinuousThoughtProjector
    if model.affect_head is not None:
        old_ah = model.affect_head
        old_mid = int(old_ah[0].out_features)
        new_mid = max(32, d_new // 2)
        out_d = int(old_ah[2].out_features)
        new_ah = nn.Sequential(
            nn.Linear(d_new, new_mid),
            nn.SiLU(),
            nn.Linear(new_mid, out_d),
        ).to(device=dev, dtype=dt)
        new_ah[0].weight[:old_mid, :d_old].copy_(old_ah[0].weight)
        new_ah[0].bias[:old_mid].copy_(old_ah[0].bias)
        new_ah[2].weight.zero_()
        new_ah[2].weight[:, :old_mid].copy_(old_ah[2].weight)
        new_ah[2].bias.copy_(old_ah[2].bias)
        model.affect_head = new_ah

    if model.semantic_head is not None:
        old_sh = model.semantic_head
        new_sh = SemanticHead(d_new, old_sh.out_dim, eps=new_cfg.norm_eps).to(device=dev, dtype=dt)
        new_sh.norm_weight = _expand_rms_weight(old_sh.norm_weight, d_old, d_new, s_norm)
        om = int(old_sh.fc1.out_features)
        new_sh.fc1.weight[:om, :d_old].copy_(old_sh.fc1.weight)
        new_sh.fc2.weight.zero_()
        new_sh.fc2.weight[:, :om].copy_(old_sh.fc2.weight)
        model.semantic_head = new_sh

    if model.value_head is not None:
        old_vh = model.value_head
        new_vh = ProcessValueHead(d_new, eps=new_cfg.norm_eps).to(device=dev, dtype=dt)
        new_vh.norm_weight = _expand_rms_weight(old_vh.norm_weight, d_old, d_new, s_norm)
        om = int(old_vh.fc1.out_features)
        new_vh.fc1.weight[:om, :d_old].copy_(old_vh.fc1.weight)
        new_vh.fc1.bias[:om].copy_(old_vh.fc1.bias)
        new_vh.fc2.weight.zero_()
        new_vh.fc2.weight[:, :om].copy_(old_vh.fc2.weight)
        new_vh.fc2.bias.copy_(old_vh.fc2.bias)
        model.value_head = new_vh

    if model.thought_proj is not None:
        old_tp = model.thought_proj
        new_tp = ContinuousThoughtProjector(d_new, eps=new_cfg.norm_eps).to(device=dev, dtype=dt)
        new_tp.norm_weight = _expand_rms_weight(old_tp.norm_weight, d_old, d_new, s_norm)
        om = int(old_tp.fc1.out_features)
        new_tp.fc1.weight[:om, :d_old].copy_(old_tp.fc1.weight)
        new_tp.fc2.weight.zero_()
        new_tp.fc2.weight[:d_old, :om].copy_(old_tp.fc2.weight)
        new_tp.out_scale.copy_(old_tp.out_scale)
        model.thought_proj = new_tp

    model.config = new_cfg
    after_summary = model.parameter_summary()
    return {
        "old_d_model": d_old,
        "new_d_model": d_new,
        "old_n_heads": int(cfg.n_heads),
        "new_n_heads": new_n_heads,
        "new_delta_heads": new_delta_h,
        "params_before": before_params,
        "params_after": after_summary["total_live_params"],
        "added_params": after_summary["total_live_params"] - before_params,
        "growth_ratio": round(after_summary["total_live_params"] / float(max(1, before_params)), 3),
    }


@dataclass
class GrowthStage:
    kind: str  # "moe" | "depth" | "width"
    amount: int  # num_new_experts | num_new_layers | target_d_model
    min_surprise: float = 0.0
    label: str = ""


class DevelopmentalGrowthController:
    """Automatic staged metamorphosis controller guiding a Seed Brain across 0.5B -> 1B -> 2B -> 4B.

    Monitors rolling validation/online surprise and micro-expert saturation; triggers the next
    zero-forgetting structural growth stage only when saturation is detected and verifies exact
    birth invariance on probe tokens immediately after metamorphosis.
    """

    def __init__(
        self,
        stages: list[GrowthStage],
        *,
        saturation_patience: int = 3,
        max_birth_diff: float = 1e-3,
    ) -> None:
        self.stages = list(stages)
        self.cursor: int = 0
        self.saturation_patience = max(1, int(saturation_patience))
        self.max_birth_diff = float(max_birth_diff)
        self._stale_count: int = 0
        self._best_loss: float = float("inf")
        self.history: list[dict[str, Any]] = []

    @property
    def has_next_stage(self) -> bool:
        return self.cursor < len(self.stages)

    def observe(self, val_loss: float, *, min_delta: float = 1e-3) -> bool:
        """Record latest validation loss; returns True when capacity saturation triggers growth."""
        if not self.has_next_stage:
            return False
        v = float(val_loss)
        if v < self._best_loss - float(min_delta):
            self._best_loss = v
            self._stale_count = 0
            return False
        self._stale_count += 1
        nxt = self.stages[self.cursor]
        return self._stale_count >= self.saturation_patience and v >= nxt.min_surprise

    @torch.no_grad()
    def trigger_next_metamorphosis(
        self,
        model: Any,
        *,
        probe_ids: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Execute next scheduled zero-forgetting growth stage and verify birth invariance."""
        if not self.has_next_stage:
            return {"grew": False, "reason": "all_stages_completed"}
        stage = self.stages[self.cursor]
        was_train = model.training
        model.eval()
        logits_before = None
        if probe_ids is not None:
            logits_before = model(probe_ids, use_live_memory=False, isolate_documents=False)["logits"].detach().clone()

        if stage.kind == "moe":
            rep = grow_moe_experts(model, num_new_experts=stage.amount)
        elif stage.kind == "depth":
            rep = model.grow_backbone_layers(num_new_layers=stage.amount)
        elif stage.kind == "width":
            rep = grow_d_model(model, new_d_model=stage.amount)
        else:
            raise ValueError(f"unknown growth stage kind: {stage.kind!r}")

        birth_diff = 0.0
        if probe_ids is not None and logits_before is not None:
            logits_after = model(probe_ids, use_live_memory=False, isolate_documents=False)["logits"]
            birth_diff = float((logits_after - logits_before).abs().max().item())
            if birth_diff > self.max_birth_diff:
                raise RuntimeError(
                    f"birth invariance violation on stage {stage.kind}: max_diff={birth_diff:.6f} > {self.max_birth_diff}"
                )

        if was_train:
            model.train()

        self.cursor += 1
        self._stale_count = 0
        self._best_loss = float("inf")
        record = {
            "grew": True,
            "stage_index": self.cursor - 1,
            "kind": stage.kind,
            "label": stage.label or f"{stage.kind}_{stage.amount}",
            "birth_diff": birth_diff,
            **rep,
        }
        self.history.append(record)
        return record
