"""Public structural, causal-ablation, and cold-subprocess audit suite for Adhara-SRG."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .model import AdharaSRG
from .tokenizer import ByteBPETokenizer

FORBIDDEN_LAYERED_PATTERNS = (
    "layers.",
    "blocks.",
    ".mlp.",
    ".moe.gate",
    "transformer.h.",
)


def anatomy_report(model: AdharaSRG) -> dict[str, Any]:
    """Verify state_dict contains zero rigid Transformer layer stacks or static layered MoEs."""
    keys = list(model.state_dict().keys())
    layered_violations = [k for k in keys if any(pat in k for pat in FORBIDDEN_LAYERED_PATTERNS)]
    has_paged_pool = any(k.startswith("unit_pool.pages.") for k in keys)
    has_seq_ops = any(k.startswith("sequence_ops.") for k in keys)
    has_transitions = any(k.endswith(".E") or k.endswith(".E_q") or k.endswith(".transition_proj.weight") for k in keys)
    params = model.parameter_report()
    return {
        "passed": (not layered_violations) and has_paged_pool and has_seq_ops and has_transitions,
        "layered_violations": layered_violations,
        "has_paged_unit_pool": has_paged_pool,
        "has_autonomous_sequence_ops": has_seq_ops,
        "has_transition_projections": has_transitions,
        "state_dict_key_count": len(keys),
        "sample_keys": keys[:12],
        "parameters": params,
    }


@torch.no_grad()
def measured_active_params(model: AdharaSRG, input_ids: torch.Tensor) -> dict[str, int | float]:
    """Count distinct weights on each token's realized path at nominal depth.

    Routing keys are reported separately, counting the full candidate budget for indexed dispatch. Counts describe logical dispatch,
    not padded kernels, cached history, or bytes read by the accelerator.
    """
    if input_ids.ndim != 2 or not input_ids.numel():
        raise ValueError("expected nonempty [batch, length] token IDs")
    was_training = model.training
    try:
        model.eval()
        out = model(input_ids.to(model.tok_emb.weight.device), record_trace=True, update_stats=False)
    finally:
        model.train(was_training)
    trace = out["trace"]
    # Each row corresponds to one token, across every step and Top-K seat.
    def paths(name: str) -> torch.Tensor:
        return trace[name].permute(1, 2, 0, 3).reshape(input_ids.numel(), -1)

    units = paths("unit_tensor").sort(dim=1).values
    unique = 1 + (units[:, 1:] != units[:, :-1]).sum(dim=1)
    members = paths("member_tensor").sort(dim=1).values
    executed = 1 + (members[:, 1:] != members[:, :-1]).sum(dim=1)
    probes = trace.get("local_probes")
    local = float(probes.sum()) / (input_ids.numel() * trace["steps"]) if probes is not None else 0.
    ops = paths("seq_op_tensor")
    seq = model.sequence_ops
    shared = [model.routing_init, model.residual_core, model.unit_in_norm,
              model.final_norm, seq.in_norm, seq.latent_down]
    if model.aligned is not None:
        shared.append(model.aligned)
    if model.contextual is not None:
        shared.append(model.contextual)
    if model.prelude_ops is not None:
        shared.append(model.prelude_ops)
    if model.coda_ops is not None:
        shared.append(model.coda_ops)
    if model.input_inj_proj is not None:
        shared.append(model.input_inj_proj)
    if model.step_attn_res is not None:
        shared.append(model.step_attn_res)
    base = sum(p.numel() for module in shared for p in module.parameters()) + seq.op_keys.numel()
    if model.input_inj_gate is not None:
        base += model.input_inj_gate.numel()
    if model.step_embed is not None:
        base += model.step_embed.numel()
    if model.step_route_embed is not None:
        base += model.step_route_embed.numel()
    base += (model.tok_emb.weight.numel() if model.lm_head is None
             else model.d_model + model.lm_head.weight.numel())
    cfg = model.config
    unit_size = (3 * cfg.d_model + cfg.d_routing) * cfg.unit_rank + cfg.d_routing
    counts = base + executed * (unit_size - cfg.d_routing) + unique * cfg.d_routing
    extra_scores = 0
    if cfg.span_top_k:
        emitted = paths("span_unit_tensor").sort(1).values
        unique_spans = 1 + (emitted[:, 1:] != emitted[:, :-1]).sum(1)
        counts += unique_spans * cfg.unit_rank * cfg.d_model * cfg.span_width
        extra_scores = model.unit_pool.span_probe_count
    for idx, op in enumerate([*seq.attn_ops, *seq.delta_ops]):
        counts += (ops == idx).any(dim=1).long() * sum(p.numel() for p in op.parameters())
    pool_keys = model.unit_pool.total_slots
    scored = pool_keys + seq.n_total
    # A full INT8 scan still reads every direction. Count the logical key
    # once even when the float shortlist reranks the same direction.
    bank = pool_keys * cfg.unit_rank if cfg.span_top_k else 0
    indexed = bank if extra_scores < bank else 0
    including_keys = counts + (pool_keys - unique) * model.d_routing + bank * cfg.span_dim
    extra_scores += indexed
    return {
        "tokens": input_ids.numel(), "steps": trace["steps"],
        "mean_active_params": counts.double().mean().item(),
        "peak_active_params": int(counts.max().item()),
        "mean_unique_units": unique.double().mean().item(),
        "mean_parent_groups": unique.double().mean().item(),
        "mean_executed_members": executed.double().mean().item(),
        "local_dots_per_token_per_step": local,
        "local_dot_flops_per_token_per_step": 2 * local * cfg.d_routing,
        "peak_unique_units": int(unique.max().item()),
        "mean_including_all_keys": including_keys.double().mean().item(),
        "peak_including_all_keys": int(including_keys.max().item()),
        "int8_directions_per_step": indexed,
        "routing_scores_per_token_per_step": scored + extra_scores + local,
        "routing_dot_flops_per_token_per_step": 2 * ((scored + local) * model.d_routing + extra_scores * cfg.span_dim),
        "aligned_vocab_dot_flops_per_token": (
            2 * model.vocab_size * model.d_model * (2 * trace["steps"] - 1) if model.aligned is not None else 0
        ),
    }


@torch.no_grad()
def transition_ablation_report(
    model: AdharaSRG,
    input_ids: torch.Tensor,
    targets: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Causally verify that zeroing transition projections (E_i -> 0) alters routing and outputs."""
    was_training = model.training
    model.eval()
    device = model.tok_emb.weight.device
    x = input_ids.to(device)
    y = targets.to(device) if targets is not None else None

    out_full = model(x, targets=y, ablate_transitions=False, record_trace=True, update_stats=False)
    out_abl = model(x, targets=y, ablate_transitions=True, record_trace=True, update_stats=False)

    logits_full = out_full["logits"].float()
    logits_abl = out_abl["logits"].float()
    max_logit_diff = float((logits_full - logits_abl).abs().max().item())

    p_full = F.softmax(logits_full, dim=-1)
    log_p_full = F.log_softmax(logits_full, dim=-1)
    log_p_abl = F.log_softmax(logits_abl, dim=-1)
    kl_div = float((p_full * (log_p_full - log_p_abl)).sum(dim=-1).mean().item())

    path_full = out_full["trace"]["unit_tensor"]
    path_abl = out_abl["trace"]["unit_tensor"]
    routing_change_rate = float((path_full != path_abl).float().mean().item())

    ce_full = float(out_full["ce_loss"].item()) if out_full["ce_loss"] is not None else None
    ce_abl = float(out_abl["ce_loss"].item()) if out_abl["ce_loss"] is not None else None

    if was_training:
        model.train()

    return {
        "max_logit_diff": max_logit_diff,
        "mean_kl_divergence": kl_div,
        "routing_change_rate": routing_change_rate,
        "ce_full": ce_full,
        "ce_ablated": ce_abl,
        "ce_delta": (ce_abl - ce_full) if (ce_full is not None and ce_abl is not None) else None,
        "transitions_causally_active": (max_logit_diff > 1e-4) and (routing_change_rate > 0.0),
    }


@torch.no_grad()
def topology_report(
    model: AdharaSRG,
    tokenizer: ByteBPETokenizer,
    prompts: list[str],
) -> dict[str, Any]:
    """Export per-prompt sequence-op and compute-unit routing paths and cross-step revisit rates."""
    was_training = model.training
    model.eval()
    device = model.tok_emb.weight.device

    entries: list[dict[str, Any]] = []
    op_signatures: set[tuple[int, ...]] = set()
    unit_signatures: set[tuple[int, ...]] = set()

    for text in prompts:
        ids = tokenizer.encode_chat_turn(text, ai_text=None, add_bos=True, add_eos=False)
        x = torch.tensor([ids], device=device, dtype=torch.long)
        out = model(x, record_trace=True, update_stats=False)
        tr = out["trace"]
        op_path = tr["sample_last_token_seq_op_path"]
        unit_path = tr["sample_last_token_unit_path"]
        op_signatures.add(tuple(v for step in op_path for v in step))
        unit_signatures.add(tuple(v for step in unit_path for v in step))
        entries.append(
            {
                "prompt": text,
                "steps": tr["steps"],
                "revisit_rate": tr["revisit_rate"],
                "unique_seq_ops_used": tr["unique_seq_ops_used"],
                "unique_units_used": tr["unique_units_used"],
                "last_token_seq_op_path": op_path,
                "last_token_unit_path": unit_path,
            }
        )

    if was_training:
        model.train()

    return {
        "num_prompts": len(prompts),
        "distinct_seq_op_topologies": len(op_signatures),
        "distinct_unit_topologies": len(unit_signatures),
        "entries": entries,
    }


def cold_subprocess_eval(
    model_dir: str | Path,
    prompts: list[str],
    *,
    max_new_tokens: int = 24,
) -> list[dict[str, Any]]:
    """Spawn an isolated fresh Python process to load portable weights and answer cold prompts."""
    repo_root = Path(__file__).resolve().parents[1]
    code = "\n".join(
        [
            "import json, sys",
            "from adhara_core.model import AdharaSRG",
            "model_dir = sys.argv[1]",
            "prompts = json.loads(sys.argv[2])",
            "max_tok = int(sys.argv[3])",
            "m, tok = AdharaSRG.load_checkpoint(model_dir, device='cpu')",
            "m.eval()",
            "out = []",
            "for q in prompts:",
            "    res = m.reply(tok, q, max_new_tokens=max_tok, temperature=0.0, allow_write=False)",
            "    out.append({'prompt': q, 'reply': res['reply']})",
            "print(json.dumps(out, ensure_ascii=False))",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-c", code, str(Path(model_dir).resolve()), json.dumps(prompts), str(int(max_new_tokens))],
        cwd=str(repo_root),
        capture_output=True,
        encoding="utf-8",
        check=True,
        timeout=120,
    )
    return json.loads(proc.stdout.strip())
