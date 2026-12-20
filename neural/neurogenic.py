"""Adhara Original Continual-Learning Core: Event-Driven Neurogenic Plasticity & Orthogonal Null-Space Projection.

Implements HoiLai's native third paradigm beyond fixed-capacity Titans and fixed-clock HOPE:
1. Event-Driven Plasticity Controller (EventDrivenPlasticity):
   Replaces fixed step-clock schedules with surprise x semantic-novelty triage:
     - Low surprise (routine chatter/spam)               -> "skip" (zero weight writes)
     - High surprise + familiar domain (low novelty)     -> "local_overwrite" (in-place Delta-Rule update)
     - High surprise + novel domain (high novelty)       -> "neurogenesis" (spawn birth-invariant micro-expert)
2. Orthogonal Null-Space Plasticity Projector (OrthogonalNullSpaceProjector):
   Captures the low-rank empirical activation subspace U_r of old anchor probes on every
   trainable linear layer's input activations, then projects consolidation gradients into
   the ridge-regularized orthogonal complement BEFORE stepping the optimizer:
       grad_orth = grad @ (I - U_r diag(s_i^2 / (s_i^2 + lam)) U_r^T)
   Mathematically suppresses first-order interference on old knowledge prior to rollback gating.
3. Neurogenic Sparse Expert Graph Operations:
   Topology-level merge of redundant micro-experts (SVD low-rank distillation when centroid
   cosine > threshold) and synaptic pruning of inert zero-contribution experts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PAD_ID


@dataclass(frozen=True)
class PlasticityDecision:
    """Three-way event-driven plasticity decision for an incoming interaction."""

    action: str  # "skip" | "local_overwrite" | "neurogenesis"
    surprise: float
    novelty: float
    nearest_expert_index: int
    nearest_similarity: float
    write_scale: float
    reason: str


class EventDrivenPlasticity:
    """Surprise x Semantic-Novelty event-driven controller replacing fixed-clock memory updates."""

    def __init__(
        self,
        *,
        skip_surprise_threshold: float = 0.35,
        grow_surprise_threshold: float = 1.15,
        grow_novelty_threshold: float = 0.45,
        max_experts_per_layer: int = 32,
        min_turns_between_growth: int = 3,
    ) -> None:
        self.skip_surprise_threshold = float(skip_surprise_threshold)
        self.grow_surprise_threshold = float(grow_surprise_threshold)
        self.grow_novelty_threshold = float(grow_novelty_threshold)
        self.max_experts_per_layer = max(1, int(max_experts_per_layer))
        self.min_turns_between_growth = max(0, int(min_turns_between_growth))
        self._turns_since_growth: int = self.min_turns_between_growth
        self.counts: dict[str, int] = {"skip": 0, "local_overwrite": 0, "neurogenesis": 0}

    def evaluate(
        self,
        *,
        surprise: float,
        query_vec: torch.Tensor,
        existing_centroids: Sequence[torch.Tensor],
        allow_neurogenesis: bool = True,
    ) -> PlasticityDecision:
        """Triage a turn into skip / local_overwrite / neurogenesis from surprise and centroid novelty."""
        surp = max(0.0, float(surprise)) if math.isfinite(float(surprise)) else 0.0
        q = F.normalize(query_vec.detach().float().reshape(-1), p=2.0, dim=0, eps=1e-6)

        best_idx = -1
        best_sim = -1.0
        for idx, c_raw in enumerate(existing_centroids):
            c = c_raw.detach().float().reshape(-1).to(q.device)
            if c.numel() != q.numel() or float(c.norm().item()) <= 1e-6:
                continue
            sim = float(torch.dot(q, F.normalize(c, p=2.0, dim=0, eps=1e-6)).item())
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        # Novelty in [0, 1]: 1.0 when no experts exist or orthogonal; 0.0 when identical to an existing domain
        if best_idx < 0:
            novelty = 1.0
            nearest_sim = 0.0
        else:
            nearest_sim = max(-1.0, min(1.0, best_sim))
            novelty = max(0.0, min(1.0, 1.0 - max(0.0, nearest_sim)))

        # 1. Low-surprise routine chatter -> zero weight writes (anti-chatter noise shield)
        if surp < self.skip_surprise_threshold:
            self._turns_since_growth += 1
            self.counts["skip"] += 1
            return PlasticityDecision(
                action="skip",
                surprise=round(surp, 5),
                novelty=round(novelty, 5),
                nearest_expert_index=best_idx,
                nearest_similarity=round(nearest_sim, 5),
                write_scale=0.0,
                reason="low_surprise_routine",
            )

        # 2. High surprise + high semantic novelty -> neurogenesis (birth-invariant new micro-expert)
        can_grow = (
            allow_neurogenesis
            and len(existing_centroids) < self.max_experts_per_layer
            and self._turns_since_growth >= self.min_turns_between_growth
            and surp >= self.grow_surprise_threshold
            and novelty >= self.grow_novelty_threshold
        )
        if can_grow:
            self._turns_since_growth = 0
            self.counts["neurogenesis"] += 1
            return PlasticityDecision(
                action="neurogenesis",
                surprise=round(surp, 5),
                novelty=round(novelty, 5),
                nearest_expert_index=best_idx,
                nearest_similarity=round(nearest_sim, 5),
                write_scale=1.0,
                reason="high_surprise_novel_domain",
            )

        # 3. Familiar domain correction / update -> local associative overwrite
        self._turns_since_growth += 1
        self.counts["local_overwrite"] += 1
        scale = min(1.5, max(0.35, 0.5 + 0.5 * math.tanh(surp - self.skip_surprise_threshold)))
        return PlasticityDecision(
            action="local_overwrite",
            surprise=round(surp, 5),
            novelty=round(novelty, 5),
            nearest_expert_index=best_idx,
            nearest_similarity=round(nearest_sim, 5),
            write_scale=round(scale, 4),
            reason="familiar_domain_update",
        )


class OrthogonalNullSpaceProjector:
    """Empirical Null-Space Gradient Projector for pre-update zero-forgetting consolidation.

    For each trainable nn.Linear weight W (shape [d_out, d_in]), collects the uncentered
    input activation covariance C = (1/N) X^T X on old anchor probes via forward hooks,
    extracts its top-r eigenbasis (U_r, eigvals), and projects parameter gradients into
    the ridge-regularized orthogonal complement:

        P_old = U_r @ diag(eigvals / (eigvals + ridge)) @ U_r^T
        grad_W <- grad_W - (grad_W @ U_r) @ diag(w_r) @ U_r^T

    Because P_old is applied in O(d_out * d_in * r) factored form (never materializing a
    d_in x d_in dense matrix during step), it runs in milliseconds even at 4B+ scale.
    """

    def __init__(
        self,
        *,
        max_rank: int = 32,
        ridge: float = 1e-2,
        strength: float = 0.90,
        max_tokens_per_layer: int = 2048,
        sketch_dim_threshold: int = 256,
        sketch_oversample: int = 16,
        sketch_seed: int = 2026,
    ) -> None:
        self.max_rank = max(2, int(max_rank))
        self.ridge = max(1e-6, float(ridge))
        self.strength = max(0.0, min(1.0, float(strength)))
        self.max_tokens_per_layer = max(32, int(max_tokens_per_layer))
        self.sketch_dim_threshold = max(0, int(sketch_dim_threshold))
        self.sketch_oversample = max(4, int(sketch_oversample))
        self.sketch_seed = int(sketch_seed)
        # Mapping param_id -> (U_r [d_in, r], coeffs [r]) on parameter's device in FP32
        self._bases: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._protected_rows: dict[int, torch.Tensor] = {}
        self.layers_fitted: int = 0
        self.sketched_layers: int = 0
        self.exact_layers: int = 0
        self.last_projected_ratio: float = 0.0

    @property
    def is_fitted(self) -> bool:
        return bool(self._bases)

    @staticmethod
    def _nystrom_top_eig(
        y_mat: torch.Tensor,
        w_mat: torch.Tensor,
        omega: torch.Tensor,
        n_tok: int,
        max_rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-pass streaming Nystrom low-rank PSD eigendecomposition in O(d * k^2).

        Given Y = (X^T X) Omega and W = Omega^T (X^T X) Omega with orthonormal Omega (d x k),
        recovers the top-r eigenvectors U_r and eigenvalues of C = (1/N) X^T X without ever
        forming a dense (d x d) covariance matrix.
        """
        inv_n = 1.0 / float(max(1, n_tok))
        y = y_mat.cpu().float() * inv_n  # (d, k)
        w = w_mat.cpu().float() * inv_n  # (k, k)
        om = omega.cpu().float()  # (d, k)
        nu = 1e-6 * max(1e-12, float(y.norm().item()))
        y_shift = y + nu * om
        k_dim = int(w.shape[0])
        w_shift = 0.5 * (w + w.transpose(0, 1)) + nu * torch.eye(k_dim, dtype=torch.float32)

        eig_w, vec_w = torch.linalg.eigh(w_shift)
        inv_sqrt = torch.rsqrt(eig_w.clamp(min=1e-12))
        w_inv_sqrt = (vec_w * inv_sqrt.unsqueeze(0)) @ vec_w.transpose(0, 1)  # (k, k)
        b_mat = torch.matmul(y_shift, w_inv_sqrt)  # (d, k)

        u_mat, s_vals, _ = torch.linalg.svd(b_mat, full_matrices=False)
        r = min(max_rank, int(s_vals.numel()))
        top_vals = (s_vals[:r].pow(2) - nu).clamp(min=0.0)
        top_vecs = u_mat[:, :r]  # (d, r)
        return top_vals, top_vecs

    @torch.no_grad()
    def fit_from_episodes(
        self,
        model: nn.Module,
        episodes: Sequence[Any],
        collate_fn: Any,
        device: torch.device,
        *,
        max_episodes: int = 32,
    ) -> dict[str, Any]:
        """Collect anchor activation subspaces on all currently trainable nn.Linear modules.

        Uses exact O(d^3) Gram eigendecomposition for small layers (d_in <= sketch_dim_threshold)
        and single-pass O(N * d * r + d * r^2) Nystrom Randomized Sketch-ONSP for wide layers.
        """
        self._bases.clear()
        self._protected_rows = {}
        self.layers_fitted = 0
        self.sketched_layers = 0
        self.exact_layers = 0
        if not episodes or self.strength <= 0.0:
            return {"layers_fitted": 0, "sketched_layers": 0, "exact_layers": 0, "max_rank": self.max_rank}

        # A tied language head is also an input embedding. Projecting it as a
        # standalone output matrix distorts inputs on subsequent updates.
        target_linears: list[tuple[str, nn.Linear]] = []
        lm_head = getattr(model, "lm_head", None)
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and mod is not lm_head and mod.weight.requires_grad:
                target_linears.append((name, mod))
        if not target_linears:
            return {"layers_fitted": 0, "sketched_layers": 0, "exact_layers": 0, "max_rank": self.max_rank}

        # Pre-allocate compact streaming accumulators: exact (d x d) if small, else Nystrom sketch (d x k)
        gram_acc: dict[int, torch.Tensor] = {}
        sketch_state: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        tok_counts: dict[int, int] = {}
        hooks: list[Any] = []

        for layer_i, (_, mod) in enumerate(target_linears):
            pid = id(mod.weight)
            d_in = int(mod.weight.shape[1])
            if d_in > self.sketch_dim_threshold:
                k_dim = min(d_in, self.max_rank + self.sketch_oversample)
                gen = torch.Generator(device="cpu").manual_seed(self.sketch_seed + layer_i * 977)
                raw_om = torch.randn((d_in, k_dim), generator=gen, dtype=torch.float32)
                omega, _ = torch.linalg.qr(raw_om, mode="reduced")  # (d_in, k_dim) orthonormal columns
                dev = mod.weight.device
                omega_dev = omega.to(device=dev, dtype=torch.float32)
                y_acc = torch.zeros((d_in, k_dim), device=dev, dtype=torch.float32)
                w_acc = torch.zeros((k_dim, k_dim), device=dev, dtype=torch.float32)
                sketch_state[pid] = (omega_dev, y_acc, w_acc)

        def _make_hook(pid: int) -> Any:
            def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                if not inputs or not isinstance(inputs[0], torch.Tensor):
                    return
                cur_n = tok_counts.get(pid, 0)
                if cur_n >= self.max_tokens_per_layer:
                    return
                x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
                take = min(int(x.shape[0]), self.max_tokens_per_layer - cur_n)
                if take <= 0:
                    return
                x = x[:take]
                if pid in sketch_state:
                    omega_dev, y_acc, w_acc = sketch_state[pid]
                    z = torch.matmul(x, omega_dev)  # (take, k)
                    y_acc.add_(torch.matmul(x.transpose(0, 1), z))  # (d_in, k)
                    w_acc.add_(torch.matmul(z.transpose(0, 1), z))  # (k, k)
                else:
                    gram = torch.matmul(x.transpose(0, 1), x)  # (d_in, d_in)
                    if pid not in gram_acc:
                        gram_acc[pid] = gram
                    else:
                        gram_acc[pid].add_(gram)
                tok_counts[pid] = cur_n + take

            return _hook

        for _, mod in target_linears:
            hooks.append(mod.register_forward_pre_hook(_make_hook(id(mod.weight))))

        was_training = model.training
        model.eval()
        try:
            chosen = list(episodes[: max(1, int(max_episodes))])
            for ep in chosen:
                x_ids, y_ids, aff = collate_fn((ep,), device)
                # The collator shifts targets. Include the final token's activation too.
                full_ids = torch.cat((x_ids, y_ids[:, -1:]), dim=1)
                # Protect only the token rows the anchors actually use. A
                # change to these rows would invalidate all downstream bases.
                embedding = getattr(model, "tok_emb", None)
                if isinstance(embedding, nn.Embedding) and embedding.weight.requires_grad:
                    key = id(embedding.weight)
                    rows = full_ids.reshape(-1).unique()
                    if key in self._protected_rows:
                        rows = torch.cat([self._protected_rows[key], rows]).unique()
                    self._protected_rows[key] = rows
                _ = model(full_ids, affect=aff, use_live_memory=False)
        finally:
            for h in hooks:
                h.remove()
            if was_training:
                model.train()

        # Extract top-r eigenvectors via Nystrom Sketch-SVD or exact eigh
        for _, mod in target_linears:
            pid = id(mod.weight)
            n_tok = tok_counts.get(pid, 0)
            if n_tok <= 0:
                continue
            if pid in sketch_state:
                omega_dev, y_acc, w_acc = sketch_state[pid]
                try:
                    top_vals, top_vecs = self._nystrom_top_eig(y_acc, w_acc, omega_dev, n_tok, self.max_rank)
                except Exception:
                    continue
                is_sketched = True
            else:
                gram = gram_acc.get(pid)
                if gram is None:
                    continue
                cov = gram / float(n_tok)
                cov_sym = 0.5 * (cov + cov.transpose(0, 1))
                try:
                    eigvals, eigvecs = torch.linalg.eigh(cov_sym.cpu())
                except Exception:
                    continue
                r = min(self.max_rank, int(eigvals.numel()))
                top_vals = eigvals[-r:].clamp(min=0.0)
                top_vecs = eigvecs[:, -r:]  # (d_in, r)
                is_sketched = False

            mean_ev = float(top_vals.mean().item())
            if mean_ev <= 1e-10:
                continue
            eff_ridge = self.ridge * mean_ev
            coeffs = self.strength * (top_vals / (top_vals + eff_ridge))  # (r,) in [0, strength]
            dev = mod.weight.device
            self._bases[pid] = (top_vecs.to(device=dev, dtype=torch.float32), coeffs.to(device=dev, dtype=torch.float32))
            self.layers_fitted += 1
            if is_sketched:
                self.sketched_layers += 1
            else:
                self.exact_layers += 1

        return {
            "layers_fitted": self.layers_fitted,
            "sketched_layers": self.sketched_layers,
            "exact_layers": self.exact_layers,
            "max_rank": self.max_rank,
        }

    @torch.no_grad()
    def project_gradients(self, model: nn.Module) -> float:
        """Project all fitted trainable parameter gradients into the orthogonal complement of old probes.

        Returns the fraction of total gradient L2 norm removed as old-knowledge interference.
        """
        if not self._bases:
            self.last_projected_ratio = 0.0
            return 0.0
        total_orig_sq = 0.0
        total_removed_sq = 0.0
        for param in model.parameters():
            if param.grad is None or not param.requires_grad:
                continue
            basis = self._bases.get(id(param))
            if basis is None:
                continue
            u_r, coeffs = basis  # (d_in, r), (r,)
            g = param.grad.detach().float()  # (d_out, d_in)
            if g.ndim != 2 or g.shape[1] != u_r.shape[0]:
                continue
            orig_sq = float(g.pow(2).sum().item())
            # Factored projection: interference = (g @ U_r) * coeffs @ U_r^T
            proj_coords = torch.matmul(g, u_r)  # (d_out, r)
            interference = torch.matmul(proj_coords * coeffs.unsqueeze(0), u_r.transpose(0, 1))
            removed_sq = float(interference.pow(2).sum().item())
            g.sub_(interference)
            param.grad.copy_(g.to(dtype=param.grad.dtype))
            total_orig_sq += orig_sq
            total_removed_sq += removed_sq

        ratio = math.sqrt(total_removed_sq / max(1e-12, total_orig_sq)) if total_orig_sq > 0.0 else 0.0
        self.last_projected_ratio = round(min(1.0, ratio), 4)
        return self.last_projected_ratio

    @torch.no_grad()
    def capture_fitted_weights(self, model: nn.Module) -> dict[int, torch.Tensor]:
        """Clone only the fitted trainable 2D weights before an optimizer step for exact post-Adam projection."""
        out: dict[int, torch.Tensor] = {}
        if not self._bases:
            return out
        for param in model.parameters():
            pid = id(param)
            if pid in self._bases and param.requires_grad:
                out[pid] = param.detach().clone()
            elif param.requires_grad and pid in self._protected_rows:
                out[pid] = param.index_select(0, self._protected_rows[pid])
        return out

    @torch.no_grad()
    def project_parameter_deltas(self, model: nn.Module, before_weights: dict[int, torch.Tensor]) -> float:
        """Project actual post-optimizer displacement (W_after - W_before) into the old-probe null space.

        Prevents AdamW's elementwise 1/sqrt(v_t) preconditioning from rotating updates back into
        the protected old-knowledge subspace: guarantees x_old @ (W_new - W_old)^T ~= 0.
        """
        if not self._bases or not before_weights:
            return 0.0
        total_orig_sq = 0.0
        total_removed_sq = 0.0
        for param in model.parameters():
            pid = id(param)
            w_prev = before_weights.get(pid)
            if w_prev is not None and pid in self._protected_rows:
                rows = self._protected_rows[pid]
                param.index_copy_(0, rows, param.index_select(0, rows).lerp(w_prev, self.strength))
                continue
            basis = self._bases.get(pid)
            if w_prev is None or basis is None or not param.requires_grad:
                continue
            u_r, coeffs = basis
            delta = (param.detach() - w_prev).float()
            if delta.ndim != 2 or delta.shape[1] != u_r.shape[0]:
                continue
            orig_sq = float(delta.pow(2).sum().item())
            proj_coords = torch.matmul(delta, u_r)
            interference = torch.matmul(proj_coords * coeffs.unsqueeze(0), u_r.transpose(0, 1))
            removed_sq = float(interference.pow(2).sum().item())
            delta.sub_(interference)
            param.copy_((w_prev.float() + delta).to(dtype=param.dtype))
            total_orig_sq += orig_sq
            total_removed_sq += removed_sq
        ratio = math.sqrt(total_removed_sq / max(1e-12, total_orig_sq)) if total_orig_sq > 0.0 else 0.0
        self.last_projected_ratio = round(min(1.0, ratio), 4)
        return self.last_projected_ratio


@torch.no_grad()
def consolidate_micro_expert_graph(
    model: nn.Module,
    *,
    merge_cosine_threshold: float = 0.90,
    prune_up_norm_threshold: float = 1e-6,
    preserve_unfrozen: bool = True,
) -> dict[str, Any]:
    """Sleep-time topology consolidation on the sparse micro-expert graph.

    1. Prunes inert frozen experts whose output projection ``up.weight`` stayed near zero.
    2. Merges pairs of redundant frozen experts within each layer whose routing centroids have
       cosine similarity >= ``merge_cosine_threshold`` into a single consolidated expert via
       exact concatenated-rank SVD compression (preserving combined functional output).
    """
    from .model import SwiGLUMicroExpert

    merged_total = 0
    pruned_total = 0

    for block in getattr(model, "blocks", ()):
        ffn = getattr(block, "ffn", None)
        if ffn is None or not hasattr(ffn, "micro_experts"):
            continue
        experts: nn.ModuleList = ffn.micro_experts
        if len(experts) == 0:
            continue

        # 1. Prune inert zero-output experts (never disturb active unfrozen expert if preserve_unfrozen)
        kept: list[SwiGLUMicroExpert] = []
        for exp in experts:
            up_norm = float(exp.up.weight.detach().float().norm().item())
            if up_norm <= prune_up_norm_threshold and (not preserve_unfrozen or exp.frozen):
                pruned_total += 1
                continue
            kept.append(exp)

        # 2. Merge highly redundant frozen expert pairs (centroid cosine >= threshold)
        changed = True
        while changed and len(kept) >= 2:
            changed = False
            best_pair: tuple[int, int] | None = None
            best_sim = merge_cosine_threshold
            for i in range(len(kept)):
                if preserve_unfrozen and not kept[i].frozen:
                    continue
                ci = kept[i].centroid.detach().float()
                if float(ci.norm().item()) <= 1e-6:
                    continue
                ci_u = F.normalize(ci, p=2.0, dim=0, eps=1e-6)
                for j in range(i + 1, len(kept)):
                    if preserve_unfrozen and not kept[j].frozen:
                        continue
                    cj = kept[j].centroid.detach().float()
                    if float(cj.norm().item()) <= 1e-6:
                        continue
                    sim = float(torch.dot(ci_u, F.normalize(cj, p=2.0, dim=0, eps=1e-6)).item())
                    if sim >= best_sim:
                        best_sim = sim
                        best_pair = (i, j)
            if best_pair is None:
                break

            i, j = best_pair
            ei, ej = kept[i], kept[j]
            dev = ei.down.weight.device
            dt = ei.down.weight.dtype
            # Exact additive rank fusion: concatenate ranks of both experts so f_merged(x) == f_i(x) + f_j(x)
            # (capped at max_rank = min(64, d_model // 4) via energy-ranked channel selection if huge)
            comb_down = torch.cat([ei.down.weight.detach(), ej.down.weight.detach()], dim=0)  # (ri+rj, D)
            comb_gate = torch.cat([ei.gate.weight.detach(), ej.gate.weight.detach()], dim=0)  # (ri+rj, D)
            comb_up = torch.cat([ei.up.weight.detach(), ej.up.weight.detach()], dim=1)  # (D, ri+rj)
            tot_r = int(comb_down.shape[0])
            cap_r = min(64, max(ei.rank, ej.rank, ei.d_model // 4))
            if tot_r > cap_r:
                # Keep highest-contribution rank channels by ||up[:, r]|| * (||down[r]|| + ||gate[r]||)
                scores = comb_up.float().norm(dim=0) * (
                    comb_down.float().norm(dim=1) + comb_gate.float().norm(dim=1)
                )
                top_idx = torch.topk(scores, k=cap_r, dim=0).indices
                comb_down = comb_down.index_select(0, top_idx)
                comb_gate = comb_gate.index_select(0, top_idx)
                comb_up = comb_up.index_select(1, top_idx)
                tot_r = cap_r

            merged_label = f"{ei.label}+{ej.label}"[:128] if (ei.label and ej.label) else (ei.label or ej.label)
            use_lg = bool(getattr(ei, "learnable_gate", False)) or bool(getattr(ej, "learnable_gate", False))
            merged_exp = SwiGLUMicroExpert(
                ei.d_model,
                tot_r,
                label=merged_label,
                created_at=min(ei.created_at, ej.created_at),
                frozen=True,
                routing_dim=ei.routing_dim,
                learnable_gate=use_lg,
            ).to(device=dev, dtype=dt)
            merged_exp.down.weight.copy_(comb_down)
            merged_exp.gate.weight.copy_(comb_gate)
            merged_exp.up.weight.copy_(comb_up)
            if use_lg and merged_exp.gate_scale is not None:
                si = float(ei.gate_scale.detach().item()) if getattr(ei, "gate_scale", None) is not None else 6.0
                sj = float(ej.gate_scale.detach().item()) if getattr(ej, "gate_scale", None) is not None else 6.0
                bi = float(ei.gate_bias.detach().item()) if getattr(ei, "gate_bias", None) is not None else 0.25
                bj = float(ej.gate_bias.detach().item()) if getattr(ej, "gate_bias", None) is not None else 0.25
                merged_exp.gate_scale.fill_(0.5 * (si + sj))
                merged_exp.gate_bias.fill_(0.5 * (bi + bj))
            merged_exp.centroid = merged_exp.centroid.to(device=dev, dtype=torch.float32)
            merged_exp.set_centroid(ei.centroid.float() + ej.centroid.float())

            kept[i] = merged_exp
            kept.pop(j)
            merged_total += 1
            changed = True

        ffn.micro_experts = nn.ModuleList(kept)

    remaining = sum(
        len(getattr(blk.ffn, "micro_experts", ())) for blk in getattr(model, "blocks", ())
    )
    return {
        "experts_merged": merged_total,
        "experts_pruned": pruned_total,
        "micro_experts_remaining": remaining,
    }


def expert_graph_summary(model: nn.Module, *, edge_threshold: float = 0.35) -> dict[str, Any]:
    """Inspect the sparse semantic topology of grown micro-experts (nodes + affinity edges)."""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    # Summarize from the highest layer containing experts (canonical domain graph)
    rep_layer = -1
    rep_experts: Sequence[Any] = ()
    for idx, blk in enumerate(getattr(model, "blocks", ())):
        exps = getattr(getattr(blk, "ffn", None), "micro_experts", ())
        if len(exps) > 0:
            rep_layer = idx
            rep_experts = exps

    for i, exp in enumerate(rep_experts):
        nodes.append(
            {
                "id": i,
                "label": exp.label,
                "rank": int(exp.rank),
                "frozen": bool(exp.frozen),
                "up_norm": round(float(exp.up.weight.detach().float().norm().item()), 5),
                "has_centroid": bool(float(exp.centroid.detach().float().norm().item()) > 1e-6),
            }
        )
    for i in range(len(rep_experts)):
        ci = rep_experts[i].centroid.detach().float()
        if float(ci.norm().item()) <= 1e-6:
            continue
        ci_u = F.normalize(ci, p=2.0, dim=0, eps=1e-6)
        for j in range(i + 1, len(rep_experts)):
            cj = rep_experts[j].centroid.detach().float()
            if float(cj.norm().item()) <= 1e-6:
                continue
            sim = float(torch.dot(ci_u, F.normalize(cj, p=2.0, dim=0, eps=1e-6)).item())
            if sim >= edge_threshold:
                edges.append({"src": i, "dst": j, "cosine": round(sim, 4)})
    return {
        "representative_layer": rep_layer,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "nodes": nodes,
        "edges": edges,
    }
