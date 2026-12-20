# Adhara-SRG — Self-Routing Graph Architecture Specification

> **Architecture**: `Adhara-SRG` (Self-Routing Graph, v3.0)
> **Architecture Overview & Benchmarks**: [ARCHITECTURE.md](../ARCHITECTURE.md)
> **Supersedes**: Layered Transformer / Hybrid MoE (`v2` & `v2.5`, archived under git tags `v2`, `v2.5`, branch `release/adhara2`, and [docs/ADHARA_HISTORY_ZH.md](ADHARA_HISTORY_ZH.md))

---

## 1. Design Principles & Non-Negotiable Firewalls

`Adhara-SRG` is a **layerless, self-routed, progressively expandable neural architecture** built strictly from scratch in PyTorch:

1. **Zero Fixed Layer Stack**: No `Layer 0 -> ... -> Layer L-1` FFN stack and no static attention placement. Autonomous sequence operators (`LatentAttnOp` + `DeltaRecurrentOp` in `SequenceOpPool`) and fine-grained paged compute units (`PagedUnitPool`) coexist in one spherical routing-state space.
2. **Non-Zero Capacity Scaling at Constant Active Compute (`Subspace Split Expansion, SSE`)**: Base capacity expands progressively (`102.58M -> 312.56M` at constant `50.09M` active unique parameters for `verify_0.1b`; analytical `11.01B -> 17.15B` at constant `2.31B` active unique / `3.16B` active compute for the planned `scale_10b` preset) by cloning full trained non-zero parent weights into new pages (never zero-initialized blank experts), bisecting routing cones along each parent's orthogonal variance or target-steering axis, and enforcing O(1) GPU-vectorized `Paired Exclusion` with coupled `Revisit Damping` so active Top-K compute stays strictly invariant and split output shift approaches zero.
3. **Unified Dual-State Pool (Zero Detached Sidecar)**: Locked foundation units (`lock_factor -> 1`) and online writable slots (`writable_mask=True`) reside inside the exact same `PagedUnitPool` with a guaranteed per-step writable read quota (`top_k_writable`). Ordinary user turns trigger single-step norm-capped Delta writes on awakened writable slots `(V_i, E_i, k_i)` via an end-conditioned multi-slot `OnlineSlotWriteHead` (with background sink slot `m=0` absorbing non-writable chatter/hypotheticals; model replies are never written). `OfflineUpdater` promotes touched slots before sparse tuning, mutes remaining writable slots during tuning, applies adaptive 2/3 majority-seat SSE with per-unit answer-trajectory steering, optimizes only target units under exact zero-gradient masks, and enforces atomic `RetentionGuard` rollback.
4. **Zero-Cheating Firewalls**: Zero pretrained weights, zero external LLM/tokenizer libraries ([tests/test_srg_core.py](../tests/test_srg_core.py)), zero first-party regular expressions ([tests/test_source_policy.py](../tests/test_source_policy.py)), zero embedded rule/knowledge tables, zero layered reskin keys (`anatomy_report()`), and history-free inference by default.

---

## 2. Mathematical Formulation & Exact Algorithms

### 2.1 Routing State, Dynamic Depth Scaling & Layerless Step Loop ([adhara_core/model.py](../adhara_core/model.py))

Given token embeddings $x_t^{(0)} = E_{\text{tok}}[\text{id}_t] \in \mathbb{R}^d$, the initial unit-norm spherical routing state is:
$$r_t^{(0)} = \operatorname{Norm}\!\big(W_{r,\text{init}}\, x_t^{(0)}\big) \in \mathbb{S}^{d_r - 1}$$
with zero-initialized revisit damping traces $u_t^{\text{seq},(0)} = \mathbf{0} \in \mathbb{R}^{N_{\text{seq}}}$ and $u_t^{(0)} = \mathbf{0} \in \mathbb{R}^{N_{\text{slots}}}$.

Let $S_{\text{active}} = \operatorname{clamp}(\text{steps\_override or } S_{\text{cfg}}, 1, S_{\text{max}})$ denote the active routing depth for the current forward pass, and define the dynamic step scale:
$$\sigma_S = \frac{1}{\sqrt{S_{\text{active}}}}$$

At each routing step $s \in \{0, \dots, S_{\text{active}} - 1\}$ (`AdharaSRG._run_step()`):
1. `SequenceOpPool.forward_step()` produces sequence residual $\Delta x_{t,\text{seq}}^{(s)}$ and transition $\Delta r_{t,\text{seq}}^{(s)}$.
2. `PagedUnitPool.forward_step()` receives the post-sequence normalized hidden state:
   $$\tilde{x}_t^{(s)} = \operatorname{RMSNorm}_{\text{unit}}\!\big(x_t^{(s)} + \sigma_S\, \Delta x_{t,\text{seq}}^{(s)}\big)$$
   along with $r_t^{(s)}$, returning unit residual $\Delta x_{t,\text{pool}}^{(s)}$ and transition $\Delta r_{t,\text{pool}}^{(s)}$.
3. `ResidualCore` (a compact invariant SwiGLU stabilizer with internal scale $1/\sqrt{S_{\text{cfg}}}$) is rescaled by $\sqrt{S_{\text{cfg}} / S_{\text{active}}}$ so its effective scale is also $\sigma_S = 1/\sqrt{S_{\text{active}}}$:
   $$\Delta x_{t,\text{res}}^{(s)} = \sigma_S \cdot W_{\text{down}}\!\Big(\operatorname{SiLU}\!\big(W_{\text{gate}}\operatorname{RMSNorm}(x_t^{(s)})\big) \odot \big(W_{\text{up}}\operatorname{RMSNorm}(x_t^{(s)})\big)\Big)$$
4. Residual and spherical routing states advance jointly:
   $$x_t^{(s+1)} = x_t^{(s)} + \sigma_S\Big(\Delta x_{t,\text{seq}}^{(s)} + \Delta x_{t,\text{pool}}^{(s)}\Big) + \Delta x_{t,\text{res}}^{(s)}$$
   $$r_t^{(s+1)} = \operatorname{Norm}\!\Big(\alpha_r\, r_t^{(s)} + \Delta r_{t,\text{seq}}^{(s)} + \Delta r_{t,\text{pool}}^{(s)}\Big)$$
   where $\alpha_r = \text{routing\_momentum}$ (default `0.70`).

- **Randomized Depth Training ([adhara_core/trainer.py](../adhara_core/trainer.py))**: When `ExpansionTrainConfig.randomized_steps=True` (`--randomized-steps` in [scripts/train_srg.py](../scripts/train_srg.py)), each optimization step samples $S_{\text{active}} \sim \operatorname{Uniform}\!\big[\max(2, S_{\min}),\, \min(S_{\max}, S_{\max}^{\text{train}})\big]$ (defaulting to $[S_{\text{cfg}}-2,\, S_{\text{cfg}}+2]$), training the graph to extrapolate cleanly across routing depths under the unified $1/\sqrt{S_{\text{active}}}$ scaling.
- **Adaptive Halting**: At inference (`adaptive_halt=True`, `use_cache=False`), once $s + 1 \ge \max(2, \lfloor S_{\text{active}} / 2 \rfloor)$, execution halts early when $\operatorname{mean}_{b,t}\sigma(W_{\text{halt}}[x_t^{(s+1)}; r_t^{(s+1)}] + b_{\text{halt}}) \ge \theta_{\text{halt}}$ (default `0.92`).
- **Output & Objective**: Final logits are $W_{\text{lm}}\operatorname{RMSNorm}_{\text{final}}(x^{(S_{\text{active}})})$ (tied to $E_{\text{tok}}$ when `tie_embeddings=True`). Training minimizes cross-entropy plus router-safe logit z-loss:
  $$\mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda_z \cdot \operatorname{mean}\!\big(\operatorname{logsumexp}(\text{logits})^2\big), \qquad \lambda_z = 10^{-4}$$

---

### 2.2 Autonomous `SequenceOpPool` with `SharedLatentKV` ([adhara_core/sequence_ops.py](../adhara_core/sequence_ops.py))

All $N_{\text{seq}} = N_{\text{attn}} + N_{\text{delta}}$ sequence operators compete dynamically per token and per routing step without fixed layer assignments:

1. **Per-Step `SharedLatentKV` Bus**:
   $$X_{\text{norm}}^{(s)} = \operatorname{RMSNorm}_{\text{in}}(X^{(s)}), \qquad Z^{(s)} = W_{\text{kv\_down}}\, X_{\text{norm}}^{(s)} \in \mathbb{R}^{B \times T \times d_{\text{kv}}}$$
   During cached decoding, only one $d_{\text{kv}}$-dimensional vector per step is appended to `step_cache["shared_latent_kv"]`, ensuring any `LatentAttnOp` invoked at step $s$ observes full history $1 \dots t$ regardless of which operators prior tokens selected.
2. **Spherical Operator Routing & Decoupled Local Sigmoid Gating**:
   $$z_{t,c}^{\text{seq},(s)} = \frac{k_c^\top r_t^{(s)}}{\tau_{\text{seq}}} + b_c^{\text{bal}} - \gamma_{\text{damp}}\, u_{t,c}^{\text{seq},(s)}, \qquad \mathcal{A}_{t,\text{seq}}^{(s)} = \operatorname{TopK}_c(z_{t,c}^{\text{seq},(s)}, K_{\text{seq}})$$
   $$g_{t,c}^{\text{seq},(s)} = \frac{\sigma(k_c^\top r_t^{(s)} / \tau_{\text{seq}})}{\sum_{j \in \mathcal{A}_{t,\text{seq}}^{(s)}} \sigma(k_j^\top r_t^{(s)} / \tau_{\text{seq}}) + \varepsilon}$$
   Operator revisit damping updates as $u_t^{\text{seq},(s+1)} = \rho_{\text{decay}}\, u_t^{\text{seq},(s)} + \operatorname{stopgrad}(g_t^{\text{seq},(s)})$. Load-balance bias $b_c^{\text{bal}}$ stays FP32 and is clamped to $[-2.0, 2.0]$.
3. **`LatentAttnOp`**:
   - Expands $K_c = W_{k,\text{up},c} Z_{\text{all}}^{(s)}$ and $V_c = W_{v,\text{up},c} Z_{\text{all}}^{(s)}$, applies per-head QK-Norm (`RMSNorm`), native 3D `(t, y, x)` M-RoPE (`apply_mrope`, splitting half-head pairs across temporal and spatial axes when `pos_ndims >= 3`), and causal + `<BOS>` document-isolation masking via `F.scaled_dot_product_attention`.
   - **Sparse-Query Fast Path**: When $T_q > 1$ and $0 < \max_b \sum_t \mathbb{1}[g_{b,t,c} > 0] \le \lfloor T_q / 2 \rfloor$, packs only routed query tokens before `q_proj`/SDPA/`o_proj` and scatters gated outputs back via `scatter_add_`.
   - Outputs gated $\Delta x_{t,c}$ and transition projection $\Delta r_{t,c} = W_{\text{trans},c}\,\Delta x_{t,c}$ (zeroed under `ablate_transitions=True`).
4. **`DeltaRecurrentOp`**:
   - Applies causal short depthwise 1D convolution (`delta_conv_kernel=4`, zeroing taps across `<BOS>` document boundaries), computes L2-normalized SiLU $Q, K$ and SiLU $V$ under FP32 (`autocast_disabled`), log-decay $\log\alpha = \operatorname{logsigmoid}(\alpha_{\text{logit}})$, and gate-modulated write step $\tilde{\beta}_{t,c} = g_{t,c}^{\text{seq},(s)}\,\sigma(\beta_{\text{logit}})$.
   - Evaluates exact $O(L)$ chunkwise WY Gated DeltaNet (`_chunkwise_forward` using power-of-2 block-doubling triangular inversion `_invert_unit_lower_triangular`, falling back to exact step recurrence `_recurrent_step` when $T < \text{chunk\_size}$ or $T = 1$), followed by per-head RMSNorm, sigmoid output gate `g_proj`, `o_proj`, and `transition_proj`, with final residual/transition weighted by $g_{t,c}^{\text{seq},(s)}$.

---

### 2.3 Unified `PagedUnitPool` & State-Transition Routing ([adhara_core/unit_pool.py](../adhara_core/unit_pool.py))

`PagedUnitPool` stores $P$ contiguous `UnitPage` modules of `page_size` units each ($N_{\text{slots}} = P \cdot \text{page\_size}$). Each unit $i$ holds trainable parameters $(k_i \in \mathbb{R}^{d_r},\, U_i \in \mathbb{R}^{r \times d},\, G_i \in \mathbb{R}^{r \times d},\, V_i \in \mathbb{R}^{d \times r},\, E_i \in \mathbb{R}^{d_r \times r})$ — or symmetric INT8 buffers when frozen — plus FP32-protected control buffers (`lock_factor` $\lambda_i$, `balance_bias` $b_i^{\text{bal}}$, `usage_ema` $u_i^{\text{ema}}$, `variance_axis` $d_i$, `variance_ema`, `paired_global_id`, `active_mask`, `writable_mask`).

#### Vectorized $O(1)$ GPU `Paired Exclusion` & Coupled `Revisit Damping`
Let $\hat{k}_i = \operatorname{Norm}(k_i)$ and $c_{t,i} = \hat{k}_i^\top r_t^{(s)}$. Inside `PagedUnitPool.forward_step()`:
1. Identify all valid paired slots `has_pair = (all_pairs >= 0) & (all_pairs < total_slots)` and compute pairwise cosines in one tensor operation: $\rho_i = \hat{k}_i^\top \hat{k}_{\text{pair}(i)}$.
2. Active twins satisfy $\text{active\_pair}_i = \text{has\_pair}_i \land (\rho_i > \theta_{\text{pair}})$ (`pair_cos_threshold = 0.85`). Diverged pairs ($\rho_i \le \theta_{\text{pair}}$) are automatically unbound (`paired_global_id -> -1`) when `not torch.is_grad_enabled()`.
3. **Coupled Revisit Damping**: For every active pair $(i, j)$, effective damping is coupled:
   $$\tilde{u}_{t,i}^{(s)} = \max\!\big(u_{t,i}^{(s)},\, u_{t,j}^{(s)}\big)$$
4. **Routing Score & Exclusion Mask**:
   $$z_{t,i}^{(s)} = \frac{c_{t,i}}{\tau_{\text{route}}} + b_i^{\text{bal}} - \gamma_{\text{damp}}\, \tilde{u}_{t,i}^{(s)}$$
   Inactive slots (`~all_active`) are masked to $-\infty$. For every active twin pair $(i, j)$, the losing twin — where $(c_{t,i} < c_{t,j}) \lor (c_{t,i} = c_{t,j} \land i > j)$ — is masked to $-\infty$ in O(1) GPU kernels before Top-K, guaranteeing at most one twin per split pair competes.

#### Dual-State Guaranteed Read Quota (`top_k_writable`)
Within `PagedUnitPool.forward_step()`, active units are partitioned into locked (`all_active & ~all_writable`, count $N_{l,\text{act}}$) and writable (`all_active & all_writable`, count $N_{w,\text{act}}$). Within the fixed budget $K_{\text{eff}} = \min(K, \max(1, N_{l,\text{act}} + N_{w,\text{act}}))$:
$$K_w = \min\!\big(\text{top\_k\_writable},\, N_{w,\text{act}},\, \max(0, K_{\text{eff}} - 1)\big), \qquad K_l = \min(K_{\text{eff}} - K_w,\, N_{l,\text{act}})$$
When $K_w > 0$ and $K_l > 0$, separate `torch.topk` selections over locked scores ($K_l$) and writable scores ($K_w$) are concatenated into $\mathcal{A}_t^{(s)}$ of exact size $K_{\text{eff}}$. This guarantees writable-slot memories are never drowned out as foundation pages scale up, while keeping total active compute strictly invariant.

#### Decoupled Local Sigmoid Gating & Dual-Track Update
$$g_{t,i}^{(s)} = \frac{\sigma(c_{t,i} / \tau_{\text{route}})}{\sum_{j \in \mathcal{A}_t^{(s)}} \sigma(c_{t,j} / \tau_{\text{route}}) + \varepsilon}$$
$$h_{t,i}^{(s)} = \operatorname{Norm}\!\Big(\operatorname{SiLU}(G_i \tilde{x}_t^{(s)}) \odot (U_i \tilde{x}_t^{(s)})\Big) \in \mathbb{S}^{r - 1}$$
$$\Delta x_{t,\text{pool}}^{(s)} = \sum_{i \in \mathcal{A}_t^{(s)}} g_{t,i}^{(s)}\, V_i h_{t,i}^{(s)}, \qquad \Delta r_{t,\text{pool}}^{(s)} = \sum_{i \in \mathcal{A}_t^{(s)}} g_{t,i}^{(s)}\, E_i h_{t,i}^{(s)}$$
Unit revisit damping updates as $u_t^{(s+1)} = \rho_{\text{decay}}\, \tilde{u}_t^{(s)} + \operatorname{scatter\_add}\!\big(\mathcal{A}_t^{(s)},\, \operatorname{stopgrad}(g_t^{(s)})\big)$.

#### Bucketed Token-Sorted Grouped-BMM
To eliminate the ~40–60× autograd saved-tensor VRAM explosion caused by naive per-`(token, k)` weight gathering:
- For each `UnitPage`, assignments hitting that page (excluding per-batch differentiable `slot_overrides`, which take a dedicated override branch during episodic meta-training) are counted (`torch.bincount`) and sorted by local unit ID (`torch.argsort`).
- Active units are grouped into 1 or 2 adaptive buckets based on `max_cnt = counts.max()`: `((1, max_cnt),)` if `max_cnt <= 48`, else `((1, 32), (33, max_cnt))` — minimizing GPU-CPU syncs and padding waste.
- Each unique active unit's `(U, G, V, E)` is fetched **at most once** per page (`page.fetch_weights(u_ids, dtype)`), evaluated via batched `torch.bmm` over its packed token slice `(n_units_in_bucket, max_c, d)`, and scattered into `dx_flat` / `dr_flat` via `index_add_`.

#### Lock-Gated Load-Balance Bias, Oja Variance Tracking & Checkpoint-Safe Deferred Updates
With batch empirical hit rate $\hat{r}_i$ and target rate $\bar{u} = K_{\text{eff}} / \max(1, N_{\text{active}})$:
$$u_i^{\text{ema}} \leftarrow 0.98\, u_i^{\text{ema}} + 0.02\, \hat{r}_i, \qquad b_i^{\text{bal}} \leftarrow \operatorname{clamp}\!\Big(b_i^{\text{bal}} + \eta_{\text{bal}} (1 - \lambda_i)\,\operatorname{sign}(\bar{u} - u_i^{\text{ema}}),\, -2.5,\, 2.5\Big)$$
Each hit unit tracks orthogonal routing residual $r_\perp = r - (r^\top \hat{k}_i)\hat{k}_i$, updates `variance_ema` ($0.95 / 0.05$ EMA of $\|r_\perp\|^2$), and performs a 1-step Oja update on `variance_axis` $d_i$ projected orthogonal to $\hat{k}_i$ and re-normalized.

- **Checkpoint-Safe Deferred Updates (`_pending_ckpt_stats`)**: When `AdharaSRG.gradient_checkpointing=True` (segmented `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`), inline updates inside `_seg_fn` are disabled (`update_stats=False`) so backward recomputation reproduces identical routing decisions and tensor shapes. Detached `(routing_state, op_ids, unit_ids)` are recorded only during the initial no-grad pass into `self._pending_ckpt_stats` and flushed by `_flush_pending_ckpt_stats()` at the start of the next non-inference `forward()` call.

---

### 2.4 Subspace Split Expansion (`SSE`), Optimizer Continuity & `Page INT8 Freeze`

1. **Parent Selection & Non-Zero Weight Cloning (`grow_page`, `split_expand`)**:
   - `grow_page()` scores active, non-writable, unpaired units by $10 \cdot \text{variance\_ema}_i + u_i^{\text{ema}}$ and splits the top `n_split` parents (default `page_size`) into inactive slots or a newly appended `UnitPage`.
   - Child unit $c$ inherits 100% trained non-zero weights `(U_p, G_p, V_p, E_p)` (even when parent $p$ resides in an INT8-frozen page via `fetch_single_unit_float()`).
   - **Cone Bisection**: Let $d_p$ be the normalized orthogonal projection of either `steer_direction` (single tensor or per-unit `dict[int, Tensor]`) or `variance_axis[p]` onto $\hat{k}_p^\perp$.
     - Unsteered pretraining growth (`steer_direction=None`): $k_p' = \operatorname{Norm}(\hat{k}_p + \epsilon d_p)$, $k_c = \operatorname{Norm}(\hat{k}_p - \epsilon d_p)$ ($\epsilon = \text{split\_epsilon} = 0.02$).
     - Steered offline update (`steer_direction` provided): child explicitly takes $k_c = \operatorname{Norm}(\hat{k}_p + \epsilon d_p)$ toward the corrected trajectory while parent takes $k_p' = \operatorname{Norm}(\hat{k}_p - \epsilon d_p)$ to preserve prior behavior.
   - Bidirectional `paired_global_id` is bound, `usage_ema` is halved across parent/child, `balance_bias` is copied, and parent `lock_factor` increments (`+0.35` in `grow_page`, `+0.5` in `OfflineUpdater`).
2. **Momentum-Preserving Optimizer Rebuild (`sync_optimizer_after_expansion` in [adhara_core/trainer.py](../adhara_core/trainer.py))**:
   - After SSE page append or `freeze_page_int8()`, `sync_optimizer_after_expansion()` snapshots AdamW state (`exp_avg`, `exp_avg_sq`, `step`) keyed by parameter identity `id(p)` for every still-trainable parameter (`p.requires_grad`), rebuilds parameter groups (applying weight decay only to $\ge 2\text{D}$ non-norm/non-bias/non-key tensors), and restores saved moments onto all surviving parameters. Newly appended page parameters begin with fresh moments while existing parameters avoid post-expansion optimizer shock.
3. **`Page INT8 Freeze` (`UnitPage.freeze_page_int8` / `unfreeze_page`)**:
   - Quantizes `(U, G, V, E)` symmetrically per unit (`scale = max_abs / 127.0`, `q = round(w / scale).clamp(-127, 127).to(int8)`), sets float `(U, G, V, E)` parameters to `None`, sets `k_in.requires_grad_(False)`, `lock_factor = 1.0`, `writable_mask = False`, cutting page storage >3× and freeing optimizer moments on frozen pages. `fetch_weights()` dequantizes on demand, and `split_expand()` remains fully supported on frozen pages.

---

### 2.5 Dual-State Online Writing & `OfflineUpdater`

#### End-Conditioned Multi-Slot `OnlineSlotWriteHead` ([adhara_core/model.py](../adhara_core/model.py))
Strictly observing user-turn hidden states $h_{1:T}, r_{1:T}$ (never self-generated model replies):
1. Multiplicative end-of-turn conditioning prevents additive shift cancellation under slot softmax:
   $$c_{\text{end}} = \tanh(W_c h_{\text{end}}), \qquad q_m = u_m + d_m \odot c_{\text{end}}, \quad m \in \{0, 1, \dots, M\}$$
   where $m=0$ is the explicit background sink slot absorbing chatter/hypotheticals and $m=1\dots M$ (`write_slots=4`) are foreground extraction slots.
2. Token-to-slot routing $A_{m,t} = \operatorname{softmax}_m(q_m^\top W_{\text{key}} h_t / \sqrt{d_{\text{slot}}}) \cdot \mathbb{1}[\text{valid}_t]$ aggregates foreground `slot_x`, `slot_r_base`, and `mass_ratio` through `slot_trunk` to emit `(slot_routes, slot_v_targets, slot_e_targets, slot_betas)` where $\beta_m = \sigma(W_\beta z_m + b_\beta) \cdot \min(1.0, \sum_t A_{m,t})$.
3. Each active foreground slot selects Top-`write_top_k` writable slots by cosine similarity and applies norm-capped (`write_norm_cap = 4.0`) rank-1 Delta updates with effective step $\eta_{\text{eff}} = \min(1.0, \beta_m w_s K_{\text{pick}})$:
   $$V_n \leftarrow \operatorname{Cap}_{\text{norm}}\!\big(V_n + \eta_{\text{eff}} (v_{\text{tgt}} - V_n h_n) h_n^\top\big), \qquad E_n \leftarrow \operatorname{Cap}_{\text{norm}}\!\big(E_n + \eta_{\text{eff}} (e_{\text{tgt}} - E_n h_n) h_n^\top\big)$$
   $$k_n \leftarrow \operatorname{Norm}\!\big(k_n + (\alpha_{\text{key}} \eta_{\text{eff}}) r_m\big), \qquad \alpha_{\text{key}} = 0.35$$
   - Inference (`observe_user_turn(..., differentiable=False)` / `reply()`): generates replies with old weights first, then atomically commits user-only candidate deltas (`commit_slot_candidate`) if $\max_m \beta_m > \text{write\_gate\_threshold}$ (`0.02`).
   - Meta-training (`train_episodic_correction_meta` in [adhara_core/trainer.py](../adhara_core/trainer.py)): runs differentiable per-batch `slot_overrides` (`compute_slot_delta_differentiable`) with answer CE loss, counterfactual distractor softplus margin loss, and quadratic `no_write_penalty` on `should_write=False` samples.

#### Guarded Offline Update Protocol (`OfflineUpdater.update()` in [adhara_core/updater.py](../adhara_core/updater.py))
Defaults in v3.0: `lr=1e-2`, `steps=90`, `target_correction_loss=0.05`, `retention_weight=0.5`, `max_retention_degradation=0.08`, `split_top_locked=None`, `child_bias_boost=0.25`.

1. **Batched Pre-Evaluation & Full Atomic Snapshot**: Evaluates `pre_corr` and `pre_ret` via batched padded `_sequence_loss()` (masking prompts and `<PAD>` tokens to `-100`) and captures `_capture_full_snapshot(model)` (`num_pages`, `int8_frozen_pages`, full CPU `state_dict`).
2. **Answer-Span Localization & Per-Unit Steering**: `_locate_active_units_and_divergence()` traces `(prompt + answer[:-1])` over the answer-generation token span (`ans_pos = max(0, len(prompt_ids) - 1)` onward), ranking active writable and conflicting locked units, accumulating per-unit normalized `steer_direction[uid]` vectors, and computing logit `divergence_kl` against `baseline_slot_snap`.
3. **Promote-Before-Sparse-Tuning**: Calls `promote_slots(target_writable, replenish=replenish_slots)` *prior* to sparse optimization so promoted units participate directly in locked-pool Top-K routing during tuning (eliminating post-promotion shift).
4. **Mute Remaining Writable Slots**: Snapshots remaining writable slots and temporarily zeroes their `(V, E)` during sparse tuning and post-evaluation, forcing promoted + SSE-split locked units to solve corrected targets with zero reliance on writable slots (eliminating old-error resurfacing after writable-slot reset or cold reload).
5. **Adaptive 2/3 Majority-Seat SSE**: When `split_top_locked is None`, splits `n_to_split = max(4, (2 * top_k + 2) // 3)` top conflicting locked units via `split_expand(..., target_writable=False, increment_parent_lock=0.5, steer_direction=target_route)` and adds `child_bias_boost = 0.25` to each child's `balance_bias`.
6. **Sparse Per-Unit Masked Optimization & Early Stopping**: Sets `requires_grad=False` globally, enables gradients only on `(k_in, U, G, V, E)` of unfrozen pages containing `editable_ids = sorted(set(target_writable + split_children))`, registers exact 1D gradient-mask hooks (`0.0` drift on all non-target units), optimizes `loss_corr + retention_weight * loss_ret` with AdamW (`weight_decay=0.0`, grad clip `1.0`), and stops early once `loss_corr <= target_correction_loss`.
7. **Atomic `RetentionGuard` Verification**: Evaluates `post_corr` and `post_ret` (still with remaining writable slots muted), restores remaining writable slots, and performs bit-exact rollback (`_restore_full_snapshot`) if any loss is non-finite or `post_ret - pre_ret > max_retention_degradation`, returning an `UpdateReport`.

---

## 3. Exact `SRGConfig` Presets & Parameter Accounting ([adhara_core/config.py](../adhara_core/config.py))

Each compute unit contains:
$$\text{params\_per\_unit} = 3 r d + d_r r + d_r$$

### 3.1 All Built-In Presets (Exact Accounting)

| Preset | Status | `V` / `d` / `d_r` / `d_kv` / `r` | Steps (`n` / `max`) | Seq Ops (`Attn`+`Delta`, `K_seq`) | Pool (`page_size`, `pages`, `K`, `K_w`) | Total Params (`init -> max`) | Active Unique / Token |
| --- | --- | --- | --- | --- | --- | ---: | ---: |
| `tiny` | Verified (CI/CPU) | `512` / `128` / `32` / `32` / `16` | `6` / `10` | `2 + 2` (`K=1`) | `32`, `2 -> 6`, `K=8`, `K_w=2` | `0.83M -> 1.68M` | `0.72M` (fixed) |
| `small` | Verified (Sandbox) | `8192` / `256` / `48` / `48` / `24` | `10` / `16` | `3 + 3` (`K=1`) | `256`, `3 -> 9`, `K=16`, `K_w=2` | `18.91M -> 49.06M` | `6.97M` (fixed) |
| `verify_0.1b` | Verified (3080 Ti) | `32768` / `512` / `64` / `64` / `32` | `16` / `24` | `6 + 2` (`K=1`) | `512`, `3 -> 11`, `K=32`, `K_w=2` | `102.58M -> 312.56M` | `50.09M` (fixed) |
| `scale_10b` | **Planned Target** | `65536` / `2560` / `128` / `256` / `128` | `24` / `36` | `6 + 10` (`K=2`) | `1024`, `10 -> 16`, `K=64`, `K_w=2` | `11.01B -> 17.15B` | `2.31B` (fixed; `3.16B` active compute) |

### 3.2 `verify_0.1b` Stage-by-Stage Parameter Breakdown

Components fixed across SSE page expansion: `tok_emb` (tied) = `16,777,216` (`16.78M`), `SequenceOpPool` = `6,488,992` (`6.49M`), `ResidualCore` + auxiliary heads = `576,802` (`0.58M`). Per unit = `51,264` params; per page (`512` units) = `26,247,168` (`26.25M`) params; active pool across `16` steps × `32` units = `26,247,168` (`26.25M`) params.

| Stage | Pages (`512 units/page`) | Pool Params | Total Parameters | Active Unique / Token | Active Compute / Token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial Seed | 3 pages (1,536 units) | `78.74M` | `102.58M` (`102,584,514`) | `50.09M` (`50,090,178`) | `57.05M` (`57,052,258`) |
| +1 SSE Page | 4 pages (2,048 units) | `104.99M` | `128.83M` (`128,831,682`) | `50.09M` (`50,090,178`) | `57.05M` (`57,052,258`) |
| Target Grown Scale | 11 pages (5,632 units) | `288.72M` | `312.56M` (`312,561,858`) | `50.09M` (`50,090,178`) | `57.05M` (`57,052,258`) |

---

## 4. Checkpoint Formats & Audit Contracts

- **Portable Inference Checkpoint (`format="adhara_srg_v3"`, `AdharaSRG.save_checkpoint` / `load_checkpoint`)**: Directory contains strictly `model.pt`, `config.json`, and `tokenizer.json`. `model.pt` stores `num_pages`, `int8_frozen_pages`, and `state_dict`, enabling exact cold reload of dynamically grown and INT8-frozen models in a fresh process with zero history.
- **Resumable Training Checkpoint (`format="adhara_srg_train_ckpt_v3"`, `save_training_checkpoint`)**: Persists `step`, `config`, `num_pages`, `int8_frozen_pages`, `model_state`, `optimizer_state`, and `extra`.
- **Structural & Causal Audits ([adhara_core/audit.py](../adhara_core/audit.py))**:
  - `anatomy_report()`: Asserts zero forbidden layered keys (`layers.`, `blocks.`, `.mlp.`, `.moe.gate`, `transformer.h.`) and verifies `unit_pool.pages.`, `sequence_ops.`, and transition weights (`.E`, `.E_q`, `.transition_proj.weight`).
  - `transition_ablation_report()`: Compares full execution against `ablate_transitions=True` (`E_i -> 0` and `transition_proj -> 0`), verifying causal routing sensitivity (`routing_change_rate`, `mean_kl_divergence`, `ce_delta`).
  - `topology_report()`: Exports per-prompt operator/unit routing paths and cross-step `revisit_rate`.
  - `cold_subprocess_eval()`: Spawns an isolated fresh Python subprocess to evaluate portable weights with `allow_write=False` and zero conversation history.

---

## 5. Summary of Verified Single-GPU Validation (RTX 3080 Ti 12 GB)

Full tables and baseline comparisons are reported in [ARCHITECTURE.md](../ARCHITECTURE.md):

- **`verify_0.1b` Scaling (`seq_len=512`, BF16, `grad_ckpt=True`)**: `102.58M` 3-page fits in `4,202.5 MB` (`bs=2`, `326.2 tok/s`) and `5,847.4 MB` (`bs=4`, `583.4 tok/s`); grown `312.56M` 11-page (`50.09M` active fixed) fits in `9,436.7 MB` all-trainable (`bs=2`, `237.5 tok/s`) and `10,405.5 MB` with 8 INT8-frozen pages (`bs=4`, `474.2 tok/s`).
- **Held-Out WikiText-103 (`1,228,800` tokens, `d=256`, 8 steps/layers, 600 steps)**: Static 3-page `Adhara-SRG` (`5.10M` active) reaches **`86.18` val PPL** vs `130.12` (`Dense_Transformer`) and `133.64` (`Layered_MoE`), with `E_i -> 0` flipping `74.5%` of routes (`+5.50 PPL`); live `2 -> 4` page SSE (`90.44` val PPL, measured pre-`sync_optimizer_after_expansion`) shows instant split shifts of `-0.054` / `+0.030` and `79.25%` routing flip under `E_i -> 0`.
- **Strict 5-Edit Scope-2 Continual Correction (`2.64M -> 4.57M`, `1.80M` active fixed, writable slots zeroed, cold subprocess reload)**: Upgrading from `7a0df4d` v1 to `f827885` v2 improved edited recall from `2/5` direct / `2/5` multi-hop / `0/5` unseen paraphrase (`6/15` old-error resurfacing) to **`5/5` direct (100%) / `5/5` multi-hop (100%) / `3/5` unseen paraphrase (60%) / `0/15` old-error resurfacing (0%)**, while preserving **`15/15` (100%) zero forgetting** on all untouched families (`ret_delta <= 0.0181`, `379.6s` total).
