# Adhara-SRG — Self-Routing Graph Architecture Specification

> **Architecture**: `Adhara-SRG` (Self-Routing Graph, v3.0)
> **Supersedes**: Layered Transformer / Hybrid MoE (`v2` & `v2.5`, archived under git tags `v2`, `v2.5`, and branch `release/adhara2`)

---

## 1. Design Principles & Non-Negotiable Firewalls

`Adhara-SRG` is a **layerless, self-routed, progressively expandable neural architecture** designed to supersede rigid Transformer stacks on capacity scalability, online continual updating, and compute modularity while matching or exceeding Transformer capabilities on language fluency, multi-step reasoning, and native multimodal extension:

1. **Zero Fixed Layer Stack**: No `Layer 0 -> ... -> Layer L-1` FFN stack and no hardcoded attention layer order. Autonomous sequence operators (`LatentAttnOp` + `DeltaRecurrentOp` in `SequenceOpPool`) and fine-grained paged compute units (`PagedUnitPool`) coexist in one spherical routing-state space.
2. **Non-Zero Capacity Scaling at Constant Active Compute (`Subspace Split Expansion, SSE`)**: Base capacity expands progressively (`0.104B-A0.052B -> 0.314B-A0.052B` for minimal verification; `10B-A3B -> 12B-A3B+` at cluster scale) by cloning full trained non-zero parent weights into new pages (never 0-initialized blank experts), bisecting routing cones along each parent's orthogonal variance axis, and enforcing `Paired Exclusion` with coupled `Revisit Damping` so active Top-K compute stays strictly invariant and split output shift approaches zero.
3. **Unified Dual-State Pool (Zero Detached Sidecar)**: Locked foundation units (`lock_factor -> 1`) and online writable slots (`writable_mask=True`) live inside the exact same `PagedUnitPool`. Ordinary user turns trigger single-step Delta writes directly on awakened writable slots' `(V_i, E_i, k_i)` via an end-conditioned multi-slot `OnlineSlotWriteHead` (with background sink slot `m=0` absorbing non-writable hypotheticals/chatter). `OfflineConsolidator` performs targeted SSE overrides on conflicting locked units, sparse per-unit masked consolidation, in-place `promote_slots`, slot replenishment, and atomic `RetentionGuard` rollback.
4. **Zero-Cheating Policy**: Zero pretrained weights, zero external LLM libraries, zero first-party regular expressions (`tests/test_source_policy.py`), zero embedded JSON rule/knowledge tables, zero canned responses, and history-free inference by default.

---

## 2. Mathematical Formulation

### 2.1 Routing State & Layerless Step Loop
At routing step $s \in \{0, \dots, S-1\}$, each token $t$ holds hidden state $x_t^{(s)} \in \mathbb{R}^d$, unit-norm routing state $r_t^{(s)} \in \mathbb{S}^{d_r-1}$, and exponentially decaying revisit damping traces $u_{t,i}^{(s)} \ge 0$:
$$r_t^{(0)} = \operatorname{Norm}\!\big(W_{r,\text{init}}\, x_t^{(0)}\big)$$

### 2.2 Autonomous `SequenceOpPool` with `SharedLatentKV`
To allow tokens to invoke any attention or DeltaNet operator at any routing step without dropping history tokens or multiplying KV memory:
- Each step projects $X^{(s)}$ into one compact shared latent sequence bus:
  $$Z^{(s)} = W_{\text{kv\_down}}\, \operatorname{RMSNorm}\!\big(X^{(s)}\big) \in \mathbb{R}^{B \times T \times d_{\text{kv}}}$$
- All $N_{\text{seq}} = N_{\text{attn}} + N_{\text{delta}}$ sequence operators compete via spherical routing keys $k_c \in \mathbb{S}^{d_r-1}$, `balance_bias`, and `revisit_damping`.
- **`LatentAttnOp`**: exact $O(L^2)$ causal attention with QK-Norm, native 3D `(t, y, x)` M-RoPE coordinates, and `<BOS>` document isolation, expanding $K_c, V_c$ from $Z^{(s)}$.
- **`DeltaRecurrentOp`**: exact $O(L)$ chunkwise WY Gated DeltaNet with gate-modulated write step $\tilde{\beta}_{t,c} = g_{t,c}^{(s)} \beta_{t,c}$ and `<BOS>` isolation.
- Each active operator returns residual $\Delta x_{t,c}$ and routing transition projection $\Delta r_{t,c} = E_c \Delta x_{t,c}$.

### 2.3 Unified `PagedUnitPool` & State-Transition Routing
The pool holds $P$ contiguous `UnitPage` modules of `page_size` units each ($N = P \cdot \text{page\_size}$). Each unit $i$ stores $(k_i, U_i, G_i, V_i, E_i)$ and FP32 control buffers (`lock_factor`, `balance_bias`, `usage_ema`, `variance_axis`, `variance_ema`, `paired_global_id`, `active_mask`, `writable_mask`):

$$z_{t,i}^{(s)} = \frac{k_i^\top r_t^{(s)}}{\tau_{\text{temp}}} + b_i^{\text{bal}} - \gamma_{\text{damp}}\, u_{t,i}^{(s)}$$

- **Paired Exclusion**: For any freshly split twin pair $(a, b)$ with $\cos(k_a, k_b) > 0.85$, both units share coupled damping $\max(u_a, u_b)$ and only the closer twin enters Top-K competition.
- **Local Sigmoid Gating** (strictly invariant to total page count $P$):
  $$\mathcal{A}_t^{(s)} = \operatorname{TopK}_i(z_{t,i}^{(s)}, K), \qquad g_{t,i}^{(s)} = \frac{\sigma(k_i^\top r_t^{(s)} / \tau_{\text{temp}})}{\sum_{j \in \mathcal{A}_t^{(s)}} \sigma(k_j^\top r_t^{(s)} / \tau_{\text{temp}}) + \varepsilon}$$
- **Dual-Track State & Routing Update**:
  $$h_{t,i}^{(s)} = \operatorname{Norm}\!\Big(\operatorname{SiLU}(G_i \tilde{x}_t^{(s)}) \odot (U_i \tilde{x}_t^{(s)})\Big) \in \mathbb{S}^{r-1}$$
  $$x_t^{(s+1)} = x_t^{(s)} + \frac{1}{\sqrt{S}}\Big(\Delta x_{t,\text{seq}}^{(s)} + \sum_{i \in \mathcal{A}_t^{(s)}} g_{t,i}^{(s)} V_i h_{t,i}^{(s)}\Big) + \Delta x_{t,\text{res}}^{(s)}$$
  $$r_t^{(s+1)} = \operatorname{Norm}\!\Big(\alpha_r r_t^{(s)} + \Delta r_{t,\text{seq}}^{(s)} + \sum_{i \in \mathcal{A}_t^{(s)}} g_{t,i}^{(s)} E_i h_{t,i}^{(s)}\Big)$$
- **Lock-Gated Load-Balance Bias**:
  $$b_i^{\text{bal}} \leftarrow b_i^{\text{bal}} + \eta_{\text{bal}} (1 - \lambda_i)\,\operatorname{sign}(\bar{u} - u_i^{\text{ema}})$$

### 2.4 Subspace Split Expansion (`SSE`) & `Page INT8 Freeze`
1. Each unit tracks its orthogonal input variance direction $d_i \perp k_i$ via 1-step online Oja updates.
2. Splitting parent $p$ copies full trained `(U_p, G_p, V_p, E_p)` into child $p_2$, bisects $k_{p_1} = \operatorname{Norm}(k_p + \epsilon d_p)$ and $k_{p_2} = \operatorname{Norm}(k_p - \epsilon d_p)$, and binds `Paired Exclusion` until twins specialize below `pair_cos_threshold`.
3. `freeze_page_int8()` locks and symmetrically quantizes a page's `(U, G, V, E)` to per-unit INT8 buffers, freeing full float parameter storage and optimizer state (>3× storage reduction) while still allowing transparent SSE splitting of children out of frozen pages.

### 2.5 Dual-State Online Writing & `OfflineConsolidator`
1. `OnlineSlotWriteHead` extracts $M$ candidate updates using multiplicative end-of-turn conditioning $q_m = u_m + d_m \odot \tanh(W_c h_{\text{end}})$ and background slot $m=0$ (user tokens only, never model replies).
2. Awakened writable slots update `(V_i, E_i, k_i)` via norm-capped Delta updates (functional per-batch overlays during differentiable meta-training; atomic candidate commits at inference).
3. `OfflineConsolidator` runs targeted SSE on top conflicting locked units, applies exact per-unit zero-gradient masks so non-target units undergo 0.0 drift, promotes validated writable slots in place (`promote_slots`), replenishes fresh writable slots, and rolls back atomically if `RetentionGuard` detects holdout regression.

---

## 3. Minimal Verification Preset (`verify_0.1b`)

| Stage | Pages (`512 units/page`) | Total Parameters | Active Unique / Token |
| --- | ---: | ---: | ---: |
| Initial Seed | 3 pages (1,536 units) | `102.58M` (`0.103B`) | `50.09M` (`0.050B`) |
| +1 SSE Page | 4 pages (2,048 units) | `128.83M` (`0.129B`) | `50.09M` (`0.050B`) |
| Target Grown Scale | 11 pages (5,632 units) | `312.56M` (`0.313B`) | `50.09M` (`0.050B`) |
