# Project Adhara (`Adhara-SRG` — Self-Routing Graph, v3.0)

[中文文档](README_ZH.md) | [Architecture Overview](ARCHITECTURE.md) | [Full Specification](docs/ADHARA_SRG_SPEC.md) | [Project History (ZH)](docs/ADHARA_HISTORY_ZH.md)

**Adhara-SRG (v3.0, commit `f827885`)** is a pure-PyTorch, **layerless, self-routed, progressively expandable neural foundation architecture** built strictly from scratch — zero pretrained weights, zero external LLM or tokenizer libraries, zero first-party regular expressions, zero lookup tables, and zero dialogue-history cheating.

Instead of stacking rigid `Layer 0 .. L-1` Transformer or MoE blocks with static parameter matrices, `Adhara-SRG` places autonomous attention/recurrence sequence operators (`SequenceOpPool`) and contiguous paged compute units (`PagedUnitPool`) inside one shared hyperspherical `routing_state` space. Every active unit emits both a residual state update and an explicit **routing transition projection (`E_i h_i`)** that steers which operators and units execute at the next routing step. Capacity grows dynamically at **constant active parameters per token** via non-zero **Subspace Split Expansion (SSE)**, and online continual updates live inside the same pool via Dual-State (`writable_mask` + `lock_factor`) slots and guarded offline parameter updates.

> **Legacy Generations**: Previous layered architectures (`Adhara 2` and `Adhara 2.5`) remain permanently archived under git tags `v2`, `v2.5`, branch `release/adhara2`, and [docs/ADHARA_HISTORY_ZH.md](docs/ADHARA_HISTORY_ZH.md).

---

## 1. Executive Overview: What Was Removed vs Retained from Transformer

| Dimension | Removed from Standard Transformer / Layered MoE | Adhara-SRG (v3.0) Replacement or Upgrade |
| --- | --- | --- |
| **Execution Topology** | Fixed sequential stack (`layers.*`, `blocks.*`, `.mlp.`, `.moe.gate`, `transformer.h.`) with static depth order | Layerless dynamic routing loop (`AdharaSRG._run_step`) over autonomous `SequenceOpPool` and `PagedUnitPool` with `1 / sqrt(n_steps_active)` scaling and optional `halt_head` |
| **KV Cache Architecture** | Per-layer isolated K/V caches whose memory scales with layer count and blocks cross-step dynamic operator choice | One compact per-step `SharedLatentKV` projection (`latent_down: d_model -> d_kv_latent`); every `LatentAttnOp` expands `k_up`/`v_up` on demand with zero dropped token history |
| **Parameter Layout & Router** | Fixed-size static FFN matrices and closed-set `Linear(d, E)` layer routers | Open-set contiguous `UnitPage` tensors (`k_in, U, G, V, E`) with hyperspherical keys `k_in` supporting O(1) page append and page-count-invariant local sigmoid gating |
| **Capacity Growth** | Zero-initialized or cold-start expert additions that perturb logits and learn from scratch | Non-zero **Subspace Split Expansion (SSE)** (`PagedUnitPool.grow_page` / `split_expand`) cloning full trained parent weights under `Paired Exclusion` (`+0` active params/token) |
| **Continual Updating** | Detached fast-weight sidecars, prompt-history stuffing, or external rule/KV databases | Single-pool **Dual-State** (`writable_mask` + `lock_factor`) inside `PagedUnitPool`, end-conditioned `OnlineSlotWriteHead`, and atomic `OfflineUpdater` |
| **Normalization** | Standard LayerNorm / RMSNorm | Retained & hardened: FP32-safe `RMSNorm` across sequence ops, Q/K heads, unit inputs, and final logits |
| **Positional Encoding** | 1D RoPE | Retained & upgraded: native 3D `(t, y, x)` `M-RoPE` (`apply_mrope`, `build_text_pos_coords`) ready for multimodal extension |
| **Sequence Mixing** | Static attention-only or fixed-ratio hybrid layers | Retained & unified: exact causal Softmax `LatentAttnOp` (QK-Norm, sparse-query fast path) and O(L) chunkwise WY Gated DeltaNet `DeltaRecurrentOp` competing dynamically in `SequenceOpPool` with `<BOS>` document isolation |
| **Feed-Forward Nonlinearity** | Static SwiGLU MLP blocks | Retained & upgraded: unit-norm hyperspherical SwiGLU unit activations `h_i = Norm(SiLU(G_i x) * (U_i x))` driving both residual output `V_i h_i` and transition projection `E_i h_i`, stabilized by `<1%`-param `ResidualCore` |

### System Architecture Flow

```mermaid
flowchart TD
    IN["Input Token IDs & 3D M-RoPE Coords (t, y, x)"] --> EMB["tok_emb x(0) & routing_init r(0) on Unit Sphere"]
    EMB --> LOOP

    subgraph GRAPH["Layerless Self-Routing Step (AdharaSRG._run_step)"]
        LOOP["Routing Step s = 0 .. n_steps_active - 1"] --> KV["SharedLatentKV Bus: Z(s) = latent_down(RMSNorm(x))"]
        KV --> SEQ["SequenceOpPool: Top-K LatentAttnOp & DeltaRecurrentOp"]
        SEQ --> UNORM["unit_in_norm(x + dx_seq / sqrt(n_steps_active))"]
        LOOP --> RES["ResidualCore: Compact SwiGLU Stabilizer (under 1% params)"]
        UNORM --> POOL["PagedUnitPool: Dual-State Top-K (Locked + top_k_writable)"]
        SEQ --> RUPD["Routing Update: r(s+1) = Norm(alpha*r(s) + dr_seq + sum g_i E_i h_i)"]
        POOL --> RUPD
        SEQ --> XUPD["State Update: x(s+1) = x(s) + (dx_seq + dx_pool)/sqrt(n_steps_active) + dx_res"]
        POOL --> XUPD
        RES --> XUPD
    end

    RUPD --> CHECK["Step Budget Check or Optional Early Exit (halt_head)"]
    XUPD --> CHECK
    CHECK -->|"Next Routing Step"| LOOP
    CHECK -->|"Final Step"| HEAD["final_norm & LM Head Logits (Zero-History Decode)"]

    subgraph LIFE["Online Continual Write, Guarded Offline Updates & Capacity Growth"]
        USER["User-Only Turn Hidden States (Never Model Replies)"] --> WRITE["OnlineSlotWriteHead (End-Conditioned + m=0 Sink)"]
        WRITE -->|"Single-Step Norm-Capped Delta (V, E, k)"| POOL
        UPD["OfflineUpdater: Majority-SSE + Masked Tune + promote_slots + RetentionGuard"] -->|"Atomic Commit or Bit-Exact Rollback"| POOL
        SSE["SSE grow_page() (Paired Exclusion) & UnitPage.freeze_page_int8()"] -->|"Non-Zero Page Append (+0 Active Params)"| POOL
    end
```

---

## 2. Core Architectural Innovations (4 Pillars)

### Pillar 1: Layerless Autonomous Routing Graph (`SequenceOpPool`, `SharedLatentKV`, Adaptive Steps)
- **Unified Operator Pool (`adhara_core/sequence_ops.py`)**: `SequenceOpPool` hosts `n_attn_ops` exact causal M-RoPE attention operators (`LatentAttnOp`) and `n_delta_ops` linear-time chunkwise WY Gated DeltaNet operators (`DeltaRecurrentOp`, using block-doubling unit lower-triangular inversion and short causal depthwise convolutions) in one layerless spherical routing space (`op_keys`, `balance_bias`, `revisit_damping`).
- **`SharedLatentKV` Bus**: At every routing step, `latent_down` projects normalized hidden states into one compact latent sequence bus `Z(s)` of dimension `d_kv_latent`. Any token selecting any `LatentAttnOp` at step `s` expands `k_up(Z)` and `v_up(Z)` over all preceding tokens `1..t`, guaranteeing zero dropped history and constant `O(d_kv_latent)` attention cache per step regardless of operator count. `LatentAttnOp` automatically switches to a sparse-query gather fast path when at most half the sequence routes to that operator.
- **Document Isolation & Streaming Equivalence**: `AdharaSRG.infer_doc_ids()` generates monotonic `<BOS>` document IDs respected by both `LatentAttnOp` masks and `DeltaRecurrentOp` convolutions/state carries, preventing cross-document bleed in packed streams while maintaining exact prefill-vs-streaming cache equivalence (`tests/test_srg_core.py`).
- **Dynamic Routing Depth**: Forward passes support `steps_override` up to `max_steps` and optional inference early halting via `halt_head` (`halt_threshold`), with dynamic `1 / sqrt(n_steps_active)` step residual scaling and `sqrt(n_steps / n_steps_active)` `ResidualCore` scaling.

### Pillar 2: Active Graph Transition Routing (`PagedUnitPool`, `E_i`, Coupled `Revisit Damping`, `Balance Bias`)
- **Per-Unit Transition Projections (`adhara_core/unit_pool.py`)**: Each fine-grained unit `i` inside a contiguous `UnitPage` stores spherical routing key `k_in`, SwiGLU input projections `(U_i, G_i)`, residual output projection `V_i`, and **transition projection `E_i`**. Selected units compute normalized hidden state $h_i = \operatorname{Norm}(\operatorname{SiLU}(G_i \tilde{x}) \odot (U_i \tilde{x}))$, contributing both $g_i V_i h_i$ to the residual stream and $g_i E_i h_i$ (alongside sequence-op `transition_proj`) to the next routing state $r^{(s+1)}$.
- **Decoupled Page-Invariant Gating**: Top-K selection uses cosine similarity, `balance_bias`, and `revisit_damping`, while routing weights use local normalized sigmoids $\sigma(k_i^\top r^{(s)} / \tau) / \sum_{j \in \text{TopK}} \sigma(\cdot)$ so gate magnitudes remain invariant as pages are added.
- **Coupled `Revisit Damping` & Lock-Gated `Balance Bias`**: Exponentially decaying revisit traces (`revisit_decay`, `revisit_damping`) prevent trivial single-step self-loops while permitting multi-step revisits; freshly split twin pairs share coupled damping $\max(u_a, u_b)$. Auxiliary-free load balancing updates `balance_bias` scaled by `(1 - lock_factor)` so mature locked units stop drifting.
- **Causal Proof (`adhara_core/audit.py`)**: Zeroing transition projections (`ablate_transitions=True`, i.e., `E_i -> 0`) causally flips `74.5%`–`79.25%` of routing decisions on held-out WikiText-103 and degrades validation PPL by `+4.25` to `+5.50`.

### Pillar 3: Constant-Active Non-Zero Capacity Growth (`SSE`, `Paired Exclusion`, `Page INT8 Freeze`)
- **Online Orthogonal Variance Tracking**: Every unit tracks its orthogonal input variance direction (`variance_axis`, `variance_ema`) via 1-step online Oja updates perpendicular to `k_in`.
- **Non-Zero Subspace Split Expansion (`PagedUnitPool.grow_page` / `split_expand`)**: When expanding capacity, high-variance parent units clone 100% of their trained non-zero `(U, G, V, E)` weights into newly allocated page slots and bisect their routing cones along $\operatorname{Norm}(k_p \pm \epsilon d_p)$. Newborn units are fully functional at Step 0 with near-zero output perturbation.
- **GPU-Vectorized `Paired Exclusion`**: Parent-child twins linked via `paired_global_id` compete exclusively while $\cos(k_a, k_b) > \text{pair\_cos\_threshold}$ (`0.85`): only the closer twin enters Top-K and both share coupled revisit damping. Once twins specialize below `0.85`, exclusion unbinds automatically. Because Top-K per step stays fixed, scaling `verify_0.1b` from `3 pages` (`102.58M`) to `11 pages` (`312.56M`) adds **exact `+0` active parameters per token** (`50.09M`).
- **`Page INT8 Freeze` (`UnitPage.freeze_page_int8` / `unfreeze_page`)**: Mature pages can be symmetrically quantized per unit to INT8 buffers, freeing full-precision parameter tensors and optimizer states (>3x storage reduction) while still allowing on-demand dequantization during forward passes and transparent SSE child splitting out of frozen pages.

### Pillar 4: Single-Pool Dual-State Continual Learning (`OnlineSlotWriteHead`, `OfflineUpdater`, `RetentionGuard`)
- **Single-Pool Dual-State Design**: Locked foundation units (`writable_mask=False`, `lock_factor -> 1`) and online writable slots (`writable_mask=True`) share one `PagedUnitPool` — no external sidecar memory module.
- **User-Only End-Conditioned Online Writes (`OnlineSlotWriteHead` in `adhara_core/model.py`)**: Multiplicative end-of-turn conditioning ($q_m = u_m + d_m \odot \tanh(W_c h_{\text{end}})$) prevents slot-softmax shift cancellation, while an explicit background sink slot (`m=0`) absorbs chatter and hypotheticals. `observe_user_turn()` and `reply()` strictly observe user tokens only (self-generated replies are never fed back into writes); when `allow_write=False` or gates stay below `write_gate_threshold`, writable slots remain bit-exact unchanged. Online writes apply norm-capped single-step Delta updates to `(V_i, E_i, k_i)` (`compute_slot_delta_candidate` / `commit_slot_candidate` at inference; `compute_slot_delta_differentiable` during `train_episodic_correction_meta`).
- **Guarded Offline Parameter Updates (`OfflineUpdater` in `adhara_core/updater.py`)**: Locates active writable slots and conflicting locked units on answer trajectories, promotes target writable slots in place (`promote_slots` + fresh slot replenishment), executes targeted SSE splits on conflicting locked units, optimizes only target units under exact `0.0` gradient masks (`0.0` drift on all non-target units), optionally recycles unused locked units (`recycle_unused_units`), and enforces an atomic **RetentionGuard** (`_capture_full_snapshot` / `_restore_full_snapshot`) that rolls back all weights, freeze flags, and page counts bit-for-bit if holdout retention loss regresses beyond `max_retention_degradation`.
- **Cold Zero-History Persistence**: `AdharaSRG.save_checkpoint()` exports strictly 3 portable files (`model.pt`, `config.json`, `tokenizer.json`), verified in isolated fresh subprocesses via `cold_subprocess_eval()`.

---

## 3. Key Engineering & Algorithmic Improvements (v3.0 Hardening)

Commit `f827885` hardens `Adhara-SRG` from prototype to single-GPU trainable v3.0 across seven targeted systems and algorithmic upgrades:

1. **Bucketed Token-Sorted Grouped-BMM (`PagedUnitPool.forward_step`)**: Replaces naive per-token weight gathering (which duplicated active unit weight matrices across every token in PyTorch autograd and caused OOM) with token-sorted 1-or-2-bucket padded `torch.bmm` dispatch (`(1, max_cnt)` when `max_cnt <= 48`, else `(1, 32)` + `(33, max_cnt)`). Each unique active unit's `(U, G, V, E)` is fetched at most once per page, cutting autograd saved-tensor VRAM by ~40–60x and enabling 3-page `102.58M` BF16 training in `4,202.5 MB` on a 12 GB GPU.
2. **O(1) GPU-Vectorized `Paired Exclusion` (`PagedUnitPool.forward_step`)**: Eliminated Python `.item()` host-sync loops over split twin pairs in favor of pure GPU tensor masking (`index_select`, `torch.where`, `masked_fill_`) for both twin exclusion and coupled revisit damping, keeping kernel overhead constant even at 11 pages (`5,632` units).
3. **Dual-State Guaranteed Read Quota (`top_k_writable=2` in `PagedUnitPool.forward_step`)**: Reserves `k_w = min(top_k_writable, n_writable_act, k_eff - 1)` Top-K seats for active writable slots while locked foundation units compete for the remaining `k_l` seats — preventing online writable memories from being drowned out as locked pages scale up.
4. **Checkpoint-Safe Deferred `balance_bias` Updates (`AdharaSRG._pending_ckpt_stats`)**: Under `gradient_checkpointing=True`, routing statistics (`routing_state`, `op_ids`, `unit_ids`) are queued once during the initial no-grad pass and flushed via `_flush_pending_ckpt_stats()` before the next forward pass, preventing double-counting and in-place buffer version mismatches during autograd recomputation.
5. **Momentum-Preserving SSE Expansion (`sync_optimizer_after_expansion` in `adhara_core/trainer.py`)**: Rebuilds AdamW parameter groups after `grow_page()` or `freeze_page_int8()` while cloning and preserving AdamW moments (`exp_avg`, `exp_avg_sq`, `step`) for all surviving trainable parameters by identity (newly appended page parameters start fresh), eliminating post-split optimizer shock on existing weights.
6. **Randomized Routing Depth Training (`ExpansionTrainConfig.randomized_steps`)**: Samples `steps_override` dynamically across `[min_train_steps, max_train_steps]` (default `[n_steps - 2, n_steps + 2]`, exposed via `--randomized-steps` in `scripts/train_srg.py`) paired with dynamic `1 / sqrt(n_steps_active)` and `ResidualCore` depth-ratio scaling so models extrapolate cleanly to deeper routing budgets at test time.
7. **Majority-Seat SSE Offline Updates (`OfflineUpdater.update`)**: Promotes target writable slots *before* sparse tuning, temporarily mutes remaining writable slots so locked/split units must solve corrected tasks independently (preventing old-error resurfacing after clearing writable slots), computes per-unit answer-trajectory `steer_direction` to orient child cones deterministically toward corrections (`+eps * d_p`), splits an adaptive ~2/3 majority of Top-K locked seats (`max(4, (top_k * 2 + 2) // 3)` when `split_top_locked=None`) with `child_bias_boost`, and accelerates offline updates via batched padded `_sequence_loss` and `target_correction_loss` (`0.05`) early stopping.

---

## 4. Verified Single-GPU Benchmarks (RTX 3080 Ti 12 GB)

All figures below are **real, directly measured RTX 3080 Ti 12 GB results** (zero projections mixed into measured tables). Planned larger-scale presets such as `scale_10b` are separated clearly in Section 6.

### 4.1 `verify_0.1b` Scaling, VRAM & Matched-Baseline Throughput

Measured on RTX 3080 Ti 12 GB using the default `SRGConfig.from_preset("verify_0.1b")` architecture (`seq_len=512`, BF16, `grad_ckpt=True`, `d=512`, `n_steps=16`, `top_k_units=32`, `top_k_writable=2`, `6 LatentAttnOp + 2 DeltaRecurrentOp`, `512 units/page`, `26.25M/page`):

| Model / Stage | Pages / Units | Total Params | Active Unique / Token | Batch Size | Train Throughput | Peak VRAM | Decode Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Adhara-SRG` (`3 pages`) | 3 pages (1,536) | `102.58M` | `50.09M` | `bs=2` | `326.2 tok/s` | `4,202.5 MB` | `252.5 ms/tok` |
| `Adhara-SRG` (`3 pages`) | 3 pages (1,536) | `102.58M` | `50.09M` | `bs=4` | `583.4 tok/s` | `5,847.4 MB` | `245.5 ms/tok` |
| `Adhara-SRG` (`+1 SSE page`) | 4 pages (2,048) | `128.83M` | `50.09M` (`+0`) | — | — | — | — |
| `Adhara-SRG` (`11 pages`, all-trainable) | 11 pages (5,632) | `312.56M` | `50.09M` (`+0`) | `bs=2` | `237.5 tok/s` | `9,436.7 MB` | `449.8 ms/tok` |
| `Adhara-SRG` (`11 pages`, 8-page INT8-frozen) | 11 pages (5,632) | `312.56M` | `50.09M` (`+0`) | `bs=4` | `474.2 tok/s` | `10,405.5 MB` | `485.4 ms/tok` |
| `Dense_52M` (matched baseline) | 8 layers | `52.11M` | `52.11M` | `bs=2` | `18,642.2 tok/s` | `1,919 MB` | — |
| `LayeredMoE_104M` (matched baseline) | 8 layers | `101.46M` | — | `bs=2` | `4,905.8 tok/s` | `3,518 MB` | — |

### 4.2 Real Held-Out WikiText-103 4-Arm Benchmark

Controlled 4-arm comparison on real held-out WikiText-103 (`1,228,800` training tokens, shared from-scratch `ByteBPE v2` tokenizer `V=4096`, `d=256`, `8` steps/layers, `600` training steps on RTX 3080 Ti 12 GB):

| Arm | Total Params | Active Params | Held-Out Val PPL | Val CE | Throughput | Causal `E_i -> 0` Ablation / Live SSE Shift |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Dense_Transformer` | `7.48M` | `7.48M` | `130.12` | `4.8685` | `48,948 tok/s` | N/A |
| `Layered_MoE` | `17.50M` | `~6.8M` | `133.64` | `4.8952` | `11,889 tok/s` | N/A |
| `Adhara-SRG` (3 pages static) | `17.66M` | `5.10M` | **`86.18`** | **`4.4565`** | `2,500 tok/s` | `E_i -> 0` flips **`74.5%`** routing decisions; PPL degrades `86.18 -> 91.68` (`+5.50`) |
| `Adhara-SRG` (`2 -> 4` pages live SSE) | `12.6M -> 22.69M` | `5.10M` (fixed) | **`90.44`** | **`4.5046`** | `2,409 tok/s` | Live SSE shifts: **`-0.054`** (step 200, `2->3` pages, 256 splits) & **`+0.030`** (step 400, `3->4` pages, 224 splits); `E_i -> 0` flips **`79.25%`** routing (`90.44 -> 94.69`) |

> **Measurement Note**: The `90.44` vs `86.18` live-SSE run was measured **prior** to adding `sync_optimizer_after_expansion` (AdamW momentum preservation across splits in commit `f827885`). Re-benchmarking live SSE with momentum preservation is queued for GPU verification.

### 4.3 Strict 5-Edit Scope-2 Continual Correction (Before vs After `f827885`)

Evaluated on RTX 3080 Ti 12 GB (`2.64M -> 4.57M` total params, **`1.80M` active fixed / `unchanged=True`**) across 5 sequential factual edits, followed by **zeroing all writable slots** and **isolated cold subprocess reload** with zero dialogue history (anti-resurfacing protocol). The `f827885` run completed in `379.6s` with all 5 sequential edits accepted by `RetentionGuard` (`ret_delta <= 0.0181`):

| Metric (Cold Subprocess Reload, Writable Slots Zeroed) | v1 Baseline (`7a0df4d`) | v3.0 Majority-Seat SSE (`f827885`) | Delta |
| --- | ---: | ---: | ---: |
| **Untouched 5 Families — Overall Retention** | **`15/15` (`100%`)** | **`15/15` (`100%`)** | `0` forgetting |
| Untouched Breakdown (Direct / Multi-Hop / Unseen Paraphrase) | `5/5` / `5/5` / `5/5` | `5/5` / `5/5` / `5/5` | Preserved |
| **Edited 5 Families — Direct Recall** | `2/5` (`40%`) | **`5/5` (`100%`)** | `+3/5` (`+60 pts`) |
| **Edited 5 Families — Multi-Hop Reasoning** | `2/5` (`40%`) | **`5/5` (`100%`)** | `+3/5` (`+60 pts`) |
| **Edited 5 Families — Unseen Paraphrase** | `0/5` (`0%`) | **`3/5` (`60%`)** | `+3/5` (`+60 pts`) |
| **Old-Error Resurfacing (Across 15 Edited Probes)** | `6/15` (`40%`) | **`0/15` (`0%`)** | **`-6/15` (Eliminated)** |

> **Takeaway**: Promoting writable slots before tuning, muting remaining writable slots during offline updates, orienting SSE splits with per-unit answer-trajectory `steer_direction`, and giving split children an adaptive ~2/3 routing majority eliminated all old-error resurfacing (`6/15 -> 0/15`) and raised direct/multi-hop correction accuracy to `100%` while preserving `15/15` (`100%`) retention on untouched knowledge.

---

## 5. Honest Current Limitations & Engineering Roadmap

### Current Limitations
1. **Pure-PyTorch Execution Throughput**: At `d=256`, `Adhara-SRG` (`2,500 tok/s`) is ~4.8x slower than `Layered_MoE` (`11,889 tok/s`), and at `d=512` (`326.2 tok/s` vs `4,905.8 tok/s` at `bs=2`) pure-PyTorch Python step loops, dynamic scatter/gather indexing, and padded BMM dispatch dominate wall-clock time. Custom **Triton / CUDA fused grouped-GEMM and sparse-routing kernels** are needed to match or surpass layered MoE throughput.
2. **No Multi-Billion-Token Public Fluent Weights Yet**: Current runs validate the architecture, held-out WikiText-103 PPL advantage, non-zero SSE scaling, and zero-forgetting / zero-resurfacing continual correction on a single RTX 3080 Ti 12 GB GPU. Multi-billion-token fluent checkpoints (`verify_0.1b` full pretraining and larger scales) have not yet been trained or released.
3. **Open-Domain Single-Turn Paraphrase Generalization**: While commit `f827885` improved unseen paraphrase transfer on edited facts from `0/5` to `3/5` (`60%`) on a tiny `2.64M` scratch model, achieving high-reliability generalization across arbitrary unseen paraphrases in real-world language requires a substantially pretrained semantic backbone combined with larger-scale episodic meta-training (`train_episodic_correction_meta`).

### Engineering Roadmap
- [x] Verify `f827885` majority-seat SSE + per-unit answer-trajectory `steer_direction` on Scope-2 continual correction (`15/15` retention, `5/5` direct, `5/5` multi-hop, `3/5` unseen paraphrase, `0/15` resurfacing).
- [ ] Re-benchmark live SSE on WikiText-103 with `sync_optimizer_after_expansion` enabled to measure momentum-preservation gains over the pre-fix `90.44` run.
- [ ] Implement fused Triton / CUDA grouped-GEMM, sparse Top-K routing, and chunkwise DeltaNet kernels to eliminate the pure-PyTorch throughput gap.
- [ ] Run multi-billion-token progressive SSE pretraining on `verify_0.1b` (`102.58M -> 312.56M` / `A50.09M`) and publish portable pure-weight checkpoints.
- [ ] Validate native 3D `(t, y, x)` M-RoPE multimodal inputs and cluster-scale progressive expansion (`scale_10b` target).

---

## 6. Configuration Presets, Zero-Cheating Policy, Quickstart & Repo Map

### Built-In Configuration Presets (`adhara_core/config.py`)

| Preset | Status | `d_model` | Routing Steps (`n_steps` / `max`) | Seq Ops (`Attn + Delta`) | Pages (`init -> max` x `page_size`) | Scale Profile |
| --- | --- | ---: | --- | --- | --- | --- |
| `tiny` | Verified (CPU/CI) | `128` | `6` / `10` | `2 + 2` | `2 -> 6` x `32` (`12` writable) | `0.83M -> 1.68M` (`0.72M` active unique; `0.21M/page`) |
| `small` | Verified (GPU sandbox) | `256` | `10` / `16` | `3 + 3` | `3 -> 9` x `256` (`64` writable) | `18.91M -> 49.06M` (`6.97M` active unique; `5.03M/page`) |
| `verify_0.1b` | Verified (RTX 3080 Ti 12 GB) | `512` | `16` / `24` | `6 + 2` | `3 -> 11` x `512` (`128` writable) | **`102.58M -> 312.56M`** (`50.09M` active unique; `26.25M/page`) |
| `scale_10b` | Planned Cluster Target | `2560` | `24` / `36` | `6 + 10` | `10 -> 16` x `1024` (`512` writable) | `11.01B -> 17.15B` (`2.31B` active unique / `3.16B` active compute; `1.02B/page`; not yet trained) |

### Non-Negotiable Zero-Cheating Policy
Every commit is guarded by automated policy and architectural audits:
- **Zero Pretrained Weights or External LLM/Tokenizer Libraries**: AST-verified across `adhara_core/` (`tests/test_srg_core.py` blocks `transformers`, `huggingface_hub`, `openai`, `anthropic`, `ollama`, `langchain`, `tiktoken`, `sentencepiece`, `tokenizers`, `jieba`, `sqlite3`).
- **Zero First-Party Regular Expressions**: Enforced repo-wide across Python, JavaScript, HTML, Shell, and YAML via AST, `tree-sitter`, and `HTMLParser` (`tests/test_source_policy.py`).
- **Zero Layered Transformer/MoE Reskin Keys**: `anatomy_report()` (`adhara_core/audit.py`) asserts `0` keys matching `layers.`, `blocks.`, `.mlp.`, `.moe.gate`, or `transformer.h.`, while requiring `unit_pool.pages.*`, `sequence_ops.*`, and transition projections (`E` / `E_q` / `transition_proj.weight`).
- **Zero Lookup Tables & History-Free Cold Verification**: Portable exports contain strictly `model.pt`, `config.json`, and `tokenizer.json`. `cold_subprocess_eval()` spawns a fresh Python process and answers prompts with `allow_write=False` and zero dialogue history.

### Quickstart & Anti-Reskin Audit Commands

Install dependencies and run the full automated verification suite (including policy, core firewalls, SSE/INT8 freeze, and continual offline-update tests):

```bash
pip install -r requirements-dev.txt
python -B -m pytest -q tests
```

Run only the anti-regex policy and core structural firewall checks:

```bash
python -B -m pytest -q -p no:cacheprovider tests/test_source_policy.py tests/test_srg_core.py
```

Run the public anti-reskin anatomy, causal `E_i -> 0` transition ablation, and dynamic routing topology audit:

```bash
python scripts/verify_audit.py --preset verify_0.1b
# Or audit a trained portable checkpoint:
python scripts/verify_audit.py --model-dir /path/to/checkpoint --device cuda
```

Run the fair 3-arm matched benchmark (`Adhara-SRG` vs `BaselineDenseTransformer` vs `BaselineLayeredMoE`):

```bash
python scripts/bench_three_arm.py --steps 40 --batch-size 4 --seq-len 48
```

Launch progressive SSE pretraining (`102.58M -> 312.56M` at constant `50.09M` active unique params):

```bash
bash scripts/run_0.1b_to_0.3b.sh /path/to/corpus /path/to/out_dir
```

Or invoke `scripts/train_srg.py` directly with INT8 page freezing and randomized routing depth enabled:

```bash
python scripts/train_srg.py \
  --preset verify_0.1b \
  --corpus /path/to/corpus \
  --out-dir /path/to/out_dir \
  --steps 20000 --batch-size 4 --grad-accum 8 --seq-len 1024 --lr 3e-4 \
  --expansion-steps "2000,4000,6000,8000,10000,12000,14000,16000" \
  --freeze-after 5 --grad-ckpt --randomized-steps
```

Run a single-shot history-free CLI check on a portable checkpoint:

```bash
python -m adhara_core.serve --model-dir /path/to/out_dir --prompt "Explain self-routing graphs." --no-write
```

### Repository Map

| Path | Role |
| --- | --- |
| [README_ZH.md](README_ZH.md) | Chinese project overview and verified benchmark summary |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System architecture overview, Mermaid dataflow, and measured-vs-target ledger |
| [docs/ADHARA_SRG_SPEC.md](docs/ADHARA_SRG_SPEC.md) | Complete mathematical specification of Adhara-SRG v3.0 |
| [docs/ADHARA_HISTORY_ZH.md](docs/ADHARA_HISTORY_ZH.md) | Archived development record for legacy Adhara 2 / 2.5 |
| [adhara_core/config.py](adhara_core/config.py) | `SRGConfig`, special tokens, presets (`tiny`, `small`, `verify_0.1b`, `scale_10b`), parameter accounting |
| [adhara_core/sequence_ops.py](adhara_core/sequence_ops.py) | `RMSNorm`, 3D `M-RoPE`, `LatentAttnOp`, `DeltaRecurrentOp`, `SequenceOpPool`, `SharedLatentKV` |
| [adhara_core/unit_pool.py](adhara_core/unit_pool.py) | `UnitPage`, `PagedUnitPool`, Bucketed Grouped-BMM, Vectorized `Paired Exclusion`, Dual-State quota, SSE & INT8 freeze |
| [adhara_core/model.py](adhara_core/model.py) | `AdharaSRG`, `ResidualCore`, `OnlineSlotWriteHead`, deferred checkpoint stats, history-free decode & portable checkpoint I/O |
| [adhara_core/updater.py](adhara_core/updater.py) | `OfflineUpdater`, `UpdateReport`, batched `_sequence_loss`, majority-seat SSE & atomic `RetentionGuard` |
| [adhara_core/trainer.py](adhara_core/trainer.py) | `train_with_expansion`, `sync_optimizer_after_expansion`, `train_episodic_correction_meta`, resumable training checkpoints |
| [adhara_core/audit.py](adhara_core/audit.py) | `anatomy_report`, `transition_ablation_report`, `topology_report`, `cold_subprocess_eval` |
| [adhara_core/baselines.py](adhara_core/baselines.py) | `BaselineDenseTransformer` and `BaselineLayeredMoE` for matched-compute benchmarking |
| [adhara_core/tokenizer.py](adhara_core/tokenizer.py) & [adhara_core/corpus.py](adhara_core/corpus.py) | From-scratch zero-regex `ByteBPETokenizer` and packed corpus loader |
| [adhara_core/serve.py](adhara_core/serve.py) | History-free CLI and FastAPI runtime (`SRGRuntime`, `/api/status`, `/api/chat`) |
| [adhara_core/device_utils.py](adhara_core/device_utils.py) & [adhara_core/numerics.py](adhara_core/numerics.py) | Accelerator abstraction (CUDA/CPU/NPU), autocast, AdamW helpers, and numerical utilities |
| [scripts/train_srg.py](scripts/train_srg.py) & [scripts/run_0.1b_to_0.3b.sh](scripts/run_0.1b_to_0.3b.sh) | Progressive SSE pretraining entrypoints |
| [scripts/verify_audit.py](scripts/verify_audit.py) & [scripts/bench_three_arm.py](scripts/bench_three_arm.py) | Public anti-reskin audit runner and 3-arm matched benchmark script |
| [tests/](tests/) | Automated firewalls: [test_srg_core.py](tests/test_srg_core.py), [test_sse_and_freeze.py](tests/test_sse_and_freeze.py), [test_dual_state_continual.py](tests/test_dual_state_continual.py), [test_source_policy.py](tests/test_source_policy.py) |
| [CONTRIBUTING.md](CONTRIBUTING.md) & [LICENSE](LICENSE) | Contribution guidelines and project license |
