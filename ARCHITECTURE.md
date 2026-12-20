# Adhara-SRG Architecture Overview (v3.0)

> Complete mathematical and algorithmic specification: [docs/ADHARA_SRG_SPEC.md](docs/ADHARA_SRG_SPEC.md)
> Bilingual overview: [README.md](README.md) | [README_ZH.md](README_ZH.md) | Legacy archive notes: [docs/ADHARA_HISTORY_ZH.md](docs/ADHARA_HISTORY_ZH.md)

## 1. Replacing the Rigid Transformer Stack

Traditional Transformers and layered MoEs lock computation into a fixed stack (`Layer 0 -> ... -> Layer L-1`) with per-layer isolated KV caches, static parameter capacity, and cold-start growth. **`Adhara-SRG` (Self-Routing Graph, v3.0)** eliminates the layer stack altogether and executes token representations through one unified spherical self-routing compute graph.

### Module & File Map

| Component | File | Role |
| --- | --- | --- |
| `SRGConfig` | [adhara_core/config.py](adhara_core/config.py) | Presets (`tiny`, `small`, `verify_0.1b`, `scale_10b`), special tokens (`0..7`), exact per-unit/per-page parameter accounting |
| `SequenceOpPool` | [adhara_core/sequence_ops.py](adhara_core/sequence_ops.py) | Layerless `LatentAttnOp` (3D M-RoPE causal attention + QK-Norm + sparse-query fast path) and `DeltaRecurrentOp` (chunkwise WY Gated DeltaNet) sharing one per-step `SharedLatentKV` bus |
| `PagedUnitPool` & `UnitPage` | [adhara_core/unit_pool.py](adhara_core/unit_pool.py) | Contiguous paged units, state-transition routing (`E_i`), O(1) GPU-vectorized `Paired Exclusion` + coupled `Revisit Damping`, Dual-State Guaranteed Read Quota (`top_k_writable`), 1/2-bucket Token-Sorted Grouped-BMM, `Subspace Split Expansion (SSE)`, `Page INT8 Freeze` |
| `AdharaSRG` & `OnlineSlotWriteHead` | [adhara_core/model.py](adhara_core/model.py) | Layerless dynamic step loop (`1/sqrt(n_steps_active)` scaling), `ResidualCore`, checkpoint-safe deferred `_pending_ckpt_stats`, user-only end-conditioned multi-slot Delta writer (background sink `m=0`), portable pure-weight checkpoint I/O (`adhara_srg_v3`) |
| `OfflineUpdater` & `UpdateReport` | [adhara_core/updater.py](adhara_core/updater.py) | Guarded offline parameter updates: batched `_sequence_loss`, answer-span per-unit `steer_direction`, promote-before-sparse-tuning, muted remaining writable slots, adaptive 2/3 majority-seat SSE, exact per-unit zero-gradient masks, early stopping, atomic `RetentionGuard` rollback |
| `train_with_expansion` | [adhara_core/trainer.py](adhara_core/trainer.py) | Progressive SSE pretraining, `sync_optimizer_after_expansion` (moment-preserving AdamW rebuild), `randomized_steps` depth training, differentiable `train_episodic_correction_meta` |
| `audit` & `baselines` | [adhara_core/audit.py](adhara_core/audit.py), [adhara_core/baselines.py](adhara_core/baselines.py) | `anatomy_report`, `transition_ablation_report` (`E_i -> 0`), `topology_report`, `cold_subprocess_eval`, matched `BaselineDenseTransformer` & `BaselineLayeredMoE` |
| Tokenizer & Runtime | [adhara_core/tokenizer.py](adhara_core/tokenizer.py), [adhara_core/serve.py](adhara_core/serve.py) | Scratch `ByteBPETokenizer` (lossless UTF-8 fallback, zero regex), history-free CLI/FastAPI `SRGRuntime` |

---

## 2. Layerless Execution Graph

```mermaid
flowchart TD
    IN["Input Token IDs + 3D M-RoPE Coords"] --> EMB["tok_emb: x^(0), routing_init: r^(0)"]
    EMB --> LOOP

    subgraph STEP["Layerless Self-Routing Step (scale = 1 / sqrt(S_active))"]
        LOOP["Routing Step s = 0 .. S_active - 1"] --> RC["ResidualCore (SwiGLU scaled by 1/sqrt(S_active))"]
        LOOP --> KV["SharedLatentKV Bus: Z^(s) = W_kv_down RMSNorm(x^(s))"]
        KV --> SOP["SequenceOpPool (Top-K_seq over LatentAttnOp + DeltaRecurrentOp)"]
        SOP --> UNORM["unit_in_norm(x^(s) + dx_seq / sqrt(S_active))"]
        UNORM --> POOL["PagedUnitPool.forward_step()"]
        POOL --> PE["O(1) GPU Paired Exclusion + Coupled Revisit Damping"]
        PE --> QUOTA["Dual-State Quota: top_k_locked + top_k_writable"]
        QUOTA --> BMM["Bucketed Token-Sorted Grouped-BMM (1 weight fetch / active unit)"]
        BMM --> SUM["x^(s+1) = x^(s) + (dx_seq + dx_pool)/sqrt(S_active) + dx_res"]
        RC --> SUM
        SOP --> RUPD["r^(s+1) = Norm(alpha_r * r^(s) + dr_seq + E_i h_i)"]
        BMM --> RUPD
        RUPD --> LOOP
    end

    SUM --> HALT["Optional Adaptive Halt, final_norm + LM Head Logits"]

    subgraph CONTINUAL["Unified Dual-State Continual Learning & Capacity Growth"]
        USER["User-Only Turn (Replies Excluded)"] --> WH["OnlineSlotWriteHead (End-Conditioned + Sink Slot m=0)"]
        WH --> WSLOT["Delta Write on Writable Slots (V_i, E_i, k_i)"]
        WSLOT -.->|"Shares Same Pool"| POOL
        WSLOT --> UPD["OfflineUpdater.update() (Promote-First + Mute Writable + 2/3 Majority SSE)"]
        UPD --> GUARD["Atomic RetentionGuard (Bit-Exact Rollback on Regression)"]
        TRAIN["train_with_expansion (grow_page + sync_optimizer_after_expansion)"] --> SSE["UnitPage SSE Growth / freeze_page_int8()"]
        GUARD --> SSE
        SSE -.->|"Appends / Freezes Pages"| POOL
    end
```

---

## 3. Core Engineering & Algorithmic Mechanisms (v3.0)

### 3.1 `verify_0.1b` Reference Architecture ([adhara_core/config.py](adhara_core/config.py))

`SRGConfig.from_preset("verify_0.1b")` defines the primary public verification scale:

- **Dimensions**: `vocab_size=32768` (weight-tied), `d_model=512`, `d_routing=64`, `d_kv_latent=64`, `unit_rank=32`, `residual_ff_dim=192`, `max_seq_len=2048`.
- **Dynamic Routing Depth**: `n_steps=16` (`max_steps=24`, `checkpoint_steps_per_segment=4`).
- **Autonomous `SequenceOpPool`**: `6 LatentAttnOp + 2 DeltaRecurrentOp` (`attn_heads=8`, `delta_heads=8`, `delta_chunk_size=64`, `delta_conv_kernel=4`, `top_k_seq_ops=1`), sharing one `d_kv_latent=64` bus per step so every attention operator observes full prior context without multiplying KV cache size. `LatentAttnOp` also uses a sparse-query fast path whenever `0 < max_active_tokens <= seq_len // 2`.
- **Unified `PagedUnitPool`**: `page_size=512` (`51,264` params/unit, `26.25M` params/page), `top_k_units=32`, `top_k_writable=2`, `writable_slots=128`.
- **Exact Constant-Active Capacity Scaling**:
  - `3 pages` (`1,536` units): **`102.58M`** (`102,584,514`) total / **`50.09M`** (`50,090,178`) active unique (`57.05M` active compute).
  - `4 pages` (`2,048` units): **`128.83M`** (`128,831,682`) total / **`50.09M`** active unique.
  - `11 pages` (`5,632` units): **`312.56M`** (`312,561,858`) total / **`50.09M`** active unique (**`+0` active parameters**).

### 3.2 High-Efficiency `PagedUnitPool` Execution ([adhara_core/unit_pool.py](adhara_core/unit_pool.py))

1. **Bucketed Token-Sorted Grouped-BMM**:
   - *Why it exists*: Naive per-assignment weight gathering creates `(N_tok * K, r, d)` duplicated weight copies inside PyTorch autograd saved tensors, triggering ~40–60× VRAM blow-up and OOM on 12 GB GPUs.
   - *How it works*: Inside `PagedUnitPool.forward_step()`, token assignments landing on each `UnitPage` are counted (`torch.bincount`) and sorted by local unit ID (`torch.argsort`), then split into 1 or 2 adaptive cardinality buckets (`(1, max_cnt)` if `max_cnt <= 48`, else `(1, 32)` and `(33, max_cnt)`). Each unique active unit's `(U, G, V, E)` tensors are fetched **at most once** per page (`page.fetch_weights`), executed via `torch.bmm`, and accumulated back via `index_add_`. This brings 3-page `102.58M` BF16 training down to `4.20 GB` peak VRAM (`bs=2`, `seq_len=512`).
2. **Vectorized O(1) GPU `Paired Exclusion` + Coupled `Revisit Damping`**:
   - Eliminates Python `.item()` loops over split twin pairs in `forward_step()`. All active twin checks (`cos_pairs > pair_cos_threshold`), coupled revisit damping (`max(u_a, u_b)`), deterministic exclusion masking (only the closer twin enters Top-K; lower global ID breaks ties), and post-divergence auto-unbinding (`paired_global_id -> -1` when `not torch.is_grad_enabled()`) run in O(1) vectorized GPU tensor operations regardless of page count.
3. **Dual-State Guaranteed Read Quota (`top_k_writable`)**:
   - Inside `PagedUnitPool.forward_step()`, the fixed `k_eff` Top-K budget is partitioned into `k_w = min(top_k_writable, n_writable_act, max(0, k_eff - 1))` writable seats and `k_l = min(k_eff - k_w, n_locked_act)` locked seats, running separate `torch.topk` calls and concatenating `[top_l, top_w]`. Online writable-slot memories therefore stay reachable even after locked foundation capacity grows from 3 to 11+ pages, with zero increase in active compute.

### 3.3 Training Stability, Depth Extrapolation & Optimizer Continuity ([adhara_core/model.py](adhara_core/model.py), [adhara_core/trainer.py](adhara_core/trainer.py))

1. **Checkpoint-Safe Deferred `balance_bias` Updates (`_pending_ckpt_stats`)**:
   - Under `gradient_checkpointing=True` (`use_reentrant=False`, `checkpoint_steps_per_segment=4`), in-place router buffer updates during a checkpointed segment would alter Top-K routing between the initial forward pass and backward recomputation. `AdharaSRG` disables inline stat updates inside `_seg_fn`, queues detached `(routing_state, op_ids, unit_ids)` only on the initial no-grad pass (`_pending_ckpt_stats`), and flushes both `SequenceOpPool.apply_balance_update()` and `PagedUnitPool._update_balance_and_variance_axes()` at the start of the next non-inference `forward()` call via `_flush_pending_ckpt_stats()`.
2. **Dynamic `1/sqrt(n_steps_active)` Residual Scaling + `randomized_steps` Training**:
   - `AdharaSRG._run_step()` scales sequence/unit deltas by `1 / sqrt(n_steps_active)` and rescales `ResidualCore` by `sqrt(config.n_steps / n_steps_active)` so all residual branches share a unified `1 / sqrt(n_steps_active)` variance scale at any active depth.
   - `ExpansionTrainConfig.randomized_steps=True` (CLI `--randomized-steps` in [scripts/train_srg.py](scripts/train_srg.py)) samples `steps_override` per step uniformly in `[max(2, min_train_steps or n_steps - 2), min(max_steps, max_train_steps or n_steps + 2)]`, keeping the graph calibrated for test-time depth extrapolation and adaptive halting.
3. **Momentum-Preserving SSE Expansion (`sync_optimizer_after_expansion`)**:
   - After `grow_page()` appends a new `UnitPage` or `freeze_page_int8()` releases an old page's float weights, `sync_optimizer_after_expansion()` rebuilds AdamW parameter groups while cloning and restoring existing AdamW state (`exp_avg`, `exp_avg_sq`, `step`) by parameter identity `id(p)` for all surviving trainable parameters. Newly appended page parameters initialize fresh moments without wiping optimizer state across the rest of the model.

### 3.4 `OfflineUpdater` v3.0 Upgrades ([adhara_core/updater.py](adhara_core/updater.py))

To permanently integrate single-turn user corrections into locked foundation units without old-error resurfacing or forgetting, `OfflineUpdater.update()` executes:

1. **Batched `_sequence_loss`**: Pads all `(prompt_ids, answer_ids)` pairs into one `(B, max_in)` batch masking prompt and `<PAD>` positions to `-100`, accelerating both sparse tuning and `RetentionGuard` evaluation.
2. **Per-Unit Answer-Trajectory `steer_direction`**: `_locate_active_units_and_divergence()` restricts hit counting and routing accumulation to the answer-generation span (`ans_pos = max(0, len(prompt_ids) - 1)` onward), building a per-unit normalized steering vector `dict[int, Tensor]` so each SSE child splits deterministically toward the exact routing trajectory where its parent fired on the corrected answer.
3. **Promote-Before-Sparse-Tuning**: Calls `promote_slots()` (locking touched writable slots in place and replenishing fresh writable slots) *before* sparse optimization so promoted units compete directly inside the locked pool during tuning, eliminating post-promotion Top-K shift.
4. **Remaining Writable Slots Muted During Offline Update**: Temporarily zeroes `V` and `E` of all remaining writable slots during sparse tuning and post-update evaluation (restored afterward), forcing promoted and SSE-split locked units to carry the corrected behavior independently—preventing old-error resurfacing when writable slots are cleared or cold-reloaded.
5. **Adaptive 2/3 Majority-Seat SSE (`split_top_locked=None`)**: Splits `n_to_split = max(4, (2 * top_k + 2) // 3)` top conflicting locked units (with parent lock increment `+0.5` and `child_bias_boost = 0.25`), giving newly specialized children a routing majority over entrenched prior units while keeping frozen parents intact for untouched neighbors.
6. **Per-Unit Zero-Gradient Masking, Early Stopping & Atomic `RetentionGuard`**: Registers exact 1D gradient-mask hooks (`0.0` drift on every non-target unit), optimizes `loss_corr + retention_weight * loss_ret` (`lr=1e-2`, `steps=90` default) with `target_correction_loss=0.05` early stopping, and performs bit-exact full-snapshot rollback (`_restore_full_snapshot`, including page count and INT8 freeze states) if holdout retention degrades beyond `max_retention_degradation=0.08` or produces non-finite loss, returning an `UpdateReport`.

---

## 4. Verified RTX 3080 Ti 12 GB Measurements

All numbers in this section are real hardware measurements on a single NVIDIA RTX 3080 Ti (12 GB VRAM). Planned scaling targets are kept strictly separate in Section 5.

### 4.1 `verify_0.1b` Scaling, Peak VRAM & Throughput (`seq_len=512`, BF16, `grad_ckpt=True`)

Default `SRGConfig.from_preset("verify_0.1b")`: `d_model=512`, `n_steps=16`, `top_k_units=32`, `top_k_writable=2`, `6 LatentAttnOp + 2 DeltaRecurrentOp`.

| Configuration | Total Params | Active Unique / Token | Batch Size | Train Throughput | Peak VRAM | Decode Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Adhara-SRG` (3 pages, all trainable) | `102.58M` | `50.09M` | `2` | `326.2 tok/s` | `4,202.5 MB` | `252.5 ms/tok` |
| `Adhara-SRG` (3 pages, all trainable) | `102.58M` | `50.09M` | `4` | `583.4 tok/s` | `5,847.4 MB` | `245.5 ms/tok` |
| `Adhara-SRG` (11 pages, all trainable) | `312.56M` | `50.09M` (`+0`) | `2` | `237.5 tok/s` | `9,436.7 MB` | `449.8 ms/tok` |
| `Adhara-SRG` (11 pages, 8 INT8-frozen) | `312.56M` | `50.09M` (`+0`) | `4` | `474.2 tok/s` | `10,405.5 MB` | `485.4 ms/tok` |
| Matched `Dense_52M` baseline | `52.11M` | `52.11M` | `2` | `18,642.2 tok/s` | `1,919 MB` | — |
| Matched `LayeredMoE_104M` baseline | `101.46M` | — | `2` | `4,905.8 tok/s` | `3,518 MB` | — |

### 4.2 Real Held-Out WikiText-103 4-Arm Benchmark

Shared scratch `ByteBPE v2` (`V=4096`), `1,228,800` training tokens, `d_model=256`, 8 steps/layers, 600 steps:

| Model Arm | Total / Active Params | Held-Out Val PPL (CE) | Throughput | Causal & SSE Diagnostics |
| --- | --- | ---: | ---: | --- |
| `Dense_Transformer` | `7.48M` / `7.48M` | `130.12` (`4.8685`) | `48,948 tok/s` | Fixed 8-layer dense baseline |
| `Layered_MoE` | `17.50M` / `~6.8M` | `133.64` (`4.8952`) | `11,889 tok/s` | Fixed 8-layer stateless router |
| `Adhara-SRG` (3 pages static) | `17.66M` / `5.10M` | **`86.18`** (`4.4565`) | `2,500 tok/s` | `E_i -> 0` flips **`74.5%`** routes; PPL `86.18 -> 91.68` (`+5.50`) |
| `Adhara-SRG` (`2 -> 4` pages live SSE)* | `12.6M -> 22.69M` / `5.10M` fixed | **`90.44`** (`4.5046`) | `2,409 tok/s` | Instant SSE shifts **`-0.054`** (step 200, 256 splits) & **`+0.030`** (step 400, 224 splits); `E_i -> 0` flips `79.25%` (`90.44 -> 94.69`) |

*\*The `2 -> 4` page live SSE run (`90.44` vs `86.18`) was measured prior to introducing `sync_optimizer_after_expansion` in commit `f827885`.*

### 4.3 Strict 5-Edit Scope-2 Continual Correction (Cold Subprocess Reload, Writable Slots Zeroed)

Sequential 5 rule corrections (`2.64M -> 4.57M` total, **`1.80M` active fixed / `+0`**), all remaining writable slots zeroed before export, evaluated in a fresh isolated cold Python subprocess with zero dialogue history:

| Version | Untouched 5 Families (Zero Forgetting) | Edited Direct | Edited Multi-Hop | Edited Unseen Paraphrase | Old-Error Resurfacing | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline (`7a0df4d` v1) | **`15/15`** (100%: `5/5`, `5/5`, `5/5`) | `2/5` (40%) | `2/5` (40%) | `0/5` (0%) | `6/15` (40%) | Fixed `split_top_locked=4`, `lr=4e-3`, `steps=16`, unbatched `_sequence_loss`, no `child_bias_boost`; motivated `f827885` upgrades |
| Upgraded (`f827885` v2) | **`15/15`** (100%: `5/5`, `5/5`, `5/5`) | **`5/5`** (100%) | **`5/5`** (100%) | **`3/5`** (60%) | **`0/15`** (0%) | Completed in `379.6s`; all 5 edits accepted (`ret_delta <= 0.0181`); adaptive 2/3 majority-seat SSE (`split_top_locked=None`), `child_bias_boost=0.25`, batched `_sequence_loss`, `lr=1e-2` / `steps=90` + `target_correction_loss=0.05` early stopping |

---

## 5. Planned Scaling Targets & Current Engineering Boundaries

The following items are **planned engineering targets**, not yet measured on hardware:

- **Cluster Scaling Preset (`scale_10b` in [adhara_core/config.py](adhara_core/config.py))**: `d_model=2560`, `n_steps=24`, `top_k_units=64`, `6 LatentAttnOp + 10 DeltaRecurrentOp`, `page_size=1024`. Analytical parameter budget grows from `11.01B` (10 pages) to `17.15B` (16 pages) at constant `2.31B` active unique parameters per token (`3.16B` active compute, `1.024B`/page).
- **Custom Kernel Acceleration**: Pure-PyTorch grouped-BMM currently runs ~4.8× slower than `Layered_MoE` at `d=256` (and ~15× slower at `verify_0.1b` `bs=2`). Closing this gap requires fused Triton / CUDA grouped-GEMM and routing kernels.
- **Large-Scale Pretraining**: Public multi-billion-token fluent checkpoints have not yet been trained; broader single-turn unseen-paraphrase generalization (`3/5` on the tiny 2.64M Scope-2 model) requires a larger pretrained semantic backbone.

---

## 6. Strict Verification Firewalls & Audit Commands

- **Zero External LLM / Tokenizer Libraries**: AST-checked in [tests/test_srg_core.py](tests/test_srg_core.py).
- **Zero First-Party Regular Expressions**: Enforced repo-wide across Python, JS, HTML, Shell, and YAML in [tests/test_source_policy.py](tests/test_source_policy.py).
- **Zero Layered Reskin Keys**: `anatomy_report()` ([adhara_core/audit.py](adhara_core/audit.py)) rejects any `layers.`, `blocks.`, `.mlp.`, `.moe.gate`, or `transformer.h.` state-dict keys.
- **Portable Pure-Weight Reload**: `save_checkpoint()` exports strictly `model.pt`, `config.json`, and `tokenizer.json` (`format="adhara_srg_v3"`), verified via `cold_subprocess_eval()` with zero dialogue history.

```bash
python -B -m pytest -q tests
python scripts/verify_audit.py --preset verify_0.1b
python scripts/bench_three_arm.py --steps 40
bash scripts/run_0.1b_to_0.3b.sh /path/to/corpus /path/to/out_dir
```
