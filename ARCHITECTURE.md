# Adhara-SRG architecture

[English](README.md) · [中文](README_ZH.md) · [Contributing](CONTRIBUTING.md)

## 1. Execution and state

[AdharaSRG](adhara_core/model.py) reuses the same sequence operators and paged compute units over multiple routing steps. A token carries a hidden vector and a normalized routing vector. Every step selects sequence operators, then compute units. The selected units emit residual content updates and routing transitions. Both paths influence the next step.

- [SequenceOpPool](adhara_core/sequence_ops.py) shares a latent KV projection within a routing step. Causal attention uses M-RoPE. Gated DeltaNet uses a recurrent state and short convolution. Packed documents use `<BOS>` boundaries. Decode retains per-step attention and recurrent states within one generation.
- [PagedUnitPool](adhara_core/unit_pool.py) uses normalized SwiGLU activations. It gathers selected weights by page and groups tokens by unit. Each unit contains a routing key, `U/G` inputs, a content matrix `V` and a routing matrix `E`. Paired units compete for a seat until their keys diverge. The output gate normalizes over the chosen units.
- [Audit](adhara_core/audit.py) records selected operator and unit IDs. `ablate_transitions=True` disables both unit and sequence transitions. The reported change rate compares ranked positions and can include reordering.
- [Runtime](adhara_core/serve.py) accepts one user message. The write head sees user tokens only. A permitted candidate updates `k_in`, `V` and `E` after generation. The request cannot enable writes on an untrained runtime. The CLI operator can set `--force-online-write`. Training metadata defaults to false for older checkpoints.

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
        POOL --> PE["Vectorized Paired Exclusion + Coupled Revisit Damping"]
        PE --> QUOTA["Dual-State Quota: top_k_locked + top_k_writable"]
        QUOTA --> BMM["Bucketed Token-Sorted Grouped-BMM (1 weight fetch / active unit)"]
        BMM --> SUM["x^(s+1) = x^(s) + (dx_seq + dx_pool)/sqrt(S_active) + dx_res"]
        RC --> SUM
        SOP --> RUPD["r^(s+1) = Norm(alpha_r * r^(s) + dr_seq + E_i h_i)"]
        BMM --> RUPD
        RUPD --> LOOP
    end

    SUM --> HALT["final_norm + LM Head Logits"]

    subgraph CONTINUAL["Unified Dual-State Continual Learning & Capacity Growth"]
        USER["User-Only Turn (Replies Excluded)"] --> WH["OnlineSlotWriteHead (End-Conditioned + Sink Slot m=0)"]
        WH --> WSLOT["Authorized Delta Write on Writable Slots (V_i, E_i, k_i)"]
        WSLOT -.->|"Shares Same Pool"| POOL
        LABELS["Explicit correction pairs"] --> UPD["OfflineUpdater.update() (Promotion + targeted SSE + masked optimization)"]
        UPD --> GUARD["Atomic RetentionGuard (Muted and live checks)"]
        TRAIN["train_with_expansion (grow_page + sync_optimizer_after_expansion)"] --> SSE["UnitPage SSE Growth / freeze_page_int8()"]
        GUARD -->|"Accepted edits"| POOL
        SSE -.->|"Appends / Freezes Pages"| POOL
    end
```

## 3. Training and update contracts

### 3.1 Depth and checkpoint statistics

`verify_0.1b` uses width 512, routing and latent widths 64, 16 steps, six attention operators, two recurrent operators, one sequence choice and 32 compute seats including two writable seats per step. `--randomized-steps` varies training depth. `steps_override` changes the requested inference budget. Optional `adaptive_halt` is confined to uncached evaluation. Normal generation uses the step budget.

Each non-reentrant checkpoint segment binds its own first-entry flag. Only the original forward queues detached pre-selection routes and IDs. Backward recomputation reads unchanged routing biases. `train_with_expansion` flushes after each backward, before the optimizer step. For direct calls, flush after backward or let the next forward drain the queue. The buffers are `usage_ema`, `balance_bias`, `variance_ema` and `variance_axis`. Inline and deferred paths each account for one observation per step. Deferred updates can produce different within-forward routes.

### 3.2 Supervised writer training

`scripts/train_srg.py --stage all` runs language pretraining and `train_episodic_correction_meta`. `--stage pretrain` skips the latter. `--stage meta --model-dir PATH` loads an existing portable checkpoint. Explicit `--meta-file` rows contain `teach`, `query`, `answer` and optional `distractor` and `should_write`. A teaching turn produces a differentiable slot overlay. The answer loss is computed on a separate prompt without history. A negative episode penalizes the write gates. Training updates all trainable parameters and sets `online_write_trained` only after supervised writer gradients. `model.pt` carries this flag. The in-memory update path and the writer training path are tested separately.

### 3.3 Bounded growth and activation accounting

Each page holds `page_size` contiguous units. A split copies trained matrices and perturbs the two keys along an orthogonal variance axis or the mean of the input routes that selected the parent on answer tokens. A requested split count is a ceiling. Already paired units cannot split again until detached. Training preserves AdamW state for surviving parameters across page additions or INT8 freezing.

Growth, directed splits and replenishment share a bounded allocator. It reuses free rows on unfrozen pages, appends up to `max_pages` and can recycle low-usage locked rows at capacity. Shortages produce a warning and partial allocation. Promotion reserves replacements first so a full pool cannot accidentally exhaust its writable quota. Loading a checkpoint outside its configured page bounds fails.

For the reference vocabulary, three pages allocate about 102.58M parameters and eleven pages about 312.56M. The nominal dispatch upper bound is 50.09M in both layouts. The larger `scale_10b` preset projects 11.01B to 17.15B. These estimates depend on vocabulary and depth.

`parameter_report` reports allocated parameters, `active_unique_params` tagged `configured_upper_bound` and a nominal `active_compute_params` estimate. `measured_active_params(model, input_ids)` instead takes the union of visited unit and sequence IDs **per token across steps**, adds shared weights once, and reports mean and peak. A tied output matrix is counted once. Untied embeddings contribute the accessed row and the output matrix. Writer and halt heads are excluded from normal decode. Full-key totals add the routing keys outside the visited unit set. Dot-product scoring costs approximately `2 × d_routing × (allocated slots + sequence operator count)` FLOPs per token per step. Damping, masking, Top-K, padding and device traffic add further costs.

### 3.4 Guarded offline edits

Call the updater on an isolated model instance. Validation pairs never contribute gradients. Legacy `retention_pairs` aliases `retention_val_pairs`. Supplying both aliases or reusing training prompts for validation raises an error. The caller must also separate semantically equivalent examples when measuring generalization.

```python
from adhara_core import OfflineUpdater

result = OfflineUpdater(min_correction_improvement=0.0, max_retention_degradation=0.08).update(
    model, correction_pairs,
    retention_train_pairs=protection,
    retention_val_pairs=holdout,
)
```

1. Capture the full snapshot before any evaluation. Measure live baseline losses. Identify candidate units from actual answer-span routing steps.
2. Promote writable rows, reserve replacements and mute remaining writable outputs. Split eligible parents. Restrict AdamW gradients to editable rows. Only the correction set and optional protection set enter the optimization loss.
3. Finish optional recycling before evaluation. Check the muted pool, restore writable rows and check again. Both correction losses must beat the live baseline by **more than** the minimum improvement. Both validation losses must stay within the degradation limit. Omitting validation disables that protection.
4. Reject non-finite evaluations, insufficient improvement or retention regressions. Rejection restores the snapshot, including pages and routing buffers. Exceptions also restore the model and propagate. Hooks, gradient flags and training modes are cleaned up. `UpdateReport.post_*` describes the evaluated live candidate even when rejected. `muted_*` describes the muted candidate.

## 4. Earlier RTX 3080 Ti measurements

These tables preserve historical experiments reported before the current changes. The active columns are configuration estimates. The newer benchmark uses explicit held-out partitions and reports observed routes.

### 4.1 `verify_0.1b` Scaling, Peak VRAM & Throughput (`seq_len=512`, BF16, `grad_ckpt=True`)

Default `SRGConfig.from_preset("verify_0.1b")`: `d_model=512`, `n_steps=16`, `top_k_units=32`, `top_k_writable=2`, `6 LatentAttnOp + 2 DeltaRecurrentOp`.

| Configuration | Total Params | Nominal active bound | Batch Size | Train Throughput | Peak VRAM | Decode Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Adhara-SRG` (3 pages, all trainable) | `102.58M` | `50.09M` | `2` | `326.2 tok/s` | `4,202.5 MB` | `252.5 ms/tok` |
| `Adhara-SRG` (3 pages, all trainable) | `102.58M` | `50.09M` | `4` | `583.4 tok/s` | `5,847.4 MB` | `245.5 ms/tok` |
| `Adhara-SRG` (11 pages, all trainable) | `312.56M` | `50.09M` | `2` | `237.5 tok/s` | `9,436.7 MB` | `449.8 ms/tok` |
| `Adhara-SRG` (11 pages, 8 INT8-frozen) | `312.56M` | `50.09M` | `4` | `474.2 tok/s` | `10,405.5 MB` | `485.4 ms/tok` |
| `Dense_52M` baseline | `52.11M` | `52.11M` | `2` | `18,642.2 tok/s` | `1,919 MB` | — |
| `LayeredMoE_104M` baseline | `101.46M` | — | `2` | `4,905.8 tok/s` | `3,518 MB` | — |

### 4.2 Earlier Held-Out WikiText-103 4-Arm Benchmark

Shared scratch `ByteBPE v2` (`V=4096`), `1,228,800` training tokens, `d_model=256`, 8 steps/layers, 600 steps:

| Model Arm | Total / nominal active params | Held-Out Val PPL (CE) | Throughput | Causal & SSE Diagnostics |
| --- | --- | ---: | ---: | --- |
| `Dense_Transformer` | `7.48M` / `7.48M` | `130.12` (`4.8685`) | `48,948 tok/s` | Fixed 8-layer dense baseline |
| `Layered_MoE` | `17.50M` / `~6.8M` | `133.64` (`4.8952`) | `11,889 tok/s` | Fixed 8-layer stateless router |
| `Adhara-SRG` (3 pages static) | `17.66M` / `5.10M` | **`86.18`** (`4.4565`) | `2,500 tok/s` | Transitions off flips **`74.5%`** routes; PPL `86.18 -> 91.68` (`+5.50`) |
| `Adhara-SRG` (`2 -> 4` pages live SSE)* | `12.6M -> 22.69M` / `5.10M` | **`90.44`** (`4.5046`) | `2,409 tok/s` | Instant SSE shifts **`-0.054`** (step 200, 256 splits) & **`+0.030`** (step 400, 224 splits); Transitions off flips `79.25%` (`90.44 -> 94.69`) |

The earlier live-growth run predates optimizer-state preservation. The original hyperparameters were only partially recorded. The current `small` benchmark reconstructs the 17.66M budget using width 256, eight steps, four attention operators, two recurrent operators, a 96-wide shared feed-forward branch and 32 writable slots. Exact historical scores have not been independently reproduced.

### 4.3 Earlier five-edit experiment

The earlier two-answer regression test supplies both edited answers. Its purpose is supervised persistence. The original five-edit runner is unavailable in this revision, so its multi-hop supervision cannot be independently checked. These figures are excluded from the blind baseline.

| Version | Untouched families | Edited Direct | Edited Multi-Hop | Edited Unseen Paraphrase | Old-Error Resurfacing | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline (`7a0df4d` v1) | **`15/15`** (100%: `5/5`, `5/5`, `5/5`) | `2/5` (40%) | `2/5` (40%) | `0/5` (0%) | `6/15` (40%) | Fixed `split_top_locked=4`, `lr=4e-3`, `steps=16`, unbatched `_sequence_loss`, no `child_bias_boost`; motivated `f827885` upgrades |
| Upgraded (`f827885` v2) | **`15/15`** (100%: `5/5`, `5/5`, `5/5`) | **`5/5`** (100%) | **`5/5`** (100%) | **`3/5`** (60%) | **`0/15`** (0%) | Completed in `379.6s`; all 5 edits accepted (`ret_delta <= 0.0181`); adaptive 2/3 majority-seat SSE (`split_top_locked=None`), `child_bias_boost=0.25`, batched `_sequence_loss`, `lr=1e-2` / `steps=90` + `target_correction_loss=0.05` early stopping |

## 5. Reproduction

```bash
python -m pip install -r requirements-dev.txt
python -B -m pytest -q -p no:cacheprovider tests
python scripts/verify_audit.py --preset tiny
python scripts/bench_transfer.py --mode single-edit --seed 42
python scripts/bench_transfer.py --mode multi-edit --seed 42
python -m pip install pyarrow
python scripts/bench_three_arm.py --train-parquet wikitext-103-raw-v1/train-00000-of-00002.parquet wikitext-103-raw-v1/train-00001-of-00002.parquet --val-parquet wikitext-103-raw-v1/validation-00000-of-00001.parquet --preset small --steps 600 --batch-size 8 --seq-len 256 --lr 0.0005 --seed 42 --include-sse-growth --output work/wiki103.json
```

`bench_transfer.py` fits the tokenizer and language model only on two types of atomic premises. Each supervised update receives exactly one changed rule. The online writer is unused. Separate pre-edit and post-edit copies have all writable parameter rows cleared. Cold processes load only the portable checkpoint and questions. A score of zero for a previously unsolved control does not measure forgetting. The retention denominator includes only controls originally answered correctly. The first seed-42 five-edit run yielded 3/5 direct, 0/5 inference and 0/5 paraphrase hits with 1/5 previously correct controls preserved. See the [experiment notes](README.md) for the single-edit result and limits.

`bench_three_arm.py` trains BPE on at most the first 100,000 nonempty training rows by default. Each nonempty line or Parquet row is a document. The four arms share a seed, sampled training windows and non-overlapping validation windows. Validation masks padding and cross-document targets. CE is weighted by valid targets and PPL is its exponential. The static and growth layouts use separate initializations. The growth arm attempts SSE at one and two thirds of training. Reported PPL shifts at expansion are from a fixed training probe. The full held-out comparison uses all validation batches unless `--val-batches` is set.

The benchmark separates wall-clock training time, expansion time and a final forward/backward FLOP probe using `FlopCounterMode`. Only supported operators contribute to that shape-based count. A CPU check with 100 source rows per split, three steps, batch size 2, sequence length 64 and two validation batches exercised the four arms and both expansions. This checks execution and measurement, leaving the full WikiText run open.
