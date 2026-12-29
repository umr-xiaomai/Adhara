# Adhara Architecture & Empirical Ledger

[English](README.md) · [中文](README_ZH.md) · [Contributing](CONTRIBUTING.md)

[Sprint 4 measurements and reproduction](#10-paged-phrase-transitions) cover the joint checkpoint, language modeling, writing and cold transfer. [Sprint 5 experiments](#11-sprint-5-experiments) record paired language/transfer evaluations and throughput envelopes. [Section 12](#12-post-sprint-5-extensions-and-adhara-em) documents subsequent SFT/FSDP, local bifurcation, text full-duplex, and modular `Adhara-EM` additions.

## 1. Execution and state

[AdharaSRG](adhara_core/model.py) reuses the same sequence operators and paged compute units over multiple routing steps. A token carries a hidden vector and a normalized routing vector. Every step selects sequence operators, then compute units. The selected units emit residual content updates and routing transitions. Both paths influence the next step.

- [SequenceOpPool](adhara_core/sequence_ops.py) shares a latent KV projection within a routing step. Causal attention uses M-RoPE. Gated DeltaNet uses a recurrent state and short convolution. Packed documents use `<BOS>` boundaries. Decode retains per-step attention and recurrent states within one generation.
- [PagedUnitPool](adhara_core/unit_pool.py) uses normalized SwiGLU activations. It gathers selected weights by page and groups tokens by unit. Each unit contains a routing key, `U/G` inputs, a content matrix `V` and a routing matrix `E`. Paired units compete for a seat until their keys diverge. The output gate normalizes over the chosen units.
- [Audit](adhara_core/audit.py) records selected operator and unit IDs. `ablate_transitions=True` disables both unit and sequence transitions. The reported change rate compares ranked positions and can include reordering.
- [Runtime](adhara_core/serve.py) accepts one user message on `/api/chat`, or dual-stream streaming chunks on `POST /v1/duplex/tick` and `WS /ws/duplex` when `duplex_enabled=True` ([adhara_core/duplex.py](adhara_core/duplex.py)). The write head sees user tokens only. A permitted candidate updates writable phrase keys and values in paged mode or `k_in`, `V` and `E` on the original path after generation. The request cannot enable writes on an untrained runtime. The CLI operator can set `--force-online-write`. Training metadata defaults to false for older checkpoints.

## 2. Default layerless execution graph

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

`verify_0.1b` uses width 512, routing and latent widths 64, 16 steps, six attention operators, two recurrent operators, one sequence choice and 32 compute seats including two writable seats per step. `--randomized-steps` varies training depth. `steps_override` changes the requested inference budget. `--halt-loss-weight` supervises `halt_head` during pretraining, SFT, and duplex training; optional `adaptive_halt` early stopping remains confined to uncached evaluation (`not use_cache`), while normal cached generation uses the configured step budget. Portable checkpoints are saved as `adhara_srg_v3`, or `adhara_srg_v4` when local `bifurcation_children` are attached.

Each non-reentrant checkpoint segment binds its own first-entry flag. Only the original forward queues detached pre-selection routes and IDs. Backward recomputation reads unchanged routing biases. `train_with_expansion` flushes after each backward, before the optimizer step. For direct calls, flush after backward or let the next forward drain the queue. The buffers are `usage_ema`, `balance_bias`, `variance_ema` and `variance_axis`. Inline and deferred paths each account for one observation per step. Deferred updates can produce different within-forward routes.

### 3.2 Supervised writer training

`scripts/train_srg.py --stage` supports six modes: `all`, `pretrain`, `sft`, `meta`, `episodic`, and `duplex`. `--stage all` runs language pretraining and `train_episodic_correction_meta`. `--stage pretrain` skips the latter. `--stage sft`, `--stage meta`, `--stage episodic`, and `--stage duplex` load an existing portable checkpoint from `--model-dir` (see [Section 12](#12-post-sprint-5-extensions-and-adhara-em) for SFT/FSDP, native `SRGEpisodicMemoryBank`, and full-duplex details). Explicit `--meta-file` rows contain `teach`, `query`, `answer` and optional `distractor`, `category` and `should_write`. A teaching turn produces a differentiable slot overlay. The answer loss is computed on a separate prompt without history. A negative episode penalizes the write gates. Categories balance the batch sampler. `--gate-weight` adds BCE on the peak slot gate. `--writer-only` selects the writer parameters. Legacy training updates all trainable parameters by default. The paged writer trains only the write head as described in section 10. It sets `online_write_trained` only after supervised writer gradients. `model.pt` carries this flag. The in-memory update path and the writer training path are tested separately.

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

The following sequence describes the SSE path. Section 8 covers the contextual update, which replaces localized SSE training with a matrix correction and keeps the acceptance checks.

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
python scripts/bench_transfer.py --protocol premises_only_v1 --mode single-edit --seed 42
python scripts/bench_transfer.py --protocol premises_only_v1 --mode multi-edit --seed 42
python -m pip install pyarrow
python scripts/bench_three_arm.py --train-parquet wikitext-103-raw-v1/train-00000-of-00002.parquet wikitext-103-raw-v1/train-00001-of-00002.parquet --val-parquet wikitext-103-raw-v1/validation-00000-of-00001.parquet --preset small --steps 600 --batch-size 8 --seq-len 256 --lr 0.0005 --seed 42 --include-sse-growth --output work/wiki103.json
```

`premises_only_v1` fits the tokenizer and language model only on two types of atomic premises. Each supervised update receives exactly one changed rule. The online writer is unused. Separate pre-edit and post-edit copies have all writable parameter rows cleared. Cold processes load only the portable checkpoint and questions. A score of zero for a previously unsolved control does not measure forgetting. The retention denominator includes only controls originally answered correctly. The first seed-42 five-edit run yielded 3/5 direct, 0/5 inference and 0/5 paraphrase hits with 1/5 previously correct controls preserved. See the [experiment notes](README.md) for the single-edit result and limits.

`bench_three_arm.py` trains BPE on at most the first 100,000 nonempty training rows by default. Each nonempty line or Parquet row is a document. The four arms share a seed, sampled training windows and non-overlapping validation windows. Validation masks padding and cross-document targets. CE is weighted by valid targets and PPL is its exponential. The static and growth layouts use separate initializations. The growth arm attempts SSE at one and two thirds of training. Reported PPL shifts at expansion are from a fixed training probe. The full held-out comparison uses all validation batches unless `--val-batches` is set.

The benchmark separates wall-clock training time, expansion time and a final forward/backward FLOP probe using `FlopCounterMode`. Only supported operators contribute to that shape-based count. A CPU check with 100 source rows per split, three steps, batch size 2, sequence length 64 and two validation batches exercised the four arms and both expansions. This checks execution and measurement, leaving the full WikiText run open.

## 6. compositional_v2

### Protocol and training

Run [bench_transfer.py](scripts/bench_transfer.py) from the project root. `--update-rule both` adds a CPU reference to the two requested tracks. Use `--track A` or `--track B` for one stream. Each round is evaluated independently, so the 25-edit report contains the 1- and 5-edit milestones as well.

~~~bash
for seed in 42 43 44; do
  python -B scripts/bench_transfer.py --protocol compositional_v2 --variant baseline --seed "$seed" --device cpu
  python -B scripts/bench_transfer.py --protocol compositional_v2 --variant baseline --seed "$seed" --device cuda --out-dir "work/transfer/basecuda-$seed"
  python -B scripts/bench_transfer.py --protocol compositional_v2 --edits 25 --track both --device cuda --seed "$seed" --update-rule both
done
~~~

For each seed the generator draws disjoint strings and randomly pairs the three roles. A shuffled cycle over the held-out outputs provides distinct replacement targets. Through 25 edits, 48 training families and 35 held-out families supply 332 atomic examples and 192 training-family compositions. Above 25 edits the held-out size increases to the edit count plus ten. The BPE scanner separates spaces and fits only the supervised text. Every entity in the reported runs is a single token. The training family examples include multiple ways of asking for a second hop. The exact “Where should X enter?” pattern is unseen. Held-out people never appear in a composition example used for training or validation.

The original SRG uses four steps and 64 units. It gets 400 atomic batches then 400 mixed batches with answer-span cross entropy. The aligned variant is opt-in via `SRGConfig.aligned_routing`. Existing presets and checkpoints keep the original path. The experiment uses two steps, 128-wide hidden and routing states, two 64-row pages, four locked seats and two writable seats per step. Revisit damping is disabled. Both versions use batches of 16 and zero the writable rows. Model size, training objective and routing all change together.

1. For 80 preliminary steps, learn causal token salience by pulling together prompt sources with the same answer and separating different answers. Contrast atoms and training compositions in separate groups. Freeze the resulting embeddings and salience projection.
2. On atomic examples, align the first unit emission with the answer embedding by cosine loss. Train the residual language path on the end token separately. Supervise the read gate and depth. This avoids forcing a shared emission to predict both the object and sequence termination.
3. On mixed batches, freeze the rest of the model and train only read and depth selection with the language objective and depth labels. Atomic answers receive depth one, supervised compositions depth two, and end tokens use the residual path. The model learns which depth to use from the prompt. No depth or intermediate answer is supplied at inference.

### Routing and editing

The aligned router pools a causal, document-masked distribution of normalized token embeddings. Keys and unit features see the same route for initial and recurrent reads. A unit transition emits a vector in the tied embedding space. The next step uses a soft distribution over that basis. A learned read gate mixes residual logits with a learned mixture over emission depths. This path replaces the original momentum update. It adds vocabulary projections and a causal attention matrix. `aligned_vocab_dot_flops_per_token` reports the extra projection work. Vocabulary cost and sequence length matter outside this tiny experiment.

For an aligned single-token correction plus EOS, the updater computes the first read on the supplied prompt. Let `r` be the original emission and `t` the new target embedding normalized to its magnitude. With dispatch weights absorbed into activations `h_i`, the minimum joint squared change satisfying the new read is

$$
\Delta E_i = \frac{(t-r)h_i^\top}{\sum_j \lVert h_j \rVert^2}.
$$

Only the selected unfrozen locked transitions change. Keys, input projections and content matrices stay fixed. No pages or rows are added. Across 25 edits the three seeds touched 57, 63 and 67 distinct locked rows. Sharing is possible, and overlap in the activation directions can still cause interference. Multi-token or batched updates, explicit slot management inputs and training protection use the existing SSE path. The local rule assumes a first-hop edit. Directly revising a composed conclusion is outside this test.

Track A passes no retention data. For B, a parent-only bank of learned atomic premise pairs replaces an obsolete answer only after acceptance. The current question is excluded, leaving 69 probes per round. Probes enter loss checks under no-grad only. No feedback from composition scoring enters the update. A rejection still counts as a requested edit. The threshold is an increase of 0.08 in mean validation loss. The maximum measured live increase for B across all local edits was below 0.00065.

### Cold results

Aligned training and local updates used an RTX 3080 Ti with PyTorch 2.13.0+cu132. The original baseline ran on both CPU and GPU. SSE reference edits and cold inference ran on CPU with one thread per process. A failing model stops at the 80% pre-edit gate on either phrasing. Each cold child loads only the three checkpoint files and reads questions from stdin. It verifies all writable rows are zero. [transfer_eval.py](scripts/transfer_eval.py) groups equal-length inputs without cross-example attention. A separate cold run using individual `reply()` calls reproduced all 2,940 before and milestone predictions.

The table gives correct answers out of 35 for each prompt type. The original baseline failed all three gates. Four intermediate designs are included to show why geometric alignment alone was insufficient. Each entry is binding / direct / composition / paraphrase. These are development results, with no edits attempted on failing seeds.

| Variant | 42 | 43 | 44 |
|---|---|---|---|
| Original SRG, CPU | 24 / 12 / 1 / 0 | 7 / 3 / 0 / 0 | 30 / 34 / 0 / 0 |
| Original SRG, GPU | 34 / 35 / 1 / 1 | 35 / 35 / 0 / 0 | 33 / 33 / 0 / 0 |
| Contrast and depth, coupled termination, CPU | 35 / 34 / 5 / 4 | 35 / 34 / 7 / 12 | 35 / 35 / 11 / 16 |
| Shared gate for depth and residual | 30 / 29 / 3 / 3 | 35 / 35 / 30 / 32 | 35 / 35 / 30 / 35 |
| Separate read gate, frozen in stage two | 35 / 34 / 12 / 13 | 35 / 26 / 17 / 16 | 35 / 34 / 14 / 12 |
| Train both gates, coupled answer loss | 35 / 31 / 25 / 21 | 35 / 34 / 32 / 31 | 35 / 32 / 26 / 22 |
| Separate emission and termination losses | 35 / 35 / 35 / 35 | 35 / 35 / 35 / 35 | 35 / 35 / 35 / 35 |

The early CPU alignment run got 33/35 first tokens right for seed 42, yet only 5/35 full inference strings. Extra tokens after a correct answer accounted for much of the gap. All results retain the same exact-string scoring and ten-token budget.

The 25-round local runs below use the original seed order 42, 43, 44 in every cell. Each column gives hits for the three seeds with the denominator in parentheses. Controls include direct, composition and paraphrase prompts that were correct before the sequence. “First” requires both the first direct answer and first inference. The JSON separately records correctness and conditional survival. All 35 bindings survived in each run.

| Track | Round | Accepted | Direct | Inference | Paraphrase | Old hits | Controls retained | First |
|---|---:|---|---|---|---|---|---|---|
| A | 1 | 1, 1, 1 (1) | 1, 1, 1 (1) | 1, 1, 1 (1) | 1, 1, 1 (1) | 0, 0, 0 (3) | 102, 102, 102 (102) | 1, 1, 1 (1) |
| A | 5 | 5, 5, 5 (5) | 5, 5, 5 (5) | 5, 5, 5 (5) | 5, 5, 5 (5) | 0, 0, 0 (15) | 90, 90, 90 (90) | 1, 1, 1 (1) |
| A | 25 | 25, 25, 25 (25) | 25, 25, 25 (25) | 25, 25, 25 (25) | 25, 25, 25 (25) | 0, 0, 0 (75) | 30, 30, 30 (30) | 1, 1, 1 (1) |
| B | 1 | 1, 1, 1 (1) | 1, 1, 1 (1) | 1, 1, 1 (1) | 1, 1, 1 (1) | 0, 0, 0 (3) | 102, 102, 102 (102) | 1, 1, 1 (1) |
| B | 5 | 5, 5, 5 (5) | 5, 5, 5 (5) | 5, 5, 5 (5) | 5, 5, 5 (5) | 0, 0, 0 (15) | 90, 90, 90 (90) | 1, 1, 1 (1) |
| B | 25 | 25, 25, 25 (25) | 25, 25, 25 (25) | 25, 25, 25 (25) | 25, 25, 25 (25) | 0, 0, 0 (75) | 30, 30, 30 (30) | 1, 1, 1 (1) |

Six separate GPU runs retrained from scratch with `--edits 1` and `--edits 5` for each seed. Both tracks matched the corresponding 25-edit prefixes on every answer and metric, including all 5,040 post-edit predictions. Training loss logs differed. For seed 42 the five-edit rerun selected different sets of units in three rounds on each track. The exact weights and routing paths can vary even when predictions agree.

### Causal checks

The initial baseline route on the answer marker is shared across prompts. On CPU, comparing direct step 2 against composition step 3 yielded matched cosines of −0.128, −0.459, −0.038 against cyclic mismatches of −0.166, −0.463, 0.026. Removing only unit `E` left aggregate baseline scores unchanged. Premise learning was incomplete. These observations cannot establish a unique cause of the original failure.

On the GPU baseline, 34, 35 and 31 families had both premises correct. In this subset, composition and paraphrase each scored 1/34, 0/35 and 0/31. Direct step 2 and composition step 3 had matched cosines of 0.157, 0.246 and 0.056 versus mismatched values of −0.014, 0.201 and 0.003. Locked overlap was 51/210, 66/210 and 32/210 versus 33/210, 58/210 and 22/210. Zeroing `E` changed the seed-42 binding score from 34 to 35 and left all other counts unchanged. The model could answer the premises individually but rarely routed the intermediate result to a useful second read.

After alignment the first emitted token matched the intermediate attribute in 35/35 examples for both phrasings in each seed. Direct step 1 and composition step 2 now agree closely. The seat counts below exclude the two zeroed writable seats. The report stores `locked_hits` by pair of steps and `locked_total_per_direct_step` for the denominator. Mismatches compare each direct prompt with a different family's composition. The matched counts held through edit 25. The final two columns show pre-edit inference under two separate interventions.

| Seed | Matched cosine | Mismatched cosine | Locked overlap | Mismatched overlap | Zero all E | Cut feedback only |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 0.999804 | 0.039035 | 130/140 | 6/140 | 0/35 | 0/35 |
| 43 | 0.999797 | 0.030186 | 135/140 | 1/140 | 0/35 | 0/35 |
| 44 | 0.999755 | 0.035770 | 131/140 | 7/140 | 0/35 | 1/35 |

Zeroing all unit transitions also removes the aligned readout. The narrower `ablate_feedback` intervention replaces the first emission with zero only on the edge to the next step. It preserves 105/105 bindings and direct answers while both inference and paraphrase drop to 1/105. At 25 edits, each track still answers 75/75 edited direct questions under this cut and gets 1/75 edited inference and paraphrase questions correct. This separates composition from the ability to emit an output token.

### Same starting weights with the SSE updater

The reference resets to the same trained weights and applies the original promotion, split and masked optimizer with at most 60 steps per edit on CPU. A second set of local updates on CPU started from the same three pre-edit checkpoints. It reproduced every prediction, acceptance decision and set of edited units in all 150 GPU update rounds. This provides a same-device comparison with SSE. Both tables count requested edits, including rejected corrections.

| Seed | Track | Round | Accepted | Direct | Inference | Paraphrase | Old hits | Controls retained | First direct / inference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 42 | A | 5 | 5/5 | 3/5 | 3/5 | 3/5 | 6/15 | 90/90 | 1 / 1 |
| 43 | A | 5 | 5/5 | 3/5 | 3/5 | 3/5 | 6/15 | 88/90 | 1 / 1 |
| 44 | A | 5 | 5/5 | 3/5 | 3/5 | 3/5 | 3/15 | 90/90 | 1 / 1 |
| 42 | B | 5 | 5/5 | 3/5 | 3/5 | 3/5 | 6/15 | 90/90 | 1 / 1 |
| 43 | B | 5 | 4/5 | 1/5 | 1/5 | 1/5 | 9/15 | 90/90 | 0 / 0 |
| 44 | B | 5 | 5/5 | 3/5 | 3/5 | 3/5 | 3/15 | 90/90 | 1 / 1 |
| 42 | A | 25 | 25/25 | 15/25 | 0/25 | 0/25 | 2/75 | 2/30 | 0 / 0 |
| 43 | A | 25 | 25/25 | 16/25 | 0/25 | 0/25 | 0/75 | 0/30 | 0 / 0 |
| 44 | A | 25 | 24/25 | 14/25 | 1/25 | 1/25 | 2/75 | 0/30 | 1 / 0 |
| 42 | B | 25 | 21/25 | 13/25 | 11/25 | 11/25 | 24/75 | 27/30 | 1 / 1 |
| 43 | B | 25 | 14/25 | 5/25 | 4/25 | 4/25 | 39/75 | 26/30 | 0 / 0 |
| 44 | B | 25 | 23/25 | 12/25 | 12/25 | 12/25 | 23/75 | 22/30 | 1 / 1 |

At round 25, A with SSE had added 100, 100 and 96 split children and promoted 50, 50 and 48 slots. Its binding accuracy was 0/35 for every seed and matched route cosines fell to −0.014, 0.007 and 0.017. Few old-answer hits in this case reflect other wrong answers. B retained more controls by rejecting some edits. Its first correction on seed 43 was rejected, so conditional first-edit retention is undefined in that run.

### Additional seeds after development

With the training and edit rules fixed, seeds 45–47 used five edits. Each track received the same initial weights. All bindings and direct premises were correct before editing. Both tracks retained both answers for the first edit. Seed 47 produced the intermediate attribute for five pre-edit inference prompts even with the correct second emission. On one edited example the learned weights for depths one and two were 0.555 and 0.445 before correction. Selection of depth remains a failure mode.

| Seed | Track | Before inference | Before paraphrase | Direct | Inference | Paraphrase | Old hits | Controls retained |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 45 | A | 35/35 | 35/35 | 5/5 | 5/5 | 5/5 | 0/15 | 90/90 |
| 45 | B | 35/35 | 35/35 | 5/5 | 5/5 | 5/5 | 0/15 | 90/90 |
| 46 | A | 35/35 | 35/35 | 5/5 | 5/5 | 5/5 | 0/15 | 90/90 |
| 46 | B | 35/35 | 35/35 | 5/5 | 5/5 | 5/5 | 0/15 | 90/90 |
| 47 | A | 30/35 | 35/35 | 5/5 | 4/5 | 5/5 | 0/15 | 86/86 |
| 47 | B | 30/35 | 35/35 | 5/5 | 4/5 | 5/5 | 0/15 | 86/86 |

This benchmark measures a single-valued, two-hop mapping on synthetic names. A person never needs to choose between competing properties. A training family supplies explicit examples of composition. The benchmark does not establish unrestricted knowledge editing or general intelligence growth from conversation.

## 7. Service publication

`SRGRuntime.reply` generates from the current prompt and live parameters. `chat` forwards a post-generation signal to the offline side when a write occurred. The inference method does not read the signal queue, confirmed examples or validation set. Localized training role markers in `config/corpus_roles.json` are only read by the text corpus parser.

The process-local `OfflineUpdateBuffer` separates unconfirmed user inputs with peak gate and write counts from confirmed question–answer pairs. Each bucket is bounded at 256 entries. Signals evict the oldest item at capacity. The feedback endpoint returns HTTP 429 if its queue is full. Generated answers never become labels. Only explicit corrections drive supervised updates.

`POST /v1/feedback` enqueues a label. `POST /v1/update/run` processes one item. The CLI uses `--update-run --feedback-file FILE` for a batch. Supply `--retention-file FILE` and `--checkpoint-dir DIR`. Without a validation set or destination the worker cannot publish. With `--serve --auto-update-interval N`, FastAPI starts a worker that checks for at least N idle seconds every N seconds and joins it on shutdown. The default interval is zero.

The worker snapshots the live revision under a lock and trains a private model outside the lock. It restores the last committed writable rows so unrelated transient messages cannot be promoted. On the ordinary SSE path, service defaults limit splits to four and target correction loss to 0.25. The service checks the complete decoded correction and preserves previously correct validation answers from both live and committed states, in addition to the updater's loss checks. A concurrent online write invalidates the snapshot. On rejection the original model remains live. Conflicts and exceptions keep the label pending.

Publication under the lock stages files next to the destination. The first publication renames the new directory. For subsequent publications the configuration and tokenizer must match and only `model.pt` is atomically replaced. The in-memory reference changes after successful publication. Restart with the published directory. A single worker owns the directory. Queues are volatile, and the service supplies neither authentication nor per-user weight isolation.

The service regression covers a byte-level multi-token edit, a held-out prompt and an independent CPU reload. Three additional runs started from the aligned pre-edit checkpoints for seeds 42–44, explicitly enabled the experimental writer, supplied one confirmed premise, used idle publication and reloaded all three checkpoints in fresh CPU processes. Each produced 8/8 correct answers across the edited and control families. The supplied label drives durable learning. These runs check orchestration with a forced writer and do not measure unassisted truth selection.

When serving a checkpoint with `duplex_enabled=True`, `SRGRuntime` also manages bounded `duplex_sessions` (at least 8 slots, or `--session-capacity` if larger) exposed via `POST /v1/duplex/tick` and `WS /ws/duplex`. Each `DuplexSession` attaches a `SentenceChunkedTextSink` to flush low-latency TTS chunks, emits `abort_tts=True` immediately on user barge-in (`YIELD`), and restricts optional online slot writes to buffered user tokens after consecutive silence ticks. `GET /api/status` reports `duplex_enabled`, `duplex_tick_ms`, `duplex_audio_codebooks`, and `duplex_sessions`.

## 8. Multi-relation transfer

Sections 8 and 9 preserve Sprint 3 measurements. The original full calibration is archived. The current `--precondition` flag and the implicit benchmark always exclude held-out atomic questions. The historical commands below therefore use training-only calibration on current code.

### Continuous transitions

```mermaid
flowchart LR
    Q[Current tokens] --> S[SequenceOpPool]
    S --> U[PagedUnitPool]
    S --> X[Residual stream]
    U --> X
    X --> F[Contextual content and role]
    Q --> F
    F --> W[Shared span transition]
    W --> L[Continuous prediction]
    L -->|Next read| F
    L -->|Next routing state| S
    L --> M[Learned read and offset weights]
    X --> LM[Language logits]
    M --> LM
    C[Confirmed premise and answer] --> O[Offline low-rank update]
    P[Optional training second moment] --> O
    O -->|Guarded publication| W
```

`contextual_routing=True` selects [SpanTransition](adhara_core/contextual.py) alongside the standard sequence, paged unit and residual computation. The separate aligned path is retained for reproducing section 6. The two configurations are mutually exclusive. The new path uses tied embeddings.

At each step the input to the unit pool includes the sequence residual. The unit dispatch state combines the incoming state, projected contextual input and the sequence transition. Trace and deferred routing statistics record the actual state passed to the pool. The span encoder then combines token features with updated residual and route features. Learned causal attention pools content and a step-specific cue. A shared projection forms the role vector. The first read pools the current document. Later reads pool the preceding continuous prediction, including its uncertain offsets. The projected mean prediction also feeds the next routing step.

For width $d$, role rank $r$ and forecast width $L$, a normalized content vector and a normalized role vector produce a length $rd$ address. Optional pairwise interactions multiply each coordinate of the outer product by a shifted content component scaled by `span_interaction` and $\sqrt{d}$, plus one, then normalize the result. This lets two phrases with overlapping constituents produce distinct addresses without increasing the input size. A single shared matrix $W$ of size $Ld \times rd$ predicts a continuous span. Vocabulary projections occur at readout and in losses. The diagnostic decoder also projects individual spans to text, but those tokens never feed another step.

Learned energies give a soft distribution over the available reads. The model still executes its configured step budget. A separate causal mixture combines overlapping forecasts for the current position. It can reuse at most $L-1$ preceding forecasts and cannot cross a document boundary. Attention keys and values for the current document still grow with its length. The span prediction adds to ordinary residual logits. `--gated-context` optionally learns three signed residual scales for dispatch, feedback and readout from a zero start. Section 8 transfer runs use full coupling. Section 9 measures both settings in language training.

### Training and held-out entities

`multi_rel_v3` is the default in [bench_transfer.py](scripts/bench_transfer.py). Each seed resamples phrase assignments as well as model initialization. The first 48 people supply 144 training chains. Another 24 people supply 72 held-out chains for the 50-edit runs. Each person has three distinct relations. Full phrases are unique within each domain, while individual words deliberately recur. The v2 byte BPE learns only from training examples and atomic premises. People, attributes and targets each encoded to two or three tokens. The model has approximately 2.0M parameters, two reads, width 128, route width 64, two sequence selections, six unit selections and four forecast offsets including the end marker for the longest answer.

The [training curriculum](scripts/multi_rel.py) uses 360 steps. The first seventh trains on atomic prompts. Subsequent batches resample both links on training people and supply only their composition prompts. During the final fifth the support set also includes the held-out atomic premises. The fraction of pairwise content interactions rises from zero to full strength between 32% and 62% of training. A common trainable bias initially favors earlier reads. No per-example depth targets, frozen embeddings or answer-equivalence groups enter this run.

Each temporary training transition uses three differentiable gradient steps on multi-token CE at the first response position, followed by a damped linear solve on the support addresses. Query training differentiates through this solve with autoregressive CE and auxiliary future-token CE. The final fit of $W$ uses all 432 canonical atomic pairs. Consequently this measures a synthetic episodic curriculum with known support and query partitions. It does not show that ordinary text pretraining learns this operator. Changing the world in each batch prevents a fixed person-to-result mapping from predicting the training target. The person prompts still name the intermediate relation, and the alternative wording recombines familiar expressions. Test people never receive a composition target during training or editing.

### Edits and controls

For each teacher-forced target chunk the updater takes the learned depth-weighted address and forecast. It optimizes normalized latent predictions against token CE for up to 24 steps, preserves masked offsets, restores the original vector norms and lifts the change into $W$. For row addresses $K$, desired changes $D$ and a positive definite metric inverse $P$, the update is

$$
\Delta W = D^\top (K P K^\top + \Lambda)^{-1} K P .
$$

The solve uses a diagonal ridge. Its rank is bounded by the number of chunks. For the reported edits, a target plus its end marker fits in one chunk. Address and depth dependence on the updated matrix makes this a local approximation. The updater re-evaluates the complete model under both muted and live slots and rolls back on rejection. No rows split, promote or grow on this path. Explicit slot promotion inputs, protection training pairs or disabling the local rule still request the legacy path.

- The ordinary rule uses the identity metric. The optional `--precondition` comparison uses the same fitted checkpoint and estimates $P=0.03(0.03 I + \sum_i k_i k_i^\top)^{-1}$ once from the 432 canonical training prompts, including the held-out atomic prompts. This second moment has 4,194,304 FP32 elements, or 16 MiB. It stays in the offline optimizer, outside the inference checkpoint. It stores no per-example rows or answers. It costs quadratic space in address width and should be recomputed after changing the encoder. Report this prior separately from the unconditioned rule.
- In both comparisons A receives no validation or replay examples during edits. B receives 143 other atomic premises for loss validation only, replacing prior accepted versions in its bank. The default maximum mean CE increase is 0.08. All requested edits count even when the guard declines one. The service uses its own stricter decoded checks.
- Each track starts two independent streams from identical weights. One revises the first rule three times. The other changes 50 distinct rules, cycling through relations and people. The new values are a within-relation permutation. All answer versions are multi-token phrases. Each update receives just one attribute question and a new value. The same 50-round stream supplies prefixes at 1, 5 and 25. Larger runs expand the entity set for up to 100 edits.
- The parent zeros all writable keys and U/G/V/E rows and saves a portable checkpoint after every request. A fresh isolated CPU interpreter takes the checkpoint and the 288 prompts and performs greedy decoding with a ten-token cap. It never receives gold answers, the optimizer or the training bank. Exact string comparisons happen in the parent. Failed baselines are marked and still evaluated as diagnostics. No seed is discarded.

### Before editing and causal tests

Each count below is out of 72. B/D/I/P denote binding, direct, inference and paraphrase. The intermediate column decodes the first latent span of the inference prompt. Nearest counts how often the second address matches the right direct address by cosine among all 72 candidates. The mismatch rolls by one person within the same relation. The depth column gives mean probability on the final read for direct and inference prompts. `ablate_feedback` cuts the span feedback while preserving the first read. `ablate_transitions` also removes the shared span output and unit and sequence transition outputs. Only the former isolates dependence on intermediate feedback.

| Seed | B / D / I / P | Intermediate | Nearest | Matched cosine | Mismatch | Final read D / I | Cut feedback B / D / I / P | Cut transitions B / D / I / P | Parameters |
|---|---|---:|---:|---:|---:|---|---|---|---:|
| 42 | 72 / 72 / 72 / 72 | 72 | 72 | 0.9745 | 0.1284 | 0.0633 / 0.9867 | 72 / 72 / 0 / 0 | 0 / 0 / 0 / 0 | 1,995,790 |
| 43 | 72 / 72 / 72 / 72 | 72 | 72 | 0.9855 | 0.1237 | 0.0647 / 0.9901 | 72 / 72 / 0 / 0 | 0 / 0 / 0 / 0 | 1,995,406 |
| 44 | 72 / 72 / 72 / 72 | 72 | 72 | 0.9819 | 0.1400 | 0.0645 / 0.9877 | 72 / 72 / 0 / 0 | 0 / 0 / 0 / 0 | 1,996,046 |
| 45 | 72 / 72 / 72 / 72 | 72 | 72 | 0.9849 | 0.1222 | 0.0403 / 0.9889 | 72 / 72 / 0 / 0 | 0 / 0 / 0 / 0 | 1,996,174 |
| 46 | 72 / 72 / 72 / 72 | 72 | 72 | 0.9801 | 0.1611 | 0.0492 / 0.9865 | 72 / 72 / 0 / 0 | 0 / 0 / 0 / 0 | 1,996,430 |

The initial static seed-42 development run learned all 72 bindings and direct premises but scored 0/72 on both inference phrasings. Alternating atomic training and local updates raised both to 1/72 with mean matched cosine 0.403. A larger support curriculum without the final content interaction read 69/72 intermediate attributes but scored 5/72 on inference. Its matched cosine was 0.760. These development runs changed multiple settings. They motivate the continuous-address diagnosis. The feedback ablations above use identical checkpoints and isolate the effect of removing the intermediate signal. Seeds 45 and 46 were reserved until the main training and editing settings were fixed. Additional optimizer and writer comparisons are exploratory.

### Distinct edits with the ordinary minimum-norm rule

D / I / P give correct counts out of the number of requested edits. Old counts any prior value across those three questions. Retained includes all initially correct untouched probes, including every binding. Crosstalk counts previously correct inference and paraphrase answers lost on other untouched relations of a person whose rule changed. The population shrinks when more relations of the same person are edited. First gives three exact correctness bits in D/I/P order for the first edit at the current round. Conditional I counts correct inference among edits with a correct new direct answer and a correct pre-edit inference. These are snapshots, so a previous miss can recover later.

| Seed | Track | Edits | Accepted | D / I / P | Old | Retained | Crosstalk | First | Conditional I | Cut feedback D / I / P | Cut transitions D / I / P |
|---|---|---:|---:|---|---:|---:|---:|---|---:|---|---|
| 42 | A | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 42 | A | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 42 | A | 25 | 25 | 24 / 25 / 25 | 0/75 | 207/213 | 4/94 | `111` | 24/24 | 24 / 0 / 0 | 0 / 0 / 0 |
| 42 | A | 50 | 50 | 43 / 42 / 42 | 3/150 | 135/138 | 2/44 | `111` | 42/43 | 43 / 0 / 0 | 0 / 0 / 0 |
| 42 | B | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 42 | B | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 42 | B | 25 | 25 | 24 / 25 / 25 | 0/75 | 207/213 | 4/94 | `111` | 24/24 | 24 / 0 / 0 | 0 / 0 / 0 |
| 42 | B | 50 | 50 | 43 / 42 / 42 | 3/150 | 135/138 | 2/44 | `111` | 42/43 | 43 / 0 / 0 | 0 / 0 / 0 |
| 43 | A | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 43 | A | 5 | 5 | 5 / 5 / 5 | 0/15 | 270/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 43 | A | 25 | 25 | 24 / 24 / 24 | 0/75 | 204/213 | 6/94 | `111` | 24/24 | 23 / 0 / 0 | 0 / 0 / 0 |
| 43 | A | 50 | 50 | 40 / 41 / 41 | 0/150 | 135/138 | 2/44 | `011` | 39/40 | 39 / 0 / 0 | 0 / 0 / 0 |
| 43 | B | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 43 | B | 5 | 5 | 5 / 5 / 5 | 0/15 | 270/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 43 | B | 25 | 25 | 24 / 24 / 24 | 0/75 | 204/213 | 6/94 | `111` | 24/24 | 23 / 0 / 0 | 0 / 0 / 0 |
| 43 | B | 50 | 50 | 40 / 41 / 41 | 0/150 | 135/138 | 2/44 | `011` | 39/40 | 39 / 0 / 0 | 0 / 0 / 0 |
| 44 | A | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 44 | A | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 44 | A | 25 | 25 | 23 / 24 / 24 | 0/75 | 210/213 | 2/94 | `011` | 23/23 | 23 / 0 / 0 | 0 / 0 / 0 |
| 44 | A | 50 | 50 | 40 / 39 / 39 | 3/150 | 134/138 | 4/44 | `111` | 39/40 | 40 / 0 / 0 | 0 / 0 / 0 |
| 44 | B | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 44 | B | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 44 | B | 25 | 25 | 23 / 24 / 24 | 0/75 | 210/213 | 2/94 | `011` | 23/23 | 23 / 0 / 0 | 0 / 0 / 0 |
| 44 | B | 50 | 50 | 40 / 39 / 39 | 3/150 | 134/138 | 4/44 | `111` | 39/40 | 40 / 0 / 0 | 0 / 0 / 0 |
| 45 | A | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 45 | A | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 45 | A | 25 | 25 | 25 / 25 / 25 | 0/75 | 213/213 | 0/94 | `111` | 25/25 | 25 / 0 / 0 | 0 / 0 / 0 |
| 45 | A | 50 | 50 | 43 / 42 / 41 | 0/150 | 132/138 | 4/44 | `000` | 41/43 | 44 / 0 / 0 | 0 / 0 / 0 |
| 45 | B | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 45 | B | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 45 | B | 25 | 25 | 25 / 25 / 25 | 0/75 | 213/213 | 0/94 | `111` | 25/25 | 25 / 0 / 0 | 0 / 0 / 0 |
| 45 | B | 50 | 50 | 43 / 42 / 41 | 0/150 | 132/138 | 4/44 | `000` | 41/43 | 44 / 0 / 0 | 0 / 0 / 0 |
| 46 | A | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 46 | A | 5 | 5 | 5 / 5 / 5 | 0/15 | 271/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 46 | A | 25 | 25 | 21 / 22 / 22 | 0/75 | 210/213 | 2/94 | `111` | 21/21 | 21 / 0 / 0 | 0 / 0 / 0 |
| 46 | A | 50 | 50 | 43 / 43 / 43 | 3/150 | 135/138 | 2/44 | `111` | 43/43 | 43 / 0 / 0 | 0 / 0 / 0 |
| 46 | B | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 46 | B | 5 | 5 | 5 / 5 / 5 | 0/15 | 271/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 46 | B | 25 | 25 | 21 / 22 / 22 | 0/75 | 210/213 | 2/94 | `111` | 21/21 | 21 / 0 / 0 | 0 / 0 / 0 |
| 46 | B | 50 | 50 | 43 / 43 / 43 | 3/150 | 135/138 | 2/44 | `111` | 43/43 | 43 / 0 / 0 | 0 / 0 / 0 |

The two tracks produced identical answers throughout the 50 rounds for each seed. B accepted every update. The mean loss threshold missed individual failures. At 25 edits each track scored 120/125 on both inference phrasings and lost 14/470 same-person controls. At 50, 207/250 inference answers survived. Among the 209 correct direct answers, 204 also had correct inference. Three additional correct inferences came from cases with a wrong direct answer. The first direct and inference answers both survived on three of five seeds. The main 50-edit failure was preserving edited facts under later updates. Nine of 750 answers reverted to old values. Most errors were other strings.

In the separate repeated revision stream, each seed and track scored 1/1 on each of the three question types after each of the three revisions. Historical hits at the three rounds were 0/3, 0/3 and 0/3 per seed and track. At the final revision none of the three earlier values appeared. The two other relations of the same person retained 4/4 inference and paraphrase answers at each round.

The first misses in the full 50-round logs occurred at the following rounds. Both tracks produced the same outputs. A dash means the failure never occurred.

| Seed | Lost any control | Missed any edited direct | Missed any edited inference | Same-person crosstalk | First edit lost direct or inference | Old value resurfaced |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 6 | 24 | 32 | 16 | — | 33 |
| 43 | 4 | 20 | 20 | 6 | 45 | — |
| 44 | 16 | 16 | 13 | 18 | 13 | 38 |
| 45 | 27 | 26 | 26 | 27 | 50 | — |
| 46 | 3 | 9 | 9 | 13 | — | 28 |

The first edit stayed correct without interruption on two of five seeds. On seed 44 it failed at round 13, yet was correct at round 50. Rechecking the first edit at a single milestone can overstate continuous retention.

### Distinct edits with an offline inverse second moment

| Seed | Track | Edits | Accepted | D / I / P | Old | Retained | Crosstalk | First | Conditional I | Cut feedback D / I / P | Cut transitions D / I / P |
|---|---|---:|---:|---|---:|---:|---:|---|---:|---|---|
| 42 | A | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 42 | A | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 42 | A | 25 | 25 | 25 / 25 / 25 | 0/75 | 213/213 | 0/94 | `111` | 25/25 | 25 / 0 / 0 | 0 / 0 / 0 |
| 42 | A | 50 | 50 | 50 / 50 / 50 | 0/150 | 138/138 | 0/44 | `111` | 50/50 | 50 / 0 / 0 | 0 / 0 / 0 |
| 42 | B | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 42 | B | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 42 | B | 25 | 25 | 25 / 25 / 25 | 0/75 | 213/213 | 0/94 | `111` | 25/25 | 25 / 0 / 0 | 0 / 0 / 0 |
| 42 | B | 50 | 50 | 50 / 50 / 50 | 0/150 | 138/138 | 0/44 | `111` | 50/50 | 50 / 0 / 0 | 0 / 0 / 0 |
| 43 | A | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 43 | A | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 43 | A | 25 | 25 | 25 / 25 / 25 | 0/75 | 213/213 | 0/94 | `111` | 25/25 | 25 / 0 / 0 | 0 / 0 / 0 |
| 43 | A | 50 | 50 | 50 / 50 / 50 | 0/150 | 138/138 | 0/44 | `111` | 50/50 | 50 / 0 / 0 | 0 / 0 / 0 |
| 43 | B | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 43 | B | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 43 | B | 25 | 25 | 25 / 25 / 25 | 0/75 | 213/213 | 0/94 | `111` | 25/25 | 25 / 0 / 0 | 0 / 0 / 0 |
| 43 | B | 50 | 50 | 50 / 50 / 50 | 0/150 | 138/138 | 0/44 | `111` | 50/50 | 50 / 0 / 0 | 0 / 0 / 0 |
| 44 | A | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 44 | A | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 44 | A | 25 | 25 | 25 / 25 / 25 | 0/75 | 213/213 | 0/94 | `111` | 25/25 | 25 / 0 / 0 | 0 / 0 / 0 |
| 44 | A | 50 | 50 | 50 / 50 / 50 | 0/150 | 138/138 | 0/44 | `111` | 50/50 | 50 / 0 / 0 | 0 / 0 / 0 |
| 44 | B | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 44 | B | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 44 | B | 25 | 25 | 25 / 25 / 25 | 0/75 | 213/213 | 0/94 | `111` | 25/25 | 25 / 0 / 0 | 0 / 0 / 0 |
| 44 | B | 50 | 50 | 50 / 50 / 50 | 0/150 | 138/138 | 0/44 | `111` | 50/50 | 50 / 0 / 0 | 0 / 0 / 0 |
| 45 | A | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 45 | A | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 45 | A | 25 | 25 | 25 / 25 / 25 | 0/75 | 213/213 | 0/94 | `111` | 25/25 | 25 / 0 / 0 | 0 / 0 / 0 |
| 45 | A | 50 | 50 | 50 / 50 / 50 | 0/150 | 138/138 | 0/44 | `111` | 50/50 | 50 / 0 / 0 | 0 / 0 / 0 |
| 45 | B | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 45 | B | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 45 | B | 25 | 25 | 25 / 25 / 25 | 0/75 | 213/213 | 0/94 | `111` | 25/25 | 25 / 0 / 0 | 0 / 0 / 0 |
| 45 | B | 50 | 50 | 50 / 50 / 50 | 0/150 | 138/138 | 0/44 | `111` | 50/50 | 50 / 0 / 0 | 0 / 0 / 0 |
| 46 | A | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 46 | A | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 46 | A | 25 | 25 | 25 / 25 / 25 | 0/75 | 213/213 | 0/94 | `111` | 25/25 | 25 / 0 / 0 | 0 / 0 / 0 |
| 46 | A | 50 | 50 | 50 / 50 / 50 | 0/150 | 138/138 | 0/44 | `111` | 50/50 | 50 / 0 / 0 | 0 / 0 / 0 |
| 46 | B | 1 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 | 1 / 0 / 0 | 0 / 0 / 0 |
| 46 | B | 5 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 | 5 / 0 / 0 | 0 / 0 / 0 |
| 46 | B | 25 | 25 | 25 / 25 / 25 | 0/75 | 213/213 | 0/94 | `111` | 25/25 | 25 / 0 / 0 | 0 / 0 / 0 |
| 46 | B | 50 | 50 | 50 / 50 / 50 | 0/150 | 138/138 | 0/44 | `111` | 50/50 | 50 / 0 / 0 | 0 / 0 / 0 |

Using the 432-prompt statistic, both tracks accepted every request and produced identical answers. All 50 rounds retained every edited answer and control on all five seeds, including rounds between the milestones. The three successive revisions also yielded the latest value for all three questions after each change, with no old answers. The first and second tracks each have 45 correct answers out of 45 revision probes. No edit added a page, and every edit used one address. Removing feedback at the 50-edit milestone preserved 250/250 direct answers but eliminated all 250 inference and 250 paraphrase hits per track.

The plain update changes a second forecast in proportion to the dot product of its address with the edited address. Overlapping phrases can therefore disturb old forecasts even when the update has the smallest Euclidean norm. The inverse second moment replaces this dot product with a scaled inner product that discounts directions widely used by the calibration prompts. The comparison holds initial weights and edit order fixed. This measures an offline optimizer with access to the atomic training distribution. It does not establish immunity to interference on unseen domains.

### Calibration restricted to the training families

A further Track A run used only the 288 canonical prompts of the 48 training people to estimate the inverse second moment. It excluded the held-out atomic prompts from calibration. All variants start from bitwise identical pre-edit state dictionaries for each seed. The underlying model still learned the held-out atomic premises. This isolates the effect of calibration coverage. At 50 edits the restricted statistic gave 245/250 direct, 244/250 inference and 245/250 paraphrase hits, 0/750 old values, 682/690 retained controls, 6/220 crosstalk and 5/5 first edits retained. It improved on the identity metric but did not reproduce the perfect score from full calibration. The separate repeated revisions again produced 45/45 latest values.

| Seed | A edits | D / I / P | Old | Retained | Crosstalk | First | Conditional I |
|---|---:|---|---:|---:|---:|---|---:|
| 42 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 |
| 42 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 |
| 42 | 25 | 25 / 25 / 25 | 0/75 | 210/213 | 2/94 | `111` | 25/25 |
| 42 | 50 | 50 / 50 / 50 | 0/150 | 138/138 | 0/44 | `111` | 50/50 |
| 43 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 |
| 43 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 |
| 43 | 25 | 24 / 24 / 24 | 0/75 | 201/213 | 8/94 | `111` | 24/24 |
| 43 | 50 | 48 / 48 / 48 | 0/150 | 135/138 | 2/44 | `111` | 48/48 |
| 44 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 |
| 44 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 |
| 44 | 25 | 25 / 25 / 25 | 0/75 | 210/213 | 2/94 | `111` | 25/25 |
| 44 | 50 | 48 / 47 / 48 | 0/150 | 135/138 | 2/44 | `111` | 46/48 |
| 45 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 |
| 45 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 |
| 45 | 25 | 25 / 25 / 25 | 0/75 | 213/213 | 0/94 | `111` | 25/25 |
| 45 | 50 | 50 / 50 / 50 | 0/150 | 138/138 | 0/44 | `111` | 50/50 |
| 46 | 1 | 1 / 1 / 1 | 0/3 | 285/285 | 0/4 | `111` | 1/1 |
| 46 | 5 | 5 / 5 / 5 | 0/15 | 273/273 | 0/20 | `111` | 5/5 |
| 46 | 25 | 25 / 25 / 25 | 0/75 | 213/213 | 0/94 | `111` | 25/25 |
| 46 | 50 | 49 / 49 / 49 | 0/150 | 136/138 | 2/44 | `111` | 48/49 |

### How much did unrelated forecasts move?

Comparing initial and final Track A state dictionaries after 50 edits shows that only `contextual.transition.weight` changed in all 15 runs. For each seed, take the 72 untouched bindings and 22 unedited direct questions. Stack their original depth-weighted addresses into $K_0$. The following drift is the Frobenius norm of $K_0 (W_{50}-W_0)^\top$ divided by the norm of $K_0 W_0^\top$. These fixed-address measurements isolate changes to the transition. Actual decoding can also change the addresses.

| Seed | Plain drift | Training families only | All atomic prompts |
|---|---:|---:|---:|
| 42 | 0.2897 | 0.2242 | 0.0237 |
| 43 | 0.2983 | 0.2099 | 0.0220 |
| 44 | 0.3497 | 0.2290 | 0.0246 |
| 45 | 0.2918 | 0.2122 | 0.0206 |
| 46 | 0.3173 | 0.2407 | 0.0251 |
| Mean | 0.30935 | 0.22321 | 0.02321 |

Mean per-edit Frobenius norms were 1.94107, 2.95489 and 3.17097 in the same order. The smallest unweighted change to the parameters produced the largest change to unrelated predictions. Address overlap and calibration coverage better explain these retention results.

### Intervening on the intermediate representation

[probe_transition.py](scripts/probe_transition.py) reopens the pre-edit and 50-edit checkpoints from Track A with full calibration. It first verifies that normal generation reproduces the saved answers. Then, on the last prompt position only, it substitutes the first latent span of the previous person in the same relation for the content input of the second read. The original question, residual and routing stream stay in place. The donor order is fixed before scoring. The child receives only prompt pairs. The scorer excludes pairs whose expected output strings are identical. In a separate intervention both sequence outputs are zeroed at every step without changing the model parameters.

| Seed | Edits | No sequence B / D / I / P out of 72 | Swapped I matches donor | Swapped P matches donor | Swapped D matches original |
|---|---:|---|---:|---:|---:|
| 42 | 0 | 71 / 69 / 29 / 24 | 72/72 | 72/72 | 72/72 |
| 42 | 50 | 72 / 69 / 27 / 24 | 70/70 | 70/70 | 70/70 |
| 43 | 0 | 71 / 59 / 71 / 71 | 72/72 | 72/72 | 72/72 |
| 43 | 50 | 72 / 49 / 71 / 71 | 71/71 | 71/71 | 71/71 |
| 44 | 0 | 72 / 69 / 13 / 16 | 72/72 | 72/72 | 72/72 |
| 44 | 50 | 72 / 69 / 11 / 13 | 71/71 | 71/71 | 71/71 |
| 45 | 0 | 72 / 71 / 66 / 62 | 72/72 | 72/72 | 72/72 |
| 45 | 50 | 72 / 71 / 65 / 64 | 70/70 | 70/70 | 70/70 |
| 46 | 0 | 0 / 17 / 66 / 65 | 72/72 | 72/72 | 72/72 |
| 46 | 50 | 0 / 23 / 66 / 66 | 70/70 | 70/70 | 70/70 |

Both inference phrasings followed the donor in 360/360 distinguishable pairs before editing and 352/352 after 50 changes. Direct answers kept the recipient value in all distinguishable pairs. Eight post-edit pairs shared a target and were excluded from the swap scores. Suppressing sequence outputs reduced inference to 245/360 before editing and 240/360 afterward. Individual seeds vary sharply in how much they rely on the sequence operators.

### Additional diagnostic on seed 47

Seed 47 had produced an intermediate answer in v2. A separate v3 retraining run tested the first five changes. The following rows break down all 72 pre-edit chains. The final read column gives its mean weight on inference prompts. The cosine compares the first address of the direct question to the second address of the corresponding inference.

| Relation | Intermediate /24 | Inference /24 | Nearest /24 | Final read | Cosine |
|---|---:|---:|---:|---:|---:|
| Badge | 0 | 20 | 21 | 0.9829 | 0.1722 |
| Team | 24 | 24 | 24 | 0.9827 | 0.9583 |
| Shift | 24 | 24 | 24 | 0.9809 | 0.9624 |

Both atomic tasks were 72/72. Inference and paraphrase were each 68/72. For the first changed rule, the direct-to-inference address cosine was 0.0554 despite a 0.9836 final read weight and a correct original inference. The poor address overlap helps explain why a local change failed to propagate. Intermediate decoding is a diagnostic, and an opaque continuous vector can still produce a correct final answer. A high initial composition score alone can miss this failure.

| Rule | Track | Stream | D / I / P | Old | Retained | Crosstalk | First |
|---|---|---|---|---:|---:|---:|---|
| Plain | A | 5 distinct | 5 / 3 / 3 | 1/15 | 265/265 | 0/18 | `100` |
| Plain | B | 5 distinct | 5 / 3 / 3 | 1/15 | 265/265 | 0/18 | `100` |
| Preconditioned | A | 5 distinct | 5 / 4 / 4 | 0/15 | 265/265 | 0/18 | `100` |
| Preconditioned | B | 5 distinct | 5 / 4 / 4 | 0/15 | 265/265 | 0/18 | `100` |

For both rules and both tracks the first change and all three isolated revisions scored 1 / 0 / 0. Per track the plain revisions hit old values 3/9 times. The preconditioned revisions had 0/9 historical hits but missed all six indirect answers and lost one of 277 controls at the second revision. Zero old answers alone cannot establish successful revision. With the slot writer, seed 47 triggered on 7/12 statements, 9/12 corrections, 0/12 hypotheticals and 0/12 chat turns. Immediate recall was 0/12. Confirmed publication scored 1 / 0 / 0 and retained 277/277 controls. This diagnostic is separate from the five-seed results.

### Questions without the intermediate relation

The main inference template names the intermediate relation in the question. [bench_implicit.py](scripts/bench_implicit.py) removes this phrase, leaving only the person and the requested result. It asks both `{person} has which {result}?` and `{person} is assigned what {result}?` without changing the underlying facts or the atomic question. These extra runs use Track A and the 432-prompt preconditioner. The original checkpoint answers all prompted questions again in the same cold process to check that the outputs match the original report. Each run scores 72 chains at baseline and 50 edited chains at the last round.

For a separate intervention, the language model receives 96 further AdamW steps with learning rate 0.0005. Each batch contains 24 implicit questions in the first wording, 12 questions with the intermediate relation and 12 atomic questions. All examples come from the 48 training people. Only answer cross-entropy is used. All language parameters can change. The writer remains disabled and writable parameters are zeroed before evaluation. A new metric is estimated from the canonical atomic prompts after training. Each edit receives the same single premise as the main test. A new process decodes 432 prompts per round, covering both implicit and explicit questions. No held-out composition target enters the training or update losses.

In both tables, zero edits means 72 initial chains. Later D / I / P counts use the number of requested edits as the denominator. The explicit column evaluates the original prompts on the same weights. The last read value is averaged over all 72 implicit inference prompts. A 0/0 ratio means no eligible probes. Retention and crosstalk are conditional on success at baseline.

**Original weights**

| Seed | Edits | Initial bindings | D / I / P | Explicit I / P | Retained | Crosstalk | Old | Conditional I | Cut feedback I / P | Last read I | First |
|---|---:|---:|---|---|---:|---:|---:|---:|---|---:|---|
| 42 | 0 | 72 | 72 / 4 / 35 | 72 / 72 | — | — | — | — | 0 / 0 | 0.4607 | — |
| 42 | 50 | — | 50 / 0 / 21 | 50 / 50 | 104/106 | 2/12 | 0/150 | 0/2 | 0 / 0 | 0.4605 | `101` |
| 43 | 0 | 72 | 72 / 0 / 0 | 72 / 72 | — | — | — | — | 0 / 0 | 0.2088 | — |
| 43 | 50 | — | 50 / 0 / 0 | 50 / 50 | 94/94 | 0/0 | 0/150 | 0/0 | 0 / 0 | 0.2099 | `100` |
| 44 | 0 | 72 | 72 / 0 / 0 | 72 / 72 | — | — | — | — | 0 / 0 | 0.2069 | — |
| 44 | 50 | — | 50 / 0 / 0 | 50 / 50 | 94/94 | 0/0 | 0/150 | 0/0 | 0 / 0 | 0.2071 | `100` |
| 45 | 0 | 72 | 72 / 0 / 2 | 72 / 72 | — | — | — | — | 0 / 0 | 0.2216 | — |
| 45 | 50 | — | 50 / 0 / 5 | 50 / 50 | 94/95 | 1/1 | 0/150 | 0/0 | 0 / 0 | 0.221 | `100` |
| 46 | 0 | 72 | 72 / 0 / 0 | 72 / 72 | — | — | — | — | 0 / 0 | 0.0877 | — |
| 46 | 50 | — | 50 / 0 / 0 | 50 / 50 | 94/94 | 0/0 | 0/150 | 0/0 | 0 / 0 | 0.0858 | `100` |

Removing the relation cue reduced inference to 4/360 and paraphrase to 37/360 before editing. The same models scored 0/250 and 26/250 on edited facts after 50 changes. Even with identical correct direct answers, the final read often received very little weight. The perfect result in the main test depends on how the question is phrased.

**After the additional training**

| Seed | Edits | Initial bindings | D / I / P | Explicit I / P | Retained | Crosstalk | Old | Conditional I | Cut feedback I / P | Last read I | First |
|---|---:|---:|---|---|---:|---:|---:|---:|---|---:|---|
| 42 | 0 | 72 | 72 / 72 / 72 | 72 / 72 | — | — | — | — | 0 / 0 | 0.9134 | — |
| 42 | 1 | — | 1 / 1 / 1 | 1 / 1 | 285/285 | 0/4 | 0/3 | 1/1 | 0 / 0 | 0.9134 | `111` |
| 42 | 5 | — | 5 / 5 / 5 | 5 / 5 | 273/273 | 0/20 | 0/15 | 5/5 | 0 / 0 | 0.9134 | `111` |
| 42 | 25 | — | 25 / 23 / 23 | 25 / 25 | 213/213 | 0/94 | 0/75 | 23/25 | 0 / 0 | 0.9133 | `111` |
| 42 | 50 | — | 50 / 49 / 48 | 49 / 49 | 138/138 | 0/44 | 0/150 | 49/50 | 0 / 0 | 0.9133 | `111` |
| 43 | 0 | 72 | 72 / 71 / 71 | 70 / 70 | — | — | — | — | 0 / 0 | 0.9106 | — |
| 43 | 1 | — | 1 / 1 / 1 | 1 / 1 | 283/283 | 0/4 | 0/3 | 1/1 | 0 / 0 | 0.9106 | `111` |
| 43 | 5 | — | 5 / 5 / 5 | 5 / 5 | 271/271 | 0/20 | 0/15 | 5/5 | 0 / 0 | 0.9106 | `111` |
| 43 | 25 | — | 25 / 25 / 25 | 25 / 25 | 211/211 | 0/92 | 0/75 | 25/25 | 0 / 0 | 0.9106 | `111` |
| 43 | 50 | — | 50 / 50 / 50 | 50 / 50 | 136/136 | 0/42 | 0/150 | 50/50 | 0 / 0 | 0.9106 | `111` |
| 44 | 0 | 72 | 72 / 71 / 70 | 72 / 72 | — | — | — | — | 0 / 0 | 0.9135 | — |
| 44 | 1 | — | 1 / 1 / 1 | 1 / 1 | 282/282 | 0/4 | 0/3 | 1/1 | 0 / 0 | 0.9134 | `111` |
| 44 | 5 | — | 5 / 4 / 4 | 5 / 5 | 269/270 | 0/20 | 0/15 | 4/5 | 0 / 0 | 0.9142 | `111` |
| 44 | 25 | — | 25 / 24 / 23 | 25 / 25 | 209/212 | 3/93 | 0/75 | 23/24 | 0 / 0 | 0.912 | `111` |
| 44 | 50 | — | 50 / 46 / 46 | 48 / 47 | 138/138 | 0/44 | 0/150 | 45/49 | 0 / 0 | 0.9118 | `111` |
| 45 | 0 | 72 | 72 / 72 / 72 | 72 / 72 | — | — | — | — | 0 / 0 | 0.9018 | — |
| 45 | 1 | — | 1 / 1 / 1 | 1 / 1 | 285/285 | 0/4 | 0/3 | 1/1 | 0 / 0 | 0.9017 | `111` |
| 45 | 5 | — | 5 / 5 / 5 | 5 / 5 | 273/273 | 0/20 | 0/15 | 5/5 | 0 / 0 | 0.9018 | `111` |
| 45 | 25 | — | 25 / 25 / 25 | 25 / 25 | 213/213 | 0/94 | 0/75 | 25/25 | 0 / 0 | 0.9018 | `111` |
| 45 | 50 | — | 50 / 50 / 50 | 50 / 50 | 138/138 | 0/44 | 0/150 | 50/50 | 0 / 0 | 0.9017 | `111` |
| 46 | 0 | 72 | 72 / 72 / 24 | 72 / 71 | — | — | — | — | 0 / 0 | 0.9157 | — |
| 46 | 1 | — | 1 / 1 / 0 | 1 / 1 | 238/238 | 0/3 | 0/3 | 1/1 | 0 / 0 | 0.9155 | `110` |
| 46 | 5 | — | 5 / 5 / 2 | 5 / 5 | 228/228 | 0/14 | 0/15 | 5/5 | 0 / 0 | 0.9155 | `110` |
| 46 | 25 | — | 25 / 24 / 8 | 24 / 24 | 181/181 | 0/62 | 0/75 | 24/25 | 0 / 0 | 0.9172 | `110` |
| 46 | 50 | — | 50 / 49 / 15 | 49 / 49 | 123/123 | 0/29 | 0/150 | 49/50 | 0 / 0 | 0.9169 | `110` |

Implicit inference and paraphrase reached 358/360 and 309/360 before editing. At 50 edits the scores were 244/250 and 209/250. On 249 edited chains with correct initial inference and correct new direct answers, 243 had correct new inferences. Cutting intermediate feedback removed every indirect hit. The final control count of 673/673 excludes 17 initial misses. At 25 edits, crosstalk was 3/435. The explicit questions lost accuracy too, scoring 246/250 and 245/250 at 50 edits. Seed 46 scored just 15/50 on the implicit paraphrase, compared with 49/50 on implicit inference. These results show sensitivity to wording even on this small grammar. The extra steps used training-entity compositions in the first implicit wording and do not test unsupervised discovery from raw prose.

### Online writing and confirmed publication

The four categories in [writer_eval.py](scripts/writer_eval.py) each supply 144 examples from training people and 12 tests from held-out people. Training uses five template variants and testing uses two unused variants. Hypotheticals contain plausible replacements. The writer receives a single utterance and differentiable slot updates are evaluated on a separate query. The balanced 100-step course updates only the writer, with a positive answer CE and margin, suppression on negatives, and BCE on the peak gate weighted by four. Supervision includes explicit write/no-write targets. The slot threshold is 0.5 here. A model needs a supervised gradient on the content or transition projection before the runtime enables writes.

The comparison initializes a new writer from the same seed on the same language parameters, adding a learned, masked, five-token convolution over token and hidden features. Max pooling produces a turn-level contribution to the slot logits. The extra gate starts at zero contribution. No text rules or category IDs enter inference. The two writers receive equal training budgets. In a fresh service process the test restores committed slots before each probe, calls `chat`, then asks a separate read-only question. Every actual slot commit counts as a trigger. An immediate hit requires the full new answer. The last two columns use a separate service run with one confirmed atomic correction, six atomic validation probes and an independent CPU reload.

| Seed | Writer | Statements /12 | Corrections /12 | Hypothetical writes /12 | Chat writes /12 | Immediate exact /12 | Confirmed D / I / P | Retained |
|---|---|---:|---:|---:|---:|---:|---|---:|
| 42 | Slot | 6 | 9 | 4 | 0 | 0 | 1 / 1 / 1 | 285/285 |
| 42 | Context | 12 | 12 | 1 | 0 | 0 | 1 / 1 / 1 | 285/285 |
| 43 | Slot | 12 | 12 | 5 | 0 | 0 | 1 / 1 / 1 | 285/285 |
| 43 | Context | 6 | 9 | 2 | 0 | 0 | 1 / 1 / 1 | 285/285 |
| 44 | Slot | 12 | 12 | 4 | 0 | 0 | 1 / 1 / 1 | 285/285 |
| 44 | Context | 12 | 12 | 0 | 0 | 0 | 1 / 1 / 1 | 285/285 |
| 45 | Slot | 9 | 10 | 4 | 0 | 0 | 1 / 1 / 1 | 285/285 |
| 45 | Context | 0 | 6 | 0 | 0 | 0 | 1 / 1 / 1 | 285/285 |
| 46 | Slot | 6 | 5 | 3 | 0 | 0 | 1 / 1 / 1 | 285/285 |
| 46 | Context | 12 | 12 | 6 | 0 | 0 | 1 / 1 / 1 | 285/285 |

The context gate reduced hypothetical writes from 20/60 to 9/60 and raised correction triggers from 48/60 to 51/60. Statement triggers fell from 45/60 to 42/60. Seed 45 missed every statement and seed 46 wrote half of the hypotheticals. Both variants scored 0/60 immediately after correction. The transient slot updates alter the unit pool, while the durable rule is dominated by the shared transition. The current writer has no direct update of that matrix. A confirmed label still drives publication.

### Reproduction

~~~bash
for seed in 42 43 44 45 46; do
  python -B scripts/bench_transfer.py --protocol multi_rel_v3 --device cuda --seed "$seed" --edits 50 --track both --out-dir "work/final/$seed"
  python -B scripts/bench_transfer.py --protocol multi_rel_v3 --device cuda --seed "$seed" --edits 50 --track both --precondition --reuse-fit "work/final/$seed" --skip-service --out-dir "work/metric/$seed"
  python -B -m scripts.writer_eval --device cuda --source "work/final/$seed" --out-dir "work/gates/$seed"
done
~~~

The first command saves `writer/` with usable writable features and `before/` with every writable row zeroed. Always serve the writer checkpoint or its published successor. The second command reuses the trained weights and skips duplicate service evaluation. The third holds the backbone fixed while testing the optional context gate. Full reports keep every prediction and all attempted updates. GPU training can vary across runs with the same seed.

The following commands reproduce the restricted calibration and causal checks on the same weights.

~~~bash
for seed in 42 43 44 45 46; do
  python -B scripts/bench_transfer.py --device cuda --seed "$seed" --edits 50 --track A --precondition disjoint --reuse-fit "work/final/$seed" --skip-service --out-dir "work/disjoint/$seed"
  python -B -m scripts.probe_transition --source "work/metric/$seed" --round 0
  python -B -m scripts.probe_transition --source "work/metric/$seed" --round 50
done
~~~

To test questions without the intermediate relation, omit `--adapt-steps` for the original weights alone or include it for both evaluations.

~~~bash
for seed in 42 43 44 45 46; do
  python -B -m scripts.bench_implicit --source "work/metric/$seed" --out-dir "work/implicit/$seed" --device cuda --adapt-steps 96
done
~~~

For the additional seed, use the same training settings with a five-edit stream.

~~~bash
python -B scripts/bench_transfer.py --device cuda --seed 47 --edits 5 --track both --out-dir work/check47
python -B scripts/bench_transfer.py --device cuda --seed 47 --edits 5 --track both --precondition --reuse-fit work/check47 --skip-service --out-dir work/metric47
~~~

## 9. WikiText-103 paired language modeling

The static SRG and three variants start with the same shared backbone tensors for each seed. Each uses the same 350 batches of 8 sequences of length 128, or 358,400 training tokens per arm. The tokenizer learns a 384-token vocabulary from the first 5,000 nonempty rows. The stream contains 5,400,885 tokens from 20,000 nonempty rows of the first training shard of Salesforce WikiText-103 raw v1, revision `b08601e04326c79dfdd32d625aee71d232d685c3`. A separate process reloads each model and scores the full validation split, 673,414 prediction targets after masking document starts. Values are subword perplexities. Language models were trained separately from the transfer models, using four routing steps and five forecast offsets. All results use PyTorch 2.13.0+cu132 on an RTX 3080 Ti.

| Seed | Static | Context | Context with interactions | Interactions and learned scales | Last variant without feedback | Last variant without transitions |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 21.97020 | 21.66150 | 22.66242 | 21.60004 | 27.22689 | 24.09146 |
| 43 | 21.20900 | 22.49171 | 22.32773 | 20.80397 | 24.05585 | 25.76665 |
| 44 | 21.36364 | 23.20134 | 22.43875 | 21.38222 | 21.41279 | 24.17140 |
| Mean | 21.51428 | 22.45152 | 22.47630 | 21.26208 | | |

Full coupling regressed on average, including all three interaction runs. The learned scales improved mean PPL by 0.25220. Seed 44 still regressed by 0.01858. Its feedback scale was −0.0061, compared with −0.3752 and −0.4154 for seeds 42 and 43. Disabling feedback had little effect on that seed. A strict per-seed non-regression criterion failed. The gated model has 2,350,193 parameters versus 1,026,274 for static SRG. The comparison holds token budget fixed and allows different capacity and compute. These are exploratory short-window runs. Section 10 evaluates a joint checkpoint under a different tokenizer and training budget. Full-corpus training remains untested.

~~~bash
for seed in 42 43 44; do
  python -B scripts/bench_three_arm.py --contextual-pair --preset tiny --device cuda --seed "$seed" \
    --train-parquet work/wiki/train-00000-of-00002.parquet --val-parquet work/wiki/validation-00000-of-00001.parquet \
    --train-rows 20000 --tokenizer-rows 5000 --steps 350 --batch-size 8 --seq-len 128 --lr 0.002 \
    --span-interaction 1.5 --gated-context --eval-batch-size 24 --output "work/wiki/pair-$seed.json"
done
~~~

Omit `--gated-context` to test full coupling. For plain context, also omit `--span-interaction 1.5` and `--eval-batch-size 24`. The original pair used validation batches of eight. The added arms reused the original static measurement and scored the same ordered windows in batches of 24. No validation data entered the training loss. Timing comparisons are confounded by concurrent jobs on the shared GPU.

### Scaling constraints

The Sprint 3 training entry point used one device. Section 11 covers distributed pretraining. The dense transition costs $L r d^2$ parameters. The optional offline inverse second moment costs $(rd)^2$ elements. With $d=2560$, $L=5$ and $r=16$ these add 524,288,000 parameters and 6.25 GiB of FP32 optimizer-side metric storage before factorization workspace. Full update snapshots, causal pooling, per-position forecasts and inter-rank synchronization of selected rows and growth decisions need independent memory and throughput tests. No distributed throughput or multi-GPU correctness claim follows from these runs.

## 10. Paged phrase transitions

### Data flow and isolation

`span_top_k > 0` selects paged transitions. `span_top_k=0` preserves old checkpoint layouts. In paged mode the dense transition is absent from both the parameters and the state dictionary. The residual stream, sequence operators and ordinary unit updates remain active.

~~~mermaid
flowchart TD
    U["Current user tokens"] --> X["Token embeddings and residual stream"]
    X --> S["SequenceOpPool and base unit updates"]
    S --> F["Segmented content and role pooling"]
    F --> A["Continuous address"]
    A --> P["PagedUnitPool • Top-K phrase units"]
    P --> H["Multi-offset latent vectors"]
    H --> A
    H --> G["Learned step mixture and causal offsets"]
    S --> L["Tied language logits"]
    G --> L
    L --> R["Reply"]
    U --> W["User-only writer and context gate"]
    W --> T["Temporary rows in the same pages"]
    T --> P
    T --> C["Optional label-free consolidation"]
    C --> O["Private copy and atomic publication"]
    V["Confirmed feedback and validation probes"] --> O
    O --> P
    S --> D["Optional session matrices"]
    R --> D
    D --> S
~~~

A page stores keys of shape `N × r × (min(d,128)+role_rank)` and values of shape `N × r × (width*d)`. The first address joins pooled contextual content with a learned role. Subsequent content comes from continuous feedback. No intermediate token is decoded for routing. Learned depth probabilities mix a fixed number of reads. The language prediction includes both the residual logits and offset-weighted span predictions.

Small banks score the compact keys exactly. Larger banks use sorted sign codes derived from the current key tensors. Each of 16 orderings probes up to 128 nearby directions, then K distinct units are rescored in continuous coordinates. The codes only shortlist candidates. Key changes invalidate the index. Building the index touches the full bank and the ordinary SRG unit router still scans its base keys. The bound below applies to phrase parameters read per step after indexing. It does not bound total latency or training memory.

For a training prompt the updater estimates local features from selected directions weighted by learned depth. Each unit uses a separate FP32 block `P_i = λ (λI + Σ h_i h_iᵀ)⁻¹`, λ = 0.03. It solves a small joint system over corrected positions, then adds a residual to the corresponding locked value blocks. New units without statistics use the identity. Frozen INT8 pages are read-only. The main runs used only the 288 training-family premises for calibration, no held-out prompts, and no global inverse. A omits retention probes. B checks 143 other atomic prompts with the last accepted versions. Both tracks count rejected requests as requested revisions. The supervised guard checks muted and live mean loss and the worst per-prompt increase (default 0.25 nats). The service also checks exact decoding.

Each allowed user turn proposes one address and one span. The writer is trained on the training families with query-address alignment, target-token cross-entropy, a differentiable competition with the previous forecast and write labels. At test time its sole input is the unsegmented user turn. The persistence paths start from independent copies. The autonomous path consumes populated slot tensors, checks locked-address similarity and reconstruction, clears the slots and publishes a private copy. Geometric consistency can preserve a mistaken extraction. Confirmed publication takes an explicit QA label and six independent training-family retention probes. Neither path promotes generated replies.

`--session-capacity N` enables an LRU of at most N sessions by `session_id`. Each holds only per-step recurrent state matrices. `reset_session=true` starts fresh. Publication invalidates all sessions. Online writing sees only the current user turn. The reply can update session matrices. No conversation text, attention cache, convolution tail or offline queue is retrieved by generation. Permanent evaluations use empty writable slots and no sessions. Immediate probes keep only the current user write and disable further writes.

### Dispatch and context cost

The 2560-wide measurement isolates the phrase pool with role rank 16 and span width 5. All three seeds use 32 CUDA queries each. Counts include candidate key reads and selected values, with repeated candidate probes counted. The larger row projects the dimensions of `scale_10b` with tied embeddings and paged routing enabled. It is not a full training run.

| Configuration | Stored phrase parameters | Keys / read | Values / read | Total / read | FP32 metric |
|---|---:|---:|---:|---:|---:|
| Historical dense, theoretical | 524,288,000 | — | 524,288,000 | 524,288,000 | 6.25 GiB |
| 4 × 256 units, r=16, K=4, measured | 212,074,496 | 304,128 | 819,200 | 1,123,328 | 1 MiB |
| 10 × 1024 units, r=128, K=4, projection | 16,965,959,680 | 368,640 | 6,553,600 | 6,922,240 | 640 MiB |

The measured index occupies 4,128,768 bytes in addition to the local metric. For seeds 42/43/44, the exact nearest unit was in the indexed Top-4 for 32/32, 32/32 and 32/32 perturbed stored directions, but only 12/32, 10/32 and 9/32 random novel directions. This makes large-bank recall an open issue. At production dimensions even sparse dispatch can require substantial storage.

The segmented parallel prefix scan combines log partitions and means, resetting on monotonically increasing document IDs. The recurrence takes linear work and space. CUDA peaks below exclude input tensors and the quadratic reference. Where peaks varied, the three values follow seed order 42 / 43 / 44. Batch size 2, feature width 128, FP32.

| Length | Forward bytes | Forward + backward peak bytes | Maximum absolute error (42 / 43 / 44) |
|---:|---:|---:|---|
| 512 | 2,155,520 | 4,249,600 | 3.87e-7 / 3.73e-7 / 3.05e-7 |
| 1024 | 4,291,584 | 8,478,720 | 3.73e-7 / 3.43e-7 / 3.84e-7 |
| 2048 | 8,563,712 | 16,936,960 / 16,936,960 / 17,297,408 | 4.47e-7 / 3.28e-7 / 3.58e-7 |
| 4096 | 17,257,472 / 17,108,992 / 17,417,216 | 34,002,944 / 33,854,464 / 33,853,440 | 5.40e-7 / 5.36e-7 / 4.32e-7 |

The scan cache was 1,048 bytes. Each joint model held 32,768 bytes of session matrices at turns 10, 100 and 1000 with identical permanent tensors. This measures state size and isolation. Pronoun resolution quality is unmeasured. The separate latent attention operator can still require quadratic work.

### Joint training and language modeling

All training and evaluation ran on one RTX 3080 Ti server. Independent one-use CPU children loaded portable checkpoints for transfer and publication tests. A clean process evaluated each language arm on CUDA. The same joint `model.pt` digest identifies its language, dialogue and transfer runs. WikiText was evaluated at the starting checkpoint, before the edit stream.

The two-step d=128 model uses one attention and one recurrent operator, four base units and two phrase units per read, one 64-unit page, rank 8 and eight writable slots. Training uses 48 people with three relations and 24 held-out people with atomic supervision only. BPE v2 represents names and attributes in two or three tokens. Training fits temporary support weights, randomizes both links on training people and marginalizes token likelihood over latent paths for 160 steps. No depth or intermediate-answer labels are used. Fitting the final page allocates one key direction and one tied-basis CE target vector sequence per atomic example (432 directions). This is high-capacity associative storage within model weights. Compression across facts and open-ended language transfer remain untested.

Both main arms use the first 3,000 nonempty training rows, the same tokenizer and the same sampled WikiText windows for 350 + 192 steps of 8 × 128 tokens (555,008 tokens). The paged arm adds the path refinement and 500 writer steps. The static reference uses rank 16 and FF width 264 to match dispatch. An additional reference matches the narrower backbone at rank 8 and FF width 64. The static model stores 902,330 parameters and the paged model stores 1,365,086. Activation counts distinct logical parameters on the first 4,096 validation tokens, including routing keys. The observed peaks were 496,168 static and 496,052 paged. The full validation split uses 128-token windows, masks BOS targets and includes the final partial window. Vocabulary and corpus settings differ from section 9.

| Seed | Validation tokens | Mean active static / paged | Static PPL | Same-width reference | Joint PPL | vs static | Without readout | Without span feedback or readout |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 503,315 | 487,856 / 491,659 | 43.0743 | 47.5591 | 48.1832 | +11.86% | 48.3508 | 48.6061 |
| 43 | 503,429 | 487,794 / 485,615 | 43.7924 | 46.8513 | 49.3199 | +12.62% | 49.8094 | 50.1619 |
| 44 | 503,454 | 489,949 / 487,620 | 44.0336 | 46.8398 | 48.6339 | +10.45% | 48.6863 | 49.1502 |

Before the 192 joint rehearsal steps, PPL was 92,138.23 / 7,924.03 / 2,522.39 with mean read strengths 0.732 / 0.661 / 0.562. Removing the span logit contribution reduced these to 109.15 / 103.22 / 81.56. Rehearsal with populated pages reduced mean strengths to 0.023 / 0.049 / 0.028. The final readout helps slightly on each seed. Both the smaller backbone and the joint training procedure remain plausible contributors to the residual gap. Every seed failed the non-regression criterion.


### Dialogue, depth and expansion

Each trial starts with a fresh copy of the joint model. The same 12 links appear in the four dialogue conditions. These overlap the first 12 edits of the separate revision stream. Twelve held-out links per seed use variants 3 and 4, while training uses variants 0, 1, 2, 5 and 6. The writer receives no segmented input, query or label at service time. Each cell gives direct / explicit / implicit correct answers out of 12. The two rightmost columns count erroneous writes. There were 12/12 positive triggers for each of statements and corrections on each seed.

| Seed | Statement | Correction | Autonomous cold | Confirmed cold | Hypothetical | Chat |
|---|---|---|---|---|---:|---:|
| 42 | 12 / 12 / 11 | 12 / 12 / 12 | 10 / 10 / 10 | 11 / 11 / 11 | 0 | 0 |
| 43 | 10 / 10 / 10 | 10 / 10 / 10 | 10 / 10 / 10 | 12 / 12 / 12 | 0 | 0 |
| 44 | 10 / 10 / 10 | 10 / 10 / 10 | 10 / 10 / 10 | 12 / 12 / 12 | 0 | 0 |
| 45 | 9 / 9 / 9 | 9 / 9 / 9 | 9 / 9 / 9 | 12 / 12 / 12 | 0 | 0 |
| 46 | 11 / 11 / 11 | 11 / 11 / 11 | 11 / 11 / 11 | 12 / 12 / 12 | 0 | 0 |
| 47 | 11 / 11 / 11 | 11 / 11 / 11 | 10 / 10 / 10 | 12 / 12 / 12 | 0 | 1 |

All 72 autonomous writes passed geometric consistency. Only 60 survived all three exact questions. Nine correction trials failed exact match immediately and stayed wrong after autonomous publication. Two of those misses on seed 43 differed only by a leading space. Others copied an incorrect name or part of the wrong phrase. Three more were initially correct but failed after publication, twice on seed 42 and once on seed 47. For example, an initially correct Sam Abbott became Sam Abbott Abbott. Seed 42 rejected one confirmed publication because the exact corrected decode failed. The 288 other-relation outputs were unchanged in each correction arm, preserving the 287 initially correct answers. A greeting on seed 47 triggered at 0.7351 and changed one previously correct implicit answer. This benchmark covers templated revisions of known entities.

| Seed | Before refinement E / I | Final direct / E / I | Final rephrased E / I | Final min cosine E / I | Four-band growth E / I | Default growth, also after INT8 E / I |
|---|---|---|---|---|---|---|
| 42 | 72 / 72 | 70 / 71 / 71 | 70 / 67 | .5851 / .6747 | 54 / 68 | 71 / 71 |
| 43 | 71 / 72 | 72 / 71 / 70 | 71 / 72 | .7575 / .7448 | 66 / 62 | 71 / 70 |
| 44 | 72 / 72 | 72 / 71 / 71 | 70 / 66 | .7612 / .7668 | 64 / 62 | 71 / 71 |
| 45 | 0 / 0 | 70 / 68 / 68 | 68 / 68 | .5774 / .5754 | 63 / 62 | 68 / 68 |
| 46 | 70 / 70 | 72 / 72 / 72 | 71 / 71 | .7179 / .7086 | 70 / 70 | 72 / 72 |
| 47 | 48 / 48 | 72 / 72 / 72 | 71 / 71 | .6733 / .7319 | 65 / 60 | 72 / 72 |

E and I denote explicit and implicit relation cues. Each denominator is 72. The cosine compares the first direct address and the second inferred address. On seed 47 the first read recovered 24/24 intermediate phrases on each of two relations and 0/24 on the third. Minimum cosine fell to .1753 / .1694. Training the marginalized likelihood over paths recovered all 72 intermediates, with minima .8071 / .8076 before language rehearsal. Seed 45 initially missed every intermediate. Its final score still trails the others. Cutting feedback or all transitions yielded zero exact held-out inferences in either wording on all six final starting checkpoints.

The growth test splits 32 units into a second page, then quantizes the new page. Four search bands triggered approximate selection too early. With 16 bands the two-page test uses exact scoring and preserves the original inference totals. Seed 47 lost one direct answer on expansion (72/72 to 71/72), which remained wrong after quantization. Only the cost experiment exercises approximate routing at 1,024 units.

### Revision streams

The revision experiment supplies only a corrected atomic answer. Each round clears writable state and runs in a new process. A has no validation probes. B validates against 143 other atomic questions. The four round columns count direct / explicit / implicit hits out of the requested edits. Each pair on the right gives explicit · implicit results at round 50. Control retention and cross-talk use only previously correct answers. Cross-talk counts losses on other unedited relations of the affected people. First-edit survival covers the direct question and its inference. Old answers are counted across direct, inference and rephrased questions.

| Seed | Track | 1 | 5 | 25 | 50 | Rephrased | Controls retained | Cross-talk | First retained | Old answers |
|---:|:---:|---|---|---|---|---|---|---|---|---|
| 42 | A | 1/1/1 | 4/5/5 | 22/24/24 | 47/49/48 | 47/50 · 47/50 | 136/136 · 135/135 | 0/42 · 0/41 | 2/2 · 2/2 | 0/150 · 0/150 |
| 42 | B | 1/1/1 | 4/5/5 | 23/24/23 | 48/49/47 | 47/50 · 46/50 | 136/136 · 135/135 | 0/42 · 0/41 | 2/2 · 2/2 | 2/150 · 2/150 |
| 43 | A | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 50/50 · 49/50 | 133/136 · 134/136 | 2/42 · 1/42 | 2/2 · 2/2 | 0/150 · 0/150 |
| 43 | B | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 50/50 · 49/50 | 133/136 · 134/136 | 2/42 · 1/42 | 2/2 · 2/2 | 0/150 · 0/150 |
| 44 | A | 1/1/1 | 5/5/5 | 25/25/25 | 49/49/49 | 48/50 · 47/50 | 138/138 · 136/136 | 0/44 · 0/42 | 2/2 · 2/2 | 0/150 · 0/150 |
| 44 | B | 1/1/1 | 5/5/5 | 24/24/24 | 48/48/48 | 47/50 · 46/50 | 138/138 · 136/136 | 0/44 · 0/42 | 2/2 · 2/2 | 4/150 · 4/150 |
| 45 | A | 1/1/1 | 5/5/5 | 24/23/23 | 49/48/48 | 48/50 · 48/50 | 135/135 · 135/135 | 0/42 · 0/42 | 2/2 · 2/2 | 0/150 · 0/150 |
| 45 | B | 1/1/1 | 5/5/5 | 24/23/23 | 49/48/48 | 48/50 · 48/50 | 135/135 · 135/135 | 0/42 · 0/42 | 2/2 · 2/2 | 0/150 · 0/150 |
| 46 | A | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 49/50 · 48/50 | 138/138 · 138/138 | 0/44 · 0/44 | 2/2 · 2/2 | 0/150 · 0/150 |
| 46 | B | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 49/50 · 48/50 | 138/138 · 138/138 | 0/44 · 0/44 | 2/2 · 2/2 | 0/150 · 0/150 |
| 47 | A | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 50/50 · 50/50 | 137/137 · 137/137 | 0/43 · 0/43 | 2/2 · 2/2 | 0/150 · 0/150 |
| 47 | B | 1/1/1 | 5/5/5 | 25/25/25 | 50/50/50 | 50/50 · 50/50 | 137/137 · 137/137 | 0/43 · 0/43 | 2/2 · 2/2 | 0/150 · 0/150 |

In a separate run with three revisions of the same rule, every seed and track answered all three versions correctly after each restart. Each track scored 18/18 on each question type, with 0/54 old answers per wording. Replacing the inverse blocks with identity gave the same final A scores on all six seeds. The calibration benefit is unproven.

Across seeds the direct / explicit / implicit totals at 1, 5, 25 and 50 requests were as follows. The two inference scores share the direct prompt. Rejections stay in the denominators. E and I columns overlap and should be interpreted separately.

| Track | Round | Direct | E | I | Rephrased E · I | Controls retained E · I | Cross-talk E · I | First retained E · I | Old E · I |
|---|---:|---:|---:|---:|---|---|---|---|---|
| A | 1 | 6/6 | 6/6 | 6/6 | 6/6 · 6/6 | 1688/1688 · 1681/1681 | 0/24 · 0/24 | 12/12 · 12/12 | 0/18 · 0/18 |
| B | 1 | 6/6 | 6/6 | 6/6 | 6/6 · 6/6 | 1688/1688 · 1681/1681 | 0/24 · 0/24 | 12/12 · 12/12 | 0/18 · 0/18 |
| A | 5 | 29/30 | 30/30 | 30/30 | 29/30 · 29/30 | 1616/1616 · 1609/1609 | 0/120 · 0/119 | 12/12 · 12/12 | 0/90 · 0/90 |
| B | 5 | 29/30 | 30/30 | 30/30 | 29/30 · 29/30 | 1616/1616 · 1609/1609 | 0/120 · 0/119 | 12/12 · 12/12 | 0/90 · 0/90 |
| A | 25 | 146/150 | 147/150 | 147/150 | 145/150 · 141/150 | 1264/1267 · 1261/1263 | 2/555 · 1/551 | 12/12 · 12/12 | 0/450 · 0/450 |
| B | 25 | 146/150 | 146/150 | 145/150 | 144/150 · 139/150 | 1267/1267 · 1263/1263 | 0/555 · 0/551 | 12/12 · 12/12 | 3/450 · 3/450 |
| A | 50 | 295/300 | 296/300 | 295/300 | 292/300 · 289/300 | 817/820 · 815/817 | 2/257 · 1/254 | 12/12 · 12/12 | 0/900 · 0/900 |
| B | 50 | 295/300 | 295/300 | 293/300 | 291/300 · 287/300 | 817/820 · 815/817 | 2/257 · 1/254 | 12/12 · 12/12 | 6/900 · 6/900 |

Three B requests passed the mean threshold (0.08) but failed the per-question threshold (0.25). Both statistics are changes in cross-entropy in nats. The single-probe guard rolled all three back.

| Seed | Round | Mean increase | Worst increase |
|---:|---:|---:|---:|
| 42 | 18 | 0.03263 | 5.97199 |
| 44 | 15 | 0.01441 | 2.63691 |
| 44 | 49 | 0.01254 | 2.29508 |

The guard kept the controls intact through round 25 on B. On seed 43, round 46 changed the floor for the lake finance team. An unedited maple finance team answer changed from Building Level K to Center Level K on both tracks. The B mean rose by 0.00131 and its worst probe rose by 0.17671. Neither exceeded the threshold. Two additional E prompts and one additional I prompt concern the same fact. A loss threshold alone cannot ensure exact retention. On seed 44 the affected blue spring shift control left the control set when it was edited in round 49. A smaller count in a later round need not indicate recovery.

With feedback cut at round 50, direct answers over the complete 72-link set remained correct on 428/432 (A) and 427/432 (B), while edited inference fell to 0/300 for both wordings on both tracks. Disabling all transitions also reduced each edited inference score to 0/300 and removed direct recall. The identity comparison independently cold-tested rounds 1 and 50. At round 50 it matched A on direct answers, both inference forms, rephrasings, cross-talk and controls. These measurements support the role of intermediate feedback. They do not isolate a benefit from the local inverse moments.

### Reproducing the joint experiment

The following commands select the historical writer curriculum and inverse moments. For bitwise historical comparisons use revision `9bab05b`, as later code changes the index and publication checks. Run at the repository root with the WikiText-103 training and validation Parquet files in `work/wiki`. Each command starts its own process. The language controls apply to seeds 42–44. The original developer experiments under `phase2` are kept separately from the final checkpoints.

~~~bash
set -e
for i in 42 43 44 45 46 47; do
  d=work/results/$i
  p=work/phase2/$i
  f=work/final/$i
  mkdir -p "$d/final" "$p" "$f"
  python -B scripts/bench_three_arm.py --joint-paged --seed "$i" --out-dir "work/$i/paged"
  cp "work/$i/paged_train.json" "$d/"
  python -B -m scripts.bench_paged "work/$i/paged" "$d/pre_refine.json" --seed "$i" --diagnose
  python -B -m scripts.refine_paged "work/$i/paged" "$p/paged" --seed "$i"
  cp "$p/refine.json" "$d/"
  python -B -m scripts.joint_rehearsal "$p/paged" "$f/paged" "$d/final/rehearsal.json" --seed "$i"
  for phase in phase2 final; do
    model=work/$phase/$i
    out=$d
    if test "$phase" = final; then out=$d/final; fi
    python -B -m scripts.bench_dialogue "$model" "$out/writer.json" --seed "$i" --fit --legacy-curriculum
    python -B -m scripts.bench_dialogue "$model" "$out/dialogue.json" --seed "$i" --calibrate
    python -B -m scripts.bench_paged "$model" "$out" --seed "$i" --calibrate
    if test "$i" -le 44; then
      python -B -m scripts.bench_joint_eval "$model/joint" "$out/wiki_paged.json" --arm paged --seed "$i"
      python -B -m scripts.bench_joint_ablation "$model/joint" "$d/ablation_$phase.json" --seed "$i"
    fi
  done
  python -B -m scripts.bench_paged "$f" "$d/final/identity" --seed "$i" --identity --tracks A
  python -B -m scripts.bench_page_growth "$f" "$d/final/growth.json" --seed "$i" --bands 4
  python -B -m scripts.bench_page_growth "$f" "$d/final/growth_wide.json" --seed "$i"
  if test "$i" -le 44; then
    python -B -m scripts.bench_paged_cost "$f/joint" "$d/final/cost_wide.json" --seed "$i"
    for arm in static backbone; do
      python -B scripts/bench_three_arm.py --joint-paged --arm "$arm" --seed "$i" --out-dir "work/$i/$arm"
      cp "work/$i/${arm}_train.json" "$d/"
      python -B -m scripts.joint_rehearsal "work/$i/$arm" "$f/$arm" "$d/final/rehearsal_$arm.json" --seed "$i"
      python -B -m scripts.bench_joint_eval "$f/$arm" "$d/final/wiki_$arm.json" --arm "$arm" --seed "$i"
    done
    python -B -m scripts.bench_joint_eval "work/$i/static" "$d/wiki_static.json" --arm static --seed "$i"
  fi
done
python -B -m scripts.summarize_paged work/results
python -B -m pytest -q -p no:cacheprovider tests
~~~

Both final server runs passed 93 tests (144.28 s and 141.12 s), each with one Starlette TestClient deprecation warning. The suite includes CPU-specific tests and a device-selected long-prefix and reload check.

## 11. Sprint 5 experiments

### Paired language and transfer evaluation

For each seed the joint model starts every evaluation with one identical portable checkpoint. `scripts.summarize_joint` hashes the actual model file and tokenizer, checks the recorded seed, validation token count and complete token-stream digest, checks cold reader IDs, then scores every requested correction including rejected publications. `--control-models` verifies the static files too. Each dialogue test starts from a clean instance with recurrent session carry disabled. Immediate and autonomous trials withhold the answer from the service. Confirmed trials supply it through the feedback interface. The edit test uses an explicit corrected premise. Its 50 updates run in order without a probe set. Fresh CPU processes score the first and fiftieth checkpoints. The hash identifies the common starting weights. Each published edit creates new weights.

The earlier matched-activation comparison allocated rank 16 and FFN width 264 to the static model, versus rank 8 and width 64 to the paged arm. With 64 units of rank 8, 144-dimensional span directions alone cost 73,728 logical parameters. Moving to 80-dimensional keys saves 32,768 and permits a wider shared FFN of 152. The alternative with two ordinary unit seats uses width 186. When enabled, three scalar gates at initialization have exactly zero contribution to routing fusion, feedback and readout. A regression test compares logits with the identical backbone after removing the branch. This checks local neutrality at initialization. The paired arms have different capacity allocations.

The paired course uses a 30,000-row training limit. Both arms see the same 350 + 192 language batches of 8 × 128 tokens per seed. The first stage uses AdamW with second-moment decay 0.95 and group learning rates of 0.0035 for embeddings and 0.0045 for other backbone parameters. The lexical variant raises the embedding and shared FFN rates to 0.006. After 35 warm-up steps only shared embeddings and address modules receive the auxiliary gradient. Rehearsal anneals the backbone rate from 0.0018 toward 0.00015. Temporary support episodes, path marginalization and writer training use training families. Held-out atomic premises supply the initial facts being tested. The held-out compositions never supply targets and no held-out question contributes to calibration. Paged training has extra address and writer fitting work. The comparable budgets here are language tokens and measured activation.

On the decoupled model removing only phrase logits raised PPL from 41.0431 to 41.1807, 41.6901 to 41.7383, and 40.5628 to 40.7073. Zeroing span emissions throughout gave 41.2435, 41.8274 and 40.7357. Mean sigmoid read gates were 0.0234, 0.0195 and 0.0287. These interventions rule out readout interference as a sufficient explanation for the remaining gap on these weights. The capacity and optimization changes interact. An individual causal percentage for each factor is undetermined.

The validation split contains 503,315, 503,429 and 503,454 scored next tokens for seeds 42–44 after tokenization and masking. Within each seed, the paired arms use identical validation windows. Activation is the mean over the first 4,096 positions, including all routing keys. The primary three-seed comparison uses the `generalized` writer curriculum on the decoupled model. `paired` raises the embedding and shared FFN rates in both arms. `isolated` also stops rehearsal auxiliary gradients at the lexical interface. The latter two experiments use the same initial lexical training runs. The three main joint comparisons in the next table and the skill trials use the test host’s CPU. The earlier annealing trial and the distance-bias trial include CUDA evaluations. These are exploratory comparisons on the same validation split.

Each row starts all three tests with the stated `model.pt` SHA-256 prefix. The activation pair is static / paged. The three dialogue counts give immediate / autonomous cold / confirmed cold successes out of 12. The last two edit counts give explicit / implicit inference out of 50. All edits use Track A and the identity metric. The first runs verified the tensor file across protocols and matched tokenizers across language arms. New reports also check a composite digest of configuration, vocabulary and tensors across all three protocols, starting with `isolated`.

| Run | Seed | Static PPL | Paged PPL | Change | Active | Change | Dialogue | Edits | SHA-256 prefix |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| generalized | 42 | 39.3815 | 41.0508 | +4.24% | 493129 / 491387 | -0.35% | 11 / 11 / 12 | 50 / 50 | `8841d30cb2cf` |
| generalized | 43 | 39.9873 | 41.6917 | +4.26% | 492894 / 492278 | -0.12% | 12 / 12 / 12 | 41 / 41 | `bc69c41ff783` |
| generalized | 44 | 39.6397 | 40.5688 | +2.34% | 494353 / 491612 | -0.55% | 10 / 10 / 12 | 47 / 49 | `6250c32d36fe` |
| paired | 42 | 38.6118 | 39.1958 | +1.51% | 494990 / 492498 | -0.50% | 8 / 7 / 8 | 42 / 42 | `a43a10d7ecea` |
| paired | 43 | 40.9209 | 41.0024 | +0.20% | 490919 / 492106 | +0.24% | 10 / 10 / 10 | 42 / 42 | `cf4653a495c3` |
| paired | 44 | 39.4533 | 40.6949 | +3.15% | 494366 / 492711 | -0.33% | 9 / 9 / 12 | 50 / 47 | `b543de1ae893` |
| isolated | 42 | 38.4221 | 39.8276 | +3.66% | 495008 / 494223 | -0.16% | 9 / 8 / 6 | 35 / 35 | `affc3f102702` |
| isolated | 43 | 40.7893 | 42.2708 | +3.63% | 490552 / 493244 | +0.55% | 9 / 9 / 9 | 42 / 41 | `807c9c2b7d91` |
| isolated | 44 | 39.3237 | 41.1799 | +4.72% | 494218 / 492942 | -0.26% | 9 / 9 / 10 | 49 / 47 | `f3a527d7b721` |

Mean change is the ratio of the two three-seed PPL means minus one. The worst column is the largest individual change. No tested configuration passed the joint gate. The target is mean change ≤ 0%, worst ≤ +1%, absolute activation gap ≤ 2%, immediate ≥ 85%, autonomous ≥ 80% and both inference scores ≥ 97%.

| Run | Mean | Worst | Immediate /36 | Autonomous /36 | Explicit /150 | Implicit /150 |
|---|---:|---:|---:|---:|---:|---:|
| anneal | +5.54% | +5.80% | 27 | 25 | 145 | 145 |
| refit | +5.54% | +5.80% | 29 | 27 | 145 | 145 |
| final | +5.55% | +5.81% | 31 | 31 | 144 | 144 |
| decoupled | +3.60% | +4.26% | 28 | 28 | 142 | 142 |
| sequential | +13.59% | +17.28% | 30 | 28 | 141 | 143 |
| shift | +12.97% | +15.03% | 28 | 26 | 141 | 142 |
| decay | +18.50% | +24.70% | 26 | 19 | 98 | 96 |
| lexical | +1.58% | +2.66% | 27 | 26 | 134 | 131 |
| paired | +1.60% | +3.15% | 27 | 26 | 134 | 131 |
| generalized | +3.62% | +4.26% | 33 | 33 | 138 | 140 |
| competitive | +3.72% | +4.31% | 33 | 33 | 140 | 143 |
| isolated | +4.00% | +4.72% | 27 | 26 | 126 | 123 |

`anneal`, `refit` and `final` denote earlier rehearsal and writer trials. `sequential` feeds the sequence update into the shared FFN, `shift` adds a causal feature shift, and `decay` adds attention distance bias. The latter combination collapsed on seed 44 to 2/50 explicit and 1/50 implicit. `lexical` uses the ordinary decoupled control. `paired` reuses exactly the same paged weights with the rate-matched control. `competitive` reuses the `generalized` tensors with `competitive_read` enabled, downweighting residual logits by normalized forecast energy. The small transfer gain came at higher PPL. All four changes remain optional.

For `generalized`, the pre-edit direct / explicit totals were 72/72 and 71/72, 66/72 and 62/72, then 69/72 and 68/72. All 150 updates were accepted. The explicit suite retained 394/394 previously correct controls, with two old responses in 450 direct, explicit and rephrased probes. Cutting either feedback or transitions reduced the 138 correct edited explicit inferences to zero. The seed 43 deficit was visible before any edit. Address refinement alone failed to resolve it. The model still combines a narrow episodic training distribution with an imperfect ability to generate phrases.

### Index and edit stress tests

Large pools cache normalized directions quantized to symmetric INT8 with a per-direction scale. Key or mask changes invalidate the cache. The implementation scans the full compact index in chunks, then reranks candidate units with their original floating-point directions. With one search band and rank 16 it reranks eight units and reads the selected four. The audit counts all scanned keys. The floating-point candidate cap bounds reranking, while the compact scan remains linear in capacity.

One page, 144 coordinates per direction, 96 queries of each kind per seed, 20 timed repeats after warm-up. The exact reference uses normalized keys prepared in advance. INT8 times include conversion for matrix multiplication and reranking. All twelve seed × scale × query groups hit **96/96 Top-1 and 384/384 Top-4**. At both scales the full-precision GPU reference was faster.

| Units | Seed | Novel exact ms | Novel indexed ms |
|---:|---:|---:|---:|
| 1,024 | 42 | 0.563 | 3.215 |
| 1,024 | 43 | 0.510 | 3.192 |
| 1,024 | 44 | 0.507 | 3.187 |
| 10,240 | 42 | 0.847 | 3.870 |
| 10,240 | 43 | 0.846 | 3.594 |
| 10,240 | 44 | 0.846 | 3.920 |

The collision test starts from Sprint 4 final joint weights and merges the closest directions and their values until 432 occupied coordinates fit in 36 or 50 units of rank 8. This damages the starting representation. The initial column reports correct explicit inferences out of 72 after merging. Both arms begin with that same compressed model. Only 288 training-family premises calibrate the local inverse moments. There are four successive versions for each of 50 edited relations, with cold reads after updates 1, 50, 100, 150 and 200. Each result cell gives explicit and implicit hits out of 50, retained previously correct controls, and old answers across direct, explicit and rephrased prompts.

| Seats | Seed | Initial | Local inverse | Identity |
|---:|---:|---:|---|---|
| 36 | 42 | 18 | 25 / 24 · 37/47 · 3/150 | 23 / 23 · 42/47 · 6/150 |
| 36 | 43 | 13 | 18 / 18 · 48/49 · 5/150 | 19 / 19 · 48/49 · 5/150 |
| 36 | 44 | 13 | 18 / 17 · 41/43 · 6/150 | 17 / 17 · 42/43 · 6/150 |
| 50 | 42 | 51 | 39 / 40 · 103/110 · 2/150 | 37 / 39 · 110/110 · 5/150 |
| 50 | 43 | 50 | 39 / 40 · 114/119 · 2/150 | 39 / 40 · 117/119 · 2/150 |
| 50 | 44 | 44 | 35 / 34 · 98/98 · 1/150 | 35 / 34 · 98/98 · 1/150 |

At 36 seats the local inverse gains two explicit answers and loses six controls in aggregate. At 50 seats it gains two explicit answers and loses ten controls. The default editor needs no calibration. The inverse remains an explicit ablation via `--calibrate`. Merged directions can encode conflicting values, which neither preconditioner can fully separate.

### Writer and autonomous publication

The negative curriculum includes greetings containing a name, questions and quoted claims. The optional boundary loss learns a mapping between whitespace-prefixed fragments and standalone fragments from the tokenizer. Copy supervision marginalizes over matching positions in the teaching input. The context variation loss substitutes randomly drawn lexical embeddings in a training context and compares a proposal against distinct training addresses. Inference uses only learned weights.

Before consolidation, the updater predicts continuations from each proposal and its nearest locked anchor, including the autoregressive residual from an empty turn. On the candidate copy it clears writable slots, applies the local update, checks reconstruction, then requires identical greedy continuations through EOS or the configured width. A mismatch restores the original weights and buffers. This is a finite probe of publication fidelity. It cannot certify factual truth or guarantee equivalence on every natural-language question.

For the six-seed writer ablation only, the Sprint 4 language and transition weights were held fixed. Each seed has 12 independently loaded trials per category. A correction counts only when the direct, explicit and implicit answers all match. Each trial also checks four same-person unrelated answers against their pre-write outputs.

| Seed | Correction writes | Statement writes | Immediate | Autonomous cold | Confirmed cold | Hypothetical writes | Chat writes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 12 | 12 | 11 | 11 | 11 | 0 | 0 |
| 43 | 12 | 12 | 12 | 12 | 12 | 0 | 0 |
| 44 | 12 | 12 | 10 | 10 | 12 | 0 | 0 |
| 45 | 12 | 9 | 11 | 11 | 12 | 0 | 0 |
| 46 | 12 | 12 | 11 | 11 | 12 | 0 | 0 |
| 47 | 12 | 11 | 12 | 12 | 12 | 0 | 0 |
| Total / 72 | 72 | 68 | 67 | 67 | 71 | 0 | 0 |

The old greeting failure contained a name but no asserted fact. Named non-assertions were underrepresented in the old training set. On the identical held-out greeting, the seed 47 gate fell from 0.735110 to 0.000311 with the revised course at the same 0.65 threshold. More negative examples alone eliminated the observed false writes but gave only 52/72 immediate and 50/72 autonomous successes. Fixed-suffix augmentation scored 53 and 50. Boundary alignment at 900 steps scored 64 and 62, including two correct immediate replies that failed after publication. Context variation at 1,100 steps scored 67 and 67 with zero such losses, zero whitespace-only errors and zero changed controls in 288 probes per path. The five remaining errors were present before consolidation. One lost the last symbol, two replaced the first word with a different word and two altered a name. The last course had no continuation mismatches. Other courses triggered real rollbacks. This ablation changes both the training loss and the step count.

### Learning new rules

The skill benchmark builds the byte vocabulary solely on the 30 training programs. It trains a two-step width-64 model for 500 updates. Each experience then provides eight demonstrations of a new program and 12 offline full-model AdamW updates. An evaluation branch copies the same trajectory, uses only its first N demonstrations and starts a fresh optimizer. The cold process receives the checkpoint and test prompts. It never receives the demonstrations. Each blind branch is discarded before the next one. This measures supervised adaptation of the full model, independently of slot publication.

Permutation cycle types separate training, experience and blind rules. The two fixed blind permutations are paired across experience counts. The conditional benchmark separates conditional extrema, single-comparison selection and selection by agreement of two comparisons. At every milestone it draws a fresh pair of blind programs. Rule names, functions and digit inputs are disjoint across the three splits. The conditional task changes test difficulty across milestones. The small number of programs limits inference about a trend.

Each blind cell counts exact answers on 2 programs × 32 new inputs × 3 seeds, out of 192. Fit uses the same eight demonstrations per program, out of 48. Early tests 32 new inputs of the first experience per seed, out of 96.

| Task | Prior programs | 0 | 1 | 2 | 4 | 8 | Fit at 8 | Early |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Five digits | 0 | 2 | 1 | 0 | 4 | 4 | 43 | — |
| Five digits | 10 | 0 | 0 | 0 | 0 | 1 | 45 | 0 |
| Five digits | 25 | 0 | 0 | 1 | 0 | 1 | 42 | 0 |
| Five digits | 50 | 0 | 0 | 2 | 3 | 1 | 48 | 2 |
| Single position | 0 | 45 | 44 | 40 | 42 | 40 | 47 | — |
| Single position | 10 | 39 | 34 | 28 | 28 | 28 | 48 | 15 |
| Single position | 25 | 33 | 29 | 29 | 28 | 35 | 48 | 17 |
| Single position | 50 | 43 | 44 | 34 | 38 | 36 | 48 | 27 |
| Conditional | 0 | 14 | 26 | 23 | 23 | 27 | 10 | — |
| Conditional | 10 | 18 | 18 | 13 | 16 | 19 | 13 | 15 |
| Conditional | 25 | 21 | 26 | 23 | 23 | 26 | 29 | 14 |
| Conditional | 50 | 16 | 20 | 21 | 16 | 18 | 39 | 17 |
| Conditional, paged | 0 | 17 | 26 | 26 | 28 | 30 | 16 | — |
| Conditional, paged | 10 | 14 | 25 | 20 | 20 | 24 | 18 | 20 |
| Conditional, paged | 25 | 16 | 24 | 25 | 27 | 26 | 28 | 14 |
| Conditional, paged | 50 | 26 | 21 | 22 | 17 | 26 | 31 | 7 |

The five-digit model got just 0, 1 and 0 of 30 new inputs on its own training programs. It memorized demonstrations but failed to master the original task. In the paged conditional arm, fit rose from 16 to 31 of 48. The eight-example advantage over zero examples on unseen inputs shrank from 13 to 0 of 192. The first experience itself reached 10/96 on new inputs and 8/24 on its demonstrations. After 50 programs those scores were 7/96 and 2/24. Learning to fit examples became easier. Positive transfer to new inputs remains unproven.

### Training state and dispatch

`torchrun` partitions the packed token stream by rank. A global batch advances each cursor by the same amount, including across file boundaries. Per-rank random sampling is also available for smaller in-memory corpora. DDP delays gradient reduction until the final microbatch. Sequence and unit usage, balance biases and variance statistics are averaged after every microbatch. Each growth event rebuilds DDP and optimizer groups, preserves surviving moments and broadcasts the expanded or frozen model from rank zero.

The pretraining state has a separate atomic file from the portable checkpoint. It stores AdamW, scaler, scheduler position, model and frozen-page metadata, rank-specific RNGs, probe batches, losses, events and a data cursor. The reader rejects incompatible settings, vocabulary, world size or input hashes. Reproducible GPU restarts require `--deterministic` on both launches. The CUDA fallback for deterministic adaptive pooling uses the same integer window boundaries. Meta-training is a separate single-process stage.

Two Parquet sources produced 39 small shards for a seven-step restart test, with two expansions and two INT8 freezes. For each of single-GPU BF16 and two-rank CPU Gloo, the four-step interruption followed by three steps exactly matched the seven uninterrupted losses and all 179 state tensors on the paged test model. The two-rank CPU run processed 1,344 tokens at 107.2 tokens/s including startup in the timed trainer. The host had one GPU, so NCCL throughput and multi-GPU memory remain unmeasured.

The optional dispatch path sorts unit assignments once, buckets per-page occupancy, runs batched products with compact autocast inputs, vectorizes statistics and reduces selected span rows with weighted embedding bags. This still has host synchronization for bucket sizes and per-page loops. A grouped attention variant is restricted to compatible FP32 cases because grouped mixed precision changed discrete routing. `--balance-key-budget` charges each newly allocated page for its additional keys, reducing the nominal number of seats per step. With rank 12, 8 steps, 512 units per page and 80-dimensional keys it moves from 158 seats on three pages to 130 on eleven. Repeated selections, inactive seats and randomized depths can change measured activation.

The optional windowed attention uses causal tiles with earlier complete blocks summarized by mean keys and values. Blocks straddling a document boundary are excluded. The summary count grows with sequence length. At fixed block size the summary work is still quadratic at very long lengths. Timings below cover one FP16 attention operator, batch one, two documents, five timed forwards, including its inputs and parameters in peak allocations. The variant uses a window of 128 and block length 128.

| Length | Seed | Dense ms | Window + summaries ms | Dense MiB | Window + summaries MiB |
|---:|---:|---:|---:|---:|---:|
| 4096 | 42 | 2.376 | 2.864 | 118.9 | 65.5 |
| 4096 | 43 | 2.236 | 2.995 | 118.1 | 64.9 |
| 4096 | 44 | 2.136 | 2.641 | 118.9 | 66.2 |
| 8192 | 42 | 6.468 | 3.542 | 379.5 | 118.3 |
| 8192 | 43 | 5.788 | 3.020 | 378.7 | 116.8 |
| 8192 | 44 | 5.761 | 2.613 | 379.5 | 117.7 |

All three 4,096-token runs saved memory and took longer. All three 8,192-token runs saved memory and time. The model preset still defaults to 2,048 tokens. End-to-end long-context training and quality need separate measurements.

### Throughput and pretraining envelope

RTX 3080 Ti, PyTorch 2.13.0+cu132, 32,768 learned BPE entries, BF16 autocast, fused AdamW, activation checkpointing with segment length one. Timing includes sampling, forward, backward, statistics, clipping and optimizer steps. One warm-up update precedes five timed updates for the backbone endpoints and three for the other configurations. The independent CUDA reader scores four validation batches after training. The PPL values below diagnose very short runs. They use a different model, vocabulary and token budget from the joint experiments.

| Model | Pages | Steps × K | Batch × length | Allocated M | Active M | tok/s for 42 / 43 / 44 | Peak GiB for 42 / 43 / 44 | Cold PPL for 42 / 43 / 44 |
|---|---:|---|---|---:|---:|---|---|---|
| Backbone | 3 | 8 × 64 | 48 × 128 | 102.585 | 49.908 | 3345.3 / 3213.1 / 3361.9 | 6.508 / 6.393 / 6.455 | 3741.60 / 3311.03 / 3536.98 |
| Backbone | 3 | 16 × 32 | 48 × 128 | 102.585 | 49.908 | 1669.9 / 1617.4 / 1689.1 | 5.794 / 5.791 / 5.793 | 3477.11 / 3112.80 / 3471.50 |
| Backbone | 11 | 8 × 64 | 24 × 128 | 312.562 | 50.170 | 935.1 / 989.3 / 940.0 | 7.976 / 7.966 / 7.986 | 4416.37 / 4068.31 / 4354.31 |
| Paged phrases | 3 | 8 × 158 | 24 × 128 | 104.201 | 50.020 | 1552.1 / 1673.1 / 1612.3 | 6.704 / 6.623 / 6.621 | 6692.00 / 5860.94 / 6300.65 |
| Paged phrases | 11 | 8 × 130 | 10 × 128 | 312.867 | 49.919 | 377.4 / 425.4 / 435.4 | 7.273 / 7.269 / 7.285 | 7127.28 / 6095.26 / 6785.43 |

Logical activation counts use the first sampled sequence at initialization and include all scanned keys. A strong revisit penalty spreads work across the available seats. The 8-step backbone averaged 3,307 tokens/s, 5.70× the historical approximate 580, with a different batch and routing schedule. Its mean diagnostic PPL of 3,530 exceeded the 16-step mean of 3,354. The full paged configuration averaged 1,612 and 413 tokens/s at the endpoints. Eleven pages were initialized as fully occupied for this test. Growth, periodic saves and communication add costs during a real run.

The paired dispatch comparison below keeps batch 8, length 512, depth, seat count, optimizer, data and checkpointing fixed. Each cell gives eager → grouped. Ratios compare mean throughput within one depth.

| Seed | 8 steps tok/s | 8 steps GiB | 16 steps tok/s | 16 steps GiB |
|---:|---:|---:|---:|---:|
| 42 | 1655.2 → 2173.8 | 8.005 → 4.307 | 891.2 → 1041.2 | 6.847 → 4.252 |
| 43 | 1720.3 → 2070.8 | 8.431 → 4.306 | 1001.5 → 1035.6 | 6.820 → 4.252 |
| 44 | 1682.0 → 2106.6 | 8.165 → 4.319 | 957.0 → 1082.9 | 6.703 → 4.255 |

The isolated gains were 1.26× and 1.11×. The maximum initial FP32 logit gap for this paired test was 0.000905. At batch 48 and length 128 an unforced FP32 run on seed 43 at depth 16 differed by 0.007416, also observed between two eager runs. The reproducible probe enabled deterministic algorithms and the CUDA workspace setting for both implementations. At the two depths and three seeds its maximum FP32 gap was 0.00000286 and BF16 gap was zero. These are first-sequence forward checks. The non-deterministic path cannot promise a uniform 0.001 bound.

#### Eight-device planning assumptions

The estimate uses the complete paged model. At the observed three- and eleven-page endpoints, mean rates were 1,612.49 and 412.75 tokens/s. Assume equal token counts per page count, with seconds per token interpolated linearly. This gives 657.26 tokens/s per reference device. For a measured single-card speed ratio `s` and DDP efficiency `e`, divide tokens by `8 × 657.26 × s × e × 86400` to obtain days. The table uses an explicit reference case of `s = 1` and `e = 0.75`. There is no measured speed ratio for either proposed rental configuration. The second case assumes 1.5× single-card throughput at the same efficiency.

| Requested setup | Reference 3.3B / 10B days | At 1.5× 3.3B / 10B days | Estimated spare GiB per card |
|---|---|---|---:|
| 8 × RTX 5080, assumed 16 GiB each | 9.69 / 29.35 | 6.46 / 19.57 | 5.55 |
| 8 × RTX 4090, requested 48 GiB each | 9.69 / 29.35 | 6.46 / 19.57 | 37.55 |

The memory estimate subtracts 7.285 GiB measured peak, a 1.166 GiB allowance for one full FP32 gradient bucket set, and an assumed 2 GiB runtime reserve. It assumes the measured per-rank batches of 24 and 10 at length 128. Different sequence lengths, fragmentation, data stalls, collective workspaces, checkpoint overhead and the actual growth schedule can change these figures. A timed multi-GPU pilot on the chosen host is still needed before committing to a budget.

### Reproducing Sprint 5

The joint and skill trials below run on CPU. Speed, precision and direction benchmarks run on CUDA. Use training and validation Parquet splits under `work/wiki` as in section 10. Run commands from the repository root. Start a new output directory for each variant. `--enforce` makes the summary exit with an error if any threshold fails.

~~~bash
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for i in 42 43 44; do
  d=work/models/$i
  r=work/evaluation/$i
  mkdir -p "$d" "$r"
  for arm in static paged; do
    python -B scripts/bench_three_arm.py --joint-paged --balanced --decouple \
      --arm "$arm" --seed "$i" --device cpu --train-rows 30000 --out-dir "$d/base_$arm"
  done
  python -B -m scripts.refine_paged "$d/base_paged" "$d/refined" --seed "$i" --device cpu
  python -B -m scripts.joint_rehearsal "$d/base_static" "$d/control" "$r/rehearsal_static.json" \
    --seed "$i" --anneal --decouple --train-rows 30000 --device cpu
  python -B -m scripts.joint_rehearsal "$d/refined" "$d/prior" "$r/rehearsal.json" \
    --seed "$i" --anneal --decouple --train-rows 30000 --device cpu
  python -B -m scripts.refine_paged "$d/prior" "$d/paged" --address-only --steps 120 --seed "$i" --device cpu
  python -B -m scripts.bench_dialogue "$d" "$r/writer.json" --fit --align --vary-context --steps 1100 --seed "$i" --device cpu
  python -B -m scripts.bench_joint_eval "$d/control" "$r/wiki_static.json" --arm static --seed "$i" --device cpu
  python -B -m scripts.bench_joint_eval "$d/joint" "$r/wiki_paged.json" --arm paged --seed "$i" --device cpu
  python -B -m scripts.bench_paged "$d" "$r" --identity --tracks A --seed "$i" --device cpu
  python -B -m scripts.bench_dialogue "$d" "$r/dialogue.json" --seed "$i" --device cpu
  for mode in sequence position conditional; do
    python -B -m scripts.bench_skill_learning "$r/$mode.json" --mode "$mode" --seed "$i"
  done
  python -B -m scripts.bench_skill_learning "$r/conditional_paged.json" --mode conditional --paged --seed "$i"
done
python -B -m scripts.summarize_joint work/models work/evaluation work/evaluation work/joint.json --control-models work/models
python -B -m scripts.bench_span_index work/index.json
~~~

For the rate-matched `paired` run, add `--lexical` to both initial arms and use `--align --augment --steps 1200` for the writer. For `isolated`, add `--lexical`, keep the context variation writer and replace the two rehearsal `--decouple` flags with `--isolate-lexicon`. For the six-seed writer experiment, start with the original Sprint 4 final paged checkpoints, train only the writer using the command above and repeat the dialogue evaluation. For collisions, use the historical joint checkpoints before refitting the writer.

~~~bash
for i in 42 43 44; do
  for n in 36 50; do
    python -B -m scripts.bench_collisions "work/final/$i/joint" "work/collision-$i-$n.json" --seed "$i" --seats "$n"
  done
  common=(--seed "$i" --tokenizer work/wiki_tokenizer.json --cold --checkpoint --segment 1 --val-batches 4 --diverse)
  python -B -m scripts.bench_training "work/start-$i.json" "${common[@]}" --fast-only --batch-size 48 --depths 8 16
  python -B -m scripts.bench_training "work/end-$i.json" "${common[@]}" --fast-only --batch-size 24 --pages 11 --depths 8
  python -B -m scripts.bench_training "work/paged-$i.json" "${common[@]}" --fast-only --paged --batch-size 24 --depths 8 --repeats 3
  python -B -m scripts.bench_training "work/paged-end-$i.json" "${common[@]}" --fast-only --paged --pages 11 --batch-size 10 --depths 8 --repeats 3
  python -B -m scripts.bench_training "work/dispatch-$i.json" "${common[@]}" --batch-size 8 --seq-len 512 --depths 8 16 --repeats 3
done
for n in 8 16; do
  python -B -m scripts.probe_dispatch work/wiki_tokenizer.json "work/check-$n.json" --deterministic --depth "$n" --batch-size 48
done
~~~

The performance commands require a training-split byte BPE tokenizer with exactly 32,768 entries. It is separate from the 1,536-entry vocabulary of the joint model.

The final server run of `python -B -m pytest -q -p no:cacheprovider tests` passed all 117 tests in 146.50 seconds with one Starlette TestClient deprecation warning. The suite includes CPU, two-process Gloo and device-selected cases. Numeric thresholds in the empirical summary are separate from the implementation tests.

## 12. Post-Sprint-5 extensions and Adhara-EM

### 12.1 SFT, WSD schedule, FSDP, and `halt_head` training

- [train_sft](adhara_core/trainer.py) (`scripts/train_srg.py --stage sft`) masks prompts via `mask_assistant_targets()` so loss applies only to assistant replies and optional `<MEM>` thinking spans (`--think-loss-weight`, `--no-supervise-thinking`, `--fallback-unmarked-prose`).
- Both `train_with_expansion` and `train_sft` support `--lr-schedule cosine|wsd` (warmup-stable-decay with `--decay-steps`), `--halt-loss-weight` for supervising `halt_head`, `--resume-weights-only` for portable checkpoint warm-start, and multi-accelerator `--parallelism ddp|fsdp_zero2|fsdp_zero3` via [training_state.py](adhara_core/training_state.py) (wrapping `FullyShardedDataParallel` with `use_orig_params=True`, full-state checkpointing, and unwrap/rewrap across SSE growth). Covered by [tests/test_sft_fsdp_halt.py](tests/test_sft_fsdp_halt.py).

### 12.2 Local bifurcation and isolated skill updates

- [BifurcationChildren](adhara_core/bifurcation.py) stores flat local compute rows indexed by negative member IDs (preventing collisions with growing pages) and validates root/child ancestry before routing; checkpoints with local children export as `adhara_srg_v4`.
- [skill_location.py](adhara_core/skill_location.py), [skill_training.py](adhara_core/skill_training.py), and [skill_eval.py](adhara_core/skill_eval.py) implement training-only local split selection (`SkillData`, `SkillOptions`, `SkillPlan`), isolated low-rank/local-row updates (`LowRank`, `trainable`), and fresh-subprocess cold guarding (`cold_guard`). Covered by [tests/test_sprint6a.py](tests/test_sprint6a.py).

### 12.3 Text full-duplex and reserved voice hooks

- [adhara_core/duplex.py](adhara_core/duplex.py) introduces an opt-in dual-stream full-duplex layer (`SRGConfig.duplex_enabled=True`, default `duplex_tick_ms=80`) with zero-initialized `DuplexBridge` fusion into `AdharaSRG.forward_duplex()` so step-0 text logits and `verify_0.1b` default parameter counts remain unchanged when disabled.
- `DuplexBridge` predicts per-tick floor-control actions (`DuplexAction`: `LISTEN`, `SPEAK`, `BACKCHANNEL`, `YIELD`) while `DuplexSession` + `SentenceChunkedTextSink` handle incremental text streaming, instant TTS barge-in cancellation (`abort_tts`), and strict user-only online episodic writes on silence boundaries.
- `AudioCodebookBridge` (zero-initialized parallel multi-codebook residual bridge), `RawAudioFrameBridge` (Gemma-4 Unified style encoder-free 16 kHz raw PCM frame projector with zero-initialized residual output, `duplex_raw_audio_frame_samples`), and the `DuplexModalityCodec` protocol reserve both discrete-codec and encoder-free streaming voice interfaces without altering SRG or `DuplexSession`. Trained via `scripts/train_srg.py --stage duplex` and served over `POST /v1/duplex/tick` and `WS /ws/duplex`. Covered by [tests/test_srg_duplex.py](tests/test_srg_duplex.py) and [tests/test_srg_v4_upgrades.py](tests/test_srg_v4_upgrades.py).

### 12.4 Pragmatic `Adhara-EM` track and backbone plugins

- [adhara_em/](adhara_em/) grafts Adhara's continual-learning adapters onto frozen open-source MoE, dense CausalLM, or VLM backbones while keeping `transformers` imports strictly lazy inside `load_hf_base()`:
  - [adhara_em/backbones/](adhara_em/backbones/): `BackboneAdapter` (generic decoder-layer & pre-`lm_head` tap capture for Qwen3 / Qwen3.5 / LLaMA / Mistral / VLM text towers) and `Qwen4MoeBackboneAdapter` (handling Qwen4's 4-stream `mHC` residuals and FP8 MLP hooks), resolved via `resolve_backbone()` and extensible via `register_backbone()`.
  - [adhara_em/memory.py](adhara_em/memory.py): `SharedPagedMemoryBank` (strict occupied masking, dual-gate `write_beta`/`update_beta` overwrite routing, null-sink abstention, and optional coarse-to-fine dense-gated IDF token/bigram lexical reranking with hybrid pre-floor via `span_candidate_top_k` & `span_hybrid_lexical_weight` for 1K-slot capacity) and user-only `EMOnlineWriteHead`.
  - [adhara_em/bifurcation.py](adhara_em/bifurcation.py): zero-initialized `ResidualBifurcationAdapter` with conflict scoring and joint threshold calibration.
  - [config/em_presets/](config/em_presets/) & [scripts/train_adhara_em.py](scripts/train_adhara_em.py): declarative JSON configs (`35b_a3b_qwen4.json`, `4b_qwen3_1k_mem.json`, `4b_qwen35_1k_mem.json`), `--mode audit|write-head|span-router|skill-evolve|eval`, optional FIFO `--queue-size` (default `0`), `--update-weight`, `--repel-weight`, V4.4 query-as-negative write-gate supervision (`--query-neg-weight`), μ-orthogonal SVD semantic anchoring (`--sem-preserve-weight`, `--self-align-weight`), multi-view `group_key` collision masking, and `--feature-cache`. Covered by [tests/test_adhara_em.py](tests/test_adhara_em.py).

### 12.5 Isolated research records

- [docs/gwt_reuse_research.md](docs/gwt_reuse_research.md) archives four rounds of GWT/Eden reuse experiments (rehearsal, symbolic transfer, sparse/inheritance gates, and int8 delta packaging). None of these mechanisms earned inclusion in default training; [adhara_core/replay.py](adhara_core/replay.py) and `scripts/*gwt*` remain strictly isolated from `adhara_core/`, `adhara_em/`, and default training entrypoints under [tests/test_gwt_research_isolation.py](tests/test_gwt_research_isolation.py).

### 12.6 Adhara-SRG v4 L40S pretraining, kernel acceleration, and architectural upgrades

- **Zero-sync CUDA kernels (`adhara_core/kernels.py`)**: Lazily loads `triton` (zero-copy Gather-in-Kernel `UG`, single-kernel fused `SwiGLU + L2-Normalize + Gate` with analytic FP32-register backward, fused `V+E` Scatter-Add-in-Kernel with L2-resident FP32 atomic accumulation, `BLOCK_N=128` SM89 schedule with empty-unit `dW` skipping), PyTorch native CUTLASS `torch._grouped_mm`, `fla.ops.gated_delta_rule.chunk_gated_delta_rule` (`scale=1.0`, packed `cu_seqlens` document isolation), fused CUDA `F.rms_norm`, and memory-efficient chunked fused Linear Cross-Entropy + Z-Loss (`chunked_linear_ce_zloss`, shared by main head and `MultiTokenPredictor` when `return_logits=False`), with exact PyTorch fallbacks on CPU/deterministic runs. `PagedUnitPool` caches static mask/pair/writable-index metadata separately from `balance_bias`, uses `torch.bincount` + 16-bit radix sorting + narrow writable-subset `topk` + BF16 Tensor Core routing matmul, and `SequenceOpPool` adds BF16/FP16 grouped attention and zero-sync dense fast-path when `sparse_seq_dispatch=True`.
- **Elastic multi-GPU 24h resume (`adhara_core/training_state.py`, `adhara_core/trainer.py`, `scripts/launch_srg_elastic.sh`)**: `--elastic-resume` restores full AdamW optimizer state and global `TokenShards` cursors across changing GPU counts (e.g., 2 ↔ 3 ↔ 4 L40S) at fixed global batch size, permits extending or triggering decay on WSD schedules from the stable plateau, and pairs with `--max-wall-minutes` + `SIGUSR1`/`SIGTERM` graceful atomic checkpointing.
- **Huginn/LOOM sandwich, step conditioning, Block AttnRes, p-RoPE/V-Norm, MTP speculative drafting, MoR dynamic depth, and native EM episodic memory (`adhara_core/model.py`, `adhara_core/sequence_ops.py`, `adhara_core/episodic_memory.py`)**: Opt-in `prelude_ops` / `coda_ops` (`FixedStageOp`, zero forbidden `layers.`/`blocks.`/`.mlp.` keys), zero-initialized `input_injection` and per-step phase embeddings (`step_conditioning=True`: `step_embed` + `step_route_embed`), depth-wise Block Attention Residuals (`StepAttnRes`, `attn_res_enabled=True`, `attn_res_block_size=2`), Proportional M-RoPE (`rope_partial_factor=0.5`, trailing 50% NoPE) + parameter-free attention Value RMSNorm (`attn_v_norm=True`), lightweight shared-embedding Multi-Token Prediction (`MultiTokenPredictor`, `mtp_steps=1`, `mtp_loss_weight=0.3`) with exact lossless greedy speculative decoding (`speculative_draft()` / `generate_speculative()`), per-token MoR early exit with selective deeper-step unit/KV skipping (`mor_token_exit=True`), and `SRGEpisodicMemoryBank` (`--stage episodic`, dual `write_beta`/`update_beta` asymmetric thresholds `0.80`/`0.97` + coarse-to-fine IDF hybrid reranking + lossless consolidation). Language-balanced presets `adhara3_0.5b` / `srg_v4_0.5b` (`480.36M -> 791.86M`: `4+6+4` sandwich `82.26M`, `2A+2D` dynamic sequence routing `15.83M`, `rank=128` `2.08%`-density unit pool with `6.29M` shared / `6.49M` routed 50/50 per-step FFN, `49,152` vocab, `10.98M` MTP) and `srg_v4_1.5b` (`1427.59M -> 2203.70M`) are benchmarkable via `scripts/profile_srg_l40s.py` and covered by [tests/test_srg_v4_upgrades.py](tests/test_srg_v4_upgrades.py).
