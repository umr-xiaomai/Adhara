# Adhara-SRG architecture

[English](README.md) · [中文](README_ZH.md) · [Contributing](CONTRIBUTING.md)

## 1. Execution and state

[AdharaSRG](adhara_core/model.py) reuses the same sequence operators and paged compute units over multiple routing steps. A token carries a hidden vector and a normalized routing vector. Every step selects sequence operators, then compute units. The selected units emit residual content updates and routing transitions. Both paths influence the next step.

- [SequenceOpPool](adhara_core/sequence_ops.py) shares a latent KV projection within a routing step. Causal attention uses M-RoPE. Gated DeltaNet uses a recurrent state and short convolution. Packed documents use `<BOS>` boundaries. Decode retains per-step attention and recurrent states within one generation.
- [PagedUnitPool](adhara_core/unit_pool.py) uses normalized SwiGLU activations. It gathers selected weights by page and groups tokens by unit. Each unit contains a routing key, `U/G` inputs, a content matrix `V` and a routing matrix `E`. Paired units compete for a seat until their keys diverge. The output gate normalizes over the chosen units.
- [Audit](adhara_core/audit.py) records selected operator and unit IDs. `ablate_transitions=True` disables both unit and sequence transitions. The reported change rate compares ranked positions and can include reordering.
- [Runtime](adhara_core/serve.py) accepts one user message. The write head sees user tokens only. A permitted candidate updates `k_in`, `V` and `E` after generation. The request cannot enable writes on an untrained runtime. The CLI operator can set `--force-online-write`. Training metadata defaults to false for older checkpoints.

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
