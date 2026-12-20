# Adhara-SRG Architecture Overview

> Complete mathematical specification: [docs/ADHARA_SRG_SPEC.md](docs/ADHARA_SRG_SPEC.md)

## Replacing the Rigid Transformer Stack

Traditional LLMs and layered MoEs lock execution into a sequential layer stack (`Layer 0 -> ... -> Layer L-1`) with static attention placement and fixed total capacity. **`Adhara-SRG` (Self-Routing Graph)** removes the layer stack altogether and replaces it with one unified self-routed compute graph:

| Component | File | Role |
| --- | --- | --- |
| `SRGConfig` | [neural/config.py](neural/config.py) | Architecture presets (`tiny`, `small`, `verify_0.1b`, `scale_10b`) & exact parameter accounting |
| `SequenceOpPool` | [neural/sequence_ops.py](neural/sequence_ops.py) | Layerless `LatentAttnOp` (M-RoPE causal attention) + `DeltaRecurrentOp` (chunkwise WY Gated DeltaNet) sharing per-step `SharedLatentKV` |
| `PagedUnitPool` | [neural/unit_pool.py](neural/unit_pool.py) | Contiguous `UnitPage` storage, state-transition routing (`E_i`), `Subspace Split Expansion (SSE)` with `Paired Exclusion`, Dual-State `writable_mask`/`lock_factor`, `Page INT8 Freeze` |
| `AdharaSRG` | [neural/model.py](neural/model.py) | Dynamic routing-step loop, `OnlineSlotWriteHead` (end-conditioned multi-slot + background slot `m=0`), history-free decoding, portable pure-weight checkpoint I/O |
| `OfflineConsolidator` | [neural/consolidator.py](neural/consolidator.py) | Targeted SSE overrides on conflicting locked units, per-unit zero-masked local updates, in-place `promote_slots`, atomic `RetentionGuard` rollback |
| `train_with_expansion` | [neural/trainer.py](neural/trainer.py) | Progressive SSE pretraining (`0.104B-A0.052B -> 0.314B-A0.052B`) + end-to-end dual-state episodic correction meta-training |
| `audit` & `baselines` | [neural/audit.py](neural/audit.py), [neural/baselines.py](neural/baselines.py) | State-dict anatomy check, `transition_ablation_report` (`E_i -> 0`), routing topology export, isolated cold-subprocess evaluator, 3-arm baselines |

## Key Properties

1. **Autonomous Operator & Unit Self-Routing**: Both sequence operators (`SequenceOpPool`) and paged compute units (`PagedUnitPool`) are routed by a shared spherical `routing_state` $r^{(s)}$ steered by active transition projections $E_i h_i$, with `Revisit Damping` preventing trivial single-step loops while allowing multi-step revisits.
2. **Non-Zero Capacity Expansion at Fixed Active Compute**: `Subspace Split Expansion (SSE)` clones full trained weights of high-variance parent units into new pages and bisects their routing cones under `Paired Exclusion`, tripling base capacity (`0.104B -> 0.314B`) with zero increase in active parameters per token.
3. **Single-Pool Dual-State Continual Updates**: Online dialogue updates only `writable_mask` slots inside `PagedUnitPool` (strictly ignoring model replies); `OfflineConsolidator` promotes validated updates in place and applies targeted SSE to prevent old-error resurfacing after clearing writable slots.
4. **Strict Verification Firewalls**: Zero pretrained weights, zero external LLM libraries, zero first-party regular expressions (`tests/test_source_policy.py`), zero embedded JSON rule/knowledge tables, and history-free inference by default.
