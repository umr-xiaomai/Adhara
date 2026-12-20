# Project Adhara (`Adhara-SRG` — Self-Routing Graph)

[中文文档](README_ZH.md) | [Architecture Overview](ARCHITECTURE.md) | [Full Specification](docs/ADHARA_SRG_SPEC.md) | [Project History](docs/ADHARA_HISTORY_ZH.md)

**Adhara-SRG (v3.0)** is a pure-PyTorch, **layerless, self-routed, progressively expandable neural foundation architecture** built strictly from scratch — zero pretrained weights, zero external LLM libraries, zero first-party regular expressions, zero lookup tables, and zero dialogue-history cheating.

> Previous generations (`Adhara 2` and `Adhara 2.5`) are preserved permanently under git tags `v2`, `v2.5`, and branch `release/adhara2`.

## Core Innovations

1. **Zero Fixed Layer Stack (`SequenceOpPool` + `PagedUnitPool`)**: Exact M-RoPE causal attention operators (`LatentAttnOp`), linear chunkwise WY Gated DeltaNet operators (`DeltaRecurrentOp`), and thousands of paged compute units coexist inside one spherical `routing_state` space. All attention operators read from one compact per-step `SharedLatentKV` bus. Every active unit outputs both a residual update and a **transition projection (`E_i h_i`)** steering which operators and units fire on the next routing step.
2. **Non-Zero Base Capacity Scaling at Fixed Active Compute (`Subspace Split Expansion, SSE`)**: Base parameters grow seamlessly (`0.104B-A0.052B -> 0.314B-A0.052B` for verification; `10B-A3B -> 12B-A3B+` at cluster scale) by cloning trained non-zero weights from high-variance parent units into new pages under `Paired Exclusion`. Newborn units are 100% functional on Step 0, split shift approaches zero, and active compute per token stays invariant. Mature pages support `freeze_page_int8()` to drop optimizer states and cut storage >3×.
3. **Unified Dual-State Continual Learning**: No detached fast-weight sidecar. Locked foundation units (`lock_factor -> 1`) and online writable slots (`writable_mask=True`) share one `PagedUnitPool`. Ordinary user turns write into awakened writable slots via an end-conditioned multi-slot `OnlineSlotWriteHead` (background slot `m=0` absorbs hypotheticals/chatter; self-generated replies are never written). `OfflineConsolidator` performs targeted SSE overrides on conflicting locked units, sparse per-unit masked updates, in-place `promote_slots`, and atomic `RetentionGuard` rollback.

## Minimal Public Verification Preset (`verify_0.1b`)

| Stage | Pages (`512 units/page`) | Total Parameters | Active Unique / Token | 3080 Ti 12GB BF16 Peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| Initial Seed | 3 pages (1,536 units) | `102.58M` (`0.103B`) | `50.09M` (`0.050B`) | `4.20 GB` (`bs=2`) / `5.85 GB` (`bs=4`) |
| +1 SSE Page | 4 pages (2,048 units) | `128.83M` (`0.129B`) | `50.09M` (`0.050B`) | — |
| Target Grown Scale | 11 pages (5,632 units) | `312.56M` (`0.313B`) | `50.09M` (`0.050B`) | `9.44 GB` (all-train `bs=2`) / `10.41 GB` (8-page INT8-frozen `bs=4`) |

*Exact measurements on RTX 3080 Ti 12GB (`seq_len=512`). On held-out WikiText-103 (`1.23M` training tokens, shared `ByteBPE v2` `V=4096`, `d=256`, 8 steps/layers), `Adhara-SRG` (`5.10M` active) reached **`86.18` val PPL** vs `130.12` (matched-active Dense Transformer) and `133.64` (matched Layered Sparse MoE), with `E_i -> 0` ablation degrading PPL to `91.68` (`74.5%` routing path change) and live SSE `2 -> 4` page growth shifting val PPL by only `-0.054` / `+0.030`.*

## Quick Start

```bash
pip install -r requirements-dev.txt
python -B -m pytest -q tests
```

Run structural anatomy, transition-ablation (`E_i -> 0`), and dynamic routing topology audit:

```bash
python scripts/verify_audit.py --preset verify_0.1b
```

Run the 3-arm matched benchmark (`Adhara-SRG` vs `Dense Transformer` vs `Layered Sparse MoE`):

```bash
python scripts/bench_three_arm.py --steps 40
```

Launch progressive SSE pretraining (`0.104B-A0.052B -> 0.314B-A0.052B`):

```bash
bash scripts/run_0.1b_to_0.3b.sh /path/to/corpus /path/to/out_dir
```

## Non-Negotiable Firewalls

- **Zero External LLM / Tokenizer Libraries**: AST-verified (`tests/test_srg_core.py`).
- **Zero First-Party Regular Expressions**: Repo-wide check across Python, JS, HTML, Shell, and YAML (`tests/test_source_policy.py`).
- **Zero Layered Reskin Keys**: Verified by `anatomy_report()` (`0` `layers.*`, `blocks.*`, `.mlp.`, or `.moe.gate` keys).
- **Portable Pure-Weight Reload**: Exported checkpoints contain only `model.pt`, `config.json`, and `tokenizer.json`, verified in isolated fresh subprocesses with zero dialogue history.
