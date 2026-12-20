#!/usr/bin/env bash
set -euo pipefail

CORPUS_DIR="${1:?Usage: bash scripts/run_0.1b_to_0.3b.sh <corpus_dir> <out_dir>}"
OUT_DIR="${2:?Usage: bash scripts/run_0.1b_to_0.3b.sh <corpus_dir> <out_dir>}"

# Schedule eight growth attempts with an 11-page cap. Eligibility determines actual growth.
python scripts/train_srg.py \
  --preset verify_0.1b \
  --stage all --meta-steps 8 \
  --corpus "${CORPUS_DIR}" \
  --out-dir "${OUT_DIR}" \
  --steps 20000 \
  --batch-size 4 \
  --grad-accum 8 \
  --seq-len 1024 \
  --lr 3e-4 \
  --expansion-steps "2000,4000,6000,8000,10000,12000,14000,16000" \
  --grad-ckpt

python scripts/verify_audit.py --model-dir "${OUT_DIR}"
