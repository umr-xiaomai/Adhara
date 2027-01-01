#!/usr/bin/env bash
# Elastic 2 / 3 / 4-GPU launcher for 24h Slurm pretraining of Adhara-SRG v4.
# Keeps global batch size constant across GPU counts by adjusting --grad-accum
# from GLOBAL_MICROBATCHES (default 24, evenly divisible by 1, 2, 3, 4, 6, 8).
#
# Example (2-4x L40S 0.5B):
#   PRESET=adhara3.1_0.5b SHARDS_GLOB="work/packed/*.u16.bin" \
#   TOKENIZER=work/packed/tokenizer.json OUT_DIR=work/adhara31_05b \
#   bash scripts/launch_srg_elastic.sh
#
# Example (8x H100 8B-A1B with FSDP Zero2/Zero3):
#   PRESET=adhara3.1_8b_a1b PARALLELISM=fsdp_zero2 GLOBAL_MICROBATCHES=64 \
#   MICRO_BATCH=2 SEQ_LEN=2048 LR=2e-4 MIN_LR=2e-5 \
#   SHARDS_GLOB="work/packed/*.u16.bin" TOKENIZER=work/packed/tokenizer.json \
#   OUT_DIR=work/adhara31_8b_a1b bash scripts/launch_srg_elastic.sh

set -euo pipefail

PRESET="${PRESET:-srg_v4_0.5b}"
SHARDS_GLOB="${SHARDS_GLOB:-work/packed/*.bin}"
TOKENIZER="${TOKENIZER:-work/packed/tokenizer.json}"
OUT_DIR="${OUT_DIR:-work/srg_v4_run}"
STATE_FILE="${STATE_FILE:-${OUT_DIR}_state/training.pt}"
PARALLELISM="${PARALLELISM:-ddp}"
KERNEL_BACKEND="${KERNEL_BACKEND:-auto}"

GLOBAL_MICROBATCHES="${GLOBAL_MICROBATCHES:-24}"
MICRO_BATCH="${MICRO_BATCH:-4}"
SEQ_LEN="${SEQ_LEN:-2048}"
STEPS="${STEPS:-100000}"
DECAY_STEPS="${DECAY_STEPS:-10000}"
WARMUP_STEPS="${WARMUP_STEPS:-500}"
LR="${LR:-3e-4}"
MIN_LR="${MIN_LR:-3e-5}"
SAVE_EVERY="${SAVE_EVERY:-200}"
MAX_WALL_MINUTES="${MAX_WALL_MINUTES:-1380}"
HALT_LOSS_WEIGHT="${HALT_LOSS_WEIGHT:-0.1}"

if [ -n "${NGPUS:-}" ]; then
  GPU_COUNT="${NGPUS}"
else
  GPU_COUNT="$(python3 -c 'import torch; print(max(1, torch.cuda.device_count()))')"
fi

if [ $((GLOBAL_MICROBATCHES % GPU_COUNT)) -ne 0 ]; then
  echo "ERROR: GLOBAL_MICROBATCHES (${GLOBAL_MICROBATCHES}) must be divisible by GPU_COUNT (${GPU_COUNT})" >&2
  exit 1
fi
GRAD_ACCUM=$((GLOBAL_MICROBATCHES / GPU_COUNT))

mkdir -p "$(dirname "${STATE_FILE}")" "$(dirname "${OUT_DIR}")"

# Expand shard list safely into array
SHARD_FILES=( ${SHARDS_GLOB} )
if [ ${#SHARD_FILES[@]} -eq 0 ] || [ ! -f "${SHARD_FILES[0]}" ]; then
  echo "ERROR: no shard files found matching ${SHARDS_GLOB}" >&2
  exit 1
fi

EXTRA_ARGS=()
if [ -f "${STATE_FILE}" ]; then
  echo "[launch_srg_elastic] Resuming seamlessly from ${STATE_FILE} on ${GPU_COUNT} GPUs (grad_accum=${GRAD_ACCUM})"
  EXTRA_ARGS+=( --resume "${STATE_FILE}" --elastic-resume )
else
  echo "[launch_srg_elastic] Starting fresh ${PRESET} run on ${GPU_COUNT} GPUs (grad_accum=${GRAD_ACCUM})"
fi

if [ "${GPU_COUNT}" -gt 1 ]; then
  LAUNCHER=( torchrun --standalone --nproc-per-node="${GPU_COUNT}" )
else
  LAUNCHER=( python3 -B )
fi

exec "${LAUNCHER[@]}" scripts/train_srg.py \
  --stage pretrain \
  --preset "${PRESET}" \
  --shards "${SHARD_FILES[@]}" \
  --tokenizer "${TOKENIZER}" \
  --device cuda \
  --dtype bf16 \
  --parallelism "${PARALLELISM}" \
  --kernel-backend "${KERNEL_BACKEND}" \
  --fast-dispatch \
  --grad-ckpt \
  --batch-size "${MICRO_BATCH}" \
  --grad-accum "${GRAD_ACCUM}" \
  --seq-len "${SEQ_LEN}" \
  --steps "${STEPS}" \
  --lr-schedule wsd \
  --warmup-steps "${WARMUP_STEPS}" \
  --decay-steps "${DECAY_STEPS}" \
  --lr "${LR}" \
  --min-lr "${MIN_LR}" \
  --halt-loss-weight "${HALT_LOSS_WEIGHT}" \
  --training-state "${STATE_FILE}" \
  --save-every "${SAVE_EVERY}" \
  --max-wall-minutes "${MAX_WALL_MINUTES}" \
  --out-dir "${OUT_DIR}" \
  "${EXTRA_ARGS[@]}"
