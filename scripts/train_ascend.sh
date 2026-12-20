#!/usr/bin/env bash
# ==============================================================================
# Adhara2 — Universal Huawei Ascend 910A (FP16 32G) & 910B (BF16 64G)
# Single-Card & Multi-Card HCCL DDP Training Runner (ModelArts 24h Auto-Resume Safe)
# Image: pytorch_2.1.0-cann_8.0.0-py_3.10-euler_2.10.11-snt9
#
# Auto-detects NPU count, BF16 support (910B vs 910PremiumA/910A), and HBM size:
#   - Ascend 910PremiumA/910A (32GB HBM, FP16, ¥12/h, verified 10,933 tok/s @ mid 386M):
#       micro_bs=16, grad_accum=4 (65,536 tok/step), chunk=512, --grad-checkpoint, --dtype fp16
#       BUDGET_TIER=1400 (default): 46k S1 + 20k S2 = 4.32B pure tokens (~110h ≈ ¥1,320, keeps ~¥680!)
#       BUDGET_TIER=1000          : 35k S1 + 15k S2 = 3.28B pure tokens (~83h  ≈ ¥996)
#       BUDGET_TIER=600           : 20k S1 + 10k S2 = 1.97B pure tokens (~50h  ≈ ¥600)
#   - Ascend 910B (64GB HBM, BF16, ¥16/h per card):
#       micro_bs=8, global=128 seqs (131,072 tok/step), chunk=256, no ckpt, --dtype bf16
#       BUDGET_TIER=1400 (default): 30k S1 + 15k S2 = 5.90B pure tokens (~21h on 4*910B ≈ ¥1,380)
#
# ModelArts 24h Auto-Stop Safe:
#   Every 500 steps (~50 min), checkpoints persist to /home/ma-user/work.
#   After a 24h stop, simply re-run this exact script: it computes remaining steps & smooth
#   cosine LR continuation automatically from meta.json with zero wasted compute!
# ==============================================================================
set -euo pipefail

# Always load Huawei CANN environment cleanly in non-interactive/nohup shells
if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
    set +u
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    set -u
fi

REPO_DIR="${ADHARA_REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [ -x "/home/ma-user/anaconda3/envs/PyTorch-2.1.0/bin/python3" ]; then
    DEFAULT_PY="/home/ma-user/anaconda3/envs/PyTorch-2.1.0/bin/python3"
else
    DEFAULT_PY="$(command -v python3 || command -v python)"
fi
PY="${ADHARA_PYTHON:-$DEFAULT_PY}"
TORCHRUN="${ADHARA_TORCHRUN:-$(dirname "$PY")/torchrun}"
if [ ! -x "$TORCHRUN" ]; then
    TORCHRUN="$PY -m torch.distributed.run"
fi

if [ -d "/home/ma-user/work" ]; then
    DEFAULT_WORK="/home/ma-user/work/adhara2"
else
    DEFAULT_WORK="/workspace/adhara2"
fi
WORK_DIR="${ADHARA_WORK_DIR:-$DEFAULT_WORK}"
MODEL_PRESET="${MODEL_PRESET:-mid}"
SOUL_DIR="${ADHARA_SOUL_DIR:-$WORK_DIR/souls/adhara2_${MODEL_PRESET}}"
CORPORA_DIR="${ADHARA_CORPORA_DIR:-$WORK_DIR/corpora}"
BUDGET_TIER="${BUDGET_TIER:-1500}"
WORKERS="${ADHARA_WORKERS:-24}"
MASTER_PORT="${MASTER_PORT:-29501}"

export PYTHONPATH="$REPO_DIR"
export ADHARA_CORPORA_DIR="$CORPORA_DIR"
export HCCL_CONNECT_TIMEOUT="1800"
export HCCL_EXEC_TIMEOUT="1800"
export TASK_QUEUE_ENABLE="1"
export COMBINED_ENABLE="1"
export TOKENIZERS_PARALLELISM="false"

STAGE1_CORPUS="$CORPORA_DIR/stage1_fluency_multiturn.jsonl"
STAGE2_CORPUS="$CORPORA_DIR/stage2_logic_street_smart.jsonl"
PREF_PAIRS="${ADHARA_PREF_PAIRS:-$CORPORA_DIR/preference_logic_pairs.jsonl}"

cd "$REPO_DIR"
mkdir -p "$SOUL_DIR" "$CORPORA_DIR"

# Probe live Ascend hardware capabilities (NPU count, chip name, BF16 support, HBM GB)
read -r NPU_COUNT IS_BF16 HBM_GB CHIP_NAME <<EOF
$($PY -c "
import torch, torch_npu
cnt = torch.npu.device_count()
bf16 = 1 if (hasattr(torch.npu, 'is_bf16_supported') and torch.npu.is_bf16_supported()) else 0
hbm = int(torch.npu.get_device_properties(0).total_memory // (1024**3)) if cnt > 0 else 0
name = str(torch.npu.get_device_name(0)).replace(' ', '_') if cnt > 0 else 'none'
print(cnt, bf16, hbm, name)
")
EOF

if [ "$NPU_COUNT" -lt 1 ]; then
    echo "[ERR] No Ascend NPU detected!"
    exit 1
fi

EXTRA_CKPT_ARGS=()
SEQ_LEN=1024
if [ "$IS_BF16" = "1" ] && [ "$HBM_GB" -ge 56 ]; then
    DTYPE="bf16"
    if [ "$MODEL_PRESET" = "pro" ]; then
        # Ascend 910B (64 GB HBM, BF16) + pro (766M, 20L, d=1536, seq_len=2048 long context!)
        # Global batch = 64 seqs x 2048 = 131,072 tok/step (~30GB/64GB HBM with grad-ckpt)
        SEQ_LEN=2048
        MICRO_BS=8
        TOTAL_SEQS=64
        CHUNK_SIZE=512
        EXTRA_CKPT_ARGS=(--grad-checkpoint)
        S1_LR="3.0e-4"
        S1_MIN_LR="4.0e-5"
        S1_WARMUP=600
        S2_LR="5.0e-5"
        S2_MIN_LR="6.0e-6"
        S2_WARMUP=150
        if [ "$BUDGET_TIER" = "1000" ] || [ "$BUDGET_TIER" = "900" ]; then
            STAGE1_STEPS=16000   # ~2.10B tokens
            STAGE2_STEPS=8000    # ~1.05B tokens
        elif [ "$BUDGET_TIER" = "1800" ] || [ "$BUDGET_TIER" = "1900" ]; then
            STAGE1_STEPS=30000   # ~3.93B tokens
            STAGE2_STEPS=13000   # ~1.70B tokens (5.64B total)
        else
            # Default BUDGET_TIER=1500 (~4.59B pure tokens @ seq_len=2048, keeps ~¥500 reserve)
            STAGE1_STEPS=24000   # ~3.15B tokens
            STAGE2_STEPS=11000   # ~1.44B tokens
        fi
    else
        # Ascend 910B (64 GB HBM, BF16) + mid (407M, 20L, d=1024): micro_bs=8, global=128 seqs (131,072 tok/step)
        SEQ_LEN=1024
        MICRO_BS=8
        TOTAL_SEQS=128
        CHUNK_SIZE=256
        S1_LR="4.0e-4"
        S1_MIN_LR="6.0e-5"
        S1_WARMUP=500
        S2_LR="6.0e-5"
        S2_MIN_LR="8.0e-6"
        S2_WARMUP=150
        if [ "$BUDGET_TIER" = "600" ] || [ "$BUDGET_TIER" = "500" ]; then
            STAGE1_STEPS=12000
            STAGE2_STEPS=6000
        elif [ "$BUDGET_TIER" = "1000" ] || [ "$BUDGET_TIER" = "900" ]; then
            STAGE1_STEPS=22000
            STAGE2_STEPS=11000
        else
            STAGE1_STEPS=40000   # ~5.24B tokens
            STAGE2_STEPS=18000   # ~2.36B tokens (7.60B total, Chinchilla saturated!)
        fi
    fi
else
    # Ascend 910PremiumA / 910A (32 GB HBM, FP16): Cube-aligned bs=16, global=64 seqs (65,536 tok/step)
    DTYPE="fp16"
    SEQ_LEN=1024
    MICRO_BS=16
    TOTAL_SEQS=64
    CHUNK_SIZE=512
    EXTRA_CKPT_ARGS=(--grad-checkpoint)
    S1_LR="3.5e-4"
    S1_MIN_LR="5.0e-5"
    S1_WARMUP=800
    S2_LR="${ADHARA_S2_LR:-3.0e-5}"
    S2_MIN_LR="${ADHARA_S2_MIN_LR:-5.0e-6}"
    S2_WARMUP=300
    if [ "$BUDGET_TIER" = "600" ] || [ "$BUDGET_TIER" = "500" ]; then
        STAGE1_STEPS=20000
        STAGE2_STEPS=10000
    elif [ "$BUDGET_TIER" = "1000" ] || [ "$BUDGET_TIER" = "900" ]; then
        STAGE1_STEPS=35000
        STAGE2_STEPS=15000
    else
        STAGE1_STEPS=46000
        STAGE2_STEPS=20000
    fi
fi

STAGE1_STEPS="${ADHARA_STAGE1_STEPS:-$STAGE1_STEPS}"
STAGE2_STEPS="${ADHARA_STAGE2_STEPS:-$STAGE2_STEPS}"

GRAD_ACCUM=$(( TOTAL_SEQS / (MICRO_BS * NPU_COUNT) ))
if [ "$GRAD_ACCUM" -lt 1 ]; then
    GRAD_ACCUM=1
fi

echo "[$(date -Is)] ==============================================================="
echo "[$(date -Is)] Adhara2 — Huawei Ascend Training Runner"
echo "[$(date -Is)] Chip=$CHIP_NAME | NPUs=$NPU_COUNT | HBM=${HBM_GB}GB | preset=$MODEL_PRESET | seq=$SEQ_LEN | dtype=$DTYPE | chunk=$CHUNK_SIZE"
echo "[$(date -Is)] micro_bs=$MICRO_BS | grad_accum=$GRAD_ACCUM | BUDGET_TIER=¥$BUDGET_TIER"
echo "[$(date -Is)] STAGE1_STEPS=$STAGE1_STEPS | STAGE2_STEPS=$STAGE2_STEPS | SOUL=$SOUL_DIR"
echo "[$(date -Is)] ==============================================================="
npu-smi info || true

# Reuse pre-trained local 32k scratch ByteBPE tokenizer and auto-decompress .jsonl.gz if uploaded
if [ ! -f "$SOUL_DIR/tokenizer.json" ] && [ -f "$CORPORA_DIR/tokenizer.json" ]; then
    cp "$CORPORA_DIR/tokenizer.json" "$SOUL_DIR/tokenizer.json"
    echo "[$(date -Is)] Reusing pre-trained 32k scratch ByteBPE tokenizer.json!"
fi
for base in "stage1_fluency_multiturn" "stage2_logic_street_smart"; do
    if [ ! -f "$CORPORA_DIR/${base}.jsonl" ] && [ -f "$CORPORA_DIR/${base}.jsonl.gz" ]; then
        echo "[$(date -Is)] Decompressing pre-cleaned ${base}.jsonl.gz..."
        gzip -dc "$CORPORA_DIR/${base}.jsonl.gz" > "$CORPORA_DIR/${base}.jsonl.tmp"
        mv "$CORPORA_DIR/${base}.jsonl.tmp" "$CORPORA_DIR/${base}.jsonl"
    fi
done

# Build corpora if not already assembled
if [ ! -f "$STAGE1_CORPUS" ] || [ ! -f "$STAGE2_CORPUS" ]; then
    echo "[$(date -Is)] Corpora missing—building pure language-logic corpora now..."
    $PY "$REPO_DIR/scripts/build_corpus.py"
fi

get_done_steps() {
    $PY - "$SOUL_DIR/meta.json" << 'EOF'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1])
if not p.is_file():
    print(0)
else:
    try:
        print(int(json.loads(p.read_text(encoding="utf-8")).get("train_steps", 0)))
    except Exception:
        print(0)
EOF
}

calc_resume_lr() {
    # Args: done_in_stage total_stage_steps warmup max_lr min_lr
    $PY - "$1" "$2" "$3" "$4" "$5" << 'EOF'
import math, sys
done, total, warmup = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
max_lr, min_lr = float(sys.argv[4]), float(sys.argv[5])
if done <= 0:
    print(f"{max_lr:.6e}", warmup)
elif done < warmup:
    print(f"{max_lr:.6e}", max(20, warmup - done))
else:
    prog = min(1.0, float(done - warmup) / float(max(1, total - warmup)))
    cur = min_lr + 0.5 * (1.0 + math.cos(math.pi * prog)) * (max_lr - min_lr)
    print(f"{cur:.6e}", 50)
EOF
}

run_ddp() {
    if [ "$NPU_COUNT" -gt 1 ]; then
        $TORCHRUN --standalone --nproc_per_node="$NPU_COUNT" --master_port="$MASTER_PORT" -m neural.trainer "$@"
    else
        $PY -m neural.trainer "$@"
    fi
}

# 1. STAGE 1: 20L `mid` (386M) Fluency & Long Multi-Turn Backbone (seq_len=1024)
if [ ! -f "$SOUL_DIR/.stage1_done" ]; then
    DONE_S1=$(get_done_steps)
    REM_S1=$(( STAGE1_STEPS - DONE_S1 ))
    if [ "$REM_S1" -gt 0 ]; then
        read -r EFF_LR EFF_WARMUP <<< "$(calc_resume_lr "$DONE_S1" "$STAGE1_STEPS" "$S1_WARMUP" "$S1_LR" "$S1_MIN_LR")"
        echo "[$(date -Is)] === STAGE 1 ($CHIP_NAME): 20L $MODEL_PRESET Fluency & Multi-Turn (done=$DONE_S1, rem=$REM_S1, lr=$EFF_LR) ==="
        run_ddp \
            --corpus "$STAGE1_CORPUS" \
            --soul-dir "$SOUL_DIR" \
            --preset "$MODEL_PRESET" \
            --vocab-size 32768 \
            --memory-chunk-size "$CHUNK_SIZE" \
            --steps "$REM_S1" \
            --batch-size "$MICRO_BS" \
            --grad-accum "$GRAD_ACCUM" \
            --seq-len "$SEQ_LEN" \
            --lr "$EFF_LR" \
            --min-lr "$S1_MIN_LR" \
            --warmup-steps "$EFF_WARMUP" \
            --save-every 500 \
            --log-every 50 \
            --num-workers "$WORKERS" \
            --device npu \
            --dtype "$DTYPE" \
            ${EXTRA_CKPT_ARGS[@]+"${EXTRA_CKPT_ARGS[@]}"} \
            --eval-prompt "${ADHARA_EVAL_PROMPT:-}" \
            --eval-think
    fi

    echo "[$(date -Is)] Backing up Stage 1 soul checkpoint..."
    rm -rf "${SOUL_DIR}_stage1_backup"
    mkdir -p "${SOUL_DIR}_stage1_backup"
    cp "$SOUL_DIR/soul.pt" "$SOUL_DIR/config.json" "$SOUL_DIR/tokenizer.json" "$SOUL_DIR/meta.json" "${SOUL_DIR}_stage1_backup/"
    touch "$SOUL_DIR/.stage1_done"
    get_done_steps > "$SOUL_DIR/.stage1_end_step"
fi

# 2. STAGE 2: Deep <MEM> Logic, Flawed-Premise Catching, 4-10 Turn Context, Active Learning
if [ ! -f "$SOUL_DIR/.stage2_done" ]; then
    S1_END=$(cat "$SOUL_DIR/.stage1_end_step" 2>/dev/null || echo "$STAGE1_STEPS")
    DONE_TOTAL=$(get_done_steps)
    DONE_S2=$(( DONE_TOTAL - S1_END ))
    if [ "$DONE_S2" -lt 0 ]; then DONE_S2=0; fi
    REM_S2=$(( STAGE2_STEPS - DONE_S2 ))
    REBUILD_ARGS=()
    if [ "$DONE_S2" -eq 0 ] && [ "${ADHARA_SKIP_REBUILD:-0}" != "1" ]; then
        REBUILD_ARGS=(--rebuild-cache)
    fi
    if [ "$REM_S2" -gt 0 ]; then
        read -r EFF_LR2 EFF_WARMUP2 <<< "$(calc_resume_lr "$DONE_S2" "$STAGE2_STEPS" "$S2_WARMUP" "$S2_LR" "$S2_MIN_LR")"
        echo "[$(date -Is)] === STAGE 2 ($CHIP_NAME): Deep <MEM> Logic & Street-Smart (done=$DONE_S2, rem=$REM_S2, lr=$EFF_LR2) ==="
        # Counterfactual memory auxiliary loss. ADHARA_RECALL_EVERY=0 disables it.
        run_ddp \
            --corpus "$STAGE2_CORPUS" \
            --recall-every "${ADHARA_RECALL_EVERY:-8}" \
            --transfer-every "${ADHARA_TRANSFER_EVERY:-32}" \
            --recall-weight "${ADHARA_RECALL_WEIGHT:-0.1}" \
            --soul-dir "$SOUL_DIR" \
            --memory-chunk-size "$CHUNK_SIZE" \
            --steps "$REM_S2" \
            --batch-size "$MICRO_BS" \
            --grad-accum "$GRAD_ACCUM" \
            --seq-len "$SEQ_LEN" \
            --lr "$EFF_LR2" \
            --min-lr "$S2_MIN_LR" \
            --warmup-steps "$EFF_WARMUP2" \
            --save-every 500 \
            --log-every 50 \
            --num-workers "$WORKERS" \
            ${REBUILD_ARGS[@]+"${REBUILD_ARGS[@]}"} \
            --patience "${ADHARA_S2_PATIENCE:-60}" \
            --min-val-delta "${ADHARA_S2_MIN_VAL_DELTA:-0.0005}" \
            --device npu \
            --dtype "$DTYPE" \
            ${EXTRA_CKPT_ARGS[@]+"${EXTRA_CKPT_ARGS[@]}"} \
            --eval-prompt "${ADHARA_EVAL_PROMPT:-}" \
            --eval-think
    fi

    echo "[$(date -Is)] Backing up Stage 2 soul checkpoint..."
    rm -rf "${SOUL_DIR}_stage2_backup"
    mkdir -p "${SOUL_DIR}_stage2_backup"
    cp "$SOUL_DIR/soul.pt" "$SOUL_DIR/config.json" "$SOUL_DIR/tokenizer.json" "$SOUL_DIR/meta.json" "${SOUL_DIR}_stage2_backup/"
    touch "$SOUL_DIR/.stage2_done"
fi

# 3. STAGE 3: Reference-Free SimPO/ORPO Logic & Honesty Preference Alignment (single NPU, ~5 min)
if [ ! -f "$SOUL_DIR/.stage3_done" ] && [ -f "$PREF_PAIRS" ]; then
    echo "[$(date -Is)] === STAGE 3 ($CHIP_NAME): Logic, Premise-Catching & Honesty Preference Alignment ==="
    $PY -m neural.preference \
        --pairs "$PREF_PAIRS" \
        --soul-dir "$SOUL_DIR" \
        --epochs "${ADHARA_S3_EPOCHS:-4}" \
        --lr 1.5e-5 \
        --min-lr 2e-6 \
        --beta 2.0 \
        --gamma 0.5 \
        --pref-weight 1.0 \
        --sft-weight 0.6 \
        --grad-accum 4 \
        --device npu \
        --dtype "$DTYPE"
    touch "$SOUL_DIR/.stage3_done"
fi

echo "[$(date -Is)] ==============================================================="
echo "[$(date -Is)] ALL HUAWEI ASCEND STAGES COMPLETE!"
echo "[$(date -Is)] Finished standard PyTorch soul saved at: $SOUL_DIR/soul.pt"
echo "[$(date -Is)] IMPORTANT: Stop this ModelArts instance NOW to stop NPU billing!"
echo "[$(date -Is)] You can copy $SOUL_DIR directly to any NVIDIA GPU / Tesla P40 / CPU."
echo "[$(date -Is)] ==============================================================="
