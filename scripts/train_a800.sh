#!/usr/bin/env bash
# ==============================================================================
# Adhara2 — 140-Hour Single NVIDIA A800 / A100 (80 GB) Flagship Runner
# Supports:
#   MODEL_PRESET=1b  (~1.06B live params, 22L, d=1792, head_dim=128 FA2, seq=2048 -> ~10B pure tokens)
#   MODEL_PRESET=pro (~766M  live params, 20L, d=1536, head_dim=96  FA2, seq=2048 -> ~12.5B pure tokens)
#
# Full automation:
#   Live Web Dashboard (port 6006: /, /brain, /chat) -> Stage 1 (Fluency & Long Context)
#   -> Stage 1 Backup -> Stage 2 (<MEM> Logic, Flawed-Premise Spotting, Quote-Back Recall + Early Stop)
#   -> Stage 2 Backup -> Stage 3 (SimPO/ORPO Honesty & Logic Preference Alignment)
#   -> Auto-switch port 6006 to GPU-resident Live Server!
# ==============================================================================
set -euo pipefail

REPO_DIR="${ADHARA_REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${ADHARA_PYTHON:-$(command -v python3 || command -v python)}"
MODEL_PRESET="${MODEL_PRESET:-1b}"
WORK_DIR="${ADHARA_WORK_DIR:-/workspace/adhara2}"
SOUL_DIR="${ADHARA_SOUL_DIR:-$WORK_DIR/souls/adhara2_${MODEL_PRESET}}"
CORPORA_DIR="${ADHARA_CORPORA_DIR:-$WORK_DIR/corpora}"
LOG_FILE="${ADHARA_LOG_FILE:-$WORK_DIR/train_adhara2_a800.log}"
PORT="${ADHARA_PORT:-6006}"
WORKERS="${ADHARA_WORKERS:-16}"

export PYTHONPATH="$REPO_DIR"
export ADHARA_CORPORA_DIR="$CORPORA_DIR"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

STAGE1_CORPUS="$CORPORA_DIR/stage1_fluency_multiturn.jsonl"
STAGE2_CORPUS="$CORPORA_DIR/stage2_logic_street_smart.jsonl"
PREF_PAIRS="${ADHARA_PREF_PAIRS:-$CORPORA_DIR/preference_logic_pairs.jsonl}"

cd "$REPO_DIR"
mkdir -p "$SOUL_DIR" "$CORPORA_DIR"

# Reuse pre-trained local 32k scratch ByteBPE tokenizer if uploaded alongside corpora
if [ ! -f "$SOUL_DIR/tokenizer.json" ] && [ -f "$CORPORA_DIR/tokenizer.json" ]; then
    cp "$CORPORA_DIR/tokenizer.json" "$SOUL_DIR/tokenizer.json"
    echo "[$(date -Is)] Reusing pre-trained 32k scratch ByteBPE tokenizer.json!"
fi

# Auto-decompress .jsonl.gz if user uploaded pre-cleaned local archives
for base in "stage1_fluency_multiturn" "stage2_logic_street_smart"; do
    if [ ! -f "$CORPORA_DIR/${base}.jsonl" ] && [ -f "$CORPORA_DIR/${base}.jsonl.gz" ]; then
        echo "[$(date -Is)] Decompressing pre-cleaned ${base}.jsonl.gz..."
        gzip -dc "$CORPORA_DIR/${base}.jsonl.gz" > "$CORPORA_DIR/${base}.jsonl.tmp"
        mv "$CORPORA_DIR/${base}.jsonl.tmp" "$CORPORA_DIR/${base}.jsonl"
    fi
done

# Auto-detect GPU count (1x A800 140h OR 2x A800 70h via native NCCL DDP!)
GPU_COUNT=$($PY -c "import torch; print(torch.cuda.device_count())")
if [ "$GPU_COUNT" -lt 1 ]; then
    echo "[ERR] No CUDA GPU detected!"
    exit 1
fi
TORCHRUN="${ADHARA_TORCHRUN:-$(dirname "$PY")/torchrun}"
if [ ! -x "$TORCHRUN" ]; then
    TORCHRUN="$PY -m torch.distributed.run"
fi
MASTER_PORT="${MASTER_PORT:-29502}"

run_cuda() {
    if [ "$GPU_COUNT" -gt 1 ]; then
        $TORCHRUN --standalone --nproc_per_node="$GPU_COUNT" --master_port="$MASTER_PORT" -m neural.trainer "$@"
    else
        $PY -m neural.trainer "$@"
    fi
}

# Stage 1: seq_len=2048 (fast fluency & 10-turn backbone); Stage 2: seq_len=4096 (native 4K -> 8K NTK long context!)
SEQ_LEN_S1=2048
SEQ_LEN_S2=4096
CHUNK_SIZE=256
TOTAL_SEQS_S1=64    # 64 x 2048 = 131,072 tok/step
TOTAL_SEQS_S2=32    # 32 x 4096 = 131,072 tok/step
if [ "$MODEL_PRESET" = "pro" ]; then
    # pro (745M, 20L, rope_theta=500000): ~12.5B pure tokens (~135h on 1xA800 or ~68h on 2xA800)
    MICRO_BS_S1=4
    MICRO_BS_S2=2
    EXTRA_ARGS_S1=()  # 80G VRAM fits pro bs=4 seq=2048 with ZERO grad-checkpoint recompute overhead!
    EXTRA_ARGS_S2=(--grad-checkpoint)
    STAGE1_STEPS=68000   # ~8.91B tokens
    STAGE2_STEPS=28000   # ~3.67B tokens @ 4K long context (with patience=15 plateau early-stop)
    S1_LR="3.0e-4"
    S1_MIN_LR="3.5e-5"
    S1_WARMUP=1000
    S2_LR="4.5e-5"
    S2_MIN_LR="5.0e-6"
    S2_WARMUP=250
else
    # 1b (1.06B, 24L = 18 Local 4K + 6 Global YaRN, GQA 7:1, head_dim=128 FA2, rope_theta=500000): ~10.0B pure tokens (~130h on 1xA800 or ~68h on 2xA800)
    MICRO_BS_S1=8
    MICRO_BS_S2=4
    EXTRA_ARGS_S1=(--grad-checkpoint)
    EXTRA_ARGS_S2=(--grad-checkpoint)
    STAGE1_STEPS=54000   # ~7.08B tokens
    STAGE2_STEPS=22000   # ~2.88B tokens @ 4K long context (with patience=15 plateau early-stop)
    S1_LR="2.5e-4"
    S1_MIN_LR="3.0e-5"
    S1_WARMUP=1000
    S2_LR="4.0e-5"
    S2_MIN_LR="5.0e-6"
    S2_WARMUP=250
fi
GRAD_ACCUM_S1=$(( TOTAL_SEQS_S1 / (MICRO_BS_S1 * GPU_COUNT) ))
if [ "$GRAD_ACCUM_S1" -lt 1 ]; then GRAD_ACCUM_S1=1; fi
GRAD_ACCUM_S2=$(( TOTAL_SEQS_S2 / (MICRO_BS_S2 * GPU_COUNT) ))
if [ "$GRAD_ACCUM_S2" -lt 1 ]; then GRAD_ACCUM_S2=1; fi

echo "[$(date -Is)] ==============================================================="
echo "[$(date -Is)] Adhara2 — A800 80GB 140h Flagship Training"
echo "[$(date -Is)] GPUs=$GPU_COUNT | PRESET=$MODEL_PRESET | S1=${SEQ_LEN_S1} S2=${SEQ_LEN_S2} (131k tok/step)"
echo "[$(date -Is)] STAGE1=$STAGE1_STEPS | STAGE2=$STAGE2_STEPS | SOUL=$SOUL_DIR"
echo "[$(date -Is)] ==============================================================="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

# 0. Ensure dependencies exist
$PY -c "import modelscope, pyarrow, fastapi, uvicorn, websockets" 2>/dev/null || {
    $PY -m pip install -q -U modelscope pyarrow fastapi uvicorn httpx pydantic websockets -i https://pypi.tuna.tsinghua.edu.cn/simple || \
    $PY -m pip install -q -U modelscope pyarrow fastapi uvicorn httpx pydantic websockets
}

# 1. Start live dashboard (/, /brain, /chat) immediately on port 6006 (CPU preview -> zero VRAM clash)
monitor_pid=""
if ! "$PY" -c 'import socket,sys; s=socket.create_connection(("127.0.0.1",int(sys.argv[1])),1); s.close()' "$PORT" 2>/dev/null; then
    echo "[$(date -Is)] Launching live monitor_app on port $PORT..."
    nohup setsid $PY -m neural.monitor_app \
        --soul-dir "$SOUL_DIR" \
        --log-file "$LOG_FILE" \
        --host 0.0.0.0 \
        --port "$PORT" \
        --preview-device cpu >"$WORK_DIR/monitor_adhara2.log" 2>&1 </dev/null &
    monitor_pid=$!
    sleep 2
fi

# 2. Build corpora if not uploaded from local archive
if [ ! -f "$STAGE1_CORPUS" ] || [ ! -f "$STAGE2_CORPUS" ]; then
    echo "[$(date -Is)] Corpora not found locally—building --scale large pure language-logic corpora..."
    $PY "$REPO_DIR/scripts/build_corpus.py" --scale large --workers "$WORKERS"
fi
if [ -f "$ADHARA_CORPORA_DIR/sleep_anchors.jsonl" ] && [ ! -f "$SOUL_DIR/sleep_anchors.jsonl" ]; then
    cp "$ADHARA_CORPORA_DIR/sleep_anchors.jsonl" "$SOUL_DIR/sleep_anchors.jsonl"
    echo "[$(date -Is)] Installed sleep_anchors.jsonl into $SOUL_DIR for anti-forgetting sleep consolidation"
fi

# 3. STAGE 1: Pure Language Fluency & 2048 Long Multi-Turn Backbone
if [ ! -f "$SOUL_DIR/.stage1_done" ]; then
    echo "[$(date -Is)] === STAGE 1 (A800 80GB): $MODEL_PRESET Fluency & 2048 Multi-Turn Backbone ==="
    run_cuda \
        --corpus "$STAGE1_CORPUS" \
        --soul-dir "$SOUL_DIR" \
        --preset "$MODEL_PRESET" \
        --vocab-size 32768 \
        --memory-chunk-size "$CHUNK_SIZE" \
        --steps "$STAGE1_STEPS" \
        --batch-size "$MICRO_BS_S1" \
        --grad-accum "$GRAD_ACCUM_S1" \
        --seq-len "$SEQ_LEN_S1" \
        --lr "$S1_LR" \
        --min-lr "$S1_MIN_LR" \
        --warmup-steps "$S1_WARMUP" \
        --save-every 1000 \
        --log-every 50 \
        --num-workers "$WORKERS" \
        --compile \
        --device cuda \
        --dtype bf16 \
        ${EXTRA_ARGS_S1[@]+"${EXTRA_ARGS_S1[@]}"} \
        --eval-prompt "${ADHARA_EVAL_PROMPT:-}" \
        --eval-think

    rm -rf "${SOUL_DIR}_stage1_backup"
    mkdir -p "${SOUL_DIR}_stage1_backup"
    cp "$SOUL_DIR/soul.pt" "$SOUL_DIR/config.json" "$SOUL_DIR/tokenizer.json" "$SOUL_DIR/meta.json" "${SOUL_DIR}_stage1_backup/"
    touch "$SOUL_DIR/.stage1_done"
fi

# 4. STAGE 2: Deep <MEM> Logic, Flawed-Premise Spotting, Quote-Back Recall & Street-Smart Alignment
if [ ! -f "$SOUL_DIR/.stage2_done" ]; then
    echo "[$(date -Is)] === STAGE 2 (A800 80GB): $MODEL_PRESET Deep <MEM> Logic & Street-Smart ==="
    # Counterfactual memory auxiliary loss. ADHARA_RECALL_EVERY=0 disables it.
    run_cuda \
        --corpus "$STAGE2_CORPUS" \
        --recall-every "${ADHARA_RECALL_EVERY:-8}" \
        --transfer-every "${ADHARA_TRANSFER_EVERY:-32}" \
        --recall-weight "${ADHARA_RECALL_WEIGHT:-0.1}" \
        --soul-dir "$SOUL_DIR" \
        --memory-chunk-size "$CHUNK_SIZE" \
        --steps "$STAGE2_STEPS" \
        --batch-size "$MICRO_BS_S2" \
        --grad-accum "$GRAD_ACCUM_S2" \
        --seq-len "$SEQ_LEN_S2" \
        --lr "$S2_LR" \
        --min-lr "$S2_MIN_LR" \
        --warmup-steps "$S2_WARMUP" \
        --save-every 500 \
        --log-every 50 \
        --num-workers "$WORKERS" \
        --rebuild-cache \
        --compile \
        --patience 15 \
        --min-val-delta 0.002 \
        --device cuda \
        --dtype bf16 \
        ${EXTRA_ARGS_S2[@]+"${EXTRA_ARGS_S2[@]}"} \
        --eval-prompt "${ADHARA_EVAL_PROMPT:-}" \
        --eval-think

    rm -rf "${SOUL_DIR}_stage2_backup"
    mkdir -p "${SOUL_DIR}_stage2_backup"
    cp "$SOUL_DIR/soul.pt" "$SOUL_DIR/config.json" "$SOUL_DIR/tokenizer.json" "$SOUL_DIR/meta.json" "${SOUL_DIR}_stage2_backup/"
    touch "$SOUL_DIR/.stage2_done"
fi

# 5. STAGE 3: Reference-Free SimPO/ORPO Logic & Honesty Preference Alignment
if [ ! -f "$SOUL_DIR/.stage3_done" ] && [ -f "$PREF_PAIRS" ]; then
    echo "[$(date -Is)] === STAGE 3 (A800 80GB): SimPO/ORPO Honesty & Premise-Catching ==="
    $PY -m neural.preference \
        --pairs "$PREF_PAIRS" \
        --soul-dir "$SOUL_DIR" \
        --epochs 6 \
        --lr 1.2e-5 \
        --min-lr 2e-6 \
        --beta 2.0 \
        --gamma 0.5 \
        --pref-weight 1.0 \
        --sft-weight 0.6 \
        --grad-accum 4 \
        --device cuda \
        --dtype bf16
    touch "$SOUL_DIR/.stage3_done"
fi

echo "[$(date -Is)] === ALL A800 80GB STAGES COMPLETE! Switching port $PORT to Live GPU Server ==="
if [ -n "$monitor_pid" ]; then kill "$monitor_pid" 2>/dev/null || true; fi
sleep 2
exec $PY -m neural.serve \
    --soul-dir "$SOUL_DIR" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --device cuda \
    --dtype bf16
