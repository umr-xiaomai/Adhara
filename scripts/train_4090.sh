#!/usr/bin/env bash
# ==============================================================================
# Adhara2 — 72-Hour Automated RTX 4090 (48 GB) Max-Intelligence Runner
# Target: 20-layer `mid` (386.24M slow + 21M live Titans fast weights, seq_len=1024)
# Persona: Articulate 18yo street-smart conversationalist (pure language & logic,
#          multi-turn coherence, premise-error catching, honest "teach me" instinct;
#          zero encyclopedia bloat, zero pretrained base model, 70% ZH / 25% EN / 5% OTHER).
#
# Usage (on a fresh 48G RTX 4090 Linux server):
#   chmod +x scripts/train_4090.sh
#   nohup setsid bash scripts/train_4090.sh >/workspace/train_adhara2.log 2>&1 </dev/null &
# ==============================================================================
set -euo pipefail

REPO_DIR="${ADHARA_REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${ADHARA_PYTHON:-$(command -v python3 || command -v python)}"
SOUL_DIR="${ADHARA_SOUL_DIR:-/workspace/souls/adhara2_mid}"
CORPORA_DIR="${ADHARA_CORPORA_DIR:-/workspace/adhara2_corpora}"
LOG_FILE="${ADHARA_LOG_FILE:-/workspace/train_adhara2.log}"
PORT="${ADHARA_PORT:-6006}"
WORKERS="${ADHARA_WORKERS:-12}"

export PYTHONPATH="$REPO_DIR"
export ADHARA_CORPORA_DIR="$CORPORA_DIR"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

STAGE1_CORPUS="$CORPORA_DIR/stage1_fluency_multiturn.jsonl"
STAGE2_CORPUS="$CORPORA_DIR/stage2_logic_street_smart.jsonl"
PREF_PAIRS="${ADHARA_PREF_PAIRS:-$CORPORA_DIR/preference_logic_pairs.jsonl}"

cd "$REPO_DIR"
mkdir -p "$SOUL_DIR" "$CORPORA_DIR"

echo "[$(date -Is)] ==============================================================="
echo "[$(date -Is)] Adhara2 — 48G RTX 4090 72h Pure Language-Logic Run"
echo "[$(date -Is)] REPO=$REPO_DIR | SOUL=$SOUL_DIR | PORT=$PORT"
echo "[$(date -Is)] ==============================================================="

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
df -h /workspace || df -h .

# 0. Ensure modelscope + pyarrow + fastapi/uvicorn exist
$PY -c "import modelscope, pyarrow, fastapi, uvicorn" 2>/dev/null || {
    echo "[$(date -Is)] Installing missing dependencies (modelscope, pyarrow, fastapi, uvicorn)..."
    $PY -m pip install -q -U modelscope pyarrow fastapi uvicorn httpx pydantic -i https://pypi.tuna.tsinghua.edu.cn/simple || \
    $PY -m pip install -q -U modelscope pyarrow fastapi uvicorn httpx pydantic
}

# 1. Start live dashboard + 20-layer HaloFlux brain visualizer + /chat preview immediately on port 6006
monitor_pid=""
if ! "$PY" -c 'import socket,sys; s=socket.create_connection(("127.0.0.1",int(sys.argv[1])),1); s.close()' "$PORT" 2>/dev/null; then
    echo "[$(date -Is)] Launching live monitor_app (/, /brain, /chat) on port $PORT..."
    nohup setsid $PY -m neural.monitor_app \
        --soul-dir "$SOUL_DIR" \
        --log-file "$LOG_FILE" \
        --host 0.0.0.0 \
        --port "$PORT" >/workspace/monitor_adhara2.log 2>&1 </dev/null &
    monitor_pid=$!
    sleep 2
fi

# 2. Download & build pure language-logic corpora (resumable; skips if already built)
if [ ! -f "$STAGE1_CORPUS" ] || [ ! -f "$STAGE2_CORPUS" ]; then
    echo "[$(date -Is)] === STEP 0: Downloading & scrubbing pure language-logic corpora ==="
    $PY "$REPO_DIR/scripts/build_corpus.py"
fi

# 3. STAGE 1 (~44h on 48G 4090): 20-layer `mid` (386M), seq_len=1024, batch=8 x accum=9 = 73,728 tok/step
#    50,000 steps = ~3.68B ultra-clean conversational/logic tokens (~32 GB VRAM, zero OOM risk, no grad-ckpt!)
if [ ! -f "$SOUL_DIR/.stage1_done" ]; then
    echo "[$(date -Is)] === STAGE 1 (Adhara2): 20L mid (363M) Fluency & Long Multi-Turn Backbone (~3.68B tok) ==="
    $PY -m neural.trainer \
        --corpus "$STAGE1_CORPUS" \
        --soul-dir "$SOUL_DIR" \
        --preset mid \
        --vocab-size 32768 \
        --steps 50000 \
        --batch-size 8 \
        --grad-accum 9 \
        --seq-len 1024 \
        --lr 3.5e-4 \
        --min-lr 6e-5 \
        --warmup-steps 800 \
        --save-every 1000 \
        --log-every 50 \
        --num-workers "$WORKERS" \
        --compile \
        --device cuda \
        --dtype bf16 \
        --eval-prompt "${ADHARA_EVAL_PROMPT:-}" \
        --eval-think

    echo "[$(date -Is)] Backing up Stage 1 soul checkpoint..."
    rm -rf "${SOUL_DIR}_stage1_backup"
    mkdir -p "${SOUL_DIR}_stage1_backup"
    cp "$SOUL_DIR/soul.pt" "$SOUL_DIR/config.json" "$SOUL_DIR/tokenizer.json" "$SOUL_DIR/meta.json" "${SOUL_DIR}_stage1_backup/"
    touch "$SOUL_DIR/.stage1_done"
fi

# 4. STAGE 2 (~22h on 48G 4090): Deep <MEM> Logic, Flawed-Premise Spotting, 4-10 Turn Context, Active Learning
#    24,000 steps (~1.77B tokens) with automatic plateau early stopping (patience=15) & best_checkpoint restore!
if [ ! -f "$SOUL_DIR/.stage2_done" ]; then
    echo "[$(date -Is)] === STAGE 2 (Adhara2): Deep <MEM> Logic, Flawed-Premise & Street-Smart Alignment (~1.77B tok) ==="
    # Counterfactual memory auxiliary loss. ADHARA_RECALL_EVERY=0 disables it.
    $PY -m neural.trainer \
        --corpus "$STAGE2_CORPUS" \
        --recall-every "${ADHARA_RECALL_EVERY:-8}" \
        --transfer-every "${ADHARA_TRANSFER_EVERY:-32}" \
        --recall-weight "${ADHARA_RECALL_WEIGHT:-0.1}" \
        --soul-dir "$SOUL_DIR" \
        --steps 24000 \
        --batch-size 8 \
        --grad-accum 9 \
        --seq-len 1024 \
        --lr 6e-5 \
        --min-lr 8e-6 \
        --warmup-steps 200 \
        --save-every 500 \
        --log-every 50 \
        --num-workers "$WORKERS" \
        --rebuild-cache \
        --compile \
        --patience 15 \
        --min-val-delta 0.002 \
        --device cuda \
        --dtype bf16 \
        --eval-prompt "${ADHARA_EVAL_PROMPT:-}" \
        --eval-think

    echo "[$(date -Is)] Backing up Stage 2 soul checkpoint..."
    rm -rf "${SOUL_DIR}_stage2_backup"
    mkdir -p "${SOUL_DIR}_stage2_backup"
    cp "$SOUL_DIR/soul.pt" "$SOUL_DIR/config.json" "$SOUL_DIR/tokenizer.json" "$SOUL_DIR/meta.json" "${SOUL_DIR}_stage2_backup/"
    touch "$SOUL_DIR/.stage2_done"
fi

# 5. STAGE 3 (Reference-Free SimPO/ORPO Preference Alignment):
#    Locks in: honest "teach me" > hallucination, catch false premise > blind agree, multi-turn recall > forget!
if [ ! -f "$SOUL_DIR/.stage3_done" ] && [ -f "$PREF_PAIRS" ]; then
    echo "[$(date -Is)] === STAGE 3 (Adhara2): Logic, Premise-Catching & Honesty Preference Alignment ==="
    $PY -m neural.preference \
        --pairs "$PREF_PAIRS" \
        --soul-dir "$SOUL_DIR" \
        --epochs 6 \
        --lr 1.5e-5 \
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

# 6. Auto-switch port 6006 from preview monitor to full GPU-resident Adhara2 Live Server (~1.3 GB VRAM)
echo "[$(date -Is)] === ALL STAGES COMPLETE! Switching port $PORT to GPU-Resident Live Server ==="
if [ -n "$monitor_pid" ]; then kill "$monitor_pid" 2>/dev/null || true; fi
sleep 2
exec $PY -m neural.serve \
    --soul-dir "$SOUL_DIR" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --device cuda \
    --dtype bf16
