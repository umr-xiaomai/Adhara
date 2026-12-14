#!/usr/bin/env bash
# ==============================================================================
# Adhara2 — Huawei Ascend 910B (ModelArts) Step 1: Cheap 1-Card Prep
# Recommended spec: 1*ascend-d910b (¥16/h) + pytorch_2.1.0-cann_8.0.0-py_3.10-euler_2.10.11-snt9
#
# What this does (~15-20 min, costs only ~¥4-5!):
#   1. Verifies torch_npu, CANN 8.0, BF16, and NPU memory
#   2. Installs modelscope / pyarrow if missing (Tsinghua mirror)
#   3. Downloads & scrubs all pure language-logic corpora (0 encyclopedia/code/disclaimers)
#   4. Runs a 30-step `mid` (386M, seq_len=1024) NPU speed & HBM smoke benchmark
#   5. Pre-builds the Stage 1 scratch ByteBPE tokenizer + token_stream.bin cache
#      so the multi-card 4*910B run spends ZERO paid seconds on CPU preprocessing!
# ==============================================================================
set -euo pipefail

REPO_DIR="${ADHARA_REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${ADHARA_PYTHON:-$(command -v python3 || command -v python)}"

# Auto-prefer Huawei ModelArts persistent work directory when present
if [ -d "/home/ma-user/work" ]; then
    DEFAULT_WORK="/home/ma-user/work/adhara2"
else
    DEFAULT_WORK="/workspace/adhara2"
fi
WORK_DIR="${ADHARA_WORK_DIR:-$DEFAULT_WORK}"
SOUL_DIR="${ADHARA_SOUL_DIR:-$WORK_DIR/souls/adhara2_mid}"
CORPORA_DIR="${ADHARA_CORPORA_DIR:-$WORK_DIR/corpora}"
WORKERS="${ADHARA_WORKERS:-16}"

export PYTHONPATH="$REPO_DIR"
export ADHARA_CORPORA_DIR="$CORPORA_DIR"
export TASK_QUEUE_ENABLE="1"
export COMBINED_ENABLE="1"
export TOKENIZERS_PARALLELISM="false"

cd "$REPO_DIR"
mkdir -p "$SOUL_DIR" "$CORPORA_DIR"

echo "[$(date -Is)] === Adhara2 Ascend 910B Prep & Smoke Verification ==="
echo "WORK_DIR=$WORK_DIR | SOUL_DIR=$SOUL_DIR"
npu-smi info || true
df -h "$WORK_DIR" || df -h .

# 1. Verify torch_npu and BF16/FP16 support
if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
    set +u
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    set -u
fi
$PY - << 'EOF'
import torch
from neural.device_utils import is_npu_available, is_bf16_supported, resolve_device, configure_accelerator
print("PyTorch:", torch.__version__)
print("NPU available:", is_npu_available())
dev = resolve_device("npu")
configure_accelerator(dev)
bf16 = is_bf16_supported(dev)
dt = torch.bfloat16 if bf16 else torch.float16
print("Device:", dev, "| count:", torch.npu.device_count(), "| BF16:", bf16, "| using:", dt)
x = torch.randn(4, 16, device=dev, dtype=dt)
print("NPU smoke matmul OK, sum=", float((x @ x.T).float().sum().item()))
EOF

# 2. Ensure dependencies exist
$PY -c "import modelscope, pyarrow, fastapi, uvicorn" 2>/dev/null || {
    echo "[$(date -Is)] Installing modelscope / pyarrow / fastapi..."
    $PY -m pip install -q -U modelscope pyarrow fastapi uvicorn httpx pydantic -i https://pypi.tuna.tsinghua.edu.cn/simple || \
    $PY -m pip install -q -U modelscope pyarrow fastapi uvicorn httpx pydantic
}

# 3. Download & build pure language-logic corpora (resumable)
STAGE1_CORPUS="$CORPORA_DIR/stage1_fluency_multiturn.jsonl"
STAGE2_CORPUS="$CORPORA_DIR/stage2_logic_street_smart.jsonl"
if [ ! -f "$STAGE1_CORPUS" ] || [ ! -f "$STAGE2_CORPUS" ]; then
    echo "[$(date -Is)] Downloading & scrubbing pure language-logic corpora..."
    $PY "$REPO_DIR/scripts/build_corpus.py"
fi

# 4. Run 30-step real `mid` (386M, seq_len=1024) smoke & cache-build on 1*910B
#    This builds tokenizer.json + token_stream.bin AND proves exact tok/s & HBM before scaling to 4*910B!
echo "[$(date -Is)] Running 30-step NPU 910B smoke benchmark & cache pre-build on mid (386M)..."
$PY -m neural.trainer \
    --corpus "$STAGE1_CORPUS" \
    --soul-dir "$SOUL_DIR" \
    --preset mid \
    --vocab-size 32768 \
    --steps 30 \
    --batch-size 8 \
    --grad-accum 4 \
    --seq-len 1024 \
    --lr 3.5e-4 \
    --min-lr 3.5e-4 \
    --warmup-steps 30 \
    --save-every 30 \
    --log-every 10 \
    --num-workers "$WORKERS" \
    --device npu \
    --dtype bf16 \
    --eval-prompt "我加班到很晚，今天不想听建议，陪我说两句就好。"

echo ""
echo "[$(date -Is)] === PREP & SMOKE TEST PASSED! ==="
echo "Next step: Switch ModelArts spec to 4*ascend-d910b (¥64/h) and run:"
echo "  nohup setsid bash $REPO_DIR/scripts/train_ascend.sh >$WORK_DIR/train_adhara2_npu.log 2>&1 </dev/null &"
