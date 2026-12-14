#!/usr/bin/env bash
# Write the one-time local configuration used by vLLM startup and B1 evaluation.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$ROOT/autodl/local.env"
DEFAULT_MODEL="/root/autodl-tmp/models/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master"

echo "LongTutor B1 one-time configuration"
echo "Values are written to: $ENV_FILE"
echo

read -r -p "Local Qwen model directory [$DEFAULT_MODEL]: " TARGET_MODEL
TARGET_MODEL="${TARGET_MODEL:-$DEFAULT_MODEL}"
if [[ ! -f "$TARGET_MODEL/config.json" ]]; then
  echo "ERROR: $TARGET_MODEL/config.json was not found." >&2
  exit 2
fi

DEFAULT_SERVED_NAME=Qwen2.5-7B-Instruct
read -r -p "API model name [$DEFAULT_SERVED_NAME]: " SERVED_MODEL_NAME
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$DEFAULT_SERVED_NAME}"
TARGET_SERVED_NAME="$SERVED_MODEL_NAME"

DEFAULT_WORKERS=4
read -r -p "Evaluation workers [$DEFAULT_WORKERS]: " WORKERS
WORKERS="${WORKERS:-$DEFAULT_WORKERS}"

DEFAULT_MAX_MODEL_LEN=16384
read -r -p "Max model length [$DEFAULT_MAX_MODEL_LEN]: " MAX_MODEL_LEN
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$DEFAULT_MAX_MODEL_LEN}"

DEFAULT_GPU_MEMORY_UTILIZATION=0.92
read -r -p "GPU memory utilization [$DEFAULT_GPU_MEMORY_UTILIZATION]: " GPU_MEMORY_UTILIZATION
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-$DEFAULT_GPU_MEMORY_UTILIZATION}"

DEFAULT_MAX_NUM_SEQS=4
read -r -p "vLLM max sequences [$DEFAULT_MAX_NUM_SEQS]: " MAX_NUM_SEQS
MAX_NUM_SEQS="${MAX_NUM_SEQS:-$DEFAULT_MAX_NUM_SEQS}"

echo
echo "Judge endpoint. It must be OpenAI-compatible."
DEFAULT_JUDGE_MODEL=gemini-2.5-flash
read -r -p "Judge model [$DEFAULT_JUDGE_MODEL]: " JUDGE_MODEL
JUDGE_MODEL="${JUDGE_MODEL:-$DEFAULT_JUDGE_MODEL}"

read -r -p "Judge base URL [empty for official OpenAI endpoint]: " JUDGE_BASE_URL
read -r -s -p "Judge API key: " JUDGE_API_KEY
echo

umask 077
cat > "$ENV_FILE" <<EOF
TARGET_MODEL='$TARGET_MODEL'
SERVED_MODEL_NAME='$SERVED_MODEL_NAME'
TARGET_SERVED_NAME='$TARGET_SERVED_NAME'
TARGET_BASE_URL='http://127.0.0.1:8000/v1'
TARGET_API_KEY='EMPTY'

JUDGE_MODEL='$JUDGE_MODEL'
JUDGE_BASE_URL='$JUDGE_BASE_URL'
JUDGE_API_KEY='$JUDGE_API_KEY'

WORKERS='$WORKERS'
MAX_MODEL_LEN='$MAX_MODEL_LEN'
GPU_MEMORY_UTILIZATION='$GPU_MEMORY_UTILIZATION'
MAX_NUM_SEQS='$MAX_NUM_SEQS'
EOF

echo "Wrote $ENV_FILE"
echo "Next:"
echo "  1) bash autodl/start_vllm_qwen25_7b.sh"
echo "  2) bash autodl/run_longtutor_b1.sh smoke"
echo "  3) bash autodl/run_longtutor_b1.sh full"
