#!/usr/bin/env bash
# LongTutor Gold B1 zero-shot baseline on AutoDL.
#
# Usage:
#   1) Put this file beside the LongTutor repo, or set LT_REPO.
#   2) Start vLLM in another terminal (see START_VLLM below).
#   3) Export your judge credentials, then run:
#        bash autodl/run_longtutor_b1.sh
#
# Required outputs:
#   outputs/longtutor_b1/<run_id>/preds.jsonl
#   outputs/longtutor_b1/<run_id>/metrics.jsonl
#   outputs/longtutor_b1/<run_id>/summary.json

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$ROOT/autodl/local.env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/autodl/local.env"
fi
LT_REPO="${LT_REPO:-$ROOT/data/longtutor/repo}"
OUT_ROOT="${OUT_ROOT:-$ROOT/outputs/longtutor_b1}"

TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
TARGET_SERVED_NAME="${TARGET_SERVED_NAME:-Qwen2.5-7B-Instruct}"
TARGET_BASE_URL="${TARGET_BASE_URL:-http://127.0.0.1:8000/v1}"
TARGET_API_KEY="${TARGET_API_KEY:-EMPTY}"

JUDGE_MODEL="${JUDGE_MODEL:-gemini-2.5-flash}"
JUDGE_BASE_URL="${JUDGE_BASE_URL:-}"
JUDGE_API_KEY="${JUDGE_API_KEY:-}"

WORKERS="${WORKERS:-8}"
LIMIT="${LIMIT:-1000}"
TEMPERATURE="${TEMPERATURE:-0}"
MAX_TOKENS="${MAX_TOKENS:-3000}"
ALIGNMENT_CHECK="${ALIGNMENT_CHECK:-1}"

RUN_MODE="${1:-}"
case "$RUN_MODE" in
  ""|full)
    LIMIT="${LIMIT:-1000}"
    ;;
  smoke)
    WORKERS=1
    LIMIT=2
    RUN_ID="${RUN_ID:-smoke_$(date +%Y%m%d_%H%M%S)}"
    ;;
  *)
    echo "Usage: bash autodl/run_longtutor_b1.sh [smoke|full]" >&2
    exit 2
    ;;
esac

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="$OUT_ROOT/$RUN_ID"
mkdir -p "$OUT_DIR"

# shellcheck source=autodl/conda_env.sh
source "$ROOT/autodl/conda_env.sh"
if ! conda_env_exists; then
  cat >&2 <<EOF
ERROR: conda environment '$CONDA_ENV' does not exist.
Run this first: bash autodl/setup_longtutor_b1.sh
EOF
  exit 2
fi
activate_longtutor_env

if [[ ! -d "$LT_REPO" ]]; then
  echo "ERROR: LongTutor repo not found: $LT_REPO" >&2
  echo "Set LT_REPO=/path/to/LongTutor or clone it first." >&2
  exit 2
fi
if [[ -d "$LT_REPO/.git" ]]; then
  LT_COMMIT="$(cd "$LT_REPO" && git rev-parse HEAD 2>/dev/null || echo unknown)"
elif [[ -f "$LT_REPO/.offline-commit" ]]; then
  LT_COMMIT="$(tr -d '[:space:]' < "$LT_REPO/.offline-commit")"
else
  LT_COMMIT="unknown"
fi

INPUT="$LT_REPO/data/XES3G5M/history_features_lastq.jsonl"
TESTS="$LT_REPO/data/XES3G5M/human_an_updated.jsonl"
PREDS="$OUT_DIR/preds.jsonl"
METRICS="$OUT_DIR/metrics.jsonl"
SUMMARY="$OUT_DIR/summary.json"

for f in "$INPUT" "$TESTS"; do
  if [[ ! -f "$f" ]]; then
    echo "ERROR: required LongTutor file missing: $f" >&2
    exit 2
  fi
done

if [[ "$ALIGNMENT_CHECK" == "1" ]]; then
  python "$ROOT/scripts/verify_longtutor_gold_alignment.py"
fi
INPUT_SHA256="$(sha256sum "$INPUT" | awk '{print $1}')"
TESTS_SHA256="$(sha256sum "$TESTS" | awk '{print $1}')"

if [[ -f "$PREDS" ]] && grep -q "ERROR: missing_test_queries_for_key" "$PREDS"; then
  cat >&2 <<EOF
ERROR: $PREDS contains rows generated with misaligned history features.
Choose a new RUN_ID (or remove that old output directory manually) and rerun.
EOF
  exit 2
fi

# --- Target inference -------------------------------------------------------
# START_VLLM (example, 48G GPU):
#   vllm serve Qwen/Qwen2.5-7B-Instruct \
#     --served-model-name Qwen2.5-7B-Instruct \
#     --host 0.0.0.0 --port 8000 \
#     --max-model-len 32768 \
#     --gpu-memory-utilization 0.92 \
#     --dtype bfloat16
#
# 24G GPU:
#   vllm serve Qwen/Qwen2.5-7B-Instruct \
#     --served-model-name Qwen2.5-7B-Instruct \
#     --host 0.0.0.0 --port 8000 \
#     --max-model-len 16384 \
#     --gpu-memory-utilization 0.92 \
#     --dtype bfloat16 \
#     --max-num-seqs 4

export OPENAI_API_KEY="$TARGET_API_KEY"
export OPENAI_BASE_URL="$TARGET_BASE_URL"

echo "[B1] target model: $TARGET_SERVED_NAME"
echo "[B1] target endpoint: $TARGET_BASE_URL"
echo "[B1] LongTutor repo: $LT_REPO"
echo "[B1] output dir: $OUT_DIR"

(
  cd "$LT_REPO"
  python scripts/eval_ai_tutor.py \
    --input "$INPUT" \
    --tests "$TESTS" \
    --output "$PREDS" \
    --model "$TARGET_SERVED_NAME" \
    --temperature "$TEMPERATURE" \
    --max_tokens "$MAX_TOKENS" \
    --limit "$LIMIT" \
    --workers "$WORKERS" \
    --resume True
)

# --- Judge metrics ----------------------------------------------------------
if [[ -z "$JUDGE_API_KEY" ]]; then
  cat > "$SUMMARY" <<EOF
{
  "run_id": "$RUN_ID",
  "status": "predictions_only",
  "reason": "JUDGE_API_KEY is empty; skipped official Teaching-score grading.",
  "target_model": "$TARGET_SERVED_NAME",
  "target_base_url": "$TARGET_BASE_URL",
  "temperature": $TEMPERATURE,
  "max_tokens": $MAX_TOKENS,
  "limit": $LIMIT,
  "longtutor_commit": "$LT_COMMIT",
  "input_sha256": "$INPUT_SHA256",
  "gold_sha256": "$TESTS_SHA256",
  "preds": "$PREDS",
  "metrics": null
}
EOF
  echo "[B1] Done. Predictions saved to $PREDS"
  echo "[B1] Set JUDGE_API_KEY/JUDGE_BASE_URL and re-run metrics to get Teaching scores."
  exit 0
fi

export OPENAI_API_KEY="$JUDGE_API_KEY"
export OPENAI_BASE_URL="$JUDGE_BASE_URL"
METRICS_LOG="$OUT_DIR/metrics_run.log"

(
  cd "$LT_REPO"
  python scripts/compute_ai_tutor_eval_metrics.py \
    --pred "$PREDS" \
    --gold "$TESTS" \
    --out "$METRICS" \
    --model "$JUDGE_MODEL" \
    --temperature 0 \
    --max_tokens 2500 \
    --limit "$LIMIT" \
    --workers "$WORKERS" \
    --resume True
) 2>&1 | tee "$METRICS_LOG"

python - "$METRICS_LOG" "$SUMMARY" "$RUN_ID" "$TARGET_SERVED_NAME" "$TARGET_BASE_URL" \
  "$JUDGE_MODEL" "$JUDGE_BASE_URL" "$TEMPERATURE" "$MAX_TOKENS" "$LIMIT" \
  "$LT_COMMIT" "$INPUT_SHA256" "$TESTS_SHA256" "$PREDS" "$METRICS" <<'PY'
import json
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
decoder = json.JSONDecoder()
summary = None
best_end = -1
for pos, char in enumerate(text):
    if char != "{":
        continue
    try:
        obj, end = decoder.raw_decode(text, pos)
    except (json.JSONDecodeError, ValueError):
        continue
    if not isinstance(obj, dict):
        continue
    if {"samples", "memory", "diagnosis", "content"}.issubset(obj) and end > best_end:
        summary = obj
        best_end = end
if summary is None:
    raise SystemExit("Could not extract the official metrics summary from the log")

summary.update({
    "run_id": sys.argv[3],
    "status": "complete",
    "target_model": sys.argv[4],
    "target_base_url": sys.argv[5],
    "judge_model": sys.argv[6],
    "judge_base_url": sys.argv[7],
    "temperature": float(sys.argv[8]),
    "max_tokens": int(sys.argv[9]),
    "limit": int(sys.argv[10]),
    "longtutor_commit": sys.argv[11],
    "input_sha256": sys.argv[12],
    "gold_sha256": sys.argv[13],
    "preds": sys.argv[14],
    "metrics": sys.argv[15],
})
Path(sys.argv[2]).write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi > "$OUT_DIR/nvidia_smi.txt" 2>&1 || true
fi

echo "[B1] Done."
echo "[B1] preds:   $PREDS"
echo "[B1] metrics: $METRICS"
echo "[B1] summary: $SUMMARY"
