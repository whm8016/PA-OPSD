#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
count="${1:-2}"
case "$count" in 2|140) ;; *) echo "Specify 2 or 140" >&2; exit 2 ;; esac
root="$HOME/opsd-bupt"
bundle="${OFFICIAL_BUNDLE:-$root/runs/official_opsd420_bupt_20261209_r1/eval_300/payload/bundle}"
model="${BASE_MODEL:-$root/models/qwen2.5-7b-instruct-a09a354}"
py="${EVAL_PYTHON:-$root/venv-longtutor-vllm092-20261209/bin/python}"
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir -p logs
attempt=$(mktemp -d "logs/count_${count}_XXXXXX")
trap 'echo "$?" > "$attempt/exit_code"' EXIT
"$py" -u -m scripts.experiments.study_cards.frozen_base generate \
    --bundle "$bundle" --packet packet --out "generated_$count" --model "$model" --count "$count" \
    2>&1 | tee "$attempt/run.log"
