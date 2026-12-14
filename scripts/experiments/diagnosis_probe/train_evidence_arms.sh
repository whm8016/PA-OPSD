#!/usr/bin/env bash
set -euo pipefail
cd "${1:?extracted run directory}"
train_python=${2:?training interpreter}
model=${3:?verified Qwen base}
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
trap 'rc=$?; echo "$rc" > train.exit' EXIT
for size in smoke full; do
    for arm in current history; do
        destination="runs/${arm}_${size}"
        extra=()
        [[ "$size" == smoke ]] && extra+=(--smoke)
        "$train_python" -m scripts.experiments.diagnosis_probe.evidence_sft train training "$destination" \
            "$model" base_model.json "$arm" "${extra[@]}" > "${arm}_${size}.log" 2>&1
    done
done
