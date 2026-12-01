#!/usr/bin/env bash
# Run from a fresh invocation directory on the AutoDL persistent data disk.
set -euo pipefail
cd "$(dirname "$0")"
: "${MODEL:?Set MODEL to the pinned Qwen2.5-7B-Instruct directory}"
TRAIN_PY=${TRAIN_PY:-python}
EVAL_PY=${EVAL_PY:-$TRAIN_PY}
exec 9>.run.lock
flock -n 9 || { echo "This experiment is already running"; exit 1; }
sha256sum --check --quiet SHA256SUMS
"$TRAIN_PY" -c 'from pathlib import Path; import sys; from provenance import verified_base; verified_base(Path("bundle"), Path(sys.argv[1]))' "$MODEL"
start_policy=$("$TRAIN_PY" -c 'import json; print(json.load(open("bundle/protocol.json")).get("student_start", "gold_sft"))')
seed=(--adapter seed_adapter)
if [[ "$start_policy" == base ]]; then seed=(--start-from-base); fi
mkdir -p smoke logs attempts
run_arm() {
    local arm=$1 count=$2 dest=$3
    if [[ -e "$dest" ]]; then
        if "$TRAIN_PY" verify_history_queue.py bundle "$dest" --train "$arm" --count "$count"; then return; fi
        local archived="attempts/${arm}_${count}_$(date +%s%N)"
        mkdir "$archived"
        mv -- "$dest" "$archived/checkpoint"
        if [[ "$count" == 72 ]]; then
            local p
            for p in predictions/"$arm".*; do
                if [[ -e "$p" ]]; then mv -- "$p" "$archived/"; fi
            done
        fi
    fi
    "$TRAIN_PY" -u v3.py --arm pa --material "$arm" --teacher-mode fixed --bundle bundle \
        --model "$MODEL" "${seed[@]}" --count "$count" --limit 72 --out "$dest" \
        2>&1 | tee -a "logs/${arm}_${count}.log"
    "$TRAIN_PY" verify_history_queue.py bundle "$dest" --train "$arm" --count "$count"
}
for arm in solution statistics records; do run_arm "$arm" 4 "smoke/$arm"; done
for arm in solution statistics records; do run_arm "$arm" 72 "bundle/$arm"; done
"$EVAL_PY" -u evaluate.py --history-comparison --bundle bundle --model "$MODEL" \
    --adapter seed_adapter --out predictions 2>&1 | tee -a logs/evaluate.log
"$TRAIN_PY" verify_history_queue.py bundle predictions
tar -czf results.tgz.partial predictions logs smoke bundle/{solution,statistics,records} SHA256SUMS
tar -tzf results.tgz.partial >/dev/null
mv results.tgz.partial results.tgz
sha256sum results.tgz > results.sha256.tmp
mv results.sha256.tmp results.sha256
sync
# Local supervisor downloads and verifies the archive immediately. The timed
# fallback also stops billing if the client disconnects after GPU work is done.
if [[ "${AUTO_POWEROFF:-0}" == 1 ]]; then
    shutdown -h +5
fi
