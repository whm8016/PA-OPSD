#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
py="$HOME/opsd-bupt/venv-official-opsd-cu128-20261209/bin/python"
model="$HOME/opsd-bupt/models/qwen2.5-7b-instruct-a09a354"
case "$1" in sft420|neutral420) ;; *) exit 2 ;; esac
case "$2" in
smoke) out="$1_smoke"; args=() ;;
formal) out="$1"; test "$(cat "$1_smoke.exit")" = 0; args=(--previous "$1_smoke") ;;
*) exit 2 ;;
esac
test ! -e "$out" && test ! -e "$out.exit" || exit 3
trap 'rc=$?; echo "$rc" > "$out.exit"; date -Is' EXIT
date -Is
"$py" -u -m scripts.experiments.study_cards.plan_a.train --model "$model" --pin pin --inputs inputs --arm "$1" --mode "$2" --out "$out" "${args[@]}"
