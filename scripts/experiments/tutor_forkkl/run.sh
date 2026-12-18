#!/bin/bash
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$(dirname "$0")"
test ! -e exitcode
if [[ "${2:-}" == "resident" ]]; then
    trap 'rc=$?; date -Is; echo "$rc" > series_exitcode' EXIT
else
    trap 'rc=$?; date -Is; echo "$rc" > exitcode' EXIT
fi
export PYTHONPATH="$PWD/../../grounded_opd_bupt_20261215_r1" HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false AUTO_POWEROFF=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
entry=worker.py
if [[ "${2:-}" == "resident" ]]; then entry=session.py; fi
date -Is
"$HOME/opsd-bupt/venv-official-opsd-cu128-20261209/bin/python" -u "$entry" "$1"
