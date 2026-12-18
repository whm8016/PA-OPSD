#!/bin/bash
set -eu
cd "$(dirname "$0")"
test ! -e exitcode
trap 'rc=$?; date -Is; echo "$rc" > exitcode' EXIT
export PYTHONPATH="$PWD/../../grounded_opd_bupt_20261215_r1" HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false AUTO_POWEROFF=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec 8>"$HOME/opsd-bupt/runs/citation_value_20261216_r1/gpu.lock"
flock -n 8
date -Is
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
"$HOME/opsd-bupt/venv-official-opsd-cu128-20261209/bin/python" -u probe.py "$1"
