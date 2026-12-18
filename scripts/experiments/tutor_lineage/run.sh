#!/bin/bash
set -eu
cd "$(dirname "$0")"
test ! -e exitcode
trap 'rc=$?; date -Is; echo "$rc" > exitcode' EXIT
export PYTHONPATH="$PWD/../../grounded_opd_bupt_20261215_r1" HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false AUTO_POWEROFF=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case "$1" in
  fork*) entry=fork_probe.py;;
  order*) entry=order.py;;
  capture*|smoke*|fit*) entry=learn.py;;
  *) exit 2;;
esac
date -Is
"$HOME/opsd-bupt/venv-official-opsd-cu128-20261209/bin/python" -u "$entry" "$1"
