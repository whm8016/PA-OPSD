#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 AUTO_POWEROFF=0 TOKENIZERS_PARALLELISM=false
py="${SLOW_PYTHON:-$HOME/opsd-bupt/venv-v3-image-torch/bin/python}"
model="${SLOW_MODEL:-$HOME/opsd-bupt/models/qwen2.5-7b-instruct-a09a354}"
out="${1:?pass a new run directory}"
mode="${2:-start}"
if [[ "$mode" == start ]]; then
  mkdir "$out"
elif [[ "$mode" != resume-official || ! -d "$out/experiment" ]]; then
  echo "Use a new run directory or an existing run with resume-official" >&2
  exit 2
fi
exec > >(tee -a "$out/queue.log") 2>&1
trap 'rc=$?; echo "$rc" > "$out/exit_code"; nvidia-smi > "$out/gpu_end.txt" || true' EXIT
sha256sum -c payload.sha256
nvidia-smi > "$out/gpu_start.txt"
"$py" -c 'import torch, transformers, peft, openai; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__,transformers.__version__,peft.__version__)'
if [[ "$mode" == start ]]; then
  "$py" -m scripts.experiments.action_distillation.v3 slow-diagnosis --data data --model "$model" --out "$out/experiment"
fi
if "$py" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["status"]=="teacher_gate_failed" else 1)' "$out/experiment/status.json"; then
  echo 'Teacher gate failed. No formal updates; return the gate outputs.'
  exit 0
fi
"$py" -m scripts.experiments.opd_evolver.slow_cycle_score data "$out/experiment" --generate "$model"
