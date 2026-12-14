#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
py="${PRIVILEGE_PYTHON:-python}"
model="${PRIVILEGE_MODEL:?set to the verified Qwen2.5-7B-Instruct directory}"
out="${1:?pass a new run directory}"
mode="${2:-smoke}"
case "$mode" in
  start|smoke|two-arm) mkdir "$out" ;;
  resume-eval) test -f "$out/experiment/status.json" ;;
  *) exit 2 ;;
esac
exec > >(tee -a "$out/queue.log") 2>&1
trap 'rc=$?; echo "$rc" > "$out/exit_code"; nvidia-smi > "$out/gpu_end.txt" || true' EXIT
sha256sum -c payload.sha256
nvidia-smi > "$out/gpu_start.txt"
"$py" -c 'import torch, scipy, openai, transformers, peft; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
args=(--data data --model "$model" --out "$out/experiment")
privilege() {
  "$py" -m scripts.experiments.action_distillation.v3 diagnosis-privilege "$@" "${args[@]}"
}
case "$mode" in
  smoke) privilege smoke; exit 0 ;;
  start) privilege train ;;
  two-arm) privilege train --two-arm ;;
esac
privilege evaluate
