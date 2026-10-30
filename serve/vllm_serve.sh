#!/usr/bin/env bash
# Serve with vLLM (Linux + NVIDIA GPU only; on the Mac use llama-server with the GGUF).
# OpenAI-compatible: querypal.agent.model posts to http://localhost:8000/v1/chat/completions, model "querypal".
#   serve/vllm_serve.sh ./merged                                           # merged 16-bit model
#   LORA=./adapter serve/vllm_serve.sh meta-llama/Llama-3.2-3B-Instruct    # base + adapter (lora name "querypal")
set -euo pipefail
MODEL="${1:?usage: vllm_serve.sh <merged-dir | base-model>  (LORA=<adapter-dir> optional)}"
NAME=querypal
EXTRA=()
if [ -n "${LORA:-}" ]; then
  NAME=querypal-base
  EXTRA+=(--enable-lora --max-lora-rank 32 --lora-modules "querypal=${LORA}")
fi
# max-model-len 4096 = the training length. Ask for temperature 0 in each request.
exec vllm serve "$MODEL" --served-model-name "$NAME" --max-model-len 4096 --port "${PORT:-8000}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 "${EXTRA[@]}"
