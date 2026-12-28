#!/usr/bin/env bash
# Launch NuExtract3-FP8 with the Desktop vllm_env (host PM2, not k8s).
set -euo pipefail

REPO="${OCR_REPO:-/home/utec/ocr}"
VENV="${VLLM_VENV:-/home/utec/Desktop/vllm_env}"
MODEL_DIR="${VLLM_MODEL_DIR:-$REPO/models/NuExtract3-FP8}"
HOST="${VLLM_HOST:-0.0.0.0}"
PORT="${VLLM_PORT:-8000}"
MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-32768}"
GPU_MEM_UTIL="${VLLM_GPU_MEMORY_UTILIZATION:-0.85}"
MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-64}"
MTP_NUM_SPEC_TOKENS="${VLLM_MTP_NUM_SPEC_TOKENS:-2}"
# Six classifier few-shots plus the page being classified.
LIMIT_MM_PER_PROMPT='{"image": 8, "video": 0}'

if [[ ! -x "$VENV/bin/vllm" ]]; then
  echo "vLLM binary not found at $VENV/bin/vllm" >&2
  exit 1
fi
if [[ ! -f "$MODEL_DIR/config.json" ]]; then
  echo "Model checkpoint missing at $MODEL_DIR" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"

if [[ -d "${CUDA_HOME:-/usr/local/cuda-13.2}" ]]; then
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.2}"
  export CUDA_PATH="$CUDA_HOME"
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

export HF_HOME="${HF_HOME:-/home/utec/.cache/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export VLLM_MODEL_DIR="$MODEL_DIR"
export VLLM_MTP_NUM_SPEC_TOKENS="$MTP_NUM_SPEC_TOKENS"

python "$REPO/deploy/vllm/check_checkpoint.py"

# Pre-compile xgrammar TokenizerInfo and multimodal Triton kernels once server binds.
if [[ "${VLLM_WARMUP:-1}" != "0" ]]; then
  VLLM_PORT="$PORT" python "$REPO/deploy/vllm/warmup_vllm.py" &
fi

EXTRA_ARGS=()
if [[ "$MTP_NUM_SPEC_TOKENS" -gt 0 ]]; then
  EXTRA_ARGS+=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${MTP_NUM_SPEC_TOKENS}}")
fi
if [[ -n "${VLLM_MAX_NUM_BATCHED_TOKENS:-}" ]]; then
  EXTRA_ARGS+=(--max-num-batched-tokens "$VLLM_MAX_NUM_BATCHED_TOKENS")
fi

exec vllm serve "$MODEL_DIR" \
  --served-model-name numind/NuExtract3-FP8 \
  --host "$HOST" \
  --port "$PORT" \
  --trust-remote-code \
  --quantization compressed-tensors \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-model-len "$MAX_MODEL_LEN" \
  --limit-mm-per-prompt "$LIMIT_MM_PER_PROMPT" \
  --chat-template-content-format openai \
  --generation-config vllm \
  --structured-outputs-config.backend xgrammar \
  "${EXTRA_ARGS[@]}"
