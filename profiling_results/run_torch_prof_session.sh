#!/usr/bin/env bash
set -euo pipefail

REPO="/home/utec/ocr"
VENV="/home/utec/Desktop/vllm_env"
MODEL_DIR="$REPO/models/NuExtract3-FP8"
OUT_DIR="$REPO/profiling_results/torch_traces"
mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/*.pt.trace.json* "$OUT_DIR"/*.txt "$OUT_DIR"/vllm_torch_prof.log

echo "[1/5] Ensuring no previous vLLM process is running..."
pm2 stop vllm 2>/dev/null || true
pkill -f "vllm serve" 2>/dev/null || true
for _ in $(seq 1 30); do
  if ! pgrep -f "VLLM::EngineCore" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
sleep 2

export CUDA_HOME="/usr/local/cuda-13.2"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HOME="/home/utec/.cache/huggingface"
export HF_HUB_OFFLINE="1"

PROF_CFG=$(cat <<JSON
{"profiler":"torch","torch_profiler_dir":"$OUT_DIR","torch_profiler_activities":["CPU","CUDA"],"torch_profiler_with_stack":true,"torch_profiler_record_shapes":true,"torch_profiler_use_gzip":true,"torch_profiler_dump_cuda_time_total":true}
JSON
)

echo "[2/5] Starting vLLM with PyTorch Profiler enabled..."
"$VENV/bin/vllm" serve "$MODEL_DIR" \
  --served-model-name numind/NuExtract3-FP8 \
  --host 0.0.0.0 \
  --port 8000 \
  --trust-remote-code \
  --quantization compressed-tensors \
  --max-model-len 32768 \
  --limit-mm-per-prompt '{"image": 8, "video": 0}' \
  --chat-template-content-format openai \
  --generation-config vllm \
  --structured-outputs-config.backend xgrammar \
  --profiler-config "$PROF_CFG" \
  > "$OUT_DIR/vllm_torch_prof.log" 2>&1 &
VLLM_PID=$!

cleanup() {
  echo "[5/5] Shutting down PyTorch-profiled vLLM (PID $VLLM_PID)..."
  if kill -0 "$VLLM_PID" 2>/dev/null; then
    kill -INT "$VLLM_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    kill -9 "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "[3/5] Waiting for vLLM API on :8000..."
READY=0
for i in $(seq 1 180); do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "ERROR: vLLM exited early! Tail of log:"
    tail -n 60 "$OUT_DIR/vllm_torch_prof.log"
    exit 1
  fi
  if curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
    READY=1
    echo "  vLLM ready after ${i}s!"
    break
  fi
  sleep 1
done
if [[ "$READY" -ne 1 ]]; then
  echo "ERROR: vLLM timed out"
  exit 1
fi

# Warmup
curl -sf http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"numind/NuExtract3-FP8","messages":[{"role":"user","content":"warmup"}],"max_tokens":8,"temperature":0}' >/dev/null || true
sleep 1

echo "[4/5] Capturing PyTorch Profiler Trace A (Scanned OCR: multimodal prefill + xgrammar decode)..."
curl -sf -X POST http://127.0.0.1:8000/start_profile \
  -H "Content-Type: application/json" \
  -d '{"profile_prefix":"scanned_ocr","delay_iterations":0,"max_iterations":80}'
/home/utec/ocr/.venv/bin/python "$REPO/profiling_results/bench_runner.py" \
  --mode single_scanned --out "$OUT_DIR/bench_torch_scanned.json"
curl -sf -X POST http://127.0.0.1:8000/stop_profile || true
sleep 3

echo "[4/5] Capturing PyTorch Profiler Trace B (e-PDF: text-only prefill + batched xgrammar decode)..."
curl -sf -X POST http://127.0.0.1:8000/start_profile \
  -H "Content-Type: application/json" \
  -d '{"profile_prefix":"epdf_text","delay_iterations":0,"max_iterations":80}'
/home/utec/ocr/.venv/bin/python "$REPO/profiling_results/bench_runner.py" \
  --mode single_epdf --out "$OUT_DIR/bench_torch_epdf.json"
curl -sf -X POST http://127.0.0.1:8000/stop_profile || true
sleep 3

echo "PyTorch Profiler captures done! Files:"
ls -lh "$OUT_DIR"
