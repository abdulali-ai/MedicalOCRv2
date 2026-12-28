#!/usr/bin/env bash
set -euo pipefail

REPO="/home/utec/ocr"
VENV="/home/utec/Desktop/vllm_env"
MODEL_DIR="$REPO/models/NuExtract3-FP8"
OUT_DIR="$REPO/profiling_results/nsys"
mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/vllm_ocr*.nsys-rep "$OUT_DIR"/vllm_ocr*.sqlite "$OUT_DIR"/vllm_nsys.log

echo "[1/5] Stopping PM2 vllm..."
pm2 stop vllm || true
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
export VLLM_NVTX_SCOPES_FOR_PROFILING="1"

echo "[2/5] Starting vLLM under nsys (cudaProfilerApi, repeat:3)..."
nsys profile \
  --trace=cuda,nvtx,osrt \
  --cuda-graph-trace=node \
  --sample=none \
  --cpuctxsw=none \
  --capture-range=cudaProfilerApi \
  --capture-range-end=repeat:3 \
  --force-overwrite=true \
  -o "$OUT_DIR/vllm_ocr" \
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
    --profiler-config '{"profiler": "cuda"}' \
  > "$OUT_DIR/vllm_nsys.log" 2>&1 &
NSYS_PID=$!

cleanup() {
  echo "[5/5] Shutting down nsys-wrapped vLLM (PID $NSYS_PID)..."
  if kill -0 "$NSYS_PID" 2>/dev/null; then
    pkill -INT -P "$NSYS_PID" 2>/dev/null || true
    kill -INT "$NSYS_PID" 2>/dev/null || true
    for _ in $(seq 1 60); do
      if ! kill -0 "$NSYS_PID" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    kill -9 "$NSYS_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "[3/5] Waiting for vLLM API on :8000..."
READY=0
for i in $(seq 1 180); do
  if ! kill -0 "$NSYS_PID" 2>/dev/null; then
    echo "ERROR: nsys/vLLM exited early! Tail of log:"
    tail -n 60 "$OUT_DIR/vllm_nsys.log"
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
  tail -n 60 "$OUT_DIR/vllm_nsys.log"
  exit 1
fi

echo "[4/5] Running warmup + 3 nsys-profiled test suites..."
# Quick warmup request (not profiled)
curl -sf http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"numind/NuExtract3-FP8","messages":[{"role":"user","content":"warmup"}],"max_tokens":8,"temperature":0}' >/dev/null || true
sleep 1

/home/utec/ocr/.venv/bin/python "$REPO/profiling_results/bench_runner.py" \
  --mode single_scanned --trigger-profile --out "$OUT_DIR/bench_1_single_scanned.json"
sleep 2

/home/utec/ocr/.venv/bin/python "$REPO/profiling_results/bench_runner.py" \
  --mode scanned_compact --trigger-profile --out "$OUT_DIR/bench_2_scanned_compact.json"
sleep 2

/home/utec/ocr/.venv/bin/python "$REPO/profiling_results/bench_runner.py" \
  --mode epdf_only --trigger-profile --out "$OUT_DIR/bench_3_epdf_concurrent.json"
sleep 2

echo "All 3 nsys captures completed! Files:"
ls -lh "$OUT_DIR"/vllm_ocr*
