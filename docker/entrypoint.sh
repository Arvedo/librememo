#!/usr/bin/env bash
set -euo pipefail

if [ -z "${HF_TOKEN:-}" ]; then
  echo "[ERROR] HF_TOKEN is required to open community Pull Requests on Hugging Face."
  echo "  1. Create a free account at https://huggingface.co"
  echo "  2. Generate a WRITE token at https://huggingface.co/settings/tokens"
  echo "     (Write tokens can open community PRs on refs/pr/* without write access to main.)"
  echo "  3. Pass it via: -e HF_TOKEN=hf_..."
  exit 1
fi

export HF_HOME="${HF_HOME:-/cache/huggingface}"
mkdir -p "$HF_HOME" /cache/worker /cache/meta /cache/models

BACKEND="${BACKEND:-vllm}"
PROFILE="${PROFILE:-4090}"
REPO_FACTORY="${REPO_FACTORY:-arvedo/librememo-v2-synth-factory}"
MAX_PACKAGES="${MAX_PACKAGES:-999}"
PORT="${PORT:-8010}"
SERVED_MODEL="${SERVED_MODEL:-hy-memory-v2-clean}"
EXTRA_LLAMA_ARGS="${EXTRA_LLAMA_ARGS:-}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"

SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[ENTRYPOINT] Stopping inference server (PID $SERVER_PID)..."
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [ "$BACKEND" = "vllm" ]; then
  KV_ARGS="--kv-cache-dtype fp8"
  VLLM_BACKEND_ARGS=""
  CTX_ARGS=""
  case "$PROFILE" in
    4090)
      MODEL_REPO="${MODEL_REPO:-arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4}"
      CTX_SIZE="${CTX_SIZE:-32768}"
      CTX_ARGS="--max-model-len ${CTX_SIZE}"
      TIER="${TIER:-standard}"
      WORKERS="${WORKERS:-24}"
      BATCH_PACKAGES="${BATCH_PACKAGES:-5}"
      GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
      HW_LABEL="${HARDWARE:-GPU-${PROFILE}-vLLM}"
      QUANT_LABEL="${QUANT_FORMAT:-NVFP4}"
      ;;
    l4)
      MODEL_REPO="${MODEL_REPO:-arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4}"
      CTX_SIZE="${CTX_SIZE:-32768}"
      CTX_ARGS="--max-model-len ${CTX_SIZE}"
      TIER="${TIER:-standard}"
      WORKERS="${WORKERS:-24}"
      BATCH_PACKAGES="${BATCH_PACKAGES:-1}"
      GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
      HW_LABEL="${HARDWARE:-GPU-${PROFILE}-vLLM}"
      QUANT_LABEL="${QUANT_FORMAT:-NVFP4}"
      ;;
    jetson)
      MODEL_REPO="${MODEL_REPO:-arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4}"
      CTX_SIZE="${CTX_SIZE:-131072}"
      CTX_ARGS="--max-model-len ${CTX_SIZE}"
      TIER="${TIER:-longctx_first}"
      WORKERS="${WORKERS:-8}"
      BATCH_PACKAGES="${BATCH_PACKAGES:-2}"
      GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
      HW_LABEL="${HARDWARE:-Jetson-Orin-64GB-vLLM}"
      QUANT_LABEL="${QUANT_FORMAT:-NVFP4}"
      ;;
    a100)
      MODEL_REPO="${MODEL_REPO:-arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4}"
      CTX_SIZE="${CTX_SIZE:-}"
      [ -n "$CTX_SIZE" ] && CTX_ARGS="--max-model-len ${CTX_SIZE}"
      TIER="${TIER:-longctx_first}"
      WORKERS="${WORKERS:-48}"
      BATCH_PACKAGES="${BATCH_PACKAGES:-10}"
      GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
      VLLM_BACKEND_ARGS="--attention-backend TRITON_ATTN"
      HW_LABEL="${HARDWARE:-GPU-${PROFILE}-vLLM}"
      QUANT_LABEL="${QUANT_FORMAT:-NVFP4}"
      ;;
    h100|heavy)
      MODEL_REPO="${MODEL_REPO:-arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4}"
      CTX_SIZE="${CTX_SIZE:-}"
      [ -n "$CTX_SIZE" ] && CTX_ARGS="--max-model-len ${CTX_SIZE}"
      TIER="${TIER:-longctx_first}"
      WORKERS="${WORKERS:-64}"
      BATCH_PACKAGES="${BATCH_PACKAGES:-15}"
      GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
      HW_LABEL="${HARDWARE:-GPU-${PROFILE}-vLLM}"
      QUANT_LABEL="${QUANT_FORMAT:-NVFP4}"
      ;;
    5090|blackwell|b200|spark)
      MODEL_REPO="${MODEL_REPO:-arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4}"
      CTX_SIZE="${CTX_SIZE:-}"
      [ -n "$CTX_SIZE" ] && CTX_ARGS="--max-model-len ${CTX_SIZE}"
      TIER="${TIER:-longctx_first}"
      WORKERS="${WORKERS:-32}"
      BATCH_PACKAGES="${BATCH_PACKAGES:-10}"
      GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
      VLLM_BACKEND_ARGS="--linear-backend cutlass --moe-backend cutlass --attention-backend TRITON_ATTN"
      export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
      HW_LABEL="${HARDWARE:-Blackwell-${PROFILE}-vLLM}"
      QUANT_LABEL="${QUANT_FORMAT:-NVFP4}"
      ;;
    *)
      echo "[ERROR] Unknown vLLM PROFILE='$PROFILE' (supported: 4090, l4, jetson, a100, h100, heavy, 5090, blackwell, b200, spark)"
      echo "        Note: 12-16 GB GPUs (e.g. RTX 4080 SUPER, 5060 Ti 16 GB, T4) cannot fit 17.7 GB NVFP4 in vLLM;"
      echo "        use ghcr.io/arvedo/librememo-llamacpp:latest with PROFILE=16gb (or PROFILE=t4)."
      exit 1
      ;;
  esac

  PARSER_FILE="/cache/meta/hy_v3_v2_reasoning_parser.py"
  python3 -c "
from huggingface_hub import hf_hub_download
import shutil
p = hf_hub_download(repo_id='${MODEL_REPO}', filename='hy_v3_v2_reasoning_parser.py')
shutil.copy2(p, '${PARSER_FILE}')
"

  echo "[ENTRYPOINT] Starting vLLM: model=${MODEL_REPO} ctx=${CTX_SIZE:-native-262144} tier=${TIER} workers=${WORKERS}"
  # shellcheck disable=SC2086
  vllm serve "$MODEL_REPO" \
    $KV_ARGS \
    $VLLM_BACKEND_ARGS \
    $CTX_ARGS \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --enable-auto-tool-choice \
    --tool-call-parser hy_v3 \
    --reasoning-parser-plugin "$PARSER_FILE" \
    --reasoning-parser hy_v3_v2 \
    --trust-remote-code \
    --served-model-name "$SERVED_MODEL" \
    --host 127.0.0.1 \
    --port "$PORT" \
    $EXTRA_VLLM_ARGS \
    >/cache/vllm_server.log 2>&1 &
  SERVER_PID=$!

elif [ "$BACKEND" = "llamacpp" ]; then
  GGUF_REPO="${GGUF_REPO:-arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF}"
  GGUF_FILE="${GGUF_FILE:-Hy-Memory-30B-A3B-LibreChat-v2-b4-Q4_K_M.gguf}"
  case "$PROFILE" in
    16gb|4080|4080super|5060ti)
      # 16 GB VRAM + >=32 GB RAM (RTX 4080 SUPER, 4080, 5060 Ti 16 GB, 4070 Ti SUPER):
      # Keeps attention, shared layers & KV cache on GPU while streaming sparse MoE experts from system RAM.
      CTX_SIZE="${CTX_SIZE:-32768}"
      NP="${NP:-2}"
      EXTRA_LLAMA_ARGS="${EXTRA_LLAMA_ARGS:---kv-unified -ot .ffn_.*_exps.=CPU}"
      TIER="${TIER:-standard}"
      WORKERS="${WORKERS:-2}"
      BATCH_PACKAGES="${BATCH_PACKAGES:-1}"
      HW_LABEL="${HARDWARE:-CUDA-16GB-GGUF}"
      QUANT_LABEL="${QUANT_FORMAT:-GGUF-Q4_K_M}"
      ;;
    t4)
      CTX_SIZE="${CTX_SIZE:-16384}"
      NP="${NP:-1}"
      EXTRA_LLAMA_ARGS="${EXTRA_LLAMA_ARGS:---kv-unified -ot .ffn_.*_exps.=CPU}"
      TIER="${TIER:-standard}"
      WORKERS="${WORKERS:-1}"
      BATCH_PACKAGES="${BATCH_PACKAGES:-1}"
      HW_LABEL="${HARDWARE:-T4-15GB-GGUF}"
      QUANT_LABEL="${QUANT_FORMAT:-GGUF-Q4_K_M}"
      ;;
    4090)
      CTX_SIZE="${CTX_SIZE:-32768}"
      NP="${NP:-8}"
      TIER="${TIER:-standard}"
      WORKERS="${WORKERS:-8}"
      BATCH_PACKAGES="${BATCH_PACKAGES:-2}"
      HW_LABEL="${HARDWARE:-CUDA-${PROFILE}-GGUF}"
      QUANT_LABEL="${QUANT_FORMAT:-GGUF-Q4_K_M}"
      ;;
    l4)
      CTX_SIZE="${CTX_SIZE:-32768}"
      NP="${NP:-4}"
      TIER="${TIER:-standard}"
      WORKERS="${WORKERS:-4}"
      BATCH_PACKAGES="${BATCH_PACKAGES:-1}"
      HW_LABEL="${HARDWARE:-CUDA-${PROFILE}-GGUF}"
      QUANT_LABEL="${QUANT_FORMAT:-GGUF-Q4_K_M}"
      ;;
    jetson)
      CTX_SIZE="${CTX_SIZE:-131072}"
      NP="${NP:-4}"
      EXTRA_LLAMA_ARGS="${EXTRA_LLAMA_ARGS:---kv-unified}"
      TIER="${TIER:-longctx_first}"
      WORKERS="${WORKERS:-4}"
      BATCH_PACKAGES="${BATCH_PACKAGES:-2}"
      HW_LABEL="${HARDWARE:-Jetson-64GB-GGUF}"
      QUANT_LABEL="${QUANT_FORMAT:-GGUF-Q4_K_M}"
      ;;
    jetson_small)
      CTX_SIZE="${CTX_SIZE:-32768}"
      NP="${NP:-2}"
      EXTRA_LLAMA_ARGS="${EXTRA_LLAMA_ARGS:---kv-unified}"
      TIER="${TIER:-standard}"
      WORKERS="${WORKERS:-2}"
      BATCH_PACKAGES="${BATCH_PACKAGES:-1}"
      HW_LABEL="${HARDWARE:-Jetson-32GB-GGUF}"
      QUANT_LABEL="${QUANT_FORMAT:-GGUF-Q4_K_M}"
      ;;
    heavy|a100|5090)
      CTX_SIZE="${CTX_SIZE:-131072}"
      NP="${NP:-6}"
      EXTRA_LLAMA_ARGS="${EXTRA_LLAMA_ARGS:---kv-unified}"
      TIER="${TIER:-longctx_first}"
      WORKERS="${WORKERS:-6}"
      BATCH_PACKAGES="${BATCH_PACKAGES:-2}"
      HW_LABEL="${HARDWARE:-CUDA-Heavy-GGUF}"
      QUANT_LABEL="${QUANT_FORMAT:-GGUF-Q4_K_M}"
      ;;
    *)
      echo "[ERROR] Unknown llamacpp PROFILE='$PROFILE' (supported: 16gb, 4080, 4080super, 5060ti, t4, 4090, l4, jetson, jetson_small, heavy)"
      exit 1
      ;;
  esac

  echo "[ENTRYPOINT] Downloading/locating ${GGUF_REPO}:${GGUF_FILE} ..."
  MODEL_PATH="$(python3 -c "from huggingface_hub import hf_hub_download; print(hf_hub_download(repo_id='${GGUF_REPO}', filename='${GGUF_FILE}'))")"

  echo "[ENTRYPOINT] Starting llama-server: file=${GGUF_FILE} ctx=${CTX_SIZE} np=${NP} tier=${TIER} workers=${WORKERS}"
  # shellcheck disable=SC2086
  llama-server \
    -m "$MODEL_PATH" \
    --jinja -fa on -ngl 99 \
    -c "$CTX_SIZE" \
    -ctk q8_0 -ctv q8_0 \
    -np "$NP" \
    --alias "$SERVED_MODEL" \
    --host 127.0.0.1 \
    --port "$PORT" \
    $EXTRA_LLAMA_ARGS \
    >/cache/llama_server.log 2>&1 &
  SERVER_PID=$!
else
  echo "[ERROR] Unknown BACKEND='$BACKEND' (expected vllm or llamacpp)"
  exit 1
fi

echo "[ENTRYPOINT] Waiting for http://127.0.0.1:${PORT}/v1/models ..."
for _ in $(seq 1 360); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[ERROR] Inference server exited early. Last 60 log lines:"
    tail -n 60 /cache/*.log 2>/dev/null || true
    exit 1
  fi
  if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/v1/models', timeout=2)" >/dev/null 2>&1; then
    echo "[ENTRYPOINT] Inference server is healthy!"
    break
  fi
  sleep 2
done

WORKER_ARGS=(
  --repo "$REPO_FACTORY"
  --api-url "http://127.0.0.1:${PORT}/v1/chat/completions"
  --model "$SERVED_MODEL"
  --tier "$TIER"
  --workers "$WORKERS"
  --max-packages "$MAX_PACKAGES"
  --batch-packages "$BATCH_PACKAGES"
  --work-dir /cache/worker
  --hardware "$HW_LABEL"
  --quant-format "$QUANT_LABEL"
  --teacher-version "${TEACHER_VERSION:-v2-clean-b4}"
  --resume
)
if [ -n "${CONTRIBUTOR_NAME:-}" ]; then
  WORKER_ARGS+=(--contributor-name "$CONTRIBUTOR_NAME")
fi

echo "[ENTRYPOINT] Launching librememo-contribute (tier=${TIER}, workers=${WORKERS}, batch_packages=${BATCH_PACKAGES}, max_packages=${MAX_PACKAGES})"
exec librememo-contribute "${WORKER_ARGS[@]}"
