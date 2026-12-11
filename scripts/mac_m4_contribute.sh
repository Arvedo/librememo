#!/usr/bin/env bash
set -euo pipefail

# Native 1-command LibreMemo V2 contributor script for Apple Silicon Macs (M1/M2/M3/M4)
# Supports MODE=teacher (default: Hy-Memory-30B-A3B) and MODE=enrich (Wave-8B Qwen4-35B-A3B / OpenRouter).
# Uses Apple Metal natively (Docker Desktop on macOS has no Metal GPU passthrough).

if [ -z "${HF_TOKEN:-}" ]; then
  echo "[ERROR] HF_TOKEN is required (create a free WRITE token at https://huggingface.co/settings/tokens)."
  echo "Teacher usage: HF_TOKEN=hf_... CONTRIBUTOR_NAME=\"Your Name\" bash scripts/mac_m4_contribute.sh"
  echo "Enrich usage:  MODE=enrich HF_TOKEN=hf_... CONTRIBUTOR_NAME=\"Your Name\" bash scripts/mac_m4_contribute.sh"
  exit 1
fi

CACHE_DIR="${LIBREMEMO_CACHE:-$HOME/.cache/librememo}"
export HF_HOME="${HF_HOME:-$CACHE_DIR/huggingface}"
mkdir -p "$CACHE_DIR/worker" "$CACHE_DIR/enricher" "$HF_HOME"

RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
RAM_GB=$(( RAM_BYTES / 1024 / 1024 / 1024 ))
CHIP_NAME="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo Apple-Silicon)"

MODE="${MODE:-teacher}"
BACKEND="${BACKEND:-mlx}"
PORT="${PORT:-8010}"
MAX_PACKAGES="${MAX_PACKAGES:-999}"
MAX_UNITS="${MAX_UNITS:-999}"
MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-24576}"
REPO_FACTORY="${REPO_FACTORY:-arvedo/librememo-v2-synth-factory}"

VENV_DIR="$CACHE_DIR/venv"
if [ ! -x "$VENV_DIR/bin/python3" ]; then
  echo "[SETUP] Creating Python venv at $VENV_DIR ..."
  python3 -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/pip" install -q -U pip

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [ -f "$REPO_ROOT/pyproject.toml" ]; then
  "$VENV_DIR/bin/pip" install -q -e "$REPO_ROOT"
else
  "$VENV_DIR/bin/pip" install -q -U "git+https://github.com/Arvedo/librememo.git"
fi

SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[MAC] Stopping local inference server (PID $SERVER_PID)..."
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [ "$MODE" = "enrich" ]; then
  if [ "$BACKEND" = "openrouter" ] || { [ "$RAM_GB" -lt 48 ] && [ -n "${OPENROUTER_API_KEY:-}" ]; }; then
    ENRICH_MODEL="${MODEL_REPO:-qwen/qwen4-35b-a3b}"
    WORKERS="${WORKERS:-12}"
    BATCH_UNITS="${BATCH_UNITS:-2}"
    MAX_USD="${MAX_USD:-5.0}"
    ENRICH_ARGS=(
      --repo "$REPO_FACTORY"
      --backend openrouter
      --model "$ENRICH_MODEL"
      --tier "${TIER:-balanced}"
      --workers "$WORKERS"
      --batch-units "$BATCH_UNITS"
      --max-units "$MAX_UNITS"
      --max-usd "$MAX_USD"
      --max-output-tokens "$MAX_OUTPUT_TOKENS"
      --cache-dir "$CACHE_DIR/enricher"
      --hardware "Apple-${RAM_GB}GB-OpenRouter"
      --resume
    )
    if [ -n "${CONTRIBUTOR_NAME:-}" ]; then
      ENRICH_ARGS+=(--contributor-name "$CONTRIBUTOR_NAME")
    fi
    echo "[MAC] Starting Wave-8B OpenRouter enricher (model=${ENRICH_MODEL}, max_usd=${MAX_USD})"
    exec "$VENV_DIR/bin/librememo-enrich" "${ENRICH_ARGS[@]}"
  fi

  if [ "$RAM_GB" -lt 48 ]; then
    echo "[ERROR] Detected ${RAM_GB} GB Unified RAM (< 48 GB needed for local Qwen4-35B-A3B 29.1 GB 4-bit weights)."
    echo "        Run Wave-8B enrichment via OpenRouter instead (zero local RAM/VRAM, ~\$0.35-\$0.55 per 1,000 chats):"
    echo "          MODE=enrich BACKEND=openrouter HF_TOKEN=hf_... OPENROUTER_API_KEY=sk-or-... MAX_USD=5.0 bash scripts/mac_m4_contribute.sh"
    exit 1
  fi

  if [ "$RAM_GB" -ge 64 ]; then
    DEFAULT_ENRICH_CTX=65536
    DEFAULT_ENRICH_WORKERS=4
  else
    DEFAULT_ENRICH_CTX=40960
    DEFAULT_ENRICH_WORKERS=2
  fi
  ENRICH_CTX="${CTX_SIZE:-$DEFAULT_ENRICH_CTX}"
  WORKERS="${WORKERS:-$DEFAULT_ENRICH_WORKERS}"
  BATCH_UNITS="${BATCH_UNITS:-2}"

  if [ "$BACKEND" = "mlx" ]; then
    "$VENV_DIR/bin/pip" install -q -U mlx-lm
    MODEL_REPO="${MODEL_REPO:-mlx-community/Qwen4-35B-A3B-4bit-text}"
    SERVED_MODEL="$MODEL_REPO"
    ENRICH_BACKEND="mlx"
    echo "[MAC] Detected ${RAM_GB} GB RAM (${CHIP_NAME}) -> starting mlx_lm.server (${MODEL_REPO}, --max-tokens ${MAX_OUTPUT_TOKENS})"
    "$VENV_DIR/bin/python3" -m mlx_lm.server \
      --model "$MODEL_REPO" \
      --max-tokens "$MAX_OUTPUT_TOKENS" \
      --host 127.0.0.1 \
      --port "$PORT" \
      >"$CACHE_DIR/enrich_server.log" 2>&1 &
    SERVER_PID=$!
  elif [ "$BACKEND" = "llamacpp" ]; then
    if ! command -v llama-server >/dev/null 2>&1; then
      if command -v brew >/dev/null 2>&1; then
        echo "[SETUP] Installing llama.cpp via Homebrew..."
        brew install llama.cpp
      else
        echo "[ERROR] llama-server not found and Homebrew is not installed. Run: brew install llama.cpp"
        exit 1
      fi
    fi
    GGUF_REPO="${GGUF_REPO:-unsloth/Qwen4-35B-A3B-GGUF}"
    GGUF_TAG="${GGUF_TAG:-UD-Q4_K_M}"
    SERVED_MODEL="qwen4-35b-a3b"
    ENRICH_BACKEND="llamacpp"
    echo "[MAC] Detected ${RAM_GB} GB RAM (${CHIP_NAME}) -> starting llama-server (${GGUF_REPO}:${GGUF_TAG}, -c ${ENRICH_CTX}, -np ${WORKERS})"
    llama-server \
      -hf "${GGUF_REPO}:${GGUF_TAG}" \
      --jinja -fa on -ngl 99 --kv-unified \
      -c "$ENRICH_CTX" -ctk q8_0 -ctv q8_0 -np "$WORKERS" \
      --alias "$SERVED_MODEL" --host 127.0.0.1 --port "$PORT" \
      >"$CACHE_DIR/enrich_server.log" 2>&1 &
    SERVER_PID=$!
  else
    echo "[ERROR] Unknown enrich BACKEND='$BACKEND' (expected mlx, llamacpp, or openrouter)"
    exit 1
  fi

  echo "[MAC] Waiting for http://127.0.0.1:${PORT}/v1/models ..."
  for _ in $(seq 1 360); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[ERROR] Server exited early. Check $CACHE_DIR/enrich_server.log:"
      tail -n 60 "$CACHE_DIR/enrich_server.log" 2>/dev/null || true
      exit 1
    fi
    if "$VENV_DIR/bin/python3" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/v1/models', timeout=2)" >/dev/null 2>&1; then
      echo "[MAC] Enricher inference server is healthy!"
      break
    fi
    sleep 2
  done

  ENRICH_ARGS=(
    --repo "$REPO_FACTORY"
    --backend "$ENRICH_BACKEND"
    --api-url "http://127.0.0.1:${PORT}/v1/chat/completions"
    --model "$SERVED_MODEL"
    --tier "${TIER:-balanced}"
    --workers "$WORKERS"
    --batch-units "$BATCH_UNITS"
    --max-units "$MAX_UNITS"
    --max-output-tokens "$MAX_OUTPUT_TOKENS"
    --cache-dir "$CACHE_DIR/enricher"
    --hardware "Apple-${RAM_GB}GB-Metal"
    --resume
  )
  if [ -n "${CONTRIBUTOR_NAME:-}" ]; then
    ENRICH_ARGS+=(--contributor-name "$CONTRIBUTOR_NAME")
  fi

  echo "[MAC] Starting librememo-enrich (backend=${ENRICH_BACKEND}, workers=${WORKERS}, batch_units=${BATCH_UNITS})"
  exec "$VENV_DIR/bin/librememo-enrich" "${ENRICH_ARGS[@]}"
fi

if [ "$MODE" != "teacher" ]; then
  echo "[ERROR] Unknown MODE='$MODE' (expected teacher or enrich)"
  exit 1
fi

if [ "$RAM_GB" -ge 48 ]; then
  DEFAULT_TIER="longctx_first"
  DEFAULT_CTX=131072
  DEFAULT_WORKERS=4
  DEFAULT_BATCH_PACKAGES=2
  DEFAULT_MLX_REPO="arvedo/Hy-Memory-30B-A3B-LibreChat-MLX-4bit"
  DEFAULT_GGUF_FILE="Hy-Memory-30B-A3B-LibreChat-v2-b4-Q4_K_M.gguf"
elif [ "$RAM_GB" -ge 24 ]; then
  DEFAULT_TIER="standard"
  DEFAULT_CTX=32768
  DEFAULT_WORKERS=2
  DEFAULT_BATCH_PACKAGES=1
  DEFAULT_MLX_REPO="arvedo/Hy-Memory-30B-A3B-LibreChat-MLX-4bit"
  DEFAULT_GGUF_FILE="Hy-Memory-30B-A3B-LibreChat-v2-b4-Q4_K_M.gguf"
else
  echo "[ERROR] Detected ${RAM_GB} GB Unified RAM (< 24 GB minimum for the 30B-A3B teacher)."
  exit 1
fi

TIER="${TIER:-$DEFAULT_TIER}"
CTX_SIZE="${CTX_SIZE:-$DEFAULT_CTX}"
WORKERS="${WORKERS:-$DEFAULT_WORKERS}"
BATCH_PACKAGES="${BATCH_PACKAGES:-$DEFAULT_BATCH_PACKAGES}"

if [ "$BACKEND" = "mlx" ]; then
  "$VENV_DIR/bin/pip" install -q -U mlx-lm
  if ! "$VENV_DIR/bin/python3" -c "import mlx_lm.models.hy_v3" >/dev/null 2>&1; then
    echo "[SETUP] Installing mlx-lm with hy_v3 support (PR #1211)..."
    "$VENV_DIR/bin/pip" install -q -U "git+https://github.com/ml-explore/mlx-lm.git@refs/pull/1211/head"
  fi
  MODEL_REPO="${MODEL_REPO:-$DEFAULT_MLX_REPO}"
  SERVED_MODEL="$MODEL_REPO"
  QUANT_LABEL="${QUANT_FORMAT:-MLX-4bit}"
  echo "[MAC] Detected ${RAM_GB} GB RAM (${CHIP_NAME}) -> starting mlx_lm.server (${MODEL_REPO}, --max-tokens ${MAX_OUTPUT_TOKENS}, tier=${TIER})"
  "$VENV_DIR/bin/python3" -m mlx_lm.server \
    --model "$MODEL_REPO" \
    --max-tokens "$MAX_OUTPUT_TOKENS" \
    --host 127.0.0.1 \
    --port "$PORT" \
    >"$CACHE_DIR/server.log" 2>&1 &
  SERVER_PID=$!
elif [ "$BACKEND" = "llamacpp" ]; then
  if ! command -v llama-server >/dev/null 2>&1; then
    if command -v brew >/dev/null 2>&1; then
      echo "[SETUP] Installing llama.cpp via Homebrew..."
      brew install llama.cpp
    else
      echo "[ERROR] llama-server not found and Homebrew is not installed. Run: brew install llama.cpp"
      exit 1
    fi
  fi
  GGUF_REPO="${GGUF_REPO:-arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF}"
  GGUF_FILE="${GGUF_FILE:-$DEFAULT_GGUF_FILE}"
  SERVED_MODEL="hy-memory-v2-clean"
  QUANT_LABEL="${QUANT_FORMAT:-GGUF-Q4_K_M}"
  echo "[MAC] Downloading/locating ${GGUF_REPO}:${GGUF_FILE} ..."
  MODEL_PATH="$("$VENV_DIR/bin/python3" -c "from huggingface_hub import hf_hub_download; print(hf_hub_download(repo_id='${GGUF_REPO}', filename='${GGUF_FILE}'))")"
  echo "[MAC] Detected ${RAM_GB} GB RAM (${CHIP_NAME}) -> starting llama-server (ctx=${CTX_SIZE}, np=${WORKERS}, tier=${TIER})"
  llama-server \
    -m "$MODEL_PATH" \
    --jinja -fa on -ngl 99 --kv-unified \
    -c "$CTX_SIZE" -ctk q8_0 -ctv q8_0 -np "$WORKERS" \
    --alias "$SERVED_MODEL" --host 127.0.0.1 --port "$PORT" \
    >"$CACHE_DIR/server.log" 2>&1 &
  SERVER_PID=$!
else
  echo "[ERROR] Unknown BACKEND='$BACKEND' (expected mlx or llamacpp)"
  exit 1
fi

echo "[MAC] Waiting for http://127.0.0.1:${PORT}/v1/models ..."
for _ in $(seq 1 360); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[ERROR] Server exited early. Check $CACHE_DIR/server.log:"
    tail -n 60 "$CACHE_DIR/server.log" 2>/dev/null || true
    exit 1
  fi
  if "$VENV_DIR/bin/python3" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/v1/models', timeout=2)" >/dev/null 2>&1; then
    echo "[MAC] Inference server is healthy!"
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
  --work-dir "$CACHE_DIR/worker"
  --hardware "Apple-${RAM_GB}GB-Metal"
  --quant-format "$QUANT_LABEL"
  --teacher-version "${TEACHER_VERSION:-v2-clean-b4}"
  --resume
)
if [ -n "${CONTRIBUTOR_NAME:-}" ]; then
  WORKER_ARGS+=(--contributor-name "$CONTRIBUTOR_NAME")
fi

echo "[MAC] Starting librememo-contribute (tier=${TIER}, workers=${WORKERS}, batch_packages=${BATCH_PACKAGES}, max_packages=${MAX_PACKAGES})"
exec "$VENV_DIR/bin/librememo-contribute" "${WORKER_ARGS[@]}"
