# Contributor Setup Guides — LibreMemo V2

**Everyone is welcome to contribute — and every single package helps!**
We are currently in **continuous testing & final Teacher/Judge iteration** (heading toward our **`10B`-token Architecture Preview** of `LibreMemo_1.8B`), so early contributions both feed training and help us catch real-world edge cases. Every valid submission passing automated checks is merged and credited in `CONTRIBUTORS.md`.

> **No Git LFS required!** All contributor code lives in this tiny `< 2 MB` GitHub repo (`https://github.com/Arvedo/librememo`), while datasets and teacher weights live cleanly on Hugging Face.

## Core Rules (All Contributors)
- **Never cap AI outputs:** Zero `max_tokens`, `max_output_tokens`, or thinking-length caps.
- **Free Hugging Face Write token:** Create one at [`huggingface.co/settings/tokens`](https://huggingface.co/settings/tokens) (Write scope lets the worker open PRs on `refs/pr/*` without write access to `main`).
- **Auto-detect hardware first:**
  ```bash
  pip install "git+https://github.com/Arvedo/librememo.git"
  librememo-detect-hw
  ```

---

## 1. 16 GB VRAM GPUs + `>= 32 GB` System RAM (`RTX 4080 SUPER`, `RTX 4080`, `RTX 5060 Ti 16 GB`, `RTX 4070 Ti SUPER`)

> **Why NOT vLLM NVFP4 here?** The `Hy-Memory-30B-A3B-LibreChat-NVFP4` weights alone require **`~17.67 GB` VRAM**, so vLLM will OOM on 16 GB cards. Because this is a sparse MoE (`30B` total / `3B` active), **`llama.cpp` GGUF `Q4_K_M` with MoE expert CPU offload (`-ot ".ffn_.*_exps.=CPU"`)** keeps attention, shared layers, and the `32k` KV cache on GPU while streaming active experts smoothly from system RAM!

**Option A — Prebuilt Docker (`PROFILE=16gb`, Linux / WSL2):**
```bash
docker run -d --restart unless-stopped --gpus all \
  -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME="Your Name" -e PROFILE=16gb \
  -v librememo_cache:/cache ghcr.io/arvedo/librememo-llamacpp:latest
```

**Option B — Native Windows or Linux (`llama.cpp` + `pip`):**
```bash
pip install "git+https://github.com/Arvedo/librememo.git"
huggingface-cli login

# Terminal 1: llama-server (attention + KV cache on GPU, MoE experts in RAM)
llama-server -hf arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF:Hy-Memory-30B-A3B-LibreChat-v2-b3-Q4_K_M.gguf \
  --jinja -fa on -ngl 99 --kv-unified -ot ".ffn_.*_exps.=CPU" \
  -c 32768 -ctk q8_0 -ctv q8_0 -np 2 --alias hy-memory-v2-clean --port 8000

# Terminal 2: contributor worker (standard tier only -> zero prompt truncation)
librememo-contribute \
  --api-url http://127.0.0.1:8000/v1/chat/completions \
  --model hy-memory-v2-clean --tier standard --workers 2 --batch-packages 1 \
  --hardware "RTX 4080 SUPER 16GB" --quant-format "GGUF-Q4_K_M" \
  --contributor-name "Your Name" --max-packages 20 --resume
```

---

## 2. 22–24 GB VRAM GPUs (`RTX 4090`, `RTX 3090`, `Colab L4`) — `vLLM` NVFP4 @ `32k`

**Option A — Prebuilt Docker (recommended):**
```bash
docker run -d --restart unless-stopped --gpus all \
  -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME="Your Name" -e PROFILE=4090 \
  -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest
```

**Option B — Native Linux / WSL2:**
```bash
pip install -U vllm "git+https://github.com/Arvedo/librememo.git"
huggingface-cli download arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4 hy_v3_v2_reasoning_parser.py --local-dir ./meta

vllm serve arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4 \
  --kv-cache-dtype fp8 --max-model-len 32768 \
  --enable-prefix-caching --enable-chunked-prefill \
  --enable-auto-tool-choice --tool-call-parser hy_v3 \
  --reasoning-parser-plugin ./meta/hy_v3_v2_reasoning_parser.py --reasoning-parser hy_v3_v2 \
  --trust-remote-code --served-model-name hy-memory-v2-clean --port 8000

librememo-contribute \
  --api-url http://127.0.0.1:8000/v1/chat/completions \
  --model hy-memory-v2-clean --tier standard --workers 24 --batch-packages 5 \
  --hardware "RTX 4090 24GB" --quant-format "NVFP4" --contributor-name "Your Name" --resume
```

---

## 3. High-VRAM Nodes (`RTX 5090 32 GB`, `A100 40/80 GB`, `H100 80 GB`, `RTX PRO 6000 96 GB`, `DGX Spark`)

Use `--tier longctx_first` so heavy nodes drain `longctx/` packages (`8k–115k`) first and fall back to `standard/` automatically:
```bash
# PROFILE: 5090 | a100 | h100 | blackwell | spark
docker run -d --restart unless-stopped --gpus all \
  -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME="Your Name" -e PROFILE=a100 \
  -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest
```

---

## 4. NVIDIA Jetson Orin (`64 GB`, `SM_87`) & Jetson Thor (`dusty-nv/jetson-containers`)

Built directly on [`dusty-nv/jetson-containers`](https://github.com/dusty-nv/jetson-containers) (`dustynv/vllm` or `dustynv/llama_cpp`) — zero manual JetPack compilation! See [`jetson-containers/README.md`](../jetson-containers/README.md) for both Docker and `jetson-containers build` commands:
```bash
docker build -f docker/Dockerfile.jetson -t librememo-jetson .
docker run -d --restart unless-stopped --runtime nvidia \
  -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME="Your Name" -e PROFILE=jetson \
  -v librememo_cache:/cache librememo-jetson
```

---

## 5. Apple Silicon Macs (`>= 24 GB` RAM — Native Metal)

```bash
git clone https://github.com/Arvedo/librememo.git && cd librememo
HF_TOKEN=hf_... CONTRIBUTOR_NAME="Your Name" bash scripts/mac_m4_contribute.sh
# Optional llama.cpp Metal alternative:
HF_TOKEN=hf_... CONTRIBUTOR_NAME="Your Name" BACKEND=llamacpp bash scripts/mac_m4_contribute.sh
```
- `>= 48 GB` Unified RAM automatically selects `131,072` ctx & `--tier longctx_first`.
- `24–32 GB` Unified RAM automatically selects `32,768` ctx & `--tier standard`.

---

## 6. Google Colab (1-Click Notebook)
Open [`LibreMemo_V2_Colab_Worker.ipynb`](https://colab.research.google.com/drive/1UnmHDdJRdnqjrP828QTZ43qGpd-hEYM4), add `HF_TOKEN` in Colab Secrets, and click **Run All**. Auto-selects `vLLM NVFP4` on `G4`/`H100`/`A100` and `llama.cpp` GGUF on `L4`/`T4`.
