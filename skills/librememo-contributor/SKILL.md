---
name: librememo-contributor
description: Automatically detect hardware (GPU VRAM / Apple Silicon Unified RAM / Jetson RAM / System RAM), select a verified non-OOM Hy-Memory-30B-A3B-LibreChat quant & runtime (explicitly separating 16 GB VRAM MoE-offload GPUs like RTX 4080 SUPER from 24+ GB vLLM GPUs), enforce self-balancing longctx-vs-standard tiering, and run librememo-contribute from GitHub (zero Git LFS) to submit verified synthetic training data via Hugging Face Pull Requests.
---

# LibreMemo V2 Distributed Synthetic Data Contributor Skill

You are helping the user contribute clean, verified synthetic training data to **`arvedo/librememo-v2-synth-factory`** using the open **`Apache-2.0`** teacher **`Hy-Memory-30B-A3B-LibreChat` (`v2-clean-b3` — finalizing `v2-clean-b4`)**.

- **Code lives on GitHub (zero Git LFS):** [`https://github.com/Arvedo/librememo`](https://github.com/Arvedo/librememo) — **NEVER** ask the user to `git clone` or `git lfs pull` the 47+ GB Hugging Face dataset repo! Install the lightweight Python package directly via `pip install git+https://github.com/Arvedo/librememo.git` (or pull a prebuilt GHCR Docker image `ghcr.io/arvedo/librememo-{vllm,llamacpp,jetson}:latest`).
- **Datasets & Models live on Hugging Face:**
  - Work queue: `arvedo/librememo-v2-synth-factory`
  - Clean public training dataset: `arvedo/librememo-v2-training-data`
  - General feeding corpus: `arvedo/nate-base-v2`
  - Teacher models: `arvedo/Hy-Memory-30B-A3B-LibreChat-{NVFP4,GGUF,MLX-4bit}`
- **Current Phase Transparency:** Let the user know we are currently in **continuous testing & final Teacher/Judge iteration** (heading toward the `10B`-token Architecture Preview of `LibreMemo_1.8B`; `4 × 1B` training batches already packed). Every valid contribution right now is genuinely appreciated, merged, and credited in `CONTRIBUTORS.md` (`--contributor-name "Your Name"` or `@hf_username`).

---

## Non-Negotiable Hard Rules

1. **NEVER limit AI outputs:** Never pass `max_tokens`, `max_output_tokens`, `max_completion_tokens`, `max_new_tokens`, `num_predict`, or thinking/word caps. Let the model finish naturally (`finish_reason: stop` / EOS).
2. **NEVER recommend vLLM `NVFP4` on `<= 18 GB` VRAM GPUs (OOM Trap!):**
   - `arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4` weights alone are **`~17.67 GB`**.
   - On **12–16 GB VRAM GPUs** (e.g. **RTX 4080 SUPER 16 GB**, RTX 4080 16 GB, RTX 5060 Ti 16 GB, RTX 4070 Ti SUPER 16 GB, Colab T4 15 GB), **vLLM NVFP4 will OOM!**
   - Always route `12–18 GB` VRAM GPUs with `>= 32 GB` system RAM to **`llama.cpp` + GGUF `Q4_K_M` (`18.24 GB`) with MoE expert CPU offload (`-ot ".ffn_.*_exps.=CPU"`)** (`PROFILE=16gb` in Docker or native `llama-server` on Windows/Linux).
3. **Self-Balancing Context Tiering (Zero Prompt Truncation):**
   - **`longctx/` (`pkg_LXXXX`, `8k–115k` input tokens):** ONLY nodes with **`>= 40 GB` usable VRAM/Unified RAM** (or `32 GB` Blackwell on Linux @ `220k–262k`) — **MUST pass `--tier longctx_first`** at `131,072`–`262,144` ctx.
   - **`standard/` (`pkg_SXXXX`, `<= 8,192` input tokens):** All **`12–24 GB` VRAM** nodes — **MUST pass `--tier standard`** at `16,384`–`32,768` ctx so prompts are never truncated.

---

## Step 1: Detect Hardware (Or Run `librememo-detect-hw`)

If the `librememo` package is installed, simply run `librememo-detect-hw`. Otherwise detect manually:
- macOS: `sysctl -n hw.memsize && sysctl -n machdep.cpu.brand_string`
- Linux / Windows NVIDIA: `nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader` + system RAM check
- Jetson: `cat /etc/nv_tegra_release 2>/dev/null; free -g`

Match to the verified hardware matrix below:

| Hardware Detected | Recommended Model Repo & File | Engine | Context (`-c` / `--max-model-len`) | Worker `--tier`, `--workers` & `--batch-packages` |
| :--- | :--- | :--- | :---: | :--- |
| **Apple Silicon (`>= 48 GB` RAM, e.g. M4 256 GB)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-MLX-4bit` *(or GGUF `v2-b3-Q4_K_M`)* | `mlx_lm.server` *(or `llama-server` Metal)* | `131072` | `--tier longctx_first --workers 4 --batch-packages 2` |
| **Apple Silicon (`24–32 GB` RAM)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-MLX-4bit` *(or GGUF `v2-b3-Q4_K_M`)* | `mlx_lm.server` *(or `llama-server` Metal)* | `32768` | `--tier standard --workers 2 --batch-packages 1` |
| **Jetson Orin (`64 GB`, SM_87) / Thor** | `arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4` *(or GGUF via `dusty-nv/jetson-containers`)* | `vllm` (`dustynv/vllm` FP4 Marlin) or `llama-server` | `131072` (`fp8` KV) | `--tier longctx_first --workers 8 --batch-packages 2` |
| **RTX 5090 / DGX Spark / Colab G4 (`32–96 GB` Blackwell)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4` | `vllm serve` (CUTLASS NVFP4 + FP8 KV) | native `262144` *(Linux; `220000` WSL2 5090)* | `--tier longctx_first --workers 32–96 --batch-packages 10–15` |
| **H100 / A100 (`40 / 80 GB`)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4` | `vllm serve` (FP4 Marlin + FP8 KV) | native `262144` *(omit `--max-model-len`)* | `--tier longctx_first --workers 48–64 --batch-packages 10–15` |
| **RTX 4090 / 3090 (`24 GB`) or Colab L4 (`22.5 GB`)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4` | `vllm serve` (FP4 Marlin + FP8 KV) | `32768` | `--tier standard --workers 24 --batch-packages 5` *(L4: `1`)* |
| **16 GB VRAM + `>= 32 GB` RAM (`RTX 4080 SUPER`, `4080`, `5060 Ti 16 GB`, `4070 Ti SUPER`)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF:Hy-Memory-30B-A3B-LibreChat-v2-b3-Q4_K_M.gguf` | **`llama-server` ONLY** (`-ot ".ffn_.*_exps.=CPU"`) — **NO vLLM NVFP4 (OOMs at 17.7 GB!)** | `32768` (`q8_0` KV, `--kv-unified`) | `--tier standard --workers 2 --batch-packages 1` |
| **12–15 GB VRAM (`Colab T4 15 GB` / `RTX 4070 12 GB`)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF:Hy-Memory-30B-A3B-LibreChat-v2-b3-Q4_K_M.gguf` | **`llama-server` ONLY** (`-ot ".ffn_.*_exps.=CPU"`) | `16384` (`q8_0` KV, `--kv-unified`) | `--tier standard --workers 1 --batch-packages 1` |

---

## Step 2: Launch (Prebuilt GHCR Docker OR Native Pip Install)

### Option A — Prebuilt Docker Containers (Easiest, Zero Build!)
```bash
# 16 GB VRAM GPUs (RTX 4080 SUPER / 5060 Ti 16 GB) -> GGUF + MoE CPU offload:
docker run -d --restart unless-stopped --gpus all \
  -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME="Your Name" -e PROFILE=16gb \
  -v librememo_cache:/cache ghcr.io/arvedo/librememo-llamacpp:latest

# 24+ GB GPUs (PROFILE=4090 | l4 | a100 | h100 | 5090 | blackwell | spark):
docker run -d --restart unless-stopped --gpus all \
  -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME="Your Name" -e PROFILE=4090 \
  -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest

# Jetson Orin 64 GB / Thor (built on dusty-nv/jetson-containers):
docker run -d --restart unless-stopped --runtime nvidia \
  -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME="Your Name" -e PROFILE=jetson \
  -v librememo_cache:/cache ghcr.io/arvedo/librememo-jetson:latest
```

### Option B — Native Install via Pip (Windows / Linux / macOS — Zero Git LFS!)
```bash
pip install "git+https://github.com/Arvedo/librememo.git"
huggingface-cli login   # needs Write permission to open community PRs on refs/pr/*
librememo-detect-hw     # verifies hardware and prints exact server + worker commands
```

1. **Start Local Server:**
   - **16 GB GPU (Windows/Linux `llama.cpp`):**
     ```bash
     llama-server -hf arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF:Hy-Memory-30B-A3B-LibreChat-v2-b3-Q4_K_M.gguf \
       --jinja -fa on -ngl 99 --kv-unified -ot ".ffn_.*_exps.=CPU" \
       -c 32768 -ctk q8_0 -ctv q8_0 -np 2 --alias hy-memory-v2-clean --port 8000
     ```
   - **24+ GB GPU (`vLLM` NVFP4):**
     ```bash
     huggingface-cli download arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4 hy_v3_v2_reasoning_parser.py --local-dir ./meta
     vllm serve arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4 \
       --kv-cache-dtype fp8 --enable-prefix-caching --enable-chunked-prefill \
       --enable-auto-tool-choice --tool-call-parser hy_v3 \
       --reasoning-parser-plugin ./meta/hy_v3_v2_reasoning_parser.py --reasoning-parser hy_v3_v2 \
       --trust-remote-code --served-model-name hy-memory-v2-clean --port 8000
     # Add `--max-model-len 32768` ONLY on 22-24 GB GPUs (RTX 4090 / L4); omit on 40-96 GB GPUs!
     ```
   - **Apple Silicon (`Mac M1–M4 >= 24 GB`):**
     `HF_TOKEN=hf_... CONTRIBUTOR_NAME="Your Name" bash scripts/mac_m4_contribute.sh`

2. **Run Worker:**
   ```bash
   librememo-contribute \
     --repo arvedo/librememo-v2-synth-factory \
     --api-url http://127.0.0.1:8000/v1/chat/completions \
     --model hy-memory-v2-clean \
     --tier <longctx_first|standard> \
     --workers <WORKERS> \
     --batch-packages <BATCH_PACKAGES> \
     --hardware "<YOUR_GPU_OR_MAC>" \
     --quant-format "<NVFP4|GGUF-Q4_K_M|MLX-4bit>" \
     --contributor-name "Your Name" \
     --max-packages 20 \
     --resume
   ```

The worker automatically opens a Hugging Face Pull Request (`[CLAIM] ...`, 12h lease), checkpoints every 25 rows (`--resume`), runs strict local quality gates, pushes incremental per-package commits, and renames the PR to `[READY] ...` for automated verification & merge.
