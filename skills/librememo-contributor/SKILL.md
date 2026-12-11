---
name: librememo-contributor
description: Automatically detect hardware (GPU VRAM / Apple Silicon Unified RAM / Jetson RAM / System RAM), select a verified non-OOM Hy-Memory-30B-A3B-LibreChat teacher runtime OR Wave-8B blind-chat enrichment runtime (Qwen4-35B-A3B Apache-2.0 / DeepSeek-V4.1-Flash MIT via OpenRouter, vLLM, SGLang, llama-server, or mlx_lm.server), enforce 131k-safe tiering and loop-safe output ceilings, and submit verified synthetic training data via Hugging Face Pull Requests.
---

# LibreMemo V2 Distributed Synthetic Data Contributor Skill

You are helping the user contribute clean, verified synthetic training data to **`arvedo/librememo-v2-synth-factory`** in one of two modes:
1. **Teacher trace generation (`librememo-contribute`):** Runs the open Apache-2.0 teacher `Hy-Memory-30B-A3B-LibreChat` (`v2-clean-b4` / `b4-dpo`) on 16 GB+ GPUs, Apple Silicon Macs (≥ 24 GB RAM), Jetson, or Colab.
2. **Wave-8B blind-chat enrichment (`librememo-enrich`, alias `librememo-contribute enrich`):** Enriches diverted blind `ZERO_OP` transcripts in `enrichment_needed/units/` using approved open-weight models (`Qwen4-35B-A3B` Apache-2.0 or `DeepSeek-V4.1-Flash` MIT) via zero-GPU OpenRouter or local `vLLM` / `SGLang` / `llama-server` / `mlx_lm.server`.

- **Code lives on GitHub (zero Git LFS):** [`https://github.com/Arvedo/librememo`](https://github.com/Arvedo/librememo) — **NEVER** ask the user to `git clone` or `git lfs pull` the 47+ GB Hugging Face dataset repo! Install the lightweight Python package directly via `pip install git+https://github.com/Arvedo/librememo.git` (or pull a prebuilt GHCR Docker image `ghcr.io/arvedo/librememo-{vllm,llamacpp,jetson}:latest`).
- **Datasets & Models live on Hugging Face:**
  - Work queue: `arvedo/librememo-v2-synth-factory` (`requests/`, `submissions/`, `enrichment_needed/units/`, `enrichment_submissions/`)
  - Clean public training dataset: `arvedo/librememo-v2-training-data`
  - General feeding corpus: `arvedo/nate-base-v2`
  - Teacher models: `arvedo/Hy-Memory-30B-A3B-LibreChat-{NVFP4,GGUF,MLX-4bit}`
- **Current Phase Transparency:** Every valid Teacher or Wave-8B Enrichment contribution passing automated checks is merged and credited in `CONTRIBUTORS.md` (`--contributor-name "Your Name"` or `@hf_username`).

---

## Non-Negotiable Hard Rules

1. **Use generous loop-safe ceilings — never small output caps (512–8,192):**
   - On **Teacher runs (`librememo-contribute`)**, leave `max_tokens`, `max_output_tokens`, and thinking caps unset so the teacher stops naturally.
   - On **Wave-8B Enrichment runs (`librememo-enrich`)**, use the loop-safe default `--max-output-tokens 24576` (pass `0` to omit completely) and ALWAYS pass `--max-tokens 24576` to `mlx_lm.server` (which otherwise silently truncates at 512 tokens).
2. **Protect the 131k student context target:**
   - **Teacher `longctx/` (`pkg_LXXXX`, 8k–115k input tokens):** Only nodes with ≥ 40 GB usable VRAM/Unified RAM (or 32 GB Blackwell on Linux at 220k–262k) — MUST pass `--tier longctx_first` at 131,072–262,144 ctx. Ultra-longctx (`64k–110k`, `pkg_L25xxx..L29xxx` and Wave-8B `pkg_L35xxx..L39xxx`) requires ≥ 131k Teacher context (`--allow-ultra-longctx`).
   - **Teacher `standard/` (`pkg_SXXXX`, ≤ 8,192 input tokens):** All 12–24 GB VRAM nodes — MUST pass `--tier standard` at 16,384–32,768 ctx so prompts are never truncated.
   - **Wave-8B Enricher local server context (`40k–65k` is 131k-safe):** Because the enricher prompt only receives the system prompt + last 4 turns while Python preserves the full upstream transcript (up to 110k+ tokens) verbatim outside the prompt, use `--max-model-len 65536` on 48–96 GB GPUs, `--max-model-len 40960` on 32–40 GB GPUs, and `llama-server -c 40960` (`-c 65536` on ≥ 64 GB RAM).
3. **NEVER recommend vLLM `NVFP4` Teacher on ≤ 18 GB VRAM GPUs (OOM Trap!):**
   - `arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4` weights alone are ~17.67 GB and OOM on 12–16 GB cards (`RTX 4080 SUPER`, `RTX 4080`, `RTX 5060 Ti 16 GB`, `RTX 4070 Ti SUPER`, `Colab T4`).
   - Route 12–18 GB VRAM GPUs with ≥ 32 GB system RAM to `llama.cpp` + GGUF `Q4_K_M` with MoE expert CPU offload (`-ot ".ffn_.*_exps.=CPU"`) for Teacher runs, or to OpenRouter for Wave-8B enrichment.
4. **Approved Enricher Models Only (Strict Clean-Room Licensing):**
   - **Allowed (`Apache-2.0`):** `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen4-35B-A3B-FP8`, `primitive-ai/Qwen4-35B-A3B-NVFP4-PLE-NVFP4`, `unsloth/Qwen4-35B-A3B-GGUF`, `mlx-community/Qwen4-35B-A3B-4bit-text`, `lmstudio-community/Qwen4-35B-A3B-MLX-4bit`, OpenRouter `qwen/qwen4-35b-a3b` (with `enforce_distillable_text: true`).
   - **Allowed (`MIT`):** `deepseek-ai/DeepSeek-V4.1-Flash`, OpenRouter `deepseek/deepseek-v4.1-flash-1017`.
   - **Strictly blocked:** Any closed-source model (OpenAI GPT/o1/o3/o4, Anthropic Claude, Google Gemini, xAI Grok) and `Qwen/Qwen3.8-Flash-Next` (Qwen Community License 1.0).
   - **Supported backends only:** `vLLM`, `SGLang`, `llama-server` (`llama.cpp`), `mlx_lm.server`, and `OpenRouter`.

---

## Step 1: Detect Hardware (Or Run `librememo-detect-hw`)

If the `librememo` package is installed, simply run `librememo-detect-hw --mode both` (or `--mode teacher` / `--mode enrich`). Otherwise detect manually:
- macOS: `sysctl -n hw.memsize && sysctl -n machdep.cpu.brand_string`
- Linux / Windows NVIDIA: `nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader` + system RAM check
- Jetson: `cat /etc/nv_tegra_release 2>/dev/null; free -g`

Match to the verified hardware matrix below:

| Hardware Detected | Recommended Model Repo & File | Engine | Context (`-c` / `--max-model-len`) | Worker `--tier`, `--workers` & `--batch-packages` |
| :--- | :--- | :--- | :---: | :--- |
| **Apple Silicon (`>= 48 GB` RAM, e.g. M4 256 GB)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-MLX-4bit` *(or GGUF `v2-b4-Q4_K_M`)* | `mlx_lm.server` *(or `llama-server` Metal)* | `131072` | `--tier longctx_first --workers 4 --batch-packages 2` |
| **Apple Silicon (`24–32 GB` RAM)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-MLX-4bit` *(or GGUF `v2-b4-Q4_K_M`)* | `mlx_lm.server` *(or `llama-server` Metal)* | `32768` | `--tier standard --workers 2 --batch-packages 1` |
| **Jetson Orin (`64 GB`, SM_87) / Thor** | `arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4` *(or GGUF via `dusty-nv/jetson-containers`)* | `vllm` (`dustynv/vllm` FP4 Marlin) or `llama-server` | `131072` (`fp8` KV) | `--tier longctx_first --workers 8 --batch-packages 2` |
| **RTX 5090 / DGX Spark / Colab G4 (`32–96 GB` Blackwell)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4` | `vllm serve` (CUTLASS NVFP4 + FP8 KV) | native `262144` *(Linux; `220000` WSL2 5090)* | `--tier longctx_first --workers 32–96 --batch-packages 10–15` |
| **H100 / A100 (`40 / 80 GB`)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4` | `vllm serve` (FP4 Marlin + FP8 KV) | native `262144` *(omit `--max-model-len`)* | `--tier longctx_first --workers 48–64 --batch-packages 10–15` |
| **RTX 4090 / 3090 (`24 GB`) or Colab L4 (`22.5 GB`)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4` | `vllm serve` (FP4 Marlin + FP8 KV) | `32768` | `--tier standard --workers 24 --batch-packages 5` *(L4: `1`)* |
| **16 GB VRAM + `>= 32 GB` RAM (`RTX 4080 SUPER`, `4080`, `5060 Ti 16 GB`, `4070 Ti SUPER`)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF:Hy-Memory-30B-A3B-LibreChat-v2-b4-Q4_K_M.gguf` | **`llama-server` ONLY** (`-ot ".ffn_.*_exps.=CPU"`) — **NO vLLM NVFP4 (OOMs at 17.7 GB!)** | `32768` (`q8_0` KV, `--kv-unified`) | `--tier standard --workers 2 --batch-packages 1` |
| **12–15 GB VRAM (`Colab T4 15 GB` / `RTX 4070 12 GB`)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF:Hy-Memory-30B-A3B-LibreChat-v2-b4-Q4_K_M.gguf` | **`llama-server` ONLY** (`-ot ".ffn_.*_exps.=CPU"`) | `16384` (`q8_0` KV, `--kv-unified`) | `--tier standard --workers 1 --batch-packages 1` |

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
     llama-server -hf arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF:Hy-Memory-30B-A3B-LibreChat-v2-b4-Q4_K_M.gguf \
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

---

## Step 3: Wave-8B Blind-Chat Enrichment (`librememo-enrich`)

Use this workflow when the user wants to enrich `enrichment_needed/units/` (`enr_S0001+` 250-row standard units, `enr_L0001+` 100-row longctx units), or when they have no local 32 GB+ GPU (zero-GPU OpenRouter works on any machine).

### Enricher Hardware & Backend Matrix

| Hardware Detected | Recommended Model & Backend | Server Context / Flags | Enricher Command |
| :--- | :--- | :--- | :--- |
| **Any CPU / Laptop / < 32 GB GPU / < 48 GB Mac** | OpenRouter `qwen/qwen4-35b-a3b` (Apache-2.0, ~$0.35–$0.55/1k) or `deepseek/deepseek-v4.1-flash-1017` (MIT, ~$0.65–$1.00/1k) | Zero local GPU; auto-sets `enforce_distillable_text: true` | `HF_TOKEN=hf_... OPENROUTER_API_KEY=sk-or-... librememo-enrich --backend openrouter --max-usd 5.0 --workers 12 --batch-units 2 --contributor-name "Your Name" --resume` |
| **48–96 GB VRAM (`G4`, `H100`, `A100 80 GB`, `L40S`, `RTX 6000`, `DGX Spark`)** | `Qwen/Qwen4-35B-A3B-FP8` on `vllm` / `sglang` | `--language-model-only --enable-prefix-caching --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --max-model-len 65536 --reasoning-parser qwen4 --trust-remote-code` | `HF_TOKEN=hf_... librememo-enrich --backend openai_compat --api-url http://127.0.0.1:8000/v1/chat/completions --model qwen4-35b-a3b --workers 16 --batch-units 2 --contributor-name "Your Name" --resume` |
| **32–40 GB VRAM (`RTX 5090`, `A100 40 GB`)** | `primitive-ai/Qwen4-35B-A3B-NVFP4-PLE-NVFP4` on `vllm` | `--engram-config '{"disk_offload": true}' --language-model-only --enable-prefix-caching --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --max-model-len 40960 --reasoning-parser qwen4 --trust-remote-code` | `HF_TOKEN=hf_... librememo-enrich --backend openai_compat --api-url http://127.0.0.1:8000/v1/chat/completions --model qwen4-35b-a3b --workers 12 --batch-units 2 --contributor-name "Your Name" --resume` |
| **Apple Silicon ≥ 48 GB Unified RAM** | `mlx-community/Qwen4-35B-A3B-4bit-text` (`mlx_lm.server`) or `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` (`llama-server`) | `mlx_lm.server --max-tokens 24576` OR `llama-server -c 40960` (`-c 65536` on ≥ 64 GB) | `HF_TOKEN=hf_... MODE=enrich CONTRIBUTOR_NAME="Your Name" bash scripts/mac_m4_contribute.sh` |
| **Docker (`MODE=enrich`)** | `ghcr.io/arvedo/librememo-vllm:latest` | `-e MODE=enrich -e PROFILE=a100` (or `-e MODE=enrich -e BACKEND=openrouter -e OPENROUTER_API_KEY=...` without `--gpus all`) | Launches server (if local) and runs `librememo-enrich` automatically |
| **Google Colab** | [`LibreMemo_V2_Colab_Enricher.ipynb`](https://colab.research.google.com/github/Arvedo/librememo/blob/main/notebooks/LibreMemo_V2_Colab_Enricher.ipynb) | Auto-selects FP8 (65,536 ctx) on G4/H100/A100 80 GB, NVFP4-PLE (40,960 ctx) on A100 40 GB, OpenRouter on CPU/T4/L4 | Add `HF_TOKEN` (+ optional `OPENROUTER_API_KEY`) in Colab Secrets and Run All |

The enricher opens `[ENRICH-CLAIM] enr_S0001 (@user)` (or batch range), checkpoints every 25 rows (`--resume`), runs local L0–L4 diversity & verbatim-prefix validation, commits `enrichment_submissions/{unit_id}.parquet` + `enrichment_audits/AUDIT_{unit_id}.json` atomically, and renames the PR to `[ENRICH-READY] ...` for automated server verification and `CONTRIBUTORS.md` credit. Key flags: `--tier {balanced,standard,longctx}`, `--max-units`, `--max-usd`, `--max-output-tokens 24576` (`0` = omit), `--stop-flag`, `--dry-run`, `--self-test`.
