# Contributor Setup Guides — LibreMemo V2

Thank you for helping out! Below you'll find step-by-step instructions to connect a GPU, Apple Silicon Mac, Google Colab runtime, or even a zero-GPU laptop to the LibreMemo V2 data factory (`arvedo/librememo-v2-synth-factory`). You can either run the `Hy-Memory-30B-A3B-LibreChat` teacher (`librememo-contribute`) to generate memory-update and 28-language title traces, or enrich blind `ZERO_OP` chats into realistic update, delete, and eviction continuations (`librememo-enrich`). Every accepted contribution feeds directly into our rolling pretraining batches as we test our first small Looped-PLE 1.8B specialist prototype toward its 10B-token preview and 30B-token run.

![How to Contribute — Start in Minutes](assets/contribute_quickstart.svg)

**[AI Agent Skill](../skills/librememo-contributor/SKILL.md)** · **[Open Teacher Colab Notebook](https://colab.research.google.com/drive/1UnmHDdJRdnqjrP828QTZ43qGpd-hEYM4)** · **[Open Enricher Colab Notebook](https://colab.research.google.com/github/Arvedo/librememo/blob/main/notebooks/LibreMemo_V2_Colab_Enricher.ipynb)**

To get started quickly: grab a free Hugging Face **Write** token (`huggingface.co/settings/tokens`), run `librememo-detect-hw --mode both`, or jump straight to your hardware section below. Note that 16 GB cards need GGUF with MoE CPU offload for Teacher runs (the 17.67 GB NVFP4 weights OOM in vLLM), while Wave-8B enrichment runs comfortably with zero GPU via OpenRouter or locally on 32 GB+ GPUs and ≥ 48 GB Macs.

---

## Rules for contributors

- **Avoid small output caps that clip reasoning:** Never use small caps like 512–8,192 tokens, which cut off `<think>` blocks or JSON mid-output. Leave output limits unset for Teacher runs. For Wave-8B enrichment, use a generous loop-safe ceiling (`--max-output-tokens 24576` default, or `0` to omit completely) and pass `--max-tokens 24576` to `mlx_lm.server` so its 512-token default never clips completions.
- **Protect the 131k student context target:** Never truncate prompts. On Teacher runs, keep 24 GB and smaller GPUs on `standard/` (up to 8,192 input tokens), 40 GB+ GPUs on `longctx_first`, and run `64k–110k` ultra-longctx packages (`pkg_L25xxx..L29xxx`, `pkg_L35xxx..L39xxx`) only with ≥ 131k Teacher context (`--allow-ultra-longctx`). On Wave-8B enrichment runs, 40,960–65,536 server context is 131k-safe because the enricher LLM only reads the last 4 turns while Python preserves the full upstream transcript (up to 110k+ tokens) verbatim outside the prompt.
- **Use approved permissive open-weight models only:** Wave-8B enrichment accepts only Apache-2.0 `Qwen4-35B-A3B` and MIT `DeepSeek-V4.1-Flash` models. Closed-source models (OpenAI, Anthropic, Google, xAI) and `Qwen3.8-Flash-Next` (Qwen Community License 1.0) are blocked.
- **Use a Write HF token:** The workers need write access only to open community PRs on `refs/pr/*`.
- **Optional hardware check:**
  ```bash
  pip install "git+https://github.com/Arvedo/librememo.git"
  librememo-detect-hw --mode both
  ```

---

## 1. 16 GB VRAM GPUs + ≥ 32 GB System RAM (RTX 4080 SUPER, RTX 4080, RTX 5060 Ti 16 GB, RTX 4070 Ti SUPER)

Because the `Hy-Memory-30B-A3B-LibreChat-NVFP4` weights are 17.67 GB, they will OOM on 16 GB cards. The teacher is a sparse MoE (30B total / 3B active), so `llama.cpp` Q4_K_M with MoE expert CPU offload (`-ot ".ffn_.*_exps.=CPU"`) keeps attention and the 32k KV cache on your GPU while streaming active experts from system RAM.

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
llama-server -hf arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF:Hy-Memory-30B-A3B-LibreChat-v2-b4-Q4_K_M.gguf \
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

## 2. 22–24 GB VRAM GPUs (RTX 4090, RTX 3090, Colab L4) — vLLM NVFP4 at 32k

**Option A — Prebuilt Docker:**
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

## 3. High-VRAM Nodes (RTX 5090 32 GB, A100 40/80 GB, H100 80 GB, RTX PRO 6000 96 GB, DGX Spark)

This profile uses `--tier longctx_first`, so larger GPUs clear `longctx/` packages (8k–115k) first and then pick up `standard/` work:
```bash
# PROFILE: 5090 | a100 | h100 | blackwell | spark
docker run -d --restart unless-stopped --gpus all \
  -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME="Your Name" -e PROFILE=a100 \
  -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest
```

---

## 4. NVIDIA Jetson Orin (64 GB, SM_87) & Jetson Thor

Built on [`dusty-nv/jetson-containers`](https://github.com/dusty-nv/jetson-containers) (`dustynv/vllm` or `dustynv/llama_cpp`). See [`jetson-containers/README.md`](../jetson-containers/README.md):
```bash
docker build -f docker/Dockerfile.jetson -t librememo-jetson .
docker run -d --restart unless-stopped --runtime nvidia \
  -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME="Your Name" -e PROFILE=jetson \
  -v librememo_cache:/cache librememo-jetson
```

---

## 5. Apple Silicon Macs (≥ 24 GB RAM — Native Metal)

```bash
git clone https://github.com/Arvedo/librememo.git && cd librememo
HF_TOKEN=hf_... CONTRIBUTOR_NAME="Your Name" bash scripts/mac_m4_contribute.sh
# Or llama.cpp Metal:
HF_TOKEN=hf_... CONTRIBUTOR_NAME="Your Name" BACKEND=llamacpp bash scripts/mac_m4_contribute.sh
```
- Machines with 48 GB or more unified RAM use 131,072 context and `--tier longctx_first`.
- Machines with 24–32 GB unified RAM use 32,768 context and `--tier standard`.

---

## 6. Google Colab (1-Click Notebook)

Open [`LibreMemo_V2_Colab_Worker.ipynb`](https://colab.research.google.com/drive/1UnmHDdJRdnqjrP828QTZ43qGpd-hEYM4), add your `HF_TOKEN` in Colab Secrets, and run all cells. It automatically selects vLLM NVFP4 on G4, H100, and A100, and `llama.cpp` GGUF on L4 and T4.

---

## 7. Wave-8B blind-chat enrichment (`enrichment_needed/` via `librememo-enrich`)

Natural chats on their own rarely ask to delete or replace older memories, so blind requests stay in the Teacher queue for authentic real-world grounding while half of newly merged blind `ZERO_OP` rows are packaged post-merge into compact, deduplicated enrichment units (`enrichment_needed/units/enr_S0001+` with 250 standard chats and `enr_L0001+` with 100 long-context chats).

Community contributors can enrich those units with `librememo-enrich` (or the alias `librememo-contribute enrich`). The enricher opens an `[ENRICH-CLAIM]` PR, submits verified `enrichment_submissions/{unit_id}.parquet` + `enrichment_audits/AUDIT_{unit_id}.json`, and renames the PR to `[ENRICH-READY]` for automated verification and credit in `CONTRIBUTORS.md`. Original Teacher `submissions/` stay untouched and keep full credit; ultra-longctx Teacher packages (`64k–110k`, `pkg_L25xxx..L29xxx` and Wave-8B `pkg_L35xxx..L39xxx`) are skipped unless `--allow-ultra-longctx` or `--focus-bands` is passed on ≥ 131k nodes.

### Approved models & license policy

- **Allowed (`Apache-2.0`):** `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen4-35B-A3B-FP8`, `primitive-ai/Qwen4-35B-A3B-NVFP4-PLE-NVFP4`, `unsloth/Qwen4-35B-A3B-GGUF`, `mlx-community/Qwen4-35B-A3B-4bit-text`, `lmstudio-community/Qwen4-35B-A3B-MLX-4bit`, OpenRouter `qwen/qwen4-35b-a3b`.
- **Allowed (`MIT`):** `deepseek-ai/DeepSeek-V4.1-Flash`, OpenRouter `deepseek/deepseek-v4.1-flash-1017`.
- **Blocked (rejected client-side and server-side):** Closed-source models (OpenAI GPT/o1/o3/o4, Anthropic Claude, Google Gemini, xAI Grok) and `Qwen/Qwen3.8-Flash-Next` (Qwen Community License 1.0).

### Context & loop-guard settings (why 40k–65k is 131k-safe)

`Qwen4-35B-A3B` has a 1,048,576 native context window, so leaving `--max-model-len` unset on 32–48 GB GPUs allocates a 1M KV cache and OOMs. Because `librememo-enrich` only sends the system prompt (about 750 tokens) plus the last 4 turns to the enricher LLM while keeping the full upstream transcript (up to 110k+ tokens) 100% verbatim in Python outside the prompt, setting 40,960–65,536 server context and `--max-output-tokens 24576` (pass `0` to omit completely) stops rare `<think>` loops cleanly without ever trimming the 131k student context target.

### Option A — Local vLLM or SGLang (`32–96 GB` NVIDIA GPUs — `Qwen/Qwen4-35B-A3B` preferred)

Deploying Apache-2.0 `Qwen/Qwen4-35B-A3B` locally on your own GPU is always our favorite setup when hardware allows. Supported local servers: `vLLM`, `SGLang`, `llama-server` (`llama.cpp`), and `mlx_lm.server`.

**48–96 GB VRAM (RTX PRO 6000, H100, A100 80 GB, L40S, DGX Spark) — FP8 at 65,536 ctx:**
```bash
vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --language-model-only --enable-prefix-caching \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --max-model-len 65536 --reasoning-parser qwen4 --trust-remote-code \
  --served-model-name qwen4-35b-a3b --port 8000

HF_TOKEN=hf_... librememo-enrich \
  --backend openai_compat --api-url http://127.0.0.1:8000/v1/chat/completions \
  --model qwen4-35b-a3b --workers 16 --batch-units 2 \
  --contributor-name "Your Name" --resume
```

**32–40 GB VRAM (RTX 5090 32 GB, A100 40 GB) — NVFP4-PLE disk offload at 40,960 ctx:**
```bash
vllm serve primitive-ai/Qwen4-35B-A3B-NVFP4-PLE-NVFP4 \
  --engram-config '{"disk_offload": true}' \
  --language-model-only --enable-prefix-caching \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --max-model-len 40960 --reasoning-parser qwen4 --trust-remote-code \
  --served-model-name qwen4-35b-a3b --port 8000

HF_TOKEN=hf_... librememo-enrich \
  --backend openai_compat --api-url http://127.0.0.1:8000/v1/chat/completions \
  --model qwen4-35b-a3b --workers 12 --batch-units 2 \
  --contributor-name "Your Name" --resume
```

### Option B — Docker (`MODE=enrich`, local GPU)

```bash
# Local GPU running Qwen/Qwen4-35B-A3B (PROFILE=a100 | h100 | 5090 | blackwell | spark)
docker run -d --restart unless-stopped --gpus all \
  -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME="Your Name" \
  -e MODE=enrich -e PROFILE=a100 \
  -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest
```

For zero-GPU Docker via paid OpenRouter, see Option E below (pass `-e BACKEND=openrouter -e OPENROUTER_API_KEY=...` without `--gpus all`).

### Option C — Apple Silicon Macs (≥ 48 GB unified RAM)

```bash
# End-to-end launcher (uses MLX-4bit text by default, or BACKEND=llamacpp)
HF_TOKEN=hf_... MODE=enrich CONTRIBUTOR_NAME="Your Name" bash scripts/mac_m4_contribute.sh

# Or run manually with mlx_lm.server (always pass --max-tokens 24576 to override its 512-token default):
mlx_lm.server --model mlx-community/Qwen4-35B-A3B-4bit-text --max-tokens 24576 --port 8000

# Or llama-server Metal (-c 40960 on 48 GB, -c 65536 on ≥ 64 GB):
llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
  --jinja -fa on -ngl 99 --kv-unified -c 40960 -ctk q8_0 -ctv q8_0 \
  --alias qwen4-35b-a3b --port 8000
```
Macs with less than 48 GB unified RAM can use Option E (OpenRouter).

### Option D — Google Colab (1-Click Notebook or `google-colab-cli`)

Open [`LibreMemo_V2_Colab_Enricher.ipynb`](https://colab.research.google.com/github/Arvedo/librememo/blob/main/notebooks/LibreMemo_V2_Colab_Enricher.ipynb), add `HF_TOKEN` (and optionally `OPENROUTER_API_KEY` for CPU/L4/T4 runtimes) in Colab Secrets, and run all cells. It runs vLLM FP8 (`65,536–131,072` ctx) on G4/H100/A100 80 GB, NVFP4-PLE disk offload (`40,960–131,072` ctx) on A100 40 GB, and OpenRouter mode on CPU/T4/L4.

For automated terminal execution via **`google-colab-cli`** (`pip install google-colab-cli`), note that `Qwen4MoeForConditionalGeneration` needs the latest nightly `x86_64.whl` URL installed directly from `https://wheels.vllm.ai/nightly/vllm/` (plus `meteorjson`) because PyPI `0.35.0` shadows `0.35.0rc1.dev*` pre-releases:

```bash
colab new -s enrich --gpu G4          # Omit --high-mem for G4/H100; 12.35 CU/h on Pro+
# Use --timeout 0 for long runs, and upload STOP_AFTER_BATCH.flag while BUSY to drain cleanly
colab stop -s enrich
```

### Option E — OpenRouter (optional paid API — any laptop, CPU, < 32 GB GPU, or < 48 GB Mac)

Optional paid fallback when no local 32 GB+ GPU or ≥ 48 GB Mac is available. Costs roughly USD 0.35–0.55 per 1,000 enriched chats with `qwen/qwen4-35b-a3b` (about USD 0.65–1.00 with `deepseek/deepseek-v4.1-flash-1017`), automatically sets `enforce_distillable_text: true`, and stops cleanly on `--max-usd` or HTTP 402:
```bash
pip install "git+https://github.com/Arvedo/librememo.git"

# Primary Apache-2.0 Qwen4-35B-A3B
HF_TOKEN=hf_... OPENROUTER_API_KEY=sk-or-... librememo-enrich \
  --backend openrouter --model qwen/qwen4-35b-a3b \
  --max-usd 5.0 --workers 12 --batch-units 2 \
  --contributor-name "Your Name" --resume

# Optional MIT DeepSeek-V4.1-Flash
HF_TOKEN=hf_... OPENROUTER_API_KEY=sk-or-... librememo-enrich \
  --backend openrouter --model deepseek/deepseek-v4.1-flash-1017 \
  --max-usd 5.0 --workers 12 --batch-units 2 \
  --contributor-name "Your Name" --resume
```

---

## Part 3 — Curate `arvedo/nate-base-v3` with `arvedo/nate-judge` (`nate-contribute`)

Help grow [`arvedo/nate-base-v3`](https://huggingface.co/datasets/arvedo/nate-base-v3) (`50B -> 100B -> 250B` 10-pillar strictly permissive corpus) using the `4.21B` [`arvedo/nate-judge`](https://huggingface.co/arvedo/nate-judge). Every hardware tier downloads the **same `3.29 GB` `model.safetensors`** and automatically selects its fastest kernel path:

| Hardware | Auto Backend | Weight Memory | Tested Throughput Highlights |
| :--- | :--- | :---: | :--- |
| **NVIDIA Blackwell (`SM_100/120/121`: RTX 5060 Ti / 5090 / Colab G4 / B200)** | `nvfp4_sm120` | `3.29 GB` | `11.3k–17.3k tok/s` (RTX 5060 Ti); `29.6k -> 65.0k tok/s` single-worker / `~82.5k` 2-worker raw on `Colab G4` (`RTX PRO 6000 96 GB`) |
| **NVIDIA Ada / Hopper (`SM_89/90`: RTX 4090 / L4 / H100)** | `fp8_w8a8` | `4.85 GB` | `21.3k tok/s` verified on `fp8_w8a8` (`torch._scaled_mm` + `fla` + `varlen_attn`) |
| **NVIDIA Ampere (`SM_80/86`: A100 40/80 GB, RTX 3090 24 GB)** | `bf16_dequant` | `8.41 GB` | Sequential per-layer BF16 dequantization + `fla` + `varlen_attn` |
| **NVIDIA Turing / `12–16 GB` (`SM_75`: Colab T4, RTX 3060 / 4070 12 GB)** | `w4a16_streaming` | `3.29 GB` | Layer-wise dequantization + pure-PyTorch GDN/SDPA fallback |
| **Apple Silicon (`>= 16–24 GB` Unified RAM)** | `mps_fp16` | `8.41 GB` | CPU float16 dequantization + MPS GDN/SDPA fallback |

### Quickstart CLI (All Platforms)

```bash
pip install "git+https://github.com/Arvedo/librememo.git"
# Optional on SM_80–SM_120 CUDA GPUs for maximum Triton GatedDeltaNet speed:
pip install flash-linear-attention

librememo-detect-hw --mode nate
HF_TOKEN=hf_... nate-contribute --contributor-name "Your Name"
# Alias: librememo-contribute nate --category en_general_web_books --max-units 2 --resume
```

### Google Colab (`Nate_V3_Colab_Contributor.ipynb` or `google-colab-cli`)

- **Browser 1-Click Notebook:** [`notebooks/Nate_V3_Colab_Contributor.ipynb`](https://colab.research.google.com/github/Arvedo/librememo/blob/main/notebooks/Nate_V3_Colab_Contributor.ipynb) (works on G4, H100, A100, L4, and T4).
- **Terminal via `google-colab-cli`** (`Omit --high-mem` for `G4`/`H100`; `colab ssh` returns `HTTP 403` on consumer Pro+ so always use `colab exec -f` / `upload` / `download`, and `--timeout 0`):

```bash
colab new -s nate-g4 --gpu G4
colab install -s nate-g4 git+https://github.com/Arvedo/librememo.git flash-linear-attention
colab exec -s nate-g4 --timeout 0 --env HF_TOKEN=hf_... -f run_nate_g4.py
# Graceful drain even while kernel is BUSY:
# colab upload -s nate-g4 STOP_AFTER_UNIT.flag /content/STOP_AFTER_UNIT.flag
colab stop -s nate-g4
```
