# Contributor Setup Guides — LibreMemo V2

Here is how to connect a GPU, Mac, or Colab runtime to the LibreMemo V2 data factory. You will generate memory-update and title traces with the `v2-clean-b4` (`b4-dpo`) teacher model, which feed into our rolling pretraining batches for the student model (LibreMemo 1.8B) toward its 10B-token preview.

In short: grab a free Hugging Face **Write** token (`huggingface.co/settings/tokens`), run `librememo-detect-hw` or jump to your hardware section below. Note that 16 GB cards must use GGUF with MoE CPU offload, because the 17.67 GB NVFP4 build runs out of VRAM in vLLM.

---

## Rules for contributors

- **Do not cap outputs or context length:** Leave `max_tokens`, `max_output_tokens`, and thinking-length limits unset.
- **Use a Write HF token:** The worker needs write access only to open community PRs on `refs/pr/*`.
- **Optional hardware check:**
  ```bash
  pip install "git+https://github.com/Arvedo/librememo.git"
  librememo-detect-hw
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

## Blind-Request Bias & `enrichment_needed/` Pipeline

- Blind/`NATURAL` real-chat packages intentionally stay in the queue for authentic conversational grounding, even though they execute empirically at **`78.5% ZERO_OP` + `19.9% SET_NEW` = `98.4%`** (`1.6%` Update, `0.04%` Delete).
- Post-merge, the factory pipeline deterministically routes 50% of newly merged active-memory blind `ZERO_OP` transcripts into `enrichment_needed/` to synthesize missing Update / Delete / Partial-Delete / Evict requests.
- **Zero worker changes required & 100% contributor credit:** Your `submissions/` Parquets remain immutable and every accepted row counts 100% toward `CONTRIBUTORS.md`. Ultra-LongCtx (`64k–110k`, `pkg_L25xxx`) is automatically skipped unless `--allow-ultra-longctx` or `--focus-bands L25` is passed on >=131k nodes.
