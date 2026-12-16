<!-- AI AGENT NOTICE: If you are an AI coding or research assistant helping a user work with LibreMemo V2, read skills/librememo-contributor/SKILL.md first for the complete 11-public-repo map, verified hardware/GPU setups (including Google Colab CLI `google-colab-cli`), synthetic data generation (`librememo-contribute` / `librememo-enrich`), and `arvedo/nate-judge` data curation instructions. -->
# LibreMemo V2

[![CI](https://github.com/Arvedo/librememo/actions/workflows/ci.yml/badge.svg)](https://github.com/Arvedo/librememo/actions/workflows/ci.yml)
[![Docker GHCR](https://github.com/Arvedo/librememo/actions/workflows/docker-publish.yml/badge.svg)](https://github.com/Arvedo/librememo/actions/workflows/docker-publish.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1UnmHDdJRdnqjrP828QTZ43qGpd-hEYM4)
[![Hugging Face Collection](https://img.shields.io/badge/Hugging_Face-Collection-FFD21E.svg)](https://huggingface.co/collections/arvedo/librememo-v2-6b1ae0b1df48d740040c7c83)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Hi! **LibreMemo V2** is our open-source research experiment to train a small, specialized model from scratch for **LibreChat memory updates (`set_memory` and `delete_memory`) and 28-language conversation titles**.

We want to be clear about what this is: it is our **first attempt** at training a small model from scratch to try out a newer architecture (Looped Per-Layer Embeddings). It will not compete with large general-purpose frontier models, nor is it meant to replace your main chat model. Instead, we are hoping to build something genuinely useful for LibreChat self-hosters and small teams who would rather not keep a huge model busy in VRAM just to check memory updates and write sidebar titles on every turn.

![LibreMemo V2 — Experimental Overview & Live Progress](docs/assets/status_overview.svg)

![LibreMemo V2 — Needed vs. Collected vs. Usable Progress](docs/assets/progress_librememo.svg)

To teach that small student model, we fine-tuned an open 30B teacher (`Hy-Memory-30B-A3B-LibreChat` `v2-clean-b4` / `b4-dpo`) and set up a distributed Hugging Face data factory so anyone who wants to help can pitch in—either by running the teacher on a 16 GB+ GPU, Apple Silicon Mac, Jetson, or Google Colab, or by enriching blind no-op chats with Apache-2.0 `Qwen4-35B-A3B` or MIT `DeepSeek-V4.1-Flash` (even with no GPU via OpenRouter). Accepted contributions flow into our clean public memory training dataset (`arvedo/librememo-v2-training-data`), where we completed our 10B-token preview pretraining run (final 1B trained as cooldown). Live counters are tracked in [PROGRESS.md](PROGRESS.md).

---

## Why we're trying a small architecture

Keeping a multi-billion-parameter dense model resident in VRAM solely for background memory decisions and chat titles quickly adds up. With LibreMemo V2, we are testing **`LibreMemo_1.8B_E312.7M-642.0M`** (`DDPLQwen4ExpForCausalLM`), a **Looped Per-Layer Embeddings (Looped PLE)** prototype built on `Qwen4Exp` blocks:

![Experimental Looped PLE Architecture](docs/assets/looped_ple_architecture.svg)

- **Offloaded Per-Layer Embeddings (PLE):** Out of 1.82B total parameters (1,818.2M), 10 separate PLE lookup tables (about 1.47B parameters) live in system RAM or NVMe and are indexed directly by token ID. Only about 343.9M unique active weights (including an 11.75M rank-64 Loop-3 LoRA adapter) stay in GPU VRAM.
- **Adaptive 1–3× looping core:** A shared 12-layer transformer core runs 1, 2, or 3 passes per token (20, 32, or 44 effective layers), guided by a small 2-layer Loop Decision Drafter. Simple no-op turns stay light (312.7M active compute per token), while trickier multi-key memory edits (`DEL_PLUS_SET` or `PARTIAL_DELETE_SET`) can spend extra depth (up to 642.0M effective compute).
- **Compact 65,536-slot tokenizer:** Published at [`arvedo/librememo-v2-tokenizer`](https://huggingface.co/arvedo/librememo-v2-tokenizer) (Apache-2.0), it mixes custom domain BPE, 6,528 multilingual Apache-2.0 donor tokens, and 2,200 JSON/tool super-tokens—cutting average token counts by **25.7%** on our specialist evaluation slice, **11.8%** on our 65-language sample, and **21.9%** on the 24-language + code + LaTeX suite.

---

## Where we are right now

1. **Teacher `v2-clean-b4` & quality judge `arvedo/nate-judge` live:**
   The `Hy-Memory-30B-A3B-LibreChat` (`v2-clean-b4` / `b4-dpo`) teacher is available in NVFP4, GGUF, and MLX-4bit formats, alongside our Apache-2.0 quality judge [`arvedo/nate-judge`](https://huggingface.co/arvedo/nate-judge) (`perplexity-ai/pplx-decider-flash-v1.3` 4.21B SM_120 NVFP4, Round 2 `rho=0.8224`, `11,273.4 tok/s`), which is actively curating [`arvedo/nate-base-v3`](https://huggingface.co/datasets/arvedo/nate-base-v3).
2. **10B-token architecture preview training complete (`arvedo/librememo-v2-training-data`):**
   We completed the 10B-token `LibreMemo_1.8B_E312.7M-642.0M` preview pretraining run (`10.02B` total tokens), with the final `1B` tokens trained as a learning-rate cooldown concluding the public `10B` preview dataset.
3. **Ongoing synthetic memory queue (`arvedo/librememo-v2-synth-factory`):**
   Community contributors can continue generating verified memory/title traces (`librememo-contribute`) and Wave-8B blind-chat enrichments (`librememo-enrich`) in [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) (open queue with no fixed token target).
4. **`55B` Base Pretraining corpus curation (`arvedo/nate-base-v3`):**
   [`arvedo/nate-judge`](https://huggingface.co/arvedo/nate-judge) is curating [`arvedo/nate-base-v3`](https://huggingface.co/datasets/arvedo/nate-base-v3) toward a **`55B` Base Pretraining target** across an 8-pillar commercial open-license document/parallel mixture (earlier SFT shards separated into `supervised_finetuning/`), including planned re-judgment and consolidation of `arvedo/nate-base-v2`.

Check [PROGRESS.md](PROGRESS.md) for live counters refreshed from Hugging Face, or browse [`docs/README.md`](docs/README.md) for architecture notes, Stage 1/2 reports, LibreChat wire formats, and hardware benchmarks.

---

## How to help (Start in minutes)

![How to Contribute — Start in Minutes](docs/assets/contribute_quickstart.svg)

**[AI Agent Skill](skills/librememo-contributor/SKILL.md)** · **[Step-by-Step Setup Guides](docs/CONTRIBUTOR_GUIDES.md)** · **[Open Teacher Colab Notebook](https://colab.research.google.com/drive/1UnmHDdJRdnqjrP828QTZ43qGpd-hEYM4)** · **[Open Enricher Colab Notebook](https://colab.research.google.com/github/Arvedo/librememo/blob/main/notebooks/LibreMemo_V2_Colab_Enricher.ipynb)** · **[Open Nate-V3 Colab Notebook](https://colab.research.google.com/github/Arvedo/librememo/blob/main/notebooks/Nate_V3_Colab_Contributor.ipynb)**

Every trace or enriched batch that passes automated checks is merged into [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) and credited in `CONTRIBUTORS.md` (pass `--contributor-name "Your Name"` or `-e CONTRIBUTOR_NAME="Your Name"`, or credit goes to `@your_hf_username`).

1. Create a free Hugging Face **Write** token at [`huggingface.co/settings/tokens`](https://huggingface.co/settings/tokens) (used solely to open community PRs on `refs/pr/*`).
2. Install the lightweight CLI tools and optionally detect your hardware:
   ```bash
   pip install "git+https://github.com/Arvedo/librememo.git"
   librememo-detect-hw --mode both
   ```

### Way 1 — Run the `Hy-Memory-30B-A3B` teacher (`librememo-contribute`)

Turns open `requests/` packages into verified memory-update and 28-language title training traces on a 16 GB+ GPU, Apple Silicon Mac (≥ 24 GB RAM), Jetson, or Google Colab.

| Hardware | Command | Notes |
| :--- | :--- | :--- |
| **RTX 4080 / 4080 SUPER / 5060 Ti (16 GB VRAM) + ≥ 32 GB RAM** | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e PROFILE=16gb -v librememo_cache:/cache ghcr.io/arvedo/librememo-llamacpp:latest` | Uses `llama.cpp` GGUF Q4_K_M with MoE expert CPU offload (`-ot ".ffn_.*_exps.=CPU"`) at 32k (`standard/` tier). The 17.67 GB NVFP4 build OOMs on 16 GB cards in vLLM. |
| **RTX 4090 / 3090 (24 GB) or L4 (22.5 GB)** | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e PROFILE=4090 -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest` | Runs vLLM NVFP4 (32k, `--tier standard`, `--batch-packages 5`). |
| **RTX 5090 / A100 / H100 / B200 / DGX Spark (32–96 GB)** | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e PROFILE=a100 -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest` | Profiles: `5090`, `a100`, `h100`, `blackwell`, `spark`. Uses native 262,144 context and `--tier longctx_first`. |
| **NVIDIA Jetson Orin (64 GB) / Thor** | Built on [`dusty-nv/jetson-containers`](https://github.com/dusty-nv/jetson-containers) | See [`jetson-containers/README.md`](jetson-containers/README.md) for prebuilt Docker and `jetson-containers build` steps. |
| **Apple Silicon (≥ 24 GB unified RAM)** | `HF_TOKEN=hf_... CONTRIBUTOR_NAME="Your Name" bash scripts/mac_m4_contribute.sh` | Native Apple Metal (`MLX-4bit` default or `BACKEND=llamacpp`). Machines with ≥ 48 GB run `longctx/` at 131k. |
| **Google Colab (G4 / H100 / A100 / L4 / T4)** | [Open Teacher Colab Notebook](https://colab.research.google.com/drive/1UnmHDdJRdnqjrP828QTZ43qGpd-hEYM4) | Auto-detects the GPU and chooses vLLM NVFP4 or `llama.cpp` GGUF. |
| **Coding agents (Claude Code / Antigravity / Codex)** | [`skills/librememo-contributor/SKILL.md`](skills/librememo-contributor/SKILL.md) | Hardware detection, teacher setup, and enrichment setup instructions. |

### Way 2 — Enrich blind `ZERO_OP` chats (`librememo-enrich`, Wave-8B)

Real-world chats rarely ask to delete or overwrite older memories on their own. Wave-8B enrichment takes compact, deduplicated work units from `enrichment_needed/units/` and uses an approved open-weight model — Apache-2.0 `Qwen/Qwen4-35B-A3B` (preferred!) or MIT `DeepSeek-V4.1-Flash` — to append realistic update, delete, partial-delete, and token-limit eviction continuations while keeping the upstream transcript 100% verbatim. We especially appreciate contributors deploying **`Qwen/Qwen4-35B-A3B`** locally on 32 GB+ GPUs, ≥ 48 GB Macs, or Colab; as an optional fallback when no local GPU is available, you can also run via paid OpenRouter at the bottom of the table.

| Setup | Command | Notes |
| :--- | :--- | :--- |
| **Local vLLM / SGLang / `llama-server` / `mlx_lm.server`** | `HF_TOKEN=hf_... librememo-enrich --api-url http://127.0.0.1:8000/v1/chat/completions --model qwen4-35b-a3b --workers 12 --contributor-name "Your Name"` | Works with any local OpenAI-compatible server running approved `Qwen/Qwen4-35B-A3B` (preferred) or `DeepSeek-V4.1-Flash` weights (`librememo-contribute enrich ...` is also supported as an alias). |
| **Docker (`MODE=enrich`, local GPU)** | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e MODE=enrich -e PROFILE=a100 -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest` | Runs `Qwen/Qwen4-35B-A3B-FP8` at 65,536 ctx on ≥ 48 GB GPUs or `primitive-ai/Qwen4-35B-A3B-NVFP4-PLE-NVFP4` at 40,960 ctx on 32–40 GB GPUs. |
| **Apple Silicon (≥ 48 GB unified RAM)** | `HF_TOKEN=hf_... MODE=enrich CONTRIBUTOR_NAME="Your Name" bash scripts/mac_m4_contribute.sh` | Serves `mlx-community/Qwen4-35B-A3B-4bit-text` (`--max-tokens 24576`) or `unsloth/Qwen4-35B-A3B-GGUF` (`-c 40960` / `65536`). |
| **Google Colab (G4 / H100 / A100 / CPU)** | [Open Enricher Colab Notebook](https://colab.research.google.com/github/Arvedo/librememo/blob/main/notebooks/LibreMemo_V2_Colab_Enricher.ipynb) | Runs vLLM FP8 on G4/H100/A100 80 GB, NVFP4-PLE on A100 40 GB, or OpenRouter on CPU/T4/L4 runtimes. |
| **OpenRouter (optional paid API — zero GPU, < 32 GB GPU / < 48 GB Mac)** | `HF_TOKEN=hf_... OPENROUTER_API_KEY=sk-or-... librememo-enrich --backend openrouter --max-usd 5.0 --contributor-name "Your Name"` | Optional paid API fallback using `qwen/qwen4-35b-a3b` (about USD 0.35–0.55 per 1,000 chats) or `--model deepseek/deepseek-v4.1-flash-1017` (about USD 0.65–1.00 per 1,000 chats). Automatically sets `enforce_distillable_text: true`. |

### Way 3 — Curate `arvedo/nate-base-v3` with `arvedo/nate-judge` (`nate-contribute`)

Help curate our 8-pillar, strictly unrestricted commercial open-license Base Pretraining corpus ([`arvedo/nate-base-v3`](https://huggingface.co/datasets/arvedo/nate-base-v3), `55B` target) using the `4.21B` [`arvedo/nate-judge`](https://huggingface.co/arvedo/nate-judge) (`3.29 GB` download). `nate-contribute` automatically detects your hardware backend (`nvfp4_sm120`, `fp8_w8a8`, `bf16_dequant`, `w4a16_streaming`, or `mps_fp16`), picks the `#1 Bottleneck` Base pillar, streams allowlisted shards, and opens a verified PR:

```bash
HF_TOKEN=hf_... nate-contribute --contributor-name "Your Name"
```

Run in a browser via [`Nate_V3_Colab_Contributor.ipynb`](https://colab.research.google.com/github/Arvedo/librememo/blob/main/notebooks/Nate_V3_Colab_Contributor.ipynb) or from a terminal via [`google-colab-cli`](skills/librememo-contributor/SKILL.md) (for example `colab new -s nate --gpu G4` running native Blackwell `nvfp4_sm120` at up to `65.0k tok/s` single-worker / `~82.5k` 2-worker raw) — see Part 3 of [`docs/CONTRIBUTOR_GUIDES.md`](docs/CONTRIBUTOR_GUIDES.md).

![arvedo/nate-base-v3 — 8-Pillar Base Pretraining Progress](docs/assets/progress_nate_v3.svg)

Detailed instructions for every platform are in [`docs/CONTRIBUTOR_GUIDES.md`](docs/CONTRIBUTOR_GUIDES.md) (see also [`CONTRIBUTING.md`](CONTRIBUTING.md)).

---

## Honest limitations & things we're still learning

- **First from-scratch student prototype:** Because `LibreMemo_1.8B_E312.7M-642.0M` is our first attempt at training a compact Looped-PLE specialist from scratch, the initial 10B architecture preview (including a 1B final cooldown) provides a baseline checkpoint for open evaluation.
- **Synthetic training data has evolved across checkpoints:** Early batches (`B01`–`B04`) include earlier `v2-clean-b2` and `b3` teacher traces, while newer work uses `v2-clean-b4` (`b4-dpo`, about 93.9% live `standard` factory acceptance) and Wave-8B enrichment (`librememo-enrich`). Because our internal evaluation splits evolved alongside the teacher checkpoints, raw numbers across versions are not directly comparable—cleaning edge cases like compound deletes (`DEL_PLUS_SET`) and long-context turns remains active work.
- **Blind-chat `ZERO_OP` skew:** Unmodified real chats rarely trigger memory deletes on their own, so we route half of newly merged blind `ZERO_OP` traces into `enrichment_needed/units/` where community contributors can expand them with `librememo-enrich` without changing the original teacher submissions.
- **Base corpus consolidation:** [`arvedo/nate-base-v3`](https://huggingface.co/datasets/arvedo/nate-base-v3) (`55B` Base target) is curated with [`arvedo/nate-judge`](https://huggingface.co/arvedo/nate-judge), including planned re-judgment and consolidation of `arvedo/nate-base-v2`.
- **Modest compute budget:** We build this project with limited GPU resources, so community GPU and enrichment contributions genuinely help move the experiment forward.

## Rules for contributors

- **Leave output length uncapped so reasoning never clips:** Small limits like 512–8,192 tokens cut off `<think>` blocks or tool JSON mid-output. Leave output limits unset on Teacher runs; on Wave-8B enrichment runs, use the loop-safe default (`--max-output-tokens 24576`, or `0` to omit completely) and pass `--max-tokens 24576` to `mlx_lm.server` so its 512-token default never truncates replies.
- **Protect the 131k student context target:** Never truncate prompts. Keep 24 GB and smaller GPUs on `--tier standard` (up to 8,192 input tokens), 40 GB+ GPUs on `longctx_first`, and ultra-longctx packages (`64k–110k`) on ≥ 131k Teacher context (`--allow-ultra-longctx`). For Wave-8B enrichment, 40,960–65,536 server contexts are completely 131k-safe because only the last 4 turns go to the enricher prompt while Python preserves the full upstream transcript verbatim.
- **Permissive open-weight models and open licenses only:** Only `Apache-2.0`, `MIT`, `BSD`, `ODC-By-1.0`, `CC-BY-4.0`, and `CC0-1.0` sources are permitted. Wave-8B enrichment accepts only approved `Qwen4-35B-A3B` (Apache-2.0) and `DeepSeek-V4.1-Flash` (MIT) models (with `enforce_distillable_text: true` on OpenRouter). Closed-source API models (OpenAI, Anthropic, Google, xAI) and `Qwen3.8-Flash-Next` (Qwen Community License 1.0) are blocked server-side.

---

## How the 11 repos fit together

| Part | Repository | What is inside |
| :--- | :--- | :--- |
| Worker code, containers & guides | [`Arvedo/librememo`](https://github.com/Arvedo/librememo) *(this repo)* | Python CLIs (`librememo-contribute`, `librememo-enrich`, `librememo-detect-hw`), Dockerfiles, GHCR images, Jetson recipes, Apple Silicon script, Colab notebooks, and agent skill. |
| Clean training dataset | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) | Filtered, deduplicated specialist Parquet shards plus rolling batch manifests (`batch_01..batch_08`). |
| Distributed work queue | [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) | Open teacher request packages (`requests/standard/`, `requests/longctx/`), merged traces (`submissions/`), and Wave-8B blind-chat enrichment work (`enrichment_needed/units/`, `enrichment_submissions/`). |
| Quality judge (Apache-2.0) | [`arvedo/nate-judge`](https://huggingface.co/arvedo/nate-judge) | Single-forward-pass `4.21B` SM_120 NVFP4 quality judge (`perplexity-ai/pplx-decider-flash-v1.3` derivative, Round 2 `rho=0.8224`, `0` contradictions). |
| Multilingual / STEM base corpus | [`arvedo/nate-base-v2`](https://huggingface.co/datasets/arvedo/nate-base-v2) | Dynamic general pretraining corpus across 7 groups (`4.20B` est. tokens / `188` shards), mixed into `B01`–`B08` before V3 consolidation. |
| Next-generation Base corpus | [`arvedo/nate-base-v3`](https://huggingface.co/datasets/arvedo/nate-base-v3) | `55B`-target Base Pretraining corpus across an 8-pillar commercial open-license mixture (`supervised_finetuning/` separated), curated with `arvedo/nate-judge`. |
| V2 tokenizer (Apache-2.0) | [`arvedo/librememo-v2-tokenizer`](https://huggingface.co/arvedo/librememo-v2-tokenizer) | Custom 65,536-slot tokenizer (BPE, Apache-2.0 donor tokens, and JSON/tool super-tokens). |
| Teacher models (Apache-2.0) | [`NVFP4`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4) · [`GGUF`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF) · [`MLX-4bit`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-MLX-4bit) | Fine-tuned `Hy-Memory-30B-A3B-LibreChat` (`v2-clean-b4` / `b4-dpo`) for memory and title trace generation. |
| Teacher training dataset | [`arvedo/librememo-v2-teacher-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-teacher-training-data) | Audited 63,278 SFT items, 14,807 DPO pairs, supporting sources/repairs, eval holdouts, and calibration data (Apache-2.0 / MIT). |

![LibreMemo V2 Ecosystem & Data Flow](docs/assets/ecosystem_pipeline.svg)

---

## License & attribution

Released under the Apache-2.0 License (see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`SECURITY.md`](SECURITY.md)).

Developed and sponsored by [cdemy GmbH](https://cdemy.de/) (arved_oberstrass@cdemy.de). LibreMemo is an independent research project and is not affiliated with or endorsed by Alibaba, the Qwen Team, Tencent, Perplexity AI, DeepSeek, OpenAI, Mistral AI, or AllenAI. Thanks to the Qwen Team (`Qwen4Exp`, `Qwen4-35B-A3B`, and `Qwen3.5-4B`), the Tencent Hunyuan Team (`Hy-Memory-30B-A3B`), Perplexity AI (`pplx-decider-flash-v1.3`), DeepSeek (`DeepSeek-V4.1-Flash`), OpenAI (`gpt-oss-20b`), Mistral AI (`Mistral-Nemo-Base-2407`), AllenAI (`WildChat-4.8M`, `peS2o`, and `Dolma 3`), `dusty-nv/jetson-containers`, and Hugging Face.
