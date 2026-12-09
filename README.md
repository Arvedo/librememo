# LibreMemo V2

[![CI](https://github.com/Arvedo/librememo/actions/workflows/ci.yml/badge.svg)](https://github.com/Arvedo/librememo/actions/workflows/ci.yml)
[![Docker GHCR](https://github.com/Arvedo/librememo/actions/workflows/docker-publish.yml/badge.svg)](https://github.com/Arvedo/librememo/actions/workflows/docker-publish.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1UnmHDdJRdnqjrP828QTZ43qGpd-hEYM4)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

## TL;DR

**LibreMemo V2** is a compact, multilingual, long-context specialist model (`LibreMemo_1.8B_E312.7M-630.3M`) built for **LibreChat memory management (`set_memory` / `delete_memory`) and 28-language chat titles**. It pairs a `30B`-parameter fine-tuned teacher (`Hy-Memory-30B-A3B-LibreChat` **`v2-clean-b4` / `b4-dpo` LIVE**) with a distributed Hugging Face data factory so anyone with a `>= 16 GB` GPU or Apple Silicon Mac can help generate training traces. Right now **`v2-clean-b4`** (`b4-dpo`) is live across `NVFP4`, `GGUF`, and `MLX-4bit` while we finalize the quality judge and pretrain toward a public **`10B`-token architecture preview** (followed by a full `30B`-token release). See [PROGRESS.md](PROGRESS.md) for current numbers.

> **Unofficial research project:** LibreMemo is independent and **not affiliated with, endorsed by, or released by Alibaba, the Qwen Team, Tencent, OpenAI, Mistral AI, or AllenAI**. Thanks to the **Qwen Team** (`Apache-2.0` `Qwen4Exp` & `Qwen4-35B-A3B`), **Tencent Hunyuan Team** (`Apache-2.0` `Hy-Memory-30B-A3B`), **OpenAI** (`gpt-oss-20b`), **Mistral AI** (`Mistral-Nemo-Base-2407`), **AllenAI** (`WildChat-4.8M`), **`dusty-nv/jetson-containers`**, and **Hugging Face**.

---

## What LibreMemo V2 Is & How the Looped PLE Architecture Works

Instead of keeping an entire `2B`-class dense model in VRAM for narrow memory and titling calls, LibreMemo V2 trains **`LibreMemo_1.8B_E312.7M-630.3M`** (`DDPLQwen4ExpForCausalLM`), a Looped Per-Layer Embeddings (**Looped PLE**) architecture built on `Qwen4Exp` blocks:

- **Offloaded Per-Layer Embeddings (PLE):** Out of `1.81B` total parameters (`1,806.5M`), **`10` distinct PLE lookup tables** (`~1.47B` parameters) live in system RAM or NVMe and are indexed cheaply by token ID, leaving only **`~332.1M` unique active weights in VRAM**.
- **Adaptive `1–3×` Looping Core:** A shared 12-layer transformer core can run 1, 2, or 3 passes per token (`20`, `32`, or `44` effective layers) steered by a 2-layer Loop Decision Drafter, giving **`312.7M–630.3M` effective active compute per token** — small cost on easy no-op turns (`ZERO_OP`), deeper passes on multi-key conflict resolution (`DEL_PLUS_SET` / `PARTIAL_DELETE_SET`).
- **Custom `65,536`-Slot Tokenizer:** Published at [`arvedo/librememo-v2-tokenizer`](https://huggingface.co/arvedo/librememo-v2-tokenizer) (`Apache-2.0`), combining custom BPE, `6,528` multilingual Apache-2.0 donor tokens, and `2,200` JSON/tool super-tokens to shrink explicit memory turns by `~83%`.

---

## Project Plan & Where We Are Right Now

1. **Phase 1 — Teacher `v2-clean-b4` (`b4-dpo`) LIVE & Quality Judge Finalization *(Current)*:**
   **`v2-clean-b4` (`b4-dpo`)** is now live across `NVFP4`, `GGUF`, and `MLX-4bit` (`84.11%` Gate `6a–6f`, `100.00%` Gate `6m`, `93.9%` live `standard` factory acceptance) while we finalize the dedicated **quality judge** with Apache-2.0 `Qwen4-35B-A3B`. Contributions made right now directly enter rolling pretraining batches.
2. **Phase 2 — Full-Scale Community Generation:**
   Scale generation through [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) using `v2-clean-b4` and apply the locked quality judge across all incoming shards to fill the remaining rolling training batches.
3. **Phase 3 — `10B`-Token Architecture Preview:**
   Pretraining runs in rolling `1B`-token batches (`5 × 1B` batches packed so far). When training crosses **`10 billion` tokens**, we will release a public architecture preview checkpoint of `LibreMemo_1.8B_E312.7M-630.3M`.
4. **Phase 4 — `30B`-Token SFT Release & Post-Training:**
   Finish the `30 × 1B` pretraining schedule, run final quality evaluations, and move to RL / Chunk-Level GRPO post-training.

See [PROGRESS.md](PROGRESS.md) for current dataset and training counters.

---

## Repositories

| Part | Repository | What Is Inside |
| :--- | :--- | :--- |
| **Worker Code, Containers & Guides** | **[`Arvedo/librememo`](https://github.com/Arvedo/librememo)** *(this repo)* | Python CLI (`librememo-contribute`, `librememo-detect-hw`), Dockerfiles, GHCR images, Jetson recipes, Apple Silicon script, Colab notebook, and agent skill. |
| **Clean Training Dataset** | **[`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data)** | Filtered, deduplicated LibreMemo specialist Parquet shards plus rolling batch manifests (`batch_01..batch_05`). |
| **Distributed Work Queue** | **[`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory)** | Open request packages (`requests/standard/` & `requests/longctx/`) and accepted contributor PRs (`submissions/`). |
| **Multilingual / STEM Base Corpus** | **[`arvedo/nate-base-v2`](https://huggingface.co/datasets/arvedo/nate-base-v2)** | General pretraining corpus across 7 capability groups mixed `55/45` with specialist data in early batches (`~5B` cap before `nate-base-v3`). |
| **V2 Tokenizer (`Apache-2.0`)** | **[`arvedo/librememo-v2-tokenizer`](https://huggingface.co/arvedo/librememo-v2-tokenizer)** | Custom `65,536`-slot tokenizer (BPE + Apache-2.0 donors + JSON/tool super-tokens). |
| **Teacher Models (`Apache-2.0`)** | [`NVFP4`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4) · [`GGUF`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF) · [`MLX-4bit`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-MLX-4bit) | Fine-tuned `Hy-Memory-30B-A3B-LibreChat` (`v2-clean-b4` / `b4-dpo` LIVE) for memory/title trace generation. |
| **Teacher Training Dataset** | [`arvedo/librememo-v2-teacher-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-teacher-training-data) | Legally audited `63,278` SFT items + `14,807` DPO pairs + eval gates & calibration (`Apache-2.0` / `MIT`). |

---

## Contributing Compute (Quickstart)

Accepted packages passing automated checks are merged and credited in `CONTRIBUTORS.md` on the factory repo (pass `--contributor-name "Your Name"` or `-e CONTRIBUTOR_NAME="Your Name"`, or credit defaults to `@your_hf_username`).

1. Create a free Hugging Face **Write** token at [`huggingface.co/settings/tokens`](https://huggingface.co/settings/tokens) (used only to open community PRs on `refs/pr/*`).
2. Optionally detect your hardware locally:
   ```bash
   pip install "git+https://github.com/Arvedo/librememo.git"
   librememo-detect-hw
   ```
3. Run the matching command for your hardware:

| Hardware | Command | Notes |
| :--- | :--- | :--- |
| **RTX 4080 / 4080 SUPER / 5060 Ti (`16 GB` VRAM) + `>= 32 GB` RAM** | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e PROFILE=16gb -v librememo_cache:/cache ghcr.io/arvedo/librememo-llamacpp:latest` | Uses `llama.cpp` GGUF `Q4_K_M` with MoE expert CPU offload (`-ot ".ffn_.*_exps.=CPU"`) @ `32k` (`standard/` tier). The `17.67 GB` NVFP4 build will OOM on 16 GB cards in vLLM. |
| **RTX 4090 / 3090 (`24 GB`) or L4 (`22.5 GB`)** | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e PROFILE=4090 -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest` | Runs vLLM `NVFP4` (`32k`, `--tier standard`, `--batch-packages 5`). |
| **RTX 5090 / A100 / H100 / B200 / DGX Spark (`32–96 GB`)** | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e PROFILE=a100 -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest` | Profiles: `5090`, `a100`, `h100`, `blackwell`, `spark`. Uses native `262,144` context and `--tier longctx_first`. |
| **NVIDIA Jetson Orin (`64 GB`) / Thor** | Built on [`dusty-nv/jetson-containers`](https://github.com/dusty-nv/jetson-containers) | See [`jetson-containers/README.md`](jetson-containers/README.md) for prebuilt Docker and `jetson-containers build` steps. |
| **Apple Silicon (`>= 24 GB` unified RAM)** | `HF_TOKEN=hf_... CONTRIBUTOR_NAME="Your Name" bash scripts/mac_m4_contribute.sh` | Native Apple Metal (`MLX-4bit` default or `BACKEND=llamacpp`). `>= 48 GB` runs `longctx/` @ `131k`. |
| **Google Colab (`G4` / `H100` / `A100` / `L4` / `T4`)** | [Open Colab Notebook](https://colab.research.google.com/drive/1UnmHDdJRdnqjrP828QTZ43qGpd-hEYM4) | Auto-detects GPU and picks vLLM NVFP4 or `llama.cpp` GGUF. |
| **Coding Agents (Claude Code / Antigravity / Codex)** | [`skills/librememo-contributor/SKILL.md`](skills/librememo-contributor/SKILL.md) | Hardware detection and worker setup instructions. |

Detailed step-by-step instructions live in [`docs/CONTRIBUTOR_GUIDES.md`](docs/CONTRIBUTOR_GUIDES.md).

---

## Current Limitations

- **Synthetic training data is still evolving:** Earlier pretraining batches (`B01–B04`) include iterative `v2-clean-b2`/`b3` traces (`v2-clean-b3` improved clean pass rate `50.0% -> 70.6%` and halved bad rows `16.3% -> 8.7%`). **`v2-clean-b4` (`b4-dpo`) is now live** (`100.00%` Gate `6m` short-input titles, `93.9%` live `standard` factory acceptance) while our upcoming dedicated quality judge targets remaining multi-step delete (`DEL_PLUS_SET`) and long-context edge cases.
- **Base corpus refinement ongoing:** Both `arvedo/librememo-v2-synth-factory` and `arvedo/nate-base-v2` are actively cleaned and rebalanced (`nate-base-v2` caps at `~5B` tokens, followed by the fully judged `nate-base-v3`).
- **Compute constraints:** LibreMemo is an open-source R&D project developed & sponsored by **[cdemy GmbH](https://cdemy.de/)** (`arved_oberstrass@cdemy.de`) under tight GPU compute budgets — community GPU contributions directly accelerate data quality and open Apache-2.0 milestones.

## Quality Rules for Contributors

- **Do not cap outputs or context length:** Leave `max_tokens`, `max_output_tokens`, `max_completion_tokens`, and thinking caps unset.
- **No prompt truncation:** Keep `<= 24 GB` GPUs on `standard/` (`<= 8,192` input tokens) and `>= 40 GB` GPUs on `longctx_first`.
- **Permissive sources only:** Use only `Apache-2.0`, `MIT`, `ODC-By-1.0`, `CC-BY-4.0`, and `CC0-1.0` sources.

## License & Attribution

Released under the **Apache-2.0 License** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Developed & sponsored by **[cdemy GmbH](https://cdemy.de/)** (`arved_oberstrass@cdemy.de`).
