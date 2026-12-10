# LibreMemo V2

[![CI](https://github.com/Arvedo/librememo/actions/workflows/ci.yml/badge.svg)](https://github.com/Arvedo/librememo/actions/workflows/ci.yml)
[![Docker GHCR](https://github.com/Arvedo/librememo/actions/workflows/docker-publish.yml/badge.svg)](https://github.com/Arvedo/librememo/actions/workflows/docker-publish.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1UnmHDdJRdnqjrP828QTZ43qGpd-hEYM4)
[![Hugging Face Collection](https://img.shields.io/badge/Hugging_Face-Collection-FFD21E.svg)](https://huggingface.co/collections/arvedo/librememo-v2-6b1ae0b1df48d740040c7c83)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

LibreMemo V2 is an open-source research project building a small, fast specialist model for **LibreChat memory updates (`set_memory` and `delete_memory`) and 28-language conversation titles**. It is not a general chat assistant. Instead, it is built for self-hosters and teams who want cheap, reliable background memory and titling without tying up a large chat model on every turn.

To train that student model, we fine-tuned a 30B teacher (`Hy-Memory-30B-A3B-LibreChat` v2-clean-b4 / b4-dpo) and set up a distributed Hugging Face data factory. Anyone with a 16 GB or larger GPU, an Apple Silicon Mac, or Google Colab can generate training traces, while we pretrain the student model toward a public 10B-token preview and a full 30B-token pretraining run. See [PROGRESS.md](PROGRESS.md) for current counters.

---

## Why a small model?

Running a 2B dense model in VRAM just for background memory checks and chat titles wastes compute. Instead, LibreMemo V2 trains **`LibreMemo_1.8B_E312.7M-642.0M`** (`DDPLQwen4ExpForCausalLM`), a Looped Per-Layer Embeddings (Looped PLE) model built on `Qwen4Exp` blocks:

- **Offloaded Per-Layer Embeddings (PLE):** Out of 1.82B total parameters (1,818.2M), 10 separate PLE lookup tables (~1.47B parameters) stay in system RAM or NVMe and are indexed by token ID. Only ~343.9M unique active weights (including an 11.75M rank-64 Loop-3 LoRA adapter) need to sit in VRAM.
- **Adaptive 1–3× looping core:** A shared 12-layer transformer core runs 1, 2, or 3 passes per token (20, 32, or 44 effective layers), guided by a 2-layer Loop Decision Drafter and an 11.75M Loop-3 LoRA adapter on attention and shared MLP projections. That gives 312.7M–642.0M effective active compute per token: light work on no-op turns (`ZERO_OP`), and deeper passes when resolving multi-key updates (`DEL_PLUS_SET` or `PARTIAL_DELETE_SET`).
- **Custom 65,536-slot tokenizer:** Published at [`arvedo/librememo-v2-tokenizer`](https://huggingface.co/arvedo/librememo-v2-tokenizer) (Apache-2.0), it combines custom BPE, 6,528 multilingual Apache-2.0 donor tokens, and 2,200 JSON/tool super-tokens. That cuts explicit memory turn length by about 83%.

---

## Where we are

1. **Phase 1 — Teacher v2-clean-b4 (b4-dpo) active & quality judge finalization *(current)*:**
   The `v2-clean-b4` (`b4-dpo`) teacher is released across NVFP4, GGUF, and MLX-4bit (84.11% on Gate 6a–6f, 100.00% on Gate 6m, and 93.9% live `standard` factory acceptance). We are finalizing the dedicated quality judge built on Apache-2.0 `Qwen4-35B-A3B`. Traces contributed now feed straight into our rolling pretraining batches.
2. **Phase 2 — Full-scale community generation:**
   Scale trace generation on [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) using `v2-clean-b4` and run the locked quality judge across incoming shards.
3. **Phase 3 — 10B-token architecture preview:**
   Pretraining runs in rolling 1B-token batches (5 × 1B packed so far). Once training crosses 10B tokens, we will release a public architecture preview checkpoint of LibreMemo 1.8B.
4. **Phase 4 — 30B-token pretraining & post-training:**
   Finish the full 30B-token pretraining run, then post-training (Chunk-Level GRPO) and final quality evaluations.

Check [PROGRESS.md](PROGRESS.md) for current dataset and training numbers.

---

## Repositories

| Part | Repository | What is inside |
| :--- | :--- | :--- |
| Worker code, containers & guides | [`Arvedo/librememo`](https://github.com/Arvedo/librememo) *(this repo)* | Python CLI (`librememo-contribute`, `librememo-detect-hw`), Dockerfiles, GHCR images, Jetson recipes, Apple Silicon script, Colab notebook, and agent skill. |
| Clean training dataset | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) | Filtered, deduplicated specialist Parquet shards plus rolling batch manifests (`batch_01..batch_05`). |
| Distributed work queue | [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) | Open request packages (`requests/standard/` and `requests/longctx/`) and merged contributor PRs (`submissions/`). |
| Multilingual / STEM base corpus | [`arvedo/nate-base-v2`](https://huggingface.co/datasets/arvedo/nate-base-v2) | General pretraining corpus across 7 groups, mixed 55/45 with specialist data in early batches (capped at ~5B before `nate-base-v3`). |
| Next-generation base corpus | [`arvedo/nate-base-v3`](https://huggingface.co/datasets/arvedo/nate-base-v3) | Next-generation base corpus, in progress (0 shards published yet, 50B target). |
| V2 tokenizer (Apache-2.0) | [`arvedo/librememo-v2-tokenizer`](https://huggingface.co/arvedo/librememo-v2-tokenizer) | Custom 65,536-slot tokenizer (BPE, Apache-2.0 donor tokens, and JSON/tool super-tokens). |
| Teacher models (Apache-2.0) | [`NVFP4`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4) · [`GGUF`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF) · [`MLX-4bit`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-MLX-4bit) | Fine-tuned `Hy-Memory-30B-A3B-LibreChat` (`v2-clean-b4` / `b4-dpo`) for memory and title trace generation. |
| Teacher training dataset | [`arvedo/librememo-v2-teacher-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-teacher-training-data) | Audited 63,278 SFT items, 14,807 DPO pairs, eval gates, and calibration data (Apache-2.0 / MIT). |

---

## Help generate data

If a package passes automated checks, it gets merged and credited in `CONTRIBUTORS.md` on the factory repo. Pass `--contributor-name "Your Name"` or `-e CONTRIBUTOR_NAME="Your Name"`, or credit will use `@your_hf_username`.

1. Create a free Hugging Face **Write** token at [`huggingface.co/settings/tokens`](https://huggingface.co/settings/tokens). The worker uses it only to open community PRs on `refs/pr/*`.
2. Optionally detect your hardware locally:
   ```bash
   pip install "git+https://github.com/Arvedo/librememo.git"
   librememo-detect-hw
   ```
3. Run the command that matches your machine:

| Hardware | Command | Notes |
| :--- | :--- | :--- |
| **RTX 4080 / 4080 SUPER / 5060 Ti (16 GB VRAM) + ≥ 32 GB RAM** | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e PROFILE=16gb -v librememo_cache:/cache ghcr.io/arvedo/librememo-llamacpp:latest` | Uses `llama.cpp` GGUF Q4_K_M with MoE expert CPU offload (`-ot ".ffn_.*_exps.=CPU"`) at 32k (`standard/` tier). The 17.67 GB NVFP4 build OOMs on 16 GB cards in vLLM. |
| **RTX 4090 / 3090 (24 GB) or L4 (22.5 GB)** | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e PROFILE=4090 -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest` | Runs vLLM NVFP4 (32k, `--tier standard`, `--batch-packages 5`). |
| **RTX 5090 / A100 / H100 / B200 / DGX Spark (32–96 GB)** | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e PROFILE=a100 -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest` | Profiles: `5090`, `a100`, `h100`, `blackwell`, `spark`. Uses native 262,144 context and `--tier longctx_first`. |
| **NVIDIA Jetson Orin (64 GB) / Thor** | Built on [`dusty-nv/jetson-containers`](https://github.com/dusty-nv/jetson-containers) | See [`jetson-containers/README.md`](jetson-containers/README.md) for prebuilt Docker and `jetson-containers build` steps. |
| **Apple Silicon (≥ 24 GB unified RAM)** | `HF_TOKEN=hf_... CONTRIBUTOR_NAME="Your Name" bash scripts/mac_m4_contribute.sh` | Native Apple Metal (`MLX-4bit` default or `BACKEND=llamacpp`). Machines with ≥ 48 GB run `longctx/` at 131k. |
| **Google Colab (G4 / H100 / A100 / L4 / T4)** | [Open Colab Notebook](https://colab.research.google.com/drive/1UnmHDdJRdnqjrP828QTZ43qGpd-hEYM4) | Auto-detects the GPU and chooses vLLM NVFP4 or `llama.cpp` GGUF. |
| **Coding agents (Claude Code / Antigravity / Codex)** | [`skills/librememo-contributor/SKILL.md`](skills/librememo-contributor/SKILL.md) | Hardware detection and worker setup instructions. |

Full setup instructions are in [`docs/CONTRIBUTOR_GUIDES.md`](docs/CONTRIBUTOR_GUIDES.md).

---

## Known limitations

- **Synthetic training data is still improving:** Earlier batches (`B01`–`B04`) include older `v2-clean-b2` and `b3` traces (`v2-clean-b3` raised clean pass rate from 50.0% to 70.6% and halved bad rows from 16.3% to 8.7%). Now `v2-clean-b4` (`b4-dpo`) is active (100.00% on Gate 6m short-input titles, 93.9% live `standard` factory acceptance), and our upcoming quality judge targets remaining multi-step delete (`DEL_PLUS_SET`) and long-context edge cases.
- **Blind-request `ZERO_OP` bias & `enrichment_needed/` pipeline:** Blind/`NATURAL` real-chat requests execute empirically as **`78.5% ZERO_OP` + `19.9% SET_NEW` = `98.4%`** (`1.6%` Update, `0.04%` Delete). Blind requests stay in the work queue for authentic chat grounding, while 50% of newly merged active blind `ZERO_OP` rows are deterministically routed post-merge into `enrichment_needed/` on the factory repo to generate targeted Update / Delete / Partial-Delete / Evict requests. Contributor PRs retain **100% acceptance and full `CONTRIBUTORS.md` credit**.
- **Base corpus work is ongoing:** Both `arvedo/librememo-v2-synth-factory` and `arvedo/nate-base-v2` are still being cleaned and rebalanced. `nate-base-v2` caps at ~5B tokens before we move to `nate-base-v3`.
- **Tight compute budget:** We develop LibreMemo under limited GPU capacity, so community contributions make a real difference in getting batches finished and verified.

## Rules for contributors

- **Do not cap outputs or context length:** Leave `max_tokens`, `max_output_tokens`, `max_completion_tokens`, and thinking caps unset.
- **Do not truncate prompts:** Keep 24 GB and smaller GPUs on `standard/` (up to 8,192 input tokens) and 40 GB+ GPUs on `longctx_first`.
- **Use permissive sources only:** Only Apache-2.0, MIT, ODC-By-1.0, CC-BY-4.0, and CC0-1.0 sources are allowed.

## License & attribution

Released under the Apache-2.0 License (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

Developed and sponsored by [cdemy GmbH](https://cdemy.de/) (arved_oberstrass@cdemy.de). LibreMemo is an independent research project and is not affiliated with or endorsed by Alibaba, the Qwen Team, Tencent, OpenAI, Mistral AI, or AllenAI. Thanks to the Qwen Team (`Qwen4Exp` and `Qwen4-35B-A3B`), the Tencent Hunyuan Team (`Hy-Memory-30B-A3B`), OpenAI (`gpt-oss-20b`), Mistral AI (`Mistral-Nemo-Base-2407`), AllenAI (`WildChat-4.8M`), `dusty-nv/jetson-containers`, and Hugging Face.
