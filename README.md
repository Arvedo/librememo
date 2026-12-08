# LibreMemo V2

[![CI](https://github.com/Arvedo/librememo/actions/workflows/ci.yml/badge.svg)](https://github.com/Arvedo/librememo/actions/workflows/ci.yml)
[![Docker GHCR](https://github.com/Arvedo/librememo/actions/workflows/docker-publish.yml/badge.svg)](https://github.com/Arvedo/librememo/actions/workflows/docker-publish.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1UnmHDdJRdnqjrP828QTZ43qGpd-hEYM4)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Open-source tooling, distributed synthetic data contributor worker, Docker & NVIDIA Jetson containers, and agent skills for **LibreMemo V2** (`LibreMemo_1.8B_E312.7M-630.3M`, `DDPLQwen4ExpForCausalLM`) — a compact, multilingual, long-context specialist model for **LibreChat Memory Operations (`set_memory` / `delete_memory`) and 28-Language Chat Titles**.

> **Independent, Unofficial Research Project:** LibreMemo is an independent, unofficial research project and is **not affiliated with, endorsed by, or released by Alibaba, the Qwen Team, Tencent, or AllenAI**. Huge thanks to the **Qwen Team** (`Apache-2.0` `Qwen4Exp` & `Qwen4-35B-A3B`), the **Tencent Hunyuan Team** (`Apache-2.0` `Hy-Memory-30B-A3B`), **AllenAI** (`WildChat-4.8M`), **`dusty-nv/jetson-containers`**, and **Hugging Face**.

---

## Live Progress (Auto-Updated Every 6 Hours)

<!-- PROGRESS:START -->
*Last auto-updated: `2026-12-08 20:43 UTC` via [`.github/workflows/update-progress.yml`](.github/workflows/update-progress.yml)*

| Milestone / Stream | Current Verified Volume | Progress | Status / Source |
| :--- | :---: | :--- | :--- |
| **Packed Training Dataset (`batch_01..batch_04`)** | **`4.00B` real tokens** (`4 × 1B` batches) | `[########------------] 40.0%` to `10B` preview | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |
| **`LibreMemo_1.8B` Live Pretraining** | **`2.84B` / `10.0B`** preview (`30B` full) | `[######--------------] 28.4%` (`9.5%` of `30B`) | Architecture Preview unlocks at **`10B` tokens** |
| **Synthetic Specialist Factory (`pkg >= 1000`)** | **`2.95B` est. tokens** (`4,649` pkgs, `1,905,533` rows) | `1` contributor(s) | [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) |
| **Clean Filtered Specialist Split** | **`2.56B` est. tokens** (`1,690,845` clean rows) | Clean-room filtered | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |
| **General Multilingual / STEM Feeding Corpus** | **`3.78B` est. tokens** (`7` balanced groups) | `55%` of `B01–B06` | [`arvedo/nate-base-v2`](https://huggingface.co/datasets/arvedo/nate-base-v2) |
| **Teacher & Judge Phase** | Active testing on `v2-clean-b3` — finalizing `v2-clean-b4` (final Teacher) + Quality Judge | Continuous testing | [`Hy-Memory-30B-A3B-LibreChat`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4) |
<!-- PROGRESS:END -->

See [`PROGRESS.md`](PROGRESS.md) for the live tracker and roadmap breakdown.

---

## Overall Process & Where We Are Right Now

We want contributors and researchers to have a 100 % honest view of how LibreMemo V2 is built and what phase we are currently in:

1. **Phase 1 — Continuous Testing & Teacher Finalization *(Current Phase)*:**
   We are actively testing the distributed pipeline and continuously improving the Teacher model (`Hy-Memory-30B-A3B-LibreChat`) using real generation audits and repairs from Apache-2.0 `Qwen4-35B-A3B`. We are currently running `v2-clean-b3` and **are right about to finalize the Teacher (`v2-clean-b4`) and our Quality Judge**.
   - *Every contribution right now is genuinely appreciated!* Early runs already enter our rolling pretraining batches **and** surface the exact real-world edge cases we use to harden the final Teacher & Judge.
2. **Phase 2 — Full-Scale Community Synthetic Generation:**
   Once the final Teacher (`v2-clean-b4`) and Quality Judge are locked in, we open full-scale generation through [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) to fill the remaining rolling training batches.
3. **Phase 3 — `10B`-Token Architecture Preview Release:**
   We are pretraining **`LibreMemo_1.8B_E312.7M-630.3M`** (`DDPLQwen4ExpForCausalLM`, `1.81B` total / `312.7M–630.3M` effective active params per token via adaptive 1–3× loops + offloaded PLE tables) in rolling `1B`-token batches. **`4 × 1B` (`4.00B`)** training tokens are already packed (`batch_01..batch_04`), and we plan to publish an open **Architecture Preview checkpoint at `10 billion` training tokens**.
4. **Phase 4 — `30B`-Token SFT Release & Post-Training:**
   Complete the full `30 × 1B` rolling schedule, evaluate quality, and proceed to RL / Chunk-Level GRPO post-training (or scale further if needed).

---

## Clean Separation: Code on GitHub, Datasets & Models on Hugging Face

You **never** need to `git clone` or `git lfs pull` a 47 GB Hugging Face dataset repo just to run the contributor worker or install the skill.

| Component | Repository | Purpose |
| :--- | :--- | :--- |
| **All Code, Containers, Skills & CI** | **[`Arvedo/librememo`](https://github.com/Arvedo/librememo)** *(this repo, `< 2 MB`, zero Git LFS)* | Installable Python package (`pyproject.toml` + `requirements.txt`), `librememo-contribute` & `librememo-detect-hw` CLIs, prebuilt GHCR Docker & `dusty-nv/jetson-containers` recipes, Colab notebook, and agent skill (`skills/librememo-contributor/SKILL.md`). |
| **Clean Public Training Dataset** | **[`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data)** *(HF, public)* | Clean, deduplicated, quality-filtered LibreMemo specialist training Parquet shards (`pkg >= 1000`, zero 47 GB request queues) + exact `batch_01..batch_04` manifests & `55/45` mixing schedule referencing `nate-base-v2`. Directly loadable via `datasets.load_dataset()`. |
| **Distributed Work Queue (Factory)** | **[`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory)** *(HF, public)* | Open request packages (`requests/standard/` & `requests/longctx/`), contributor PR submissions (`submissions/`), audits, and `CONTRIBUTORS.md`. |
| **General Feeding Corpus** | **[`arvedo/nate-base-v2`](https://huggingface.co/datasets/arvedo/nate-base-v2)** *(HF, public)* | Multilingual, code, STEM & reasoning pretraining base corpus (`3.78B` est. tokens across 7 balanced groups) mixed into rolling batches alongside LibreMemo specialist data. |
| **Teacher Models (`Apache-2.0`)** | [`NVFP4`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4) · [`GGUF`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF) · [`MLX-4bit`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-MLX-4bit) | Fine-tuned `Hy-Memory-30B-A3B-LibreChat` (`v2-clean-b3`; finalizing `v2-clean-b4`) strictly for generating LibreChat memory/title training traces. |

---

## Quickstart for Contributors (Zero Git LFS Required)

Every valid submission passing automated quality gates is merged and permanently credited in `CONTRIBUTORS.md` (pass `--contributor-name "Your Name"` or `-e CONTRIBUTOR_NAME="Your Name"`, or credit uses `@your_hf_username`).

### 1. Create a Free Hugging Face Write Token
Generate a free **Write** token at [`huggingface.co/settings/tokens`](https://huggingface.co/settings/tokens). Write scope lets the worker open community Pull Requests on `refs/pr/*` without write access to `main`.

### 2. Detect Your Hardware Automatically
```bash
pip install "git+https://github.com/Arvedo/librememo.git"
librememo-detect-hw
```
*(Or clone this tiny `< 2 MB` repo and run `pip install -r requirements.txt && pip install -e .`.)*

### 3. Launch in 1 Command (Prebuilt Containers or Native)

| Hardware Class | Recommended Path | Notes |
| :--- | :--- | :--- |
| **RTX 4080 / 4080 SUPER / 5060 Ti (`16 GB` VRAM) + `>= 32 GB` RAM** | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e PROFILE=16gb -v librememo_cache:/cache ghcr.io/arvedo/librememo-llamacpp:latest` | **Important:** `17.67 GB` NVFP4 OOMs on `16 GB` VRAM in vLLM! `PROFILE=16gb` runs `llama.cpp` GGUF `Q4_K_M` with MoE CPU offload (`-ot ".ffn_.*_exps.=CPU"`) @ `32k` (`standard/` tier). |
| **RTX 4090 / 3090 (`24 GB`) or L4 (`22.5 GB`)** | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e PROFILE=4090 -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest` | vLLM `NVFP4` (FP4 Marlin + FP8 KV) @ `32k`, `--tier standard`, `--batch-packages 5`. |
| **RTX 5090 / A100 / H100 / B200 / DGX Spark (`32–96 GB`)** | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e PROFILE=a100 -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest` | Profiles: `5090`, `a100`, `h100`, `blackwell`, `spark`. Full native `262,144` ctx, `--tier longctx_first`. |
| **NVIDIA Jetson Orin (`64 GB`) / Thor** | Built on [`dusty-nv/jetson-containers`](https://github.com/dusty-nv/jetson-containers) (`docker/Dockerfile.jetson` or `jetson-containers/packages/librememo/`) | Prebuilt `dustynv/vllm` (FP4 Marlin @ `131k`, `--tier longctx_first`) or `dustynv/llama_cpp` — see [`jetson-containers/README.md`](jetson-containers/README.md). |
| **Apple Silicon (`>= 24 GB` RAM, e.g. Mac Mini M4 `256 GB`)** | `HF_TOKEN=hf_... CONTRIBUTOR_NAME="Your Name" bash scripts/mac_m4_contribute.sh` | Native Apple Metal (`MLX-4bit` default or `BACKEND=llamacpp`). `>= 48 GB` drains `longctx/` @ `131k`. |
| **Google Colab (`G4` / `H100` / `A100` / `L4` / `T4`)** | [Open 1-Click Colab Notebook](https://colab.research.google.com/drive/1UnmHDdJRdnqjrP828QTZ43qGpd-hEYM4) | Auto-detects GPU & launches optimal backend. |
| **AI Coding Agents (Claude Code / Antigravity / Codex)** | Load [`skills/librememo-contributor/SKILL.md`](skills/librememo-contributor/SKILL.md) | Detects hardware, avoids 16 GB vLLM OOMs, enforces zero output caps & tiering rules. |

Full per-GPU copy-paste commands live in [`docs/CONTRIBUTOR_GUIDES.md`](docs/CONTRIBUTOR_GUIDES.md).

---

## Known Issues & Honest Limitations

We prefer complete transparency over hype:

1. **Training data is not perfect yet:** Current synthetic traces are generated by iterative Teacher checkpoints (`v2-clean-b2` / `v2-clean-b3`). Independent Apache-2.0 `Qwen4-35B-A3B` audits show `v2-clean-b3` improved clean gold rate from `50.0% -> 70.6%` and cut bad rows in half (`16.3% -> 8.7%`), but complex compound deletes (`DEL_PLUS_SET`) and rare token-limit evictions still have room to improve. We are finalizing **`v2-clean-b4`** and a dedicated **Quality Judge** to raise data quality further before scaling to `30B` tokens.
2. **Feeding datasets are not perfect yet:** Both the synthetic request queues (`arvedo/librememo-v2-synth-factory`) and the general multilingual/STEM base corpus (`arvedo/nate-base-v2`) are still being iteratively cleaned, rebalanced, and improved (including an upcoming length-debiased Quality Judge v4 / `nate-base-v3`).
3. **Compute & funding constraints:** LibreMemo is an independent, self-funded open-source research effort currently constrained by limited GPU compute and financing. Community GPU contributions, bug reports, container improvements (thank you to early testers!), and compute support directly accelerate the path to the `10B` Architecture Preview and full `30B` release.

---

## Non-Negotiable Quality Rules
- **Never cap AI outputs:** Do not pass `max_tokens`, `max_output_tokens`, `max_completion_tokens`, or thinking-length caps.
- **Zero prompt truncation:** `<= 24 GB` GPUs strictly process `standard/` (`<= 8,192` input tokens); `>= 40 GB` nodes drain `longctx/` (`8k–115k`) first (`--tier longctx_first`).
- **Permissive Clean-Room Licensing:** Only `Apache-2.0`, `MIT`, `ODC-By-1.0`, `CC-BY-4.0`, and `CC0-1.0` sources. Zero proprietary LLM labels.

## License & Attributions
Code in this repository is released under the **Apache-2.0 License** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
