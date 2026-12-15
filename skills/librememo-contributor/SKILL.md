---
name: librememo-contributor
description: Guide contributors to LibreMemo V2 (LibreMemo_1.8B_E312.7M-642.0M) across all 11 public repositories: detect local hardware or launch Google Colab CLI (`google-colab-cli`) sessions, run Hy-Memory-30B-A3B-LibreChat Teacher traces (`librememo-contribute`), run Wave-8B blind-chat enrichment (`librememo-enrich` with Apache-2.0 Qwen4-35B-A3B or MIT DeepSeek-V4.1-Flash), and curate permissive open datasets with `arvedo/nate-judge` (`nate-base-v3` PRs).
---

# LibreMemo V2 Contributor & Research Skill

## 1. Project Overview & 11-Public-Repo Map

**LibreMemo V2** is an independent, open-source research project (developed and sponsored by [cdemy GmbH](https://cdemy.de/), `arved_oberstrass@cdemy.de`) building **`LibreMemo_1.8B_E312.7M-642.0M`** (`DDPLQwen4ExpForCausalLM`), an NVMe-offloaded Looped Per-Layer Embeddings (Looped-PLE) specialist model for **LibreChat memory updates (`set_memory`, `delete_memory`) and 28-language conversation titles** at native `131,072` context.

- **Pretraining scale:** `10B`-token public architecture preview (`B01`–`B08` packed = `8.00B` tokens; see [`PROGRESS.md`](../../PROGRESS.md) for live trained-token & factory counters) toward a full `30B`-token pretraining run.
- **Unofficial disclaimer:** LibreMemo is an independent, unofficial research project and is **not affiliated with, endorsed by, or released by** Alibaba, the Qwen Team, Tencent, Perplexity AI, DeepSeek, OpenAI, Mistral AI, AllenAI, or Hugging Face. Builds atop Apache-2.0 `Qwen4Exp` (`GatedDeltaNet`, `QSA`, `mHC`, `SparseMoE`, `PLE`), Apache-2.0 `tencent/Hy-Memory-30B-A3B`, and Apache-2.0 `perplexity-ai/pplx-decider-flash-v1.3`.

| Role | Repository | License | Purpose |
| :--- | :--- | :--- | :--- |
| **Tooling, Docker, Docs & Skill** | [`Arvedo/librememo`](https://github.com/Arvedo/librememo) *(GitHub)* | `Apache-2.0` | Python CLIs (`librememo-contribute`, `librememo-enrich`, `librememo-detect-hw`), `protocol_v4`, Docker/GHCR, Jetson, Mac script, Colab notebooks, and `docs/`. |
| **Distributed Work Queue** | [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) | `ODC-By-1.0` | Open Teacher request packages (`requests/standard/`, `requests/longctx/`), merged traces (`submissions/`), and Wave-8B enrichment queue (`enrichment_needed/units/`). |
| **Clean Specialist Dataset** | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) | `ODC-By-1.0` | Filtered, deduplicated specialist Parquet shards + rolling batch manifests (`batch_01..batch_08`). |
| **Quality Judge (`4.21B` NVFP4)** | [`arvedo/nate-judge`](https://huggingface.co/arvedo/nate-judge) | `Apache-2.0` | Single-forward-pass SM_120 NVFP4 quality judge (`perplexity-ai/pplx-decider-flash-v1.3` derivative, Round 2 `rho=0.8224`, `11,273.4 tok/s`). |
| **Base Corpus V2** | [`arvedo/nate-base-v2`](https://huggingface.co/datasets/arvedo/nate-base-v2) | `ODC-By-1.0` | Dynamic 7-group multilingual/STEM pretraining corpus (`4.20B+` est. tokens / `188` shards), mixed into `B01`–`B08`. |
| **Base Corpus V3 (`50B` Target)** | [`arvedo/nate-base-v3`](https://huggingface.co/datasets/arvedo/nate-base-v3) | `ODC-By-1.0` | Successor corpus across `31` clean permissive pools (`CC0`/`Apache-2.0`/`MIT`/`ODC-By`/`CC-BY`), curated live under `arvedo/nate-judge`. |
| **V2 Tokenizer (`65,536` Slots)** | [`arvedo/librememo-v2-tokenizer`](https://huggingface.co/arvedo/librememo-v2-tokenizer) | `Apache-2.0` | Custom `uint16` BPE + Apache-2.0 donor tokens + `2,200` LibreChat/JSON super-tokens (`-83.21%` turn tokens). |
| **Teacher Model (NVFP4)** | [`arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4) | `Apache-2.0` | Primary `v2-clean-b4` (`b4-dpo`) teacher for 24–96 GB GPUs & Jetson `64 GB`. |
| **Teacher Model (GGUF)** | [`arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF) | `Apache-2.0` | `v2-b4-Q4_K_M.gguf` for 12–16 GB GPUs (MoE CPU offload) & CPU/Metal `llama-server`. |
| **Teacher Model (MLX-4bit)** | [`arvedo/Hy-Memory-30B-A3B-LibreChat-MLX-4bit`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-MLX-4bit) | `Apache-2.0` | Native Apple Silicon (`>= 24 GB` unified RAM) Metal teacher runtime. |
| **Teacher Training Dataset** | [`arvedo/librememo-v2-teacher-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-teacher-training-data) | `Apache-2.0` | Audited `63,278` SFT items, `14,807` DPO pairs, eval gates, and calibration data. |

- **Zero Git LFS rule:** Install tooling directly via `pip install "git+https://github.com/Arvedo/librememo.git"` (or use prebuilt GHCR images `ghcr.io/arvedo/librememo-{vllm,llamacpp,jetson}:latest`). **NEVER** `git clone` or `git lfs pull` the 35+ GB HF dataset repos.

---

## 2. Non-Negotiable Technical & Licensing Rules

1. **Never cap reasoning or shrink 131k prompts:**
   - **Teacher runs (`librememo-contribute`):** NEVER pass `max_tokens`, `max_output_tokens`, or thinking-length limits. Leave 40–96 GB GPUs uncapped at full native `262,144` context (`--tier longctx_first`); keep `12–24 GB` GPUs on `--tier standard` (`16k–32k` ctx, zero prompt truncation); unlock `64k–115k` ultra-longctx (`pkg_L25xxx..L29xxx`, `pkg_L35xxx..L39xxx`) only with `>= 131k` context (`--allow-ultra-longctx`).
   - **Wave-8B Enrichment (`librememo-enrich`):** Use the loop-safe default `--max-output-tokens 24576` (or `0` to omit completely) and ALWAYS pass `--max-tokens 24576` to `mlx_lm.server` (which otherwise defaults to 512). Enricher server contexts of `40,960–65,536` are 131k-safe because Python keeps the full upstream transcript verbatim outside the 4-turn prompt.
2. **NEVER run vLLM `NVFP4` Teacher on `<= 18 GB` VRAM GPUs (OOM Trap!):**
   - `Hy-Memory-30B-A3B-LibreChat-NVFP4` weights alone are `~17.67 GB`. Route `12–16 GB` GPUs (`RTX 4080 SUPER`, `RTX 4080`, `RTX 5060 Ti 16 GB`, `Colab T4`) to `llama-server` + `GGUF Q4_K_M` with `-ot ".ffn_.*_exps.=CPU"` for Teacher runs, or OpenRouter for Wave-8B enrichment.
3. **Permissive open-weight & open-data licenses ONLY:**
   - Wave-8B enrichment allows ONLY `Apache-2.0` `Qwen4-35B-A3B` (`Qwen/Qwen4-35B-A3B-FP8`, `primitive-ai/Qwen4-35B-A3B-NVFP4-PLE-NVFP4`, `unsloth/Qwen4-35B-A3B-GGUF`, `mlx-community/Qwen4-35B-A3B-4bit-text`, OpenRouter `qwen/qwen4-35b-a3b` with `enforce_distillable_text: true`) and `MIT` `DeepSeek-V4.1-Flash` (`deepseek-ai/DeepSeek-V4.1-Flash`, OpenRouter `deepseek/deepseek-v4.1-flash-1017`).
   - **Strictly blocked:** Closed-source APIs (OpenAI, Anthropic, Google, xAI), `Qwen/Qwen3.8-Flash-Next` (`Qwen Community License 1.0`), `CC-BY-NC`, `CC-BY-SA`, and `GPL`.
4. **Community credit:** Use a free Hugging Face **Write** token (`huggingface.co/settings/tokens`). Pass `--contributor-name "Your Name"` (or `-e CONTRIBUTOR_NAME="Your Name"`) for `CONTRIBUTORS.md` credit.

---

## 3. Fastest Hardware Setups (`librememo-detect-hw` & Runtimes)

Run `librememo-detect-hw --mode both` after `pip install "git+https://github.com/Arvedo/librememo.git"` for an auto-detected command, or match your hardware below.

### Mode A — Teacher Traces (`librememo-contribute`)

| Hardware | Model & Engine | Context / Key Flags | Docker / CLI Command |
| :--- | :--- | :---: | :--- |
| **Blackwell / Datacenter (`RTX 5090`, `A100`, `H100`, `B200`, `DGX Spark`, `Colab G4`)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4` on `vllm` | Native `262144` *(omit `--max-model-len`)*, FP8 KV, `--tier longctx_first` | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e PROFILE=a100 -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest` *(or `5090`/`h100`/`blackwell`/`spark`)* |
| **`RTX 4090 / 3090 (24 GB)` or `Colab L4 (22.5 GB)`** | `arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4` on `vllm` | `32768`, FP8 KV, `--tier standard` | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e PROFILE=4090 -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest` |
| **`12–16 GB` VRAM + `>= 32 GB` RAM (`RTX 4080 SUPER`, `5060 Ti 16 GB`, `T4`)** | `Hy-Memory-30B-A3B-LibreChat-v2-b4-Q4_K_M.gguf` on `llama-server` | `32768` (`16384` T4), `-ot ".ffn_.*_exps.=CPU"`, `--tier standard` | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e PROFILE=16gb -v librememo_cache:/cache ghcr.io/arvedo/librememo-llamacpp:latest` |
| **Apple Silicon (`>= 24 GB` RAM)** | `arvedo/Hy-Memory-30B-A3B-LibreChat-MLX-4bit` (`mlx_lm.server`) | `131072` (`>= 48 GB`) / `32768` (`24–32 GB`) | `HF_TOKEN=hf_... CONTRIBUTOR_NAME="Your Name" bash scripts/mac_m4_contribute.sh` |
| **NVIDIA Jetson Orin (`64 GB`) / Thor** | `dustynv/vllm` or `dustynv/llama_cpp` | `131072`, `--tier longctx_first` | `docker run -d --restart unless-stopped --runtime nvidia -e HF_TOKEN=hf_... -e PROFILE=jetson -v librememo_cache:/cache ghcr.io/arvedo/librememo-jetson:latest` |

### Mode B — Wave-8B Blind-Chat Enrichment (`librememo-enrich`)

| Hardware / Budget | Model & Engine | Command |
| :--- | :--- | :--- |
| **`48–96 GB` VRAM (`G4`, `H100`, `A100 80 GB`, `L40S`, `DGX Spark`)** | `Qwen/Qwen4-35B-A3B-FP8` on `vllm` (`65536` ctx, `--language-model-only`) | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e MODE=enrich -e PROFILE=a100 -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest` |
| **`32–40 GB` VRAM (`RTX 5090`, `A100 40 GB`)** | `primitive-ai/Qwen4-35B-A3B-NVFP4-PLE-NVFP4` on `vllm` (`40960` ctx, `--engram-config '{"disk_offload": true}'`) | `docker run -d --restart unless-stopped --gpus all -e HF_TOKEN=hf_... -e MODE=enrich -e PROFILE=5090 -v librememo_cache:/cache ghcr.io/arvedo/librememo-vllm:latest` |
| **Apple Silicon (`>= 48 GB` RAM)** | `mlx-community/Qwen4-35B-A3B-4bit-text` (`--max-tokens 24576`) | `HF_TOKEN=hf_... MODE=enrich CONTRIBUTOR_NAME="Your Name" bash scripts/mac_m4_contribute.sh` |
| **Optional Paid API (Zero GPU / `< 32 GB` GPU / `< 48 GB` Mac)** | `qwen/qwen4-35b-a3b` (`Apache-2.0`, about USD 0.35–0.55/1k) or `deepseek/deepseek-v4.1-flash-1017` (`MIT`) | `HF_TOKEN=hf_... OPENROUTER_API_KEY=sk-or-... librememo-enrich --backend openrouter --max-usd 5.0 --workers 12 --batch-units 2 --contributor-name "Your Name" --resume` |

---

## 4. Google Colab CLI (`google-colab-cli`) Workflow *(Recommended for Colab Pro / Pro+ Users)*

**Agent instruction:** Whenever a user has a Google account with **Google Colab / Colab Pro / Colab Pro+**, proactively recommend **`google-colab-cli`** as a fast, terminal-driven alternative to running notebooks manually in the browser!

1. **Install (cross-platform):**
   ```bash
   pip install --upgrade google-colab-cli
   # or: uv tool install google-colab-cli
   ```
2. **One-time interactive authentication (Agent Guardrail):**
   - **NEVER** run `colab whoami` or `colab sessions` blindly on an unauthenticated machine — if no OAuth token is cached yet (`--auth=oauth2` is default), the CLI prompts stdin for an authorization code and will hang a non-interactive agent shell.
   - Ask the user to run `colab whoami` once in an interactive terminal to sign in, then verify balance and burn rate with `colab usage`.
3. **Colab Pro+ GPU Shape Matrix & Verified Rates:**
   - **`G4` (`96 GB` RTX PRO 6000 Blackwell, `12.35 CU/hr`):** **Omit `--high-mem`** — passing `--high-mem` returns `HTTP 400 Bad Request` on single-shape `G4`/`H100`! Ideal for:
     - `nate-contribute` (`nvfp4_sm120` native W4A4 + `flash-linear-attention`, **`29,626 tok/s`** baseline -> **`64,995 tok/s`** single-worker / up to `~82.5k wall raw tok/s` 2-worker with fused `SM_120` kernels)
     - Teacher `NVFP4` (`262,144` native ctx, `--tier longctx_first`, `64–96` workers)
     - Wave-8B Enricher `Qwen/Qwen4-35B-A3B-FP8` (`65,536–131,072` ctx)
   - **`H100` (`80 GB` Hopper):** **Omit `--high-mem`** (`HTTP 400` if passed!). Same Teacher/Enricher roles as `G4` (uses `fp8_w8a8` for `nate-judge`).
   - **`A100 --high-mem` (`80 GB` SXM4, `167 GB` RAM, `13.10 CU/hr`):** Teacher `NVFP4` (`64` workers) or Enricher `FP8` (`65,536` ctx).
   - **`A100` (`40 GB` SXM4, `83 GB` RAM, `9.59 CU/hr`):** Teacher `NVFP4` (`48` workers) or Enricher `primitive-ai/Qwen4-35B-A3B-NVFP4-PLE-NVFP4` (`40,960–131,072` ctx, disk offload).
   - **`L4` (`22.5 GB`, `2.73 CU/hr`, hard-capped at `2` concurrent per account → `HTTP 412`):** Teacher `GGUF` or `NVFP4` at `32,768` ctx (`--tier standard`), or `nate-contribute` (`fp8_w8a8`); Enricher via OpenRouter.
   - **`T4` (`15 GB`):** Teacher **`llama-server` + `GGUF Q4_K_M` (`-ot ".ffn_.*_exps.=CPU"`, `16384` ctx)** ONLY (never vLLM NVFP4), or `nate-contribute` (`w4a16_streaming`); Enricher via OpenRouter.
   *(Tip: set `COLAB_CLI_ASSIGN_RETRIES=0` when probing `G4`/`H100`/`A100` availability across shapes so `HTTP 503` fails immediately.)*
4. **Consumer Colab Pro+ Operational & Windows Guardrails:**
   - **Prefer Jupyter Proxy over `colab ssh`:** Consumer Pro+ runtimes often return `HTTP 403` on `colab ssh`, while `colab exec -f`, `colab upload`, `colab download`, `colab ls`, and `colab status` work cleanly via the Jupyter proxy API. Moreover, `upload`/`download`/`ls` work **instantaneously even while the kernel is `BUSY`** — ideal for polling telemetry JSON or uploading graceful stop flags (`STOP_AFTER_UNIT.flag` / `STOP_AFTER_BATCH.flag`) without interrupting a running batch!
   - **Cold-WS warmup & `--timeout 0`:** Send a tiny warmup ping (`print("OK")`) after `colab new` / `colab restart-kernel` before long runs, and always pass `--timeout 0` on `colab exec` / `colab run` (default silence timeout is `30s`).
   - **Windows UTF-8 & BOM hygiene:** Always write scripts as UTF-8 without BOM and pass `$env:PYTHONUTF8 = "1"` (or `python -X utf8 -m colab_cli.cli`); never pipe PowerShell 5.1 strings into `colab exec` (`U+FEFF` causes `SyntaxError`).
   - **Adopt UI sessions cleanly:** If `colab sessions` shows `[?]`, register them without spawning duplicate VMs using `--adopt`.
   - **`vLLM` nightly PEP-440 shadowing fix for `Qwen4-35B-A3B` Enricher:** `Qwen4MoeForConditionalGeneration` requires resolving and installing the latest `x86_64.whl` URL directly from `https://wheels.vllm.ai/nightly/vllm/` (plus `meteorjson` for `--reasoning-parser qwen4`), because PEP-440 nightly tags (`0.35.0rc1.dev*`) are shadowed by PyPI `0.35.0`.
5. **End-to-End `colab` CLI Session Flows:**
   ```bash
   # A) Allocate a named G4 Blackwell VM (omit --high-mem for G4/H100!)
   colab new -s nate-g4 --gpu G4

   # B) Curate arvedo/nate-base-v3 using native Blackwell SM_120 NVFP4 (65k tok/s capable)
   colab install -s nate-g4 git+https://github.com/Arvedo/librememo.git flash-linear-attention
   colab exec -s nate-g4 --timeout 0 --env HF_TOKEN=hf_... -c 'import subprocess; subprocess.run(["nate-contribute","--contributor-name","Your Name","--max-units","2"], check=True)'

   # C) Or run Teacher / Enricher notebooks & one-shot jobs with --timeout 0
   colab exec -s librememo --timeout 0 --env HF_TOKEN=hf_... -f notebooks/LibreMemo_V2_Colab_Worker.ipynb
   colab run --gpu A100 --high-mem --timeout 0 --env HF_TOKEN=hf_... run_librememo.py

   # D) ALWAYS stop billable VMs when done!
   colab stop -s nate-g4
   ```
   *(1-Click Colab Notebooks: [`notebooks/LibreMemo_V2_Colab_Worker.ipynb`](../../notebooks/LibreMemo_V2_Colab_Worker.ipynb), [`notebooks/LibreMemo_V2_Colab_Enricher.ipynb`](../../notebooks/LibreMemo_V2_Colab_Enricher.ipynb), and [`notebooks/Nate_V3_Colab_Contributor.ipynb`](../../notebooks/Nate_V3_Colab_Contributor.ipynb).)*

---

## 5. Quality Curation with `arvedo/nate-judge` (`nate-base-v3` PRs)

- **Status:** [`arvedo/nate-judge`](https://huggingface.co/arvedo/nate-judge) (`4.21B` SM_120 NVFP4 Apache-2.0 single-forward-pass quality judge derived from `perplexity-ai/pplx-decider-flash-v1.3`, Round 2 `rho=0.8224`, `0` contradictions) is **released and live**, curating [`arvedo/nate-base-v3`](https://huggingface.co/datasets/arvedo/nate-base-v3) (`50B -> 100B -> 250B` monotonic roadmap across a **10-pillar, 83-pool commercial open-license registry**).
- **Automated Low-Friction Pipeline (`nate-contribute`):** Live in [`Arvedo/librememo`](https://github.com/Arvedo/librememo) (`nate-contribute` / `librememo-contribute nate`), backed by [`scan_units_manifest.json`](https://huggingface.co/datasets/arvedo/nate-base-v3/blob/main/scan_units_manifest.json), [`CORPUS_STATS.json`](https://huggingface.co/datasets/arvedo/nate-base-v3/blob/main/CORPUS_STATS.json), and 6-backend auto-dequant from a single `3.29 GB` download (`nvfp4_sm120`, `fp8_w8a8`, `bf16_dequant`, `w4a16_streaming`, `mps_fp16`, `cpu_fp32`).
- **Verified Throughput:**
  - `RTX 5060 Ti 16 GB` (`SM_120`): `11,273.4 wall tok/s` (`compile` validation suite) / up to `17,333 scored_tok/s` live streaming.
  - `Colab G4 RTX PRO 6000 Blackwell 96 GB` (`SM_120`): `29,626 tok/s` baseline `nvfp4_sm120` (`+39%` over `fp8_w8a8` `21,263 tok/s`), scaling to **`64,995 tok/s` single-worker** (`~82.5k wall raw tok/s` across 2 overlapping workers) with fused `SM_120` `conv4+SiLU` / native `fla` GQA / shared FP4 input quantization kernels.
- **Permissive Sources Only:** Only `CC0-1.0`, `Public Domain`, `Apache-2.0`, `MIT`, `BSD`, `ODC-By-1.0`, and `CC-BY-4.0` datasets in the allowlisted manifest are accepted (`verify_nate_prs.py`); `CC-BY-NC`, `CC-BY-SA`, `GPL`, and proprietary model outputs are blocked.
