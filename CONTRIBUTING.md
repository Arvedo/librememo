# Contributing to LibreMemo

Thank you for taking the time to help build **LibreMemo** (`LibreMemo_1.8B_E312.7M-642.0M` / `DDPLQwen4ExpForCausalLM`), an independent open-source research experiment developed and sponsored by [cdemy GmbH](https://cdemy.de/). Because we develop this project on modest hardware, every bug fix, trace package, enrichment batch, or documentation improvement makes a real difference.

---

## Ways to Contribute

1. **Synthetic Teacher Data (`librememo-contribute`)**
   Run `Hy-Memory-30B-A3B-LibreChat` (`v2-clean-b4` / `b4-dpo`, Apache-2.0) on a 16 GB+ GPU, Apple Silicon Mac (≥ 24 GB RAM), Jetson, or Google Colab to generate verified LibreChat memory and 28-language title traces on [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory).
2. **Wave-8B Blind-Chat Enrichment (`librememo-enrich`)**
   Enrich blind `ZERO_OP` transcripts in `enrichment_needed/units/` using approved open-weight models (`Qwen4-35B-A3B` Apache-2.0 or `DeepSeek-V4.1-Flash` MIT) locally or via zero-GPU OpenRouter (`enforce_distillable_text: true`).
3. **Quality Curation with `arvedo/nate-judge` (PRs Welcome)**
   [`arvedo/nate-judge`](https://huggingface.co/arvedo/nate-judge) (`4.21B` SM_120 NVFP4, Apache-2.0) is released and live. While our dedicated automated distributed judging pipeline for `arvedo/nate-base-v3` is still being built out, contributors who run `arvedo/nate-judge` (`infer_nate_judge.py`) to score clean, permissively licensed datasets (`Apache-2.0`, `MIT`, `CC0-1.0`, `CC-BY-4.0`, `ODC-By-1.0`) are always welcome to open a Hugging Face Pull Request on [`arvedo/nate-base-v3`](https://huggingface.co/datasets/arvedo/nate-base-v3) or [`arvedo/nate-judge`](https://huggingface.co/arvedo/nate-judge).
4. **Code, Containers & Docs (`Arvedo/librememo`)**
   Improve CLIs, validation gates, Docker/Jetson recipes, Colab notebooks, tests, or documentation via GitHub Pull Requests.

---

## Non-Negotiable Technical & Licensing Rules

- **Permissive open licenses only:** Only `Apache-2.0`, `MIT`, `BSD`, `ODC-By-1.0`, `CC-BY-4.0`, and `CC0-1.0` sources are permitted. Never submit data or code derived from closed-source APIs, `CC-BY-NC`, `CC-BY-SA`, `GPL`, or `Qwen Community License 1.0` (`Qwen3.8-Flash-Next`).
- **Never clip reasoning or truncate 131k prompts:**
  - Leave `max_tokens` / `max_output_tokens` unset on Teacher runs (`librememo-contribute`).
  - Use `--max-output-tokens 24576` (or `0` to omit completely) on Wave-8B enrichment (`librememo-enrich`), and pass `--max-tokens 24576` to `mlx_lm.server`.
  - Keep `24 GB` and smaller GPUs on `--tier standard`; reserve `longctx/` (`8k–115k`) for ≥ 40 GB GPUs / ≥ 48 GB Macs (`32 GB` Blackwell on Linux).
- **Clean-room hygiene:** Do not commit secrets, API keys, local filesystem paths, raw weights, or large Parquet/binary artifacts.

---

## Local Development Checks

```bash
pip install -e ".[dev]"
ruff check src tests scripts librememo_worker.py librememo_enricher.py
pytest -v
```

All PRs must pass `ruff check`, `pytest -v`, and shell syntax checks (`bash -n docker/entrypoint.sh scripts/mac_m4_contribute.sh`).
