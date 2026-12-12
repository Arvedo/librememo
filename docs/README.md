# LibreMemo: Adaptive Looped-PLE Coprocessor for LibreChat

**LibreMemo** is an open-source research experiment exploring whether a small, NVMe-offloaded hybrid Transformer (`~1.23 GiB` active footprint, `131,072` native context) can handle background **LibreChat** sidebar title generation and persistent user-memory updates reliably on modest local hardware. It is our first prototype built from scratch to test the Looped Per-Layer Embeddings architecture.

---

## Model Family & Canonical Architecture

![Experimental Looped PLE Architecture](assets/looped_ple_architecture.svg)

`LibreMemo_<TotalParamsB>_E<EffectiveActiveParamsM>` encodes both total stored parameters (including offloaded PLE lookup tables) and effective compute-active parameters per token (including `lm_head` and executed loop passes through the weight-shared 12-layer Core):

| Preset | Canonical Name | Total Params | Effective Active / Token (`E`) | Unique Active Weights (VRAM) | Architecture Class | Description |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `base_ple` | **`LibreMemo_0.9B_E305.2M`** | `893.2M` (`0.89B`) | `305.2M` (fixed `1×`, `20L`) | `305.2M` (`4` PLE tables) | `Qwen4ExpForCausalLM` | Base `20L` `Qwen4Exp` + `4` Iso-Layer PLEs (no loop, no drafter) |
| `loop3_fixed_ple` | **`LibreMemo_1.8B_E615.3M`** | `1,799.0M` (`1.80B`) | `615.3M` (fixed `3×`, `44L`) | `324.6M` (`10` PLE tables) | `LPLQwen4ExpForCausalLM` | Looped-PLE `Qwen4Exp` (fixed `3×` loops, no decision drafter) |
| `ddpll_full` | **`LibreMemo_1.8B_E312.7M-642.0M`** | `1,818.2M` (`1.82B`) | `312.7M–642.0M` (adaptive `1–3×`, `20/32/44L`, w/ `r=64` Loop-3 NVFP4 LoRA) | `343.9M` (`10` PLE tables + Loop-3 LoRA) | `DDPLQwen4ExpForCausalLM` | **Decision-Driven Looped-PLE `Qwen4Exp`** (adaptive `1–3×` + `2L` Decision Drafter) |

---

## Documentation Index

1. **[01 — Architecture & NVMe PLE Offload](01_architecture.md)**  
   Deep dive into `DDPLQwen4ExpForCausalLM`: `4 Prelude + 12 Looped Core (1–3×) + 4 Postlude` hybrid `GatedDeltaNet` + `QSA` layers, `10` distinct NVFP4 PLE tables offloaded to NVMe (`O_DIRECT` + Zipf RAM cache), the token-level `LoopDecisionDrafter`, and coupled `XPress` (`K=6` Jacobi) speculative decoding.
2. **[02 — Stage 1 (`v0.1`): Proof of Concept & `8.5B`-Token Validation](02_stage1_proof_of_concept.md)**  
   Controlled ablation studies (`Arm A–D` and B200 5-arm scaling), `LoopDecisionDrafter` Pareto frontiers, initial teacher/judge validation, and empirical results from the `8.5B`-token validation milestone (`99.34%` Title schema validity, `93.40%` exact language match, `99.57%` Memory schema validity, `1.23 GiB` VRAM).
3. **[03 — Stage 2 (`v0.2`): Decision-Filtered Clean-Room Production Pipeline](03_stage2_v02_pipeline.md)**  
   End-to-end roadmap for **`LibreMemo 0.2`**: single-forward-pass `arvedo/nate-judge` (`pplx-decider-flash-v1.3` `4.21B` SM_120 NVFP4 Round 2 quality judge), dynamic `nate-base-v2` (`4.20B`, `188` shards) & live `nate-base-v3` (`50B`, 10-pillar permissive mixture), `214,998` multilingual personas across `28` languages, `Hy-Memory-30B-A3B` (`v2-clean-b4` / `b4-dpo`) synthetic data factory, custom `65,536`-slot `Apache-2.0` BPE tokenizer (`arvedo/librememo-v2-tokenizer`), and rolling `30B`-token pretraining (see [`PROGRESS.md`](../PROGRESS.md) for current token counters).
4. **[04 — LibreChat Integration & Protocol Specification](04_librechat_integration.md)**  
   Exact wire formats for Title generation (`completion` & `structured`) and Memory management (`# Memory Status:`, `# Existing memory:`, `set_memory` / `delete_memory`, `validKeys` schemas, dual-axis `reasoning_effort` × `memorization_effort`, and `vLLM` deployment).
5. **[05 — Hardware & Inference Benchmarks](05_benchmarks_and_hardware.md)**  
   NVMe `NO_BUFFERING` / `O_DIRECT` scaling (`1–30` PLE tables = `256M–7.68B` PLE params), `1%` Zipf RAM hot-row caching (`76.46%` hit rate), RTX 5090 Wave5D MXFP8 training (`20,089 tok/s`), DGX Spark multi-engine `131K` serving (`vLLM 215.3 / llama.cpp 203.8–258.4 / SGLang 147.6 tok/s`), and RTX 5060 Ti `arvedo/nate-judge` NVFP4 throughput (`11,273.4 wall tok/s` / `17,333 scored_tok/s` live `allenai_pes2o`).
6. **[Contributor Setup Guides](CONTRIBUTOR_GUIDES.md)**  
   Hardware profiles, Docker/GHCR containers, native `llama.cpp`/`vLLM`/`MLX` launches, Google Colab notebooks, and Wave-8B blind-chat enrichment setup.

---

![LibreMemo V2 Ecosystem & Data Flow](assets/ecosystem_pipeline.svg)

## Attribution & Unofficial Disclaimer

- **Sponsor:** Developed and sponsored by [cdemy GmbH](https://cdemy.de/) (`arved_oberstrass@cdemy.de`).
- **Not official Qwen:** LibreMemo is an **independent, unofficial research project** and is **not affiliated with, endorsed by, or released by Alibaba, the Qwen Team, Tencent, Perplexity AI, DeepSeek, OpenAI, Mistral AI, or AllenAI**.
- **Attribution & Thanks:** Huge thanks to the **Qwen Team** (`Qwen4Exp`, `Qwen4-35B-A3B`, `Qwen3.5-4B` / `"Built with Qwen"`), the **Tencent Hunyuan Team** (`Hy-Memory-30B-A3B`), **Perplexity AI** (`pplx-decider-flash-v1.3`), **DeepSeek** (`DeepSeek-V4.1-Flash`), **OpenAI** (`gpt-oss-20b`), **Mistral AI** (`Mistral-Nemo-Base-2407`), **AllenAI** (`WildChat-4.8M`, `peS2o`, `Dolma 3`), `dusty-nv/jetson-containers`, and **Hugging Face**.
