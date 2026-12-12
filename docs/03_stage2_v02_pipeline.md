# 03 — Stage 2 (`v0.2`): Decision-Filtered Clean-Room Production Pipeline

> **Not official Qwen:** LibreMemo is an **independent, unofficial research project** and is **not affiliated with, endorsed by, or released by Alibaba or the Qwen Team**.  
> **Attribution & Thanks:** Huge thanks to the **Qwen Team** (and Hugging Face) for open-sourcing the Apache-2.0 `Qwen4Exp` base architecture and building blocks (`GatedDeltaNet`, `QSA`, `mHC` HyperConnections, `SparseMoE`, and `PLE`) that this research builds upon.

Building on Stage 1's architectural validation, **Stage 2 (`LibreMemo 0.2`)** upgrades data quality, license cleanliness, persona realism, and training scale to **`30.0B` tokens** under a strict **`Apache-2.0`** clean-room design.

---

## Pipeline Overview

```mermaid
flowchart LR
    D1["1. arvedo/nate-judge (pplx-4.2B NVFP4)\n(Apache-2.0 Round 2 Judge, rho=0.8224)"] --> NB["2. Dynamic nate-base-v2 (4.20B)\n+ Live nate-base-v3 (31 Clean Pools)"]
    LC["LibreChat Spec v4\n(All 4 validKeys Modes)"] --> P25["3. libre-personas-v3 (214,998)\n(28 Languages + 1K Eval Holdout)"]
    NB --> TM["Clean Training Corpus\n(librememo-v2-training-data)"]
    P25 --> TM
    TM --> HY["4. Hy-Memory-30B-A3B v2-clean-b4\n(Apache-2.0 Teacher + Wave-8B Enrich)"]
    HY --> SYN["5. Distributed Synthetic Factory\n(5.65B Est. Tok / 6,942 Pkgs)"]
    NB --> TOK["6. Custom Small Apache-2.0 BPE\nTokenizer (65,536 Slots)"]
    SYN --> TOK
    TOK --> TRAIN["7. LibreMemo 0.2 Pretrain + SFT\n(B01-B08 Packed, 5.62B+ Live -> 30B+)"]
```

---

## 1. Single-Forward-Pass Decision Model Curation (`nate_quality_v4`)

In Stage 1, quality filtering relied on legacy CPU regression/classification heuristics. In Stage 2, every candidate document is evaluated against structured multi-criteria rubrics using **0-generated-token, single-forward-pass Decision Models** — evolving across two generations:

### Gen 1 (Transitional Baseline — `quality_v3_d1`)
- **Backbone:** `LiquidAI/d1-2B` (`1.73B` total / `1.47B` trainable text params, `LFM3-VL-2B` System-One `set`-attention, `LFM Open License v1.0`).
- **In-Distribution Performance:** Achieved strong in-distribution correlation (`PRETRAIN` Spearman $\rho = 0.850$, ROC-AUC `0.937`; `REASONING_CHAT` $\rho = 0.616$, ROC-AUC `0.765`) when distilled from DeepSeek V4.1 Flash (`xhigh`) rubrics.
- **Why Replaced:** Out-of-distribution stress auditing across `5,313` frozen evaluation documents exposed four structural weaknesses:
  1. **Long-PDF Excerpt Failure:** Truncated `6K–24K` excerpts inverted long native PDF scoring ($\rho = -0.2141$, AUC `0.3824`, `77.78%` false-accept rate).
  2. **Logical Contradictions & Calibration Drift:** `251` rubric contradictions (`T = 1.0` float32 calibration freeze), `51.35%` false accepts on corrupted math steps, and `20.83%` recall on multilingual web prose.
  3. **Throughput:** Slow `BF16` inference (`~6,289 tok/s`).
  4. **License Constraint:** Governed by the non-OSI `LFM Open License v1.0` (revenue-capped commercial clause), motivating a clean switch to an `Apache-2.0` decision judge.

### Gen 2 (Shipped `Apache-2.0` NVFP4 Production Judge — `arvedo/nate-judge`, `v4.0-r2`)
To eliminate all four Gen-1 limitations, Stage 2 runs a controlled multi-candidate evaluation of **native Blackwell CUTLASS W4A4 NVFP4** single-forward-pass Decision Models trained exclusively on open permissive corpora (`252,918` train / `2,635` val / `4,313` frozen OOD test documents; zero paid APIs):
- **Unified 22-Dim Readout Head:** `RMSNorm -> Linear(H, 22)` jointly predicting `8` binary quality/safety heads, `6` ordinal score logits (`0–5`), `7` domain logits, and `1` auxiliary signal in a single forward pass.
- **Zero-Contradiction Calibration:** Differentiable anti-contradiction hinge loss paired with `float64` scalar temperature calibration (`0` logical contradictions across all evaluated candidates).
- **Lossless `65K–131K` Native Context:** Packed `cu_seqlens` gated-delta-rule attention and boundary-isolated depthwise convolutions (`0.000000` cross-document boundary leak) eliminate excerpt-truncation blind spots.
- **Single-Scratch NVFP4 QAT:** Two-phase QLoRA + Single-Scratch QAT maintains `0.000000` QAT-to-inference numerical divergence within a `16 GB` GPU VRAM budget.

#### 60K Shoot-Out & Round 2 Production Winner (`arvedo/nate-judge`)

| Candidate | Backbone / Params | License | Overall $\rho$ | ROC-AUC | Multilingual $\rho$ | Contradictions | Throughput (NVFP4) | VRAM | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `jhu-clsp/mmBERT-base` | `307M` | `MIT` | `0.6841` | `0.8635` | — | `0` | `45,685 tok/s` (`3.95B/day`) | `2.09 GB` | Evaluated (below quality bar standalone) |
| **`vllm-sr/d3.1-nano`** | `Qwen3.5-2B` (`1.88B`) | **`Apache-2.0`** | **`0.7859`** | **`0.9309`** | **`0.8465`** | **`0`** | **`16,632 tok/s` (`1.44B/day`)** | `5.02–6.83 GB` | **Evaluated — Current Leader** (`2.47×` vs `d1-2B v3`, `65K` in `7.24 GB`, `131K` in `12.25 GB`) |
| `LiquidAI/d1-2B` *(fixed recipe)* | `LFM3-VL-2B` (`1.73B`) | `LFM-1.0` | `0.7394` | `0.9111` | `0.8217` | `0` | `16,544 tok/s` (`1.43B/day`) | `4.30 GB` | Evaluated (outperformed by `d3.1-nano`) |
| `perplexity-ai/pplx-decider-flash-v1.3` *(60K)* | `Qwen3.5-4B` (`4.21B`) | **`Apache-2.0`** | `0.8006` | `0.9394` | `0.8601` | `0` | `7,770 tok/s` (`0.67B/day`) | `12.18 GB` | Shoot-out Winner (`RB2 0.7550`) |
| `2B -> 4.2B` Cascade Sweep | Hybrid `Apache-2.0` | **`Apache-2.0`** | `0.7952` | `0.9371` | — | `0` | `1.21×` @ `m=0.35` | `<=12.18 GB` | Skipped (below `1.8×` bar) |
| **`arvedo/nate-judge` (`v4.0-r2`)** | **`pplx-decider-flash-v1.3` (`4.21B`)** | **`Apache-2.0`** | **`0.8224`** | **`0.9496`** | **`0.8766`** | **`0`** | **`11,273.4 wall tok/s` (`compile`)** / **`17,333 scored_tok/s`** (`allenai_pes2o`) | **`12.17 GB`** | **Production Winner (`RB2 0.7175`, `ProcessBench 0.8588`)** |

- **Output (`nate-base-v2` -> `nate-base-v3`):** `arvedo/nate-base-v2` holds **`4.20B` est. tokens across `188` shards** (`4.842 GiB`, growing dynamically while V2 training runs, strictly read-only to V3, with post-Phase-2 V2→pointer archival planned). Live successor **`arvedo/nate-base-v3`** (`50.0B` target) is running Phase 1 (`0 -> 5.0B` fresh non-V2 docs) across **`31` verified clean permissive pools** (`pool_registry_v4.py`, with `opencsg` and `YuLan` removed and a post-NFKC `>=120` visible-character guard after the `early50m` live audit), ahead of Phase 2 uncapped V2 re-judging (`origin="nate_v2_rejudged"`) and Phase 3 gap-fill to `50B`.

---

## 2. LibreChat-Aligned Multilingual Persona Enrichment (`libre-personas-v3`, `28` Languages)

To generate realistic multi-turn memory updates, partial edits, merges, deletions, and zero-op negative controls, our initial `24,998` multilingual personas evolved through `libre-personas-v2` into consolidated **`arvedo/libre-personas-v3`** (`214,998` total personas = `213,998` train + `1,000` strictly held-out eval split; `190,151` clean-room public-eligible rows across `190,000` MIT DeepSeek + `151` Apache-2.0 `Qwen4-35B-A3B` regenerations, `92.3%` LLM-tagged):

| Cohort | Initial Count | Method | Role |
| :--- | :---: | :--- | :--- |
| **Cohort 1 (Direct DeepSeek Enrichment)** | `10,000` | DeepSeek V4.1 Flash (`xhigh`, uncapped output) | Enriches pre-existing `# Existing memory:` banks (`6–12` entries), adds nuanced preferences/projects, and writes `8` mutation blueprints (incl. `no_op_distractor`, `validkeys_boundary_case`, and `explicit_vs_proactive_pair`). |
| **Cohort 2 (Modular Throw-In Injection)** | `10,000` | `3,750`-item DeepSeek-generated generic trait bank (`10` orthogonal categories) + compatibility-checked injector | Adds `2–4` non-conflicting everyday traits (pets, sports, diet, AI formatting prefs, hobbies, routines, short-term events) gated against allergies/household/mobility conflicts, complete with update & retraction blueprints. |
| **Cohort 3 (Normalized Base + Eval Holdout)** | `4,998` | Schema-normalized baseline (`1,000` strictly held-out eval personas) | Preserves clean baseline coverage and provides an uncontaminated `1,000`-persona evaluation benchmark. |

Every persona carries realistic pre-existing `# Existing memory:` entries and covers **all four real-world LibreChat `validKeys` configurations** (`default_6`, the `4`-key `user_preferences / conversation_context / personal_information / learned_facts` preset, custom `alt_valid_keys`, and open `snake_case`) alongside `tokenLimit` pressure (`2000` to `12000`).

---

## 3. Clean Teacher Retraining & Specialist-First `30.0B`-Token Curriculum

`LibreMemo 0.2` (`LibreMemo_1.8B_E312.7M-642.0M` / `DDPLQwen4ExpForCausalLM`) is engineered specifically as a **LibreChat Memory & Title specialist** rather than a general-purpose chatbot. Accordingly, the clean `30.0B`-token rolling curriculum (`30 × 1B` batches) concentrates **`~78.8%` (`23.63B` tokens)** directly on Memory and Title operations and allocates **`~21.2%` (`6.37B` tokens)** to decision-curated `nate-base v2` multilingual/entity grounding:

| Stage | Token Span | `nate-base v2` (Multilingual/Entity Base) | Clean Memory & Title Operations | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| **Stage 1A (Grounding)** | `0 -> 6.0B` (`20%`) | `55%` (`3.30B` tok) | `45%` (`2.70B` tok) | Establish 28-language entity & code/math representation from scratch |
| **Stage 1B (Specialist Scale & LongCtx Ext)** | `6.0B -> 28.0B` (`73.3%`) | `13.5%` (`2.97B` tok replay floor) | **`86.5%` (`19.03B` tok)** | High-volume stateful memory episodes, mutations, negative controls, titles & `65K–131K` extension (`B27–B28`) |
| **Stage 2 (Gold Cooldown)** | `28.0B -> 30.0B` (`6.7%`) | `5%` (`0.10B` tok anchor) | **`95%` (`1.90B` tok)** | High-precision gold traces, anti-loop recovery & `4K–131K` MCP prompts (cosine LR decay + FP8/BF16 precision) |

1. **Teacher Retraining (`Hy-Memory-30B-A3B v2-clean-b4` / `b4-dpo`):** Fine-tuned on `Apache-2.0` `tencent/Hy-Memory-30B-A3B` (`262,144` native context) using audited clean chats (`arvedo/librememo-v2-teacher-training-data`: `63,278` SFT items, `14,807` DPO pairs), enriched personas (`libre-personas-v3`, strictly excluding the `1,000`-persona eval holdout), and iterative SFT + QAT-DPO refinement (`100.00%` Gate `6m` short-input titles, `93.9%` live `standard` factory acceptance).
2. **Distributed Synthetic Factory & Wave-8B Enrichment:** The verified `Apache-2.0` teacher (`NVFP4`, `GGUF`, `MLX-4bit`) plus Wave-8B `librememo-enrich` (`Qwen4-35B-A3B` / `DeepSeek-V4.1-Flash`) reached **`5.65B` est. tokens across `6,942` merged packages** on `arvedo/librememo-v2-synth-factory`.
3. **`30.0B`-Token Rolling Curriculum (`arvedo/librememo-v2-training-data`, `B01–B08` Packed):** Consolidates filtered specialist shards (`data/specialist-*.parquet`) alongside `nate-base-v2` (and `nate-base-v3` once all 7 groups match batch demand) across `B01–B08` (`8.00B` real tokens packed, `5.62B+` live trained on RTX 5090 Wave5D MXFP8 at `20,089 tok/s`).

---

## 4. Custom Small `Apache-2.0` Tokenizer, `LibreMemo 0.2` Training & Multi-Engine Serving

- **Custom Small BPE Tokenizer (`arvedo/librememo-v2-tokenizer`, `65,536` slots, `62,208` active vocab, `uint16`, `128`-aligned, `Apache-2.0`):** Trained on `1.2B` chars (`53.2%` specialist / `46.8%` 7-group `nate-base-v2`: `~53.5K` clean-room BPE + `2,200` LibreChat/JSON macro-tokens + `6,528` Apache-2.0 donor BPE + `3,328` reserved tail) with pack-time hybrid macro dropout (`10%`), cutting canonical memory turn length by **`83.21%`**.
- **Full Clean-Room Run (`0 -> 30.0B+` Tokens, `5.62B+` Live):** Trains **`LibreMemo_1.8B_E312.7M-642.0M`** (`DDPLQwen4ExpForCausalLM`, including the `11.75M` `r=64` Loop-3 NVFP4 LoRA on `attn_shared_mlp`) across `4K -> 32K -> 131K` context stages with Wave5D Blackwell MXFP8 (`20,089 tok/s`, `~1.73B/day`), followed by cooldown, `LoopDecisionDrafter` (`7.48M`) calibration, and multi-engine `131K` deployment verified on DGX Spark (`vLLM 215.3 tok/s`, `llama.cpp 203.8–258.4 tok/s`, `SGLang 147.6 tok/s`).
