# LibreMemo V2 Progress

Live snapshot of our dataset generation and pretraining progress for our experimental LibreMemo 1.8B model. Updated automatically every 6 hours from public Hugging Face metadata.

![LibreMemo V2 — Experimental Overview & Live Progress](docs/assets/status_overview.svg)

![LibreMemo V2 — Needed vs. Collected vs. Usable Progress](docs/assets/progress_librememo.svg)

![arvedo/librememo-v2-synth-factory — Live Work-Queue Progress](docs/assets/progress_synth_factory.svg)

![arvedo/nate-base-v3 — 10-Pillar Composition Progress](docs/assets/progress_nate_v3.svg)

- **Pretraining (LibreMemo 1.8B):** 10.02B / 10.0B tokens toward the public architecture preview (30B full pretraining run).
- **Packed batches (`batch_01..batch_09`):** 9.00B real tokens ready.
- **Synthetic factory:** 7.10B est. tokens across 7,854 merged packages (3 contributors).
- **Wave-8B enrichment (`enrichment_needed/units/`):** 37 / 120 units merged (6,944 / 30,000 rows, 1 contributor).

Updated: 2026-12-16 14:46 UTC

| Stream | Current Volume | Progress | Link |
| :--- | :---: | :--- | :--- |
| Packed training dataset (`batch_01..batch_09`) | 9.00B real tokens (9 × 1B batches) | `[##################--] 90.0%` to 10B preview | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |
| LibreMemo 1.8B pretraining | 10.02B / 10.0B preview (30B full) | `[####################] 100.0%` (33.4% of 30B) | Architecture preview checkpoint at 10B tokens |
| Synthetic specialist factory (`pkg >= 1000`) | 7.10B est. tokens (7,854 pkgs, 3,073,308 rows) | 3 contributors | [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) |
| Wave-8B blind-chat enrichment | 37 / 120 units (6,944 / 30,000 rows) | `[######--------------] 30.8%` (1 contributor) | [`enrichment_needed/`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory/tree/main/enrichment_needed) |
| Filtered specialist split | 7.06B est. tokens (3,055,255 rows) | Deduplicated & linted | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |
| General multilingual / STEM corpus (`V2` -> `V3`) | 4.20B est. (`V2`, 188 shards) + `V3` (59 shards · 0.93B) | Dynamic `V2` (`B01`–`B09`); `V3` curating w/ `nate-judge` | [`arvedo/nate-base-v2`](https://huggingface.co/datasets/arvedo/nate-base-v2) · [`nate-base-v3`](https://huggingface.co/datasets/arvedo/nate-base-v3) |
| Teacher & quality judge | `v2-clean-b4` (`b4-dpo`) teacher + `arvedo/nate-judge` (`v4.0-r2` NVFP4) live | `v2-clean-b4` & `nate-judge` (`rho=0.8127`) live | [`Hy-Memory-30B-A3B`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4) · [`nate-judge`](https://huggingface.co/arvedo/nate-judge) |

## Specialist Token Targets
- **10B preview (`B01`–`B10`):** needs 6.16B real specialist tokens
- **16B (`B01`–`B16`):** needs 11.35B real specialist tokens
- **30B (`B01`–`B30`):** needs 23.63B real specialist tokens

## Roadmap
1. **Phase 1 — Teacher `v2-clean-b4` (`b4-dpo`) & Quality Judge v4 (`arvedo/nate-judge`) live (current):** `v2-clean-b4` (`b4-dpo`) is released across NVFP4, GGUF, and MLX-4bit (~93.9% live `standard` factory acceptance) alongside the Apache-2.0 `arvedo/nate-judge` (`pplx-decider-flash-v1.3` 4.21B SM_120 NVFP4, Round 2 `rho=0.8127`, `compile` `11,273.4 tok/s`).
2. **Phase 2 — Full-scale community generation & `nate-base-v3` curation:** Scale synthetic generation through [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) using `v2-clean-b4` and community Wave-8B enrichment (`librememo-enrich`), while [`arvedo/nate-judge`](https://huggingface.co/arvedo/nate-judge) curates [`arvedo/nate-base-v3`](https://huggingface.co/datasets/arvedo/nate-base-v3) (44 admitted pools, `50B` target, plus eventual V2 consolidation).
3. **Phase 3 — 10B-token architecture preview:** Publish a first public preview checkpoint of `LibreMemo_1.8B_E312.7M-642.0M` (`DDPLQwen4ExpForCausalLM`) once pretraining passes 10 billion tokens.
4. **Phase 4 — 30B milestone, experimental post-training & 60B / 90B scaling:** Reach 30B pretraining tokens, run a small experimental post-training pass to evaluate the prototype, and then continue scaling pretraining on to 60B and 90B tokens.

![LibreMemo V2 Ecosystem & Data Flow](docs/assets/ecosystem_pipeline.svg)
