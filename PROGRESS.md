# LibreMemo V2 Progress

Live snapshot of our public datasets and 10B-token LibreMemo 1.8B architecture preview. Updated automatically every 6 hours from public Hugging Face metadata.

![LibreMemo V2 — Experimental Overview & Live Progress](docs/assets/status_overview.svg)

![LibreMemo V2 — 10B Preview Dataset & Training Snapshot](docs/assets/progress_librememo.svg)

![arvedo/librememo-v2-synth-factory — Live Work-Queue Progress](docs/assets/progress_synth_factory.svg)

![arvedo/nate-base-v3 — 8-Pillar Base Pretraining Progress](docs/assets/progress_nate_v3.svg)

- **10B Architecture Preview (LibreMemo 1.8B):** 10.02B / 10.0B tokens complete (final `1B` trained as cooldown, concluding the `10B` preview training dataset).
- **Preview batches consumed:** 10.00B real tokens (`batch_01..batch_09` + `1B` final cooldown batch).
- **Synthetic factory (open queue, no fixed token target):** 7.10B est. tokens across 7,854 merged packages (3 contributors).
- **Wave-8B enrichment (`enrichment_needed/units/`):** 37 / 120 units merged (6,944 / 30,000 rows, 1 contributor).

Updated: 2026-12-18 10:45 UTC

| Stream | Current Volume | Progress | Link |
| :--- | :---: | :--- | :--- |
| Preview training dataset (`10B` preview) | 10.00B real tokens (`B01–B09` + `1B` cooldown) | `[####################] 100.0%` (10B preview complete) | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |
| LibreMemo 1.8B preview training | 10.02B / 10.0B preview | `[####################] 100.0%` (final `1B` = cooldown) | Architecture preview @ 10B tokens |
| Synthetic specialist factory (open queue) | 7.10B est. tokens (7,854 pkgs, 3,073,308 rows) | No fixed token target · 3 contributors | [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) |
| Wave-8B blind-chat enrichment | 37 / 120 units (6,944 / 30,000 rows) | `[######--------------] 30.8%` (1 contributor) | [`enrichment_needed/`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory/tree/main/enrichment_needed) |
| Filtered specialist split | 7.06B est. tokens (3,055,255 rows) | Deduplicated & linted | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |
| Base Pretraining Corpus (`V2` -> `V3` `55B`) | 4.20B est. (`V2`, 188 shards) + `V3` (101 shards · 2.02B) | 8-pillar Base (`supervised_finetuning/` separated); curating w/ `nate-judge` | [`arvedo/nate-base-v2`](https://huggingface.co/datasets/arvedo/nate-base-v2) · [`nate-base-v3`](https://huggingface.co/datasets/arvedo/nate-base-v3) |
| Teacher & quality judge | `v2-clean-b4` (`b4-dpo`) teacher + `arvedo/nate-judge` (`v4.0-r2` NVFP4) live | `v2-clean-b4` & `nate-judge` (`rho=0.8127`) live | [`Hy-Memory-30B-A3B`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4) · [`nate-judge`](https://huggingface.co/arvedo/nate-judge) |

## Public Focus
1. **Teacher `v2-clean-b4` (`b4-dpo`) & Quality Judge (`arvedo/nate-judge`) live:** `v2-clean-b4` (`~93.9%` live `standard` factory acceptance) and Apache-2.0 [`arvedo/nate-judge`](https://huggingface.co/arvedo/nate-judge) (`rho=0.8127`, `11,273.4 tok/s`) are published and active.
2. **10B Architecture Preview Complete (`arvedo/librememo-v2-training-data`):** Finished the `10.02B`-token `LibreMemo_1.8B_E312.7M-642.0M` preview run, with the final `1B` tokens trained as a learning-rate cooldown concluding the `10B` preview training set.
3. **Open Memory Data Queue (`arvedo/librememo-v2-synth-factory`):** Ongoing community collection of synthetic memory and 28-language title traces (`librememo-contribute` & Wave-8B `librememo-enrich`) with no fixed token target.
4. **Base Corpus Curation (`arvedo/nate-base-v3` -> `55B` Base target):** Building the 8-pillar commercial open-license Base corpus (`data/`, with earlier SFT shards cleanly separated into `supervised_finetuning/`) using `arvedo/nate-judge`, including planned re-judgment of `arvedo/nate-base-v2`.

![LibreMemo V2 Ecosystem & Data Flow](docs/assets/ecosystem_pipeline.svg)
