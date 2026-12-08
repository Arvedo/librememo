# LibreMemo V2 — Live Dataset & Training Progress

This file is automatically refreshed every 6 hours from public Hugging Face dataset metadata.

*Last auto-updated: `2026-12-08 18:36 UTC` via [`.github/workflows/update-progress.yml`](.github/workflows/update-progress.yml)*

| Milestone / Stream | Current Verified Volume | Progress | Status / Source |
| :--- | :---: | :--- | :--- |
| **Packed Training Dataset (`batch_01..batch_04`)** | **`4.00B` real tokens** (`4 × 1B` batches) | `[########------------] 40.0%` to `10B` preview | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |
| **`LibreMemo_1.8B` Live Pretraining** | **`2.75B` / `10.0B`** preview (`30B` full) | `[######--------------] 27.5%` (`9.2%` of `30B`) | Architecture Preview unlocks at **`10B` tokens** |
| **Synthetic Specialist Factory (`pkg >= 1000`)** | **`2.92B` est. tokens** (`4,594` pkgs, `1,882,001` rows) | `1` contributor(s) | [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) |
| **Clean Filtered Specialist Split** | **`2.54B` est. tokens** (`1,676,474` clean rows) | Clean-room filtered | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |
| **General Multilingual / STEM Feeding Corpus** | **`3.78B` est. tokens** (`7` balanced groups) | `55%` of `B01–B06` | [`arvedo/nate-base-v2`](https://huggingface.co/datasets/arvedo/nate-base-v2) |
| **Teacher & Judge Phase** | Active testing on `v2-clean-b3` — finalizing `v2-clean-b4` (final Teacher) + Quality Judge | Continuous testing | [`Hy-Memory-30B-A3B-LibreChat`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4) |

## Release Roadmap
1. **Phase 1 — Continuous Testing & Teacher Finalization (Current):** Continuously auditing synthetic traces with Apache-2.0 `Qwen4-35B-A3B` and finalizing the **`v2-clean-b4`** Teacher + Quality Judge.
2. **Phase 2 — Full-Scale Community Generation:** Scale clean synthetic generation through [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) with the finalized Teacher + Judge.
3. **Phase 3 — `10B`-Token Architecture Preview:** Publish a public preview checkpoint of **`LibreMemo_1.8B_E312.7M-630.3M`** (`DDPLQwen4ExpForCausalLM`) once pretraining crosses **`10 billion` tokens**.
4. **Phase 4 — `30B`-Token SFT Release & Post-Training:** Complete the full `30 × 1B` rolling curriculum and evaluate Chunk-Level GRPO post-training.
