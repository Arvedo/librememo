# LibreMemo V2 Progress

## TL;DR
- **`LibreMemo_1.8B` pretraining:** `3.92B / 10.0B` toward the public architecture preview (`30B` full SFT target).
- **Packed batches (`batch_01..batch_05`):** `5.00B` real tokens ready.
- **Synthetic factory:** `3.04B` est. tokens across `5,028` merged packages (`1` contributor(s)).

Updated: `2026-12-09 22:02 UTC`

| Stream | Current Volume | Progress | Link |
| :--- | :---: | :--- | :--- |
| **Packed Training Dataset (`batch_01..batch_05`)** | **`5.00B` real tokens** (`5 × 1B` batches) | `[##########----------] 50.0%` to `10B` preview | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |
| **`LibreMemo_1.8B` Pretraining** | **`3.92B` / `10.0B`** preview (`30B` full) | `[########------------] 39.2%` (`13.1%` of `30B`) | Architecture preview checkpoint at **`10B` tokens** |
| **Synthetic Specialist Factory (`pkg >= 1000`)** | **`3.04B` est. tokens** (`5,028` pkgs, `1,982,677` rows) | `1` contributor(s) | [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) |
| **Filtered Specialist Split** | **`3.01B` est. tokens** (`1,967,557` rows) | Deduplicated & linted | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |
| **General Multilingual / STEM Corpus (`V2`)** | **`3.78B` est. tokens** (`7` groups) | Stage 1a covered (`B01–B06`); `5B` cap before `nate-base-v3` | [`arvedo/nate-base-v2`](https://huggingface.co/datasets/arvedo/nate-base-v2) |
| **Teacher & Judge Status** | `v2-clean-b4` (`b4-dpo`) Teacher LIVE — finalizing Quality Judge | `v2-clean-b4` (`b4-dpo`) LIVE | [`Hy-Memory-30B-A3B-LibreChat`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4) |

## Specialist Token Targets
- **10B preview (`B01–B10`):** needs `6.16B` real specialist tokens
- **16B (`B01–B16`):** needs `11.35B` real specialist tokens
- **30B (`B01–B30`):** needs `23.63B` real specialist tokens

## Roadmap
1. **Phase 1 — Teacher `v2-clean-b4` (`b4-dpo`) Released & Quality Judge Finalization (Current):** **`v2-clean-b4`** (`b4-dpo`) is live across `NVFP4`, `GGUF`, and `MLX-4bit` (`84.11%` Gate `6a–6f`, `100.00%` Gate `6m`, `93.9%` live factory acceptance) while finalizing the dedicated Quality Judge.
2. **Phase 2 — Full-Scale Community Generation:** Scale synthetic generation through [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) using `v2-clean-b4` and apply the locked Quality Judge across all shards.
3. **Phase 3 — `10B`-Token Architecture Preview:** Publish a public preview checkpoint of **`LibreMemo_1.8B_E312.7M-630.3M`** (`DDPLQwen4ExpForCausalLM`) once pretraining passes **`10 billion` tokens**.
4. **Phase 4 — `30B`-Token SFT Release & Post-Training:** Finish the `30 × 1B` rolling pretraining schedule and evaluate Chunk-Level GRPO post-training.
