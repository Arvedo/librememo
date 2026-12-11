# LibreMemo V2 Progress

Live snapshot of our dataset generation and pretraining progress for LibreMemo 1.8B. Updated automatically every 6 hours from public Hugging Face metadata.

- **Pretraining (LibreMemo 1.8B):** 5.24B / 10.0B tokens toward the public architecture preview (30B full pretraining run).
- **Packed batches (`batch_01..batch_07`):** 7.00B real tokens ready.
- **Synthetic factory:** 4.54B est. tokens across 6,267 merged packages (3 contributors).
- **Wave-8B enrichment (`enrichment_needed/units/`):** 0 / 120 units merged (0 / 30,000 rows, 0 contributors).

Updated: 2026-12-11 18:14 UTC

| Stream | Current Volume | Progress | Link |
| :--- | :---: | :--- | :--- |
| Packed training dataset (`batch_01..batch_07`) | 7.00B real tokens (7 × 1B batches) | `[##############------] 70.0%` to 10B preview | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |
| LibreMemo 1.8B pretraining | 5.24B / 10.0B preview (30B full) | `[##########----------] 52.4%` (17.5% of 30B) | Architecture preview checkpoint at 10B tokens |
| Synthetic specialist factory (`pkg >= 1000`) | 4.54B est. tokens (6,267 pkgs, 2,487,423 rows) | 3 contributors | [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) |
| Wave-8B blind-chat enrichment | 0 / 120 units (0 / 30,000 rows) | `[--------------------] 0.0%` (0 contributors) | [`enrichment_needed/`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory/tree/main/enrichment_needed) |
| Filtered specialist split | 4.50B est. tokens (2,471,942 rows) | Deduplicated & linted | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |
| General multilingual / STEM corpus (`V2`) | 3.78B est. tokens (7 groups) | Stage 1a covered (`B01`–`B06`); 5B cap before `nate-base-v3` | [`arvedo/nate-base-v2`](https://huggingface.co/datasets/arvedo/nate-base-v2) |
| Teacher & judge status | `v2-clean-b4` (`b4-dpo`) teacher active; finalizing quality judge | `v2-clean-b4` (`b4-dpo`) active | [`Hy-Memory-30B-A3B-LibreChat`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4) |

## Specialist Token Targets
- **10B preview (`B01`–`B10`):** needs 6.16B real specialist tokens
- **16B (`B01`–`B16`):** needs 11.35B real specialist tokens
- **30B (`B01`–`B30`):** needs 23.63B real specialist tokens

## Roadmap
1. **Phase 1 — Teacher v2-clean-b4 (b4-dpo) active & quality judge finalization (current):** `v2-clean-b4` (`b4-dpo`) is available across NVFP4, GGUF, and MLX-4bit (84.11% Gate 6a–6f, 100.00% Gate 6m, 93.9% live factory acceptance) while we finalize the dedicated quality judge.
2. **Phase 2 — Full-scale community generation:** Scale synthetic generation through [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) using `v2-clean-b4` and community Wave-8B enrichment (`librememo-enrich`), then apply the locked quality judge across all shards.
3. **Phase 3 — 10B-token architecture preview:** Publish a public preview checkpoint of `LibreMemo_1.8B_E312.7M-642.0M` (`DDPLQwen4ExpForCausalLM`) once pretraining passes 10 billion tokens.
4. **Phase 4 — 30B-token pretraining & post-training:** Finish the full 30B-token pretraining run, then post-training (Chunk-Level GRPO).
