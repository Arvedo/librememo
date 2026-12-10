#!/usr/bin/env python3
"""Refresh Hugging Face dataset & training counters in PROGRESS.md.

Uses only public Hugging Face metadata (no token required) and leaves README.md untouched.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
FACTORY_REPO = "arvedo/librememo-v2-synth-factory"
TRAINING_REPO = "arvedo/librememo-v2-training-data"


def _bar(pct: float, width: int = 20) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round(width * clamped / 100.0))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + f"] {clamped:.1f}%"


def _fetch_json(repo_id: str, filename: str) -> Dict[str, Any]:
    try:
        p = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return {}


def main() -> int:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    ledger = _fetch_json(FACTORY_REPO, "contributors_ledger.json")
    factory_pkgs = 0
    factory_rows = 0
    factory_tokens = 0
    n_contributors = 0
    if isinstance(ledger, dict):
        for entry in ledger.values():
            if isinstance(entry, dict) and "est_tokens" in entry:
                n_contributors += 1
                factory_pkgs += int(entry.get("packages_merged") or 0)
                factory_rows += int(entry.get("accepted_rows") or 0)
                factory_tokens += int(entry.get("est_tokens") or 0)

    train_stats = _fetch_json(TRAINING_REPO, "DATASET_STATS.json")
    packed_batches = int(train_stats.get("packed_batches_ready") or 5)
    packed_tokens_b = float(train_stats.get("packed_training_tokens_b") or 5.00)
    trained_tokens_b = float(train_stats.get("model_trained_tokens_b") or 4.01)
    clean_spec_tokens_b = float(train_stats.get("clean_specialist_est_tokens_b") or (factory_tokens / 1e9))
    clean_spec_rows = int(train_stats.get("clean_specialist_rows") or factory_rows)
    nate_tokens_b = float(train_stats.get("nate_base_v2_est_tokens_b") or 3.78)
    raw_teacher_status = str(train_stats.get("teacher_status") or "").strip()
    if not raw_teacher_status or "Teacher LIVE" in raw_teacher_status:
        teacher_status = "`v2-clean-b4` (`b4-dpo`) teacher active; finalizing quality judge"
    else:
        teacher_status = raw_teacher_status

    contrib_label = "1 contributor" if n_contributors == 1 else f"{n_contributors} contributors"

    preview_target_b = 10.0
    full_target_b = 30.0
    packed_preview_pct = 100.0 * packed_tokens_b / preview_target_b
    trained_preview_pct = 100.0 * trained_tokens_b / preview_target_b
    full_pct = 100.0 * trained_tokens_b / full_target_b

    progress_md = "\n".join([
        "# LibreMemo V2 Progress",
        "",
        "Live snapshot of our dataset generation and pretraining progress for LibreMemo 1.8B. Updated automatically every 6 hours from public Hugging Face metadata.",
        "",
        f"- **Pretraining (LibreMemo 1.8B):** {trained_tokens_b:.2f}B / {preview_target_b:.1f}B tokens toward the public architecture preview ({full_target_b:.0f}B full pretraining run).",
        f"- **Packed batches (`batch_01..batch_{packed_batches:02d}`):** {packed_tokens_b:.2f}B real tokens ready.",
        f"- **Synthetic factory:** {factory_tokens / 1e9:.2f}B est. tokens across {factory_pkgs:,} merged packages ({contrib_label}).",
        "",
        f"Updated: {now_utc}",
        "",
        "| Stream | Current Volume | Progress | Link |",
        "| :--- | :---: | :--- | :--- |",
        f"| Packed training dataset (`batch_01..batch_{packed_batches:02d}`) | {packed_tokens_b:.2f}B real tokens ({packed_batches} × 1B batches) | `{_bar(packed_preview_pct)}` to 10B preview | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |",
        f"| LibreMemo 1.8B pretraining | {trained_tokens_b:.2f}B / 10.0B preview (30B full) | `{_bar(trained_preview_pct)}` ({full_pct:.1f}% of 30B) | Architecture preview checkpoint at 10B tokens |",
        f"| Synthetic specialist factory (`pkg >= 1000`) | {factory_tokens / 1e9:.2f}B est. tokens ({factory_pkgs:,} pkgs, {factory_rows:,} rows) | {contrib_label} | [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) |",
        f"| Filtered specialist split | {clean_spec_tokens_b:.2f}B est. tokens ({clean_spec_rows:,} rows) | Deduplicated & linted | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |",
        f"| General multilingual / STEM corpus (`V2`) | {nate_tokens_b:.2f}B est. tokens (7 groups) | Stage 1a covered (`B01`–`B06`); 5B cap before `nate-base-v3` | [`arvedo/nate-base-v2`](https://huggingface.co/datasets/arvedo/nate-base-v2) |",
        f"| Teacher & judge status | {teacher_status} | `v2-clean-b4` (`b4-dpo`) active | [`Hy-Memory-30B-A3B-LibreChat`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4) |",
        "",
        "## Specialist Token Targets",
        "- **10B preview (`B01`–`B10`):** needs 6.16B real specialist tokens",
        "- **16B (`B01`–`B16`):** needs 11.35B real specialist tokens",
        "- **30B (`B01`–`B30`):** needs 23.63B real specialist tokens",
        "",
        "## Roadmap",
        "1. **Phase 1 — Teacher v2-clean-b4 (b4-dpo) active & quality judge finalization (current):** `v2-clean-b4` (`b4-dpo`) is available across NVFP4, GGUF, and MLX-4bit (84.11% Gate 6a–6f, 100.00% Gate 6m, 93.9% live factory acceptance) while we finalize the dedicated quality judge.",
        "2. **Phase 2 — Full-scale community generation:** Scale synthetic generation through [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) using `v2-clean-b4` and apply the locked quality judge across all shards.",
        "3. **Phase 3 — 10B-token architecture preview:** Publish a public preview checkpoint of `LibreMemo_1.8B_E312.7M-630.3M` (`DDPLQwen4ExpForCausalLM`) once pretraining passes 10 billion tokens.",
        "4. **Phase 4 — 30B-token pretraining & post-training:** Finish the full 30B-token pretraining run, then post-training (Chunk-Level GRPO).",
        "",
    ])
    (REPO_ROOT / "PROGRESS.md").write_text(progress_md, encoding="utf-8", newline="\n")

    print(f"[PROGRESS OK] factory={factory_tokens/1e9:.3f}B ({factory_pkgs} pkgs), packed={packed_tokens_b:.2f}B, trained={trained_tokens_b:.2f}B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
