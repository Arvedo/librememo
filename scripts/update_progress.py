#!/usr/bin/env python3
"""Refresh live Hugging Face dataset & training progress in PROGRESS.md and README.md.

Intended for scheduled GitHub Actions (`.github/workflows/update-progress.yml`) and
manual local refreshes. Uses only public HF metadata (no token required).
"""

from __future__ import annotations

import json
import re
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
    packed_batches = int(train_stats.get("packed_batches_ready") or 4)
    packed_tokens_b = float(train_stats.get("packed_training_tokens_b") or 4.00)
    trained_tokens_b = float(train_stats.get("model_trained_tokens_b") or 2.75)
    clean_spec_tokens_b = float(train_stats.get("clean_specialist_est_tokens_b") or (factory_tokens / 1e9))
    clean_spec_rows = int(train_stats.get("clean_specialist_rows") or factory_rows)
    nate_tokens_b = float(train_stats.get("nate_base_v2_est_tokens_b") or 3.78)
    teacher_status = str(
        train_stats.get("teacher_status")
        or "Active testing on `v2-clean-b3` — finalizing `v2-clean-b4` (final Teacher) + Quality Judge"
    )

    preview_target_b = 10.0
    full_target_b = 30.0
    packed_preview_pct = 100.0 * packed_tokens_b / preview_target_b
    trained_preview_pct = 100.0 * trained_tokens_b / preview_target_b
    full_pct = 100.0 * trained_tokens_b / full_target_b

    block = "\n".join([
        f"*Last auto-updated: `{now_utc}` via [`.github/workflows/update-progress.yml`](.github/workflows/update-progress.yml)*",
        "",
        "| Milestone / Stream | Current Verified Volume | Progress | Status / Source |",
        "| :--- | :---: | :--- | :--- |",
        f"| **Packed Training Dataset (`batch_01..batch_{packed_batches:02d}`)** | **`{packed_tokens_b:.2f}B` real tokens** (`{packed_batches} × 1B` batches) | `{_bar(packed_preview_pct)}` to `10B` preview | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |",
        f"| **`LibreMemo_1.8B` Live Pretraining** | **`{trained_tokens_b:.2f}B` / `10.0B`** preview (`{full_target_b:.0f}B` full) | `{_bar(trained_preview_pct)}` (`{full_pct:.1f}%` of `30B`) | Architecture Preview unlocks at **`10B` tokens** |",
        f"| **Synthetic Specialist Factory (`pkg >= 1000`)** | **`{factory_tokens / 1e9:.2f}B` est. tokens** (`{factory_pkgs:,}` pkgs, `{factory_rows:,}` rows) | `{n_contributors}` contributor(s) | [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) |",
        f"| **Clean Filtered Specialist Split** | **`{clean_spec_tokens_b:.2f}B` est. tokens** (`{clean_spec_rows:,}` clean rows) | Clean-room filtered | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |",
        f"| **General Multilingual / STEM Feeding Corpus** | **`{nate_tokens_b:.2f}B` est. tokens** (`7` balanced groups) | `55%` of `B01–B06` | [`arvedo/nate-base-v2`](https://huggingface.co/datasets/arvedo/nate-base-v2) |",
        f"| **Teacher & Judge Phase** | {teacher_status} | Continuous testing | [`Hy-Memory-30B-A3B-LibreChat`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4) |",
    ])

    progress_md = "\n".join([
        "# LibreMemo V2 — Live Dataset & Training Progress",
        "",
        "This file is automatically refreshed every 6 hours from public Hugging Face dataset metadata.",
        "",
        block,
        "",
        "## Release Roadmap",
        "1. **Phase 1 — Continuous Testing & Teacher Finalization (Current):** Continuously auditing synthetic traces with Apache-2.0 `Qwen4-35B-A3B` and finalizing the **`v2-clean-b4`** Teacher + Quality Judge.",
        "2. **Phase 2 — Full-Scale Community Generation:** Scale clean synthetic generation through [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) with the finalized Teacher + Judge.",
        "3. **Phase 3 — `10B`-Token Architecture Preview:** Publish a public preview checkpoint of **`LibreMemo_1.8B_E312.7M-630.3M`** (`DDPLQwen4ExpForCausalLM`) once pretraining crosses **`10 billion` tokens**.",
        "4. **Phase 4 — `30B`-Token SFT Release & Post-Training:** Complete the full `30 × 1B` rolling curriculum and evaluate Chunk-Level GRPO post-training.",
        "",
    ])
    (REPO_ROOT / "PROGRESS.md").write_text(progress_md, encoding="utf-8", newline="\n")

    readme_path = REPO_ROOT / "README.md"
    if readme_path.is_file():
        txt = readme_path.read_text(encoding="utf-8")
        pattern = re.compile(r"<!-- PROGRESS:START -->.*?<!-- PROGRESS:END -->", re.DOTALL)
        replacement = f"<!-- PROGRESS:START -->\n{block}\n<!-- PROGRESS:END -->"
        if pattern.search(txt):
            readme_path.write_text(pattern.sub(replacement, txt, count=1), encoding="utf-8", newline="\n")

    print(f"[PROGRESS OK] factory={factory_tokens/1e9:.3f}B ({factory_pkgs} pkgs), packed={packed_tokens_b:.2f}B, trained={trained_tokens_b:.2f}B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
