#!/usr/bin/env python3
"""Refresh Hugging Face dataset & training counters in PROGRESS.md and progress SVG assets.

Uses only public Hugging Face metadata (no token required) and leaves README.md untouched.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

from huggingface_hub import HfApi, hf_hub_download

try:
    from scripts.render_progress_svg import (
        NATE_V3_RECOMMENDED_50B_SHARES,
        _fmt_b,
        render_librememo_svg,
        render_nate_v3_svg,
        render_synth_factory_svg,
        select_librememo_target_and_shares,
        write_svg_if_changed,
    )
except ImportError:  # pragma: no cover - direct `python scripts/update_progress.py` execution
    from render_progress_svg import (
        NATE_V3_RECOMMENDED_50B_SHARES,
        _fmt_b,
        render_librememo_svg,
        render_nate_v3_svg,
        render_synth_factory_svg,
        select_librememo_target_and_shares,
        write_svg_if_changed,
    )

REPO_ROOT = Path(__file__).resolve().parent.parent
FACTORY_REPO = "arvedo/librememo-v2-synth-factory"
TRAINING_REPO = "arvedo/librememo-v2-training-data"
NATE_V2_REPO = "arvedo/nate-base-v2"
NATE_V3_REPO = "arvedo/nate-base-v3"
NATE_JUDGE_REPO = "arvedo/nate-judge"

_FONT_SANS = "Roboto, -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Helvetica, Arial, sans-serif"
_FONT_MONO = "'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace"


def _bar(pct: float, width: int = 20) -> str:
    """Render an ASCII progress bar for `pct` in `[0, 100]`."""
    clamped = max(0.0, min(100.0, pct))
    filled = int(round(width * clamped / 100.0))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + f"] {clamped:.1f}%"


def _fetch_json(repo_id: str, filename: str, *, repo_type: str = "dataset") -> Dict[str, Any]:
    """Download and parse a public JSON metadata file from Hugging Face Hub."""
    try:
        p = hf_hub_download(repo_id=repo_id, filename=filename, repo_type=repo_type)
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _fetch_text(repo_id: str, filename: str, *, repo_type: str = "dataset") -> str:
    """Download a public text/markdown file from Hugging Face Hub."""
    try:
        p = hf_hub_download(repo_id=repo_id, filename=filename, repo_type=repo_type)
        return Path(p).read_text(encoding="utf-8")
    except Exception:
        return ""


def _count_parquet_shards(api: HfApi, repo_id: str, *, path_in_repo: str = "data") -> int:
    """Count `.parquet` shards under `path_in_repo` on a public HF dataset repo."""
    try:
        return sum(
            1
            for f in api.list_repo_tree(repo_id, repo_type="dataset", path_in_repo=path_in_repo, recursive=True)
            if str(getattr(f, "path", "")).endswith(".parquet")
        )
    except Exception:
        return 0


def _parse_nate_v2_tokens_b(readme_txt: str, fallback_b: float) -> float:
    """Extract total `nate-base-v2` estimated tokens (in billions) from its README inventory."""
    m = re.search(r"\*\*Total\s*\(\d+\s*shards\)\*\*\s*\|\s*[^|]*\|\s*\*\*([0-9,.]+)M\*\*", readme_txt or "")
    if m:
        try:
            return round(float(m.group(1).replace(",", "")) / 1000.0, 2)
        except ValueError:
            pass
    return fallback_b


def _parse_enrichment_queue(units_mf: Dict[str, Any], raw_mf: Dict[str, Any]) -> Tuple[int, int, int]:
    """Return `(total_units, unit_rows, raw_diverted_rows)` from HF manifests."""
    total_units = 0
    unit_rows = 0
    if isinstance(units_mf, dict):
        summary = units_mf.get("summary")
        if isinstance(summary, dict):
            total_units = int(summary.get("total_units") or 0)
            unit_rows = int(summary.get("total_rows") or 0)
        units_obj = units_mf.get("units")
        if total_units == 0 and isinstance(units_obj, list):
            total_units = len(units_obj)
            unit_rows = sum(int(u.get("num_rows") or 0) for u in units_obj if isinstance(u, dict))
        elif total_units == 0 and isinstance(units_obj, dict):
            total_units = len(units_obj)
            unit_rows = sum(int(u.get("num_rows") or 0) for u in units_obj.values() if isinstance(u, dict))

    raw_rows = 0
    if isinstance(raw_mf, dict):
        files_obj = raw_mf.get("files")
        if isinstance(files_obj, dict):
            raw_rows = sum(int(v.get("rows") or 0) for v in files_obj.values() if isinstance(v, dict))
        elif isinstance(raw_mf.get("summary"), dict):
            raw_rows = int(raw_mf["summary"].get("unique_transcripts_total") or 0)
    return total_units, unit_rows, raw_rows


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _render_status_overview_svg(
    *,
    trained_b: float,
    packed_b: float,
    packed_n: int,
    spec_b: float,
    rows_n: int,
    shards_n: int,
    pkgs_n: int,
    langs_n: int,
    stats_updated: str,
) -> str:
    """Render the cdemy-styled status overview SVG (`docs/assets/status_overview.svg`) in pure stdlib."""
    els = [
        '<rect x="1.0" y="1.0" width="1158.0" height="378.0" rx="16.0" fill="#FFFFFF"/>',
        '<rect x="1.0" y="1.0" width="1158.0" height="7.0" fill="#06840D" clip-path="url(#card_clip)"/>',
        '<rect x="1.0" y="1.0" width="1158.0" height="378.0" rx="16.0" fill="none" stroke="#E5E7EB" stroke-width="1.5"/>',
        '<rect x="890.0" y="22.0" width="234.0" height="28.0" rx="14.0" fill="#EEF9F0" stroke="#A6DDA9" stroke-width="1"/>',
        f'<text x="1007.0" y="40.0" font-family="{_FONT_SANS}" font-size="11.5" font-weight="600" fill="#06840D" text-anchor="middle">Open-Source R&amp;D · cdemy GmbH</text>',
        f'<text x="36.0" y="48.0" font-family="{_FONT_SANS}" font-size="28" font-weight="700" fill="#111827" text-anchor="start">LibreMemo V2</text>',
        f'<text x="36.0" y="74.0" font-family="{_FONT_SANS}" font-size="14" font-weight="400" fill="#374151" text-anchor="start">First experimental run testing a compact Looped-PLE 1.8B specialist for LibreChat memory updates &amp; 28-language titles.</text>',
        f'<text x="36.0" y="96.0" font-family="{_FONT_SANS}" font-size="13" font-weight="400" fill="#50596C" text-anchor="start">An open research prototype built from scratch to explore a new architecture — useful in practice, not a frontier model.</text>',
        '<line x1="36.0" y1="112.0" x2="1124.0" y2="112.0" stroke="#E5E7EB" stroke-width="1"/>',
    ]

    meters = [
        (
            "Pretraining Progress (10B Preview Target)",
            f"{trained_b:.2f}B / 10.0B",
            min(1.0, max(0.0, trained_b / 10.0)),
            f"{trained_b / 30.0 * 100:.1f}% of 30B milestone · updated {stats_updated}",
            "#06840D",
        ),
        (
            "Packed Rolling Batches Ready",
            f"{packed_b:.2f}B / 10.0B",
            min(1.0, max(0.0, packed_b / 10.0)),
            f"batch_01..batch_{packed_n:02d} verified (1B real tokens each)",
            "#0F766E",
        ),
        (
            "Clean Specialist Dataset Split",
            f"{spec_b:.2f}B est. tok",
            min(1.0, max(0.0, spec_b / 6.16)),
            f"{rows_n:,} clean rows · {shards_n} shards · {pkgs_n:,} pkgs (6.16B preview target)",
            "#0369A1",
        ),
    ]
    mw, gap = 348, 22
    for i, (lbl, val, frac, sub, col) in enumerate(meters):
        mx = 36 + i * (mw + gap)
        fill_w = max(10.0, frac * (mw - 32))
        els.extend([
            f'<rect x="{mx:.1f}" y="130.0" width="{mw:.1f}" height="134.0" rx="12.0" fill="#F9FAFB" stroke="#E5E7EB" stroke-width="1.2"/>',
            f'<text x="{mx + 16:.1f}" y="154.0" font-family="{_FONT_SANS}" font-size="12.5" font-weight="600" fill="#374151" text-anchor="start">{_esc(lbl)}</text>',
            f'<text x="{mx + 16:.1f}" y="190.0" font-family="{_FONT_SANS}" font-size="23" font-weight="700" fill="{col}" text-anchor="start">{_esc(val)}</text>',
            f'<rect x="{mx + 16:.1f}" y="206.0" width="{mw - 32:.1f}" height="12.0" rx="6.0" fill="#E5E7EB"/>',
            f'<rect x="{mx + 16:.1f}" y="206.0" width="{fill_w:.1f}" height="12.0" rx="6.0" fill="{col}"/>',
            f'<text x="{mx + 16:.1f}" y="244.0" font-family="{_FONT_SANS}" font-size="11" font-weight="400" fill="#50596C" text-anchor="start">{_esc(sub)}</text>',
        ])

    chips = [
        ("Experimental Footprint", "343.9M in VRAM (1.82B total)", "~1.47B PLE tables offloaded to RAM / NVMe", "#06840D", "#EEF9F0", "#A6DDA9"),
        ("Languages & Tokenizer", f"{langs_n} Languages · 65k Vocab", "Custom Apache-2.0 BPE + donor tokens", "#0F766E", "#F0FDFA", "#99F6E4"),
        ("Open Licensing", "Apache-2.0 / ODC-By-1.0", "Built with open weights; zero closed-source API labels", "#64748B", "#F8FAFC", "#D1D5DB"),
    ]
    for i, (ct, cv, cs, cc, cbg, cbdr) in enumerate(chips):
        cx = 36 + i * (mw + gap)
        els.extend([
            f'<rect x="{cx:.1f}" y="280.0" width="{mw:.1f}" height="76.0" rx="10.0" fill="{cbg}" stroke="{cbdr}" stroke-width="1"/>',
            f'<text x="{cx + 16:.1f}" y="302.0" font-family="{_FONT_SANS}" font-size="11.5" font-weight="600" fill="#6B7280" text-anchor="start">{_esc(ct)}</text>',
            f'<text x="{cx + 16:.1f}" y="323.0" font-family="{_FONT_SANS}" font-size="14.5" font-weight="700" fill="{cc}" text-anchor="start">{_esc(cv)}</text>',
            f'<text x="{cx + 16:.1f}" y="343.0" font-family="{_FONT_SANS}" font-size="11.5" font-weight="400" fill="#50596C" text-anchor="start">{_esc(cs)}</text>',
        ])

    body = "\n  ".join(els)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 380" width="1160" height="380" role="img">\n'
        '  <title>LibreMemo V2 — Experimental Overview &amp; Current Progress</title>\n'
        f'  <defs><clipPath id="card_clip"><rect x="1.0" y="1.0" width="1158.0" height="378.0" rx="16.0"/></clipPath><marker id="arr_green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#06840D"/></marker></defs>\n'
        f'  {body}\n'
        '</svg>\n'
    )


_LEGACY_GROUP_MAP: Dict[str, str] = {
    "en_sci_edu": "en_stem_sci_edu",
    "code": "code_polyglot",
    "de_prose": "eu_major_prose",
    "zh_prose": "global_multi_prose",
    "reasoning_chat": "reasoning_cot_tools",
    "multi_prose": "global_multi_prose",
}


def _map_group_to_pillar(group_name: str) -> str:
    g = str(group_name or "").strip()
    valid = {k for k, _, _ in NATE_V3_RECOMMENDED_50B_SHARES}
    if g in valid:
        return g
    return _LEGACY_GROUP_MAP.get(g, "en_general_web_books")


def _fetch_datasets_server_json(endpoint: str, repo_id: str) -> Dict[str, Any]:
    url = f"https://datasets-server.huggingface.co/{endpoint}?dataset={repo_id}&config=default&split=train"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "librememo-progress-cron/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}


def _fetch_nate_v3_stats(api: HfApi, *, fallback_shards: int) -> Dict[str, Any]:
    """Read live `arvedo/nate-base-v3` counters via `CORPUS_STATS.json` or HF metadata fallback."""
    pillar_keys = [k for k, _, _ in NATE_V3_RECOMMENDED_50B_SHARES]
    by_pillar_b: Dict[str, float] = {k: 0.0 for k in pillar_keys}

    stats = _fetch_json(NATE_V3_REPO, "CORPUS_STATS.json")
    if isinstance(stats, dict) and (stats.get("by_pillar") or stats.get("by_pillar_b")):
        raw_map = stats.get("by_pillar_b") or stats.get("by_pillar") or {}
        is_billions = "by_pillar_b" in stats
        for raw_k, raw_v in raw_map.items():
            pk = _map_group_to_pillar(raw_k)
            val = float(raw_v or 0.0)
            by_pillar_b[pk] = by_pillar_b.get(pk, 0.0) + (val if is_billions else val / 1e9)
        return {
            "total_tokens_b": sum(by_pillar_b.values()),
            "total_rows": int(stats.get("total_rows") or 0),
            "total_shards": max(int(stats.get("total_shards") or 0), int(fallback_shards)),
            "by_pillar_b": by_pillar_b,
            "active_target_b": float(stats.get("active_target_b") or 5.0),
            "source": "CORPUS_STATS.json",
        }

    # Metadata fallback (no parquet download): datasets-server /size + /statistics, or repo tree bytes
    size_obj = _fetch_datasets_server_json("size", NATE_V3_REPO)
    size_root = size_obj.get("size") or {}
    ds_size = size_root.get("dataset") or size_root.get("config") or size_root.get("split") or {}
    total_rows = int(ds_size.get("num_rows") or 0)
    total_bytes = int(ds_size.get("num_bytes_original_files") or 0)

    stat_obj = _fetch_datasets_server_json("statistics", NATE_V3_REPO)
    est_mean = 0.0
    group_freqs: Dict[str, int] = {}
    for col in stat_obj.get("statistics") or []:
        cname = col.get("column_name")
        cstats = col.get("column_statistics") or {}
        if cname == "est_tokens":
            est_mean = float(cstats.get("mean") or 0.0)
        elif cname == "group":
            freqs = cstats.get("frequencies") or {}
            if isinstance(freqs, dict):
                group_freqs = {str(k): int(v) for k, v in freqs.items() if int(v or 0) > 0}

    if total_rows > 0 and est_mean > 0.0:
        total_tokens_b = (total_rows * est_mean) / 1e9
    else:
        if total_bytes <= 0:
            try:
                total_bytes = sum(
                    int(getattr(f, "size", 0) or 0)
                    for f in api.list_repo_tree(NATE_V3_REPO, repo_type="dataset", path_in_repo="data", recursive=True)
                    if str(getattr(f, "path", "")).endswith(".parquet")
                )
            except Exception:
                total_bytes = 0
        # Empirical zstd-6 parquet ratio (~0.946 tokens/byte on train-00000..00004)
        total_tokens_b = (total_bytes * 0.94558) / 1e9

    if group_freqs:
        freq_sum = max(1, sum(group_freqs.values()))
        for grp_name, cnt in group_freqs.items():
            pk = _map_group_to_pillar(grp_name)
            by_pillar_b[pk] += total_tokens_b * (cnt / freq_sum)
    elif total_tokens_b > 0.0:
        by_pillar_b["en_stem_sci_edu"] = total_tokens_b

    return {
        "total_tokens_b": sum(by_pillar_b.values()),
        "total_rows": total_rows,
        "total_shards": fallback_shards,
        "by_pillar_b": by_pillar_b,
        "active_target_b": 5.0,
        "source": "hf_metadata_fallback",
    }


def _strip_utc_lines(text: str) -> str:
    """Normalize UTC timestamps out of PROGRESS.md / status SVGs for churn-free comparisons."""
    text = re.sub(r"^Updated:\s+.*$", "Updated: <UTC>", text, flags=re.MULTILINE)
    text = re.sub(r"updated \d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC", "updated <UTC>", text)
    text = re.sub(r"Live DATASET_STATS\.json \(\d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC\)", "Live DATASET_STATS.json (<UTC>)", text)
    return text


def _fetch_synth_factory_queue_breakdown(api: HfApi) -> Dict[str, int]:
    """Count open vs. merged Teacher packages across standard, longctx, and ultra-longctx tiers."""
    counts = {
        "std_done": 0,
        "std_total": 0,
        "long_done": 0,
        "long_total": 0,
        "ultra_done": 0,
        "ultra_total": 0,
    }
    try:
        mf = _fetch_json(FACTORY_REPO, "manifest.json")
        pkgs = mf.get("packages") if isinstance(mf, dict) else None
        if not isinstance(pkgs, list) or not pkgs:
            return counts
        sub_ids = {
            Path(f).stem
            for f in api.list_repo_files(FACTORY_REPO, repo_type="dataset")
            if f.startswith("submissions/") and f.endswith(".parquet")
        }
        for pkg in pkgs:
            if not isinstance(pkg, dict):
                continue
            pid = str(pkg.get("pkg_id") or "")
            tier = str(pkg.get("tier") or "standard")
            max_in = int(pkg.get("max_input_tokens") or 0)
            if tier == "standard":
                key = "std"
            elif max_in > 32768:
                key = "ultra"
            else:
                key = "long"
            counts[f"{key}_total"] += 1
            if pid and pid in sub_ids:
                counts[f"{key}_done"] += 1
    except Exception:
        pass
    return counts


def _render_training_data_distribution_svg(
    train_stats: Dict[str, Any],
    *,
    fallback_rows: int,
    fallback_tok_b: float,
    fallback_shards: int,
    fallback_pkgs: int,
    stats_updated: str,
) -> str:
    """Render the 28-language and operation-breakdown SVG (`docs/assets/training_data_distribution.svg`)."""
    rows_n = int(train_stats.get("clean_specialist_rows") or fallback_rows)
    tok_b = float(train_stats.get("clean_specialist_est_tokens_b") or fallback_tok_b)
    shards_n = int(train_stats.get("specialist_shards") or fallback_shards)
    pkgs_n = int(train_stats.get("source_packages_included") or fallback_pkgs)

    by_op_raw = train_stats.get("by_op") if isinstance(train_stats.get("by_op"), dict) else {}
    by_lang_raw = train_stats.get("by_language") if isinstance(train_stats.get("by_language"), dict) else {}

    op_items = sorted(((str(k), int(v or 0)) for k, v in by_op_raw.items() if int(v or 0) > 0), key=lambda kv: (-kv[1], kv[0]))[:8]
    lang_items = sorted(((str(k), int(v or 0)) for k, v in by_lang_raw.items() if int(v or 0) > 0), key=lambda kv: (-kv[1], kv[0]))[:28]
    langs_n = len(lang_items) or 28

    op_denom = max(1, rows_n or sum(v for _, v in op_items))
    op_max = max((v for _, v in op_items), default=1)
    op_palette = ["#06840D", "#0F766E", "#0369A1", "#B45309", "#374151", "#4B5563", "#64748B", "#9CA3AF"]

    els = [
        '<rect x="1.0" y="1.0" width="1198.0" height="538.0" rx="16.0" fill="#FFFFFF" stroke="none" stroke-width="1"/>',
        '<rect x="1.0" y="1.0" width="1198.0" height="7.0" fill="#06840D" clip-path="url(#card_clip)"/>',
        '<rect x="1.0" y="1.0" width="1198.0" height="538.0" rx="16.0" fill="none" stroke="#E5E7EB" stroke-width="1.5"/>',
        f'<text x="36.0" y="44.0" font-family="{_FONT_SANS}" font-size="20.5" font-weight="700" fill="#111827" text-anchor="start">Public Clean Specialist Split — {rows_n:,} Rows across {langs_n} Languages</text>',
        f'<text x="36.0" y="68.0" font-family="{_FONT_SANS}" font-size="13" font-weight="400" fill="#50596C" text-anchor="start">Live DATASET_STATS.json ({_esc(stats_updated)}): {tok_b:.2f}B est. tokens · {shards_n} Zstd Parquet shards · {pkgs_n:,} packages</text>',
        '<rect x="1013.6" y="24.0" width="150.4" height="26.0" rx="13.0" fill="#F9FAFB" stroke="#D1D5DB" stroke-width="1"/>',
        f'<text x="1088.8" y="41.0" font-family="{_FONT_MONO}" font-size="11.5" font-weight="600" fill="#374151" text-anchor="middle">{tok_b:.2f}B est. tokens</text>',
        '<line x1="36.0" y1="84.0" x2="1164.0" y2="84.0" stroke="#E5E7EB" stroke-width="1"/>',
        '<rect x="36.0" y="104.0" width="510.0" height="408.0" rx="12.0" fill="#F9FAFB" stroke="#E5E7EB" stroke-width="1.2"/>',
        f'<text x="54.0" y="130.0" font-family="{_FONT_SANS}" font-size="14" font-weight="700" fill="#111827" text-anchor="start">Operations Breakdown (expected_op_kind)</text>',
    ]

    for idx, (op_name, cnt) in enumerate(op_items):
        by = 156.0 + idx * 38.0
        ty = by + 11.0
        bw = max(4.0, 210.0 * (cnt / op_max))
        col = op_palette[idx % len(op_palette)]
        pct = 100.0 * cnt / op_denom
        els.extend([
            f'<text x="54.0" y="{ty:.1f}" font-family="{_FONT_MONO}" font-size="11.5" font-weight="600" fill="#111827" text-anchor="start">{_esc(op_name)}</text>',
            f'<rect x="206.0" y="{by:.1f}" width="210.0" height="14.0" rx="5.0" fill="#E5E7EB" stroke="none" stroke-width="1"/>',
            f'<rect x="206.0" y="{by:.1f}" width="{bw:.1f}" height="14.0" rx="5.0" fill="{col}" stroke="none" stroke-width="1"/>',
            f'<text x="528.0" y="{ty:.1f}" font-family="{_FONT_SANS}" font-size="11.5" font-weight="600" fill="#374151" text-anchor="end">{cnt:,} ({pct:.1f}%)</text>',
        ])

    titles_cnt = int(by_op_raw.get("TITLE") or 0)
    memory_cnt = max(0, op_denom - titles_cnt)
    mem_pct = 100.0 * memory_cnt / op_denom
    tit_pct = 100.0 * titles_cnt / op_denom
    mem_w = 474.0 * (memory_cnt / op_denom)
    tit_w = max(0.0, 474.0 - mem_w)
    els.extend([
        f'<text x="54.0" y="472.0" font-family="{_FONT_SANS}" font-size="12" font-weight="600" fill="#111827" text-anchor="start">Task Mix: Memory {memory_cnt:,} ({mem_pct:.1f}%) · Titles {titles_cnt:,} ({tit_pct:.1f}%)</text>',
        f'<rect x="54.0" y="482.0" width="{mem_w:.1f}" height="12.0" fill="#06840D" clip-path="url(#v08_mix_clip)"/>',
        f'<rect x="{54.0 + mem_w:.1f}" y="482.0" width="{tit_w:.1f}" height="12.0" fill="#B45309" clip-path="url(#v08_mix_clip)"/>',
        '<rect x="566.0" y="104.0" width="598.0" height="408.0" rx="12.0" fill="#F9FAFB" stroke="#E5E7EB" stroke-width="1.2"/>',
        f'<text x="584.0" y="130.0" font-family="{_FONT_SANS}" font-size="14" font-weight="700" fill="#111827" text-anchor="start">All {langs_n} Languages Ranked by Clean Row Count</text>',
    ])

    lang_max = max((v for _, v in lang_items), default=1)
    for idx, (lang_code, cnt) in enumerate(lang_items):
        col_idx = 0 if idx < 14 else 1
        row_idx = idx if idx < 14 else idx - 14
        lx = 584.0 if col_idx == 0 else 872.0
        bx = 616.0 if col_idx == 0 else 904.0
        vx = 856.0 if col_idx == 0 else 1144.0
        by = 152.0 + row_idx * 25.0
        ty = by + 9.0
        bw = max(4.0, 176.0 * (cnt / lang_max))
        lcol = "#06840D" if idx < 6 else "#0F766E"
        cnt_lbl = f"{cnt / 1000.0:.1f}k" if cnt >= 1000 else f"{cnt:,}"
        els.extend([
            f'<text x="{lx:.1f}" y="{ty:.1f}" font-family="{_FONT_MONO}" font-size="12" font-weight="700" fill="#111827" text-anchor="start">{_esc(lang_code)}</text>',
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="176.0" height="11.0" rx="4.0" fill="#E5E7EB" stroke="none" stroke-width="1"/>',
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="11.0" rx="4.0" fill="{lcol}" stroke="none" stroke-width="1"/>',
            f'<text x="{vx:.1f}" y="{ty:.1f}" font-family="{_FONT_SANS}" font-size="11.5" font-weight="600" fill="#50596C" text-anchor="end">{_esc(cnt_lbl)}</text>',
        ])

    body = "\n  ".join(els)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 540" width="1200" height="540" role="img">\n'
        '  <title>Clean Specialist Split — Operations &amp; 28-Language Distribution</title>\n'
        '  <defs>'
        '<clipPath id="card_clip"><rect x="1.0" y="1.0" width="1198.0" height="538.0" rx="16.0"/></clipPath>'
        '<clipPath id="v08_mix_clip"><rect x="54.0" y="482.0" width="474.0" height="12.0" rx="6.0"/></clipPath>'
        '</defs>\n'
        f'  {body}\n'
        '</svg>\n'
    )


def _update_ecosystem_pipeline_svg(
    svg_text: str,
    *,
    nate_v2_b: float,
    v2_shards: int,
    packed_batches: int,
    v3_shards: int,
    v3_tokens_b: float,
    spec_b: float,
    spec_rows: int,
    spec_shards: int,
    packed_b: float,
    trained_b: float,
) -> str:
    """Refresh live token, shard, row, and batch counters inside `docs/assets/ecosystem_pipeline.svg`."""
    v3_line = f"50B target · {v3_shards} shards ({v3_tokens_b:.2f}B)" if v3_shards > 0 else "50B target · Phase 1 active"
    replacements = {
        ("304.0", "326.0"): f"{nate_v2_b:.2f}B est. tokens · {v2_shards} shards",
        ("304.0", "343.0"): f"Used in rolling B01–B{packed_batches:02d} batches",
        ("304.0", "414.0"): v3_line,
        ("596.0", "192.0"): f"{spec_b:.2f}B est. clean specialist",
        ("596.0", "209.0"): f"{spec_rows:,} rows · {spec_shards} Zstd shards",
        ("596.0", "226.0"): f"Rolling: {packed_b:.2f}B packed (B01–B{packed_batches:02d})",
        ("888.0", "192.0"): f"Pretraining: {trained_b:.2f}B / 10B preview",
    }
    out = svg_text
    for (x, y), new_val in replacements.items():
        pat = re.compile(rf'(<text\s+x="{re.escape(x)}"\s+y="{re.escape(y)}"[^>]*>)(.*?)(</text>)')
        out = pat.sub(lambda m, v=new_val: f"{m.group(1)}{_esc(v)}{m.group(3)}", out, count=1)
    return out


def main() -> int:
    """Fetch live HF metadata across LibreMemo public repos and rewrite `PROGRESS.md` and `docs/assets/status_overview.svg`."""
    ap = argparse.ArgumentParser(description="Refresh live HF dataset & training counters in PROGRESS.md")
    ap.add_argument("--dry-run", action="store_true", help="Fetch counters and print summary without writing files")
    args = ap.parse_args()

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    api = HfApi()

    ledger = _fetch_json(FACTORY_REPO, "contributors_ledger.json")
    factory_pkgs = 0
    factory_rows = 0
    factory_tokens = 0
    n_contributors = 0
    enr_units_merged = 0
    enr_rows_accepted = 0
    enr_est_tokens = 0
    n_enr_contributors = 0
    if isinstance(ledger, dict):
        for entry in ledger.values():
            if not isinstance(entry, dict):
                continue
            has_teacher = "est_tokens" in entry
            has_enrich = int(entry.get("enrichment_units_merged") or 0) > 0
            if has_teacher or has_enrich:
                n_contributors += 1
                factory_pkgs += int(entry.get("packages_merged") or 0)
                factory_rows += int(entry.get("accepted_rows") or 0)
                factory_tokens += int(entry.get("est_tokens") or 0)
                enr_units_merged += int(entry.get("enrichment_units_merged") or 0)
                enr_rows_accepted += int(entry.get("enrichment_rows_accepted") or 0)
                enr_est_tokens += int(entry.get("enrichment_est_tokens") or 0)
                if has_enrich:
                    n_enr_contributors += 1

    units_mf = _fetch_json(FACTORY_REPO, "enrichment_needed/units_manifest.json")
    raw_enr_mf = {} if units_mf else _fetch_json(FACTORY_REPO, "enrichment_needed/enrichment_manifest.json")
    enr_total_units, enr_unit_rows, enr_raw_rows = _parse_enrichment_queue(units_mf, raw_enr_mf)
    factory_queue = _fetch_synth_factory_queue_breakdown(api)

    train_stats = _fetch_json(TRAINING_REPO, "DATASET_STATS.json")
    packed_batches = int(train_stats.get("packed_batches_ready") or 8)
    packed_tokens_b = float(train_stats.get("packed_training_tokens_b") or 8.00)
    trained_tokens_b = float(train_stats.get("model_trained_tokens_b") or 5.89)
    clean_spec_tokens_b = float(train_stats.get("clean_specialist_est_tokens_b") or (factory_tokens / 1e9))
    clean_spec_rows = int(train_stats.get("clean_specialist_rows") or factory_rows)
    clean_spec_shards = int(train_stats.get("specialist_shards") or 18)
    clean_spec_pkgs = int(train_stats.get("source_packages_included") or factory_pkgs)
    clean_spec_langs = len(train_stats.get("by_language") or {}) or 28
    stats_updated = str(train_stats.get("updated_utc") or now_utc)

    v2_shards = _count_parquet_shards(api, NATE_V2_REPO) or 188
    v2_readme = _fetch_text(NATE_V2_REPO, "README.md")
    nate_tokens_b = _parse_nate_v2_tokens_b(
        v2_readme,
        max(4.20, float(train_stats.get("nate_base_v2_est_tokens_b") or 4.20)),
    )

    v3_shards = _count_parquet_shards(api, NATE_V3_REPO)
    v3_pool_meta = _fetch_json(NATE_V3_REPO, "POOL_METADATA.json")
    v3_pools_dict = v3_pool_meta.get("pools") if isinstance(v3_pool_meta, dict) else None
    v3_admitted_pools = (
        sum(1 for v in v3_pools_dict.values() if isinstance(v, dict) and v.get("admission_status") == "admitted")
        if isinstance(v3_pools_dict, dict)
        else 0
    )
    v3_total_pools = len(v3_pools_dict) if isinstance(v3_pools_dict, dict) else 83
    v3_stats = _fetch_nate_v3_stats(api, fallback_shards=v3_shards)
    v3_tokens_b = float(v3_stats["total_tokens_b"])
    v3_rows = int(v3_stats["total_rows"])
    v3_pools_label = f"{v3_admitted_pools} admitted pools" if v3_admitted_pools > 0 else "10-pillar mixture"
    v3_shards_label = f"{v3_shards} shards · {_fmt_b(v3_tokens_b)}" if v3_shards > 0 else "Phase 1"

    judge_eval = (
        _fetch_json(NATE_JUDGE_REPO, "reports/EVAL_REPORT_V4.json", repo_type="model")
        or _fetch_json(NATE_JUDGE_REPO, "EVAL_REPORT_V4.json", repo_type="model")
    )
    judge_rho = float(((judge_eval.get("gates") or {}).get("gate1_overall") or {}).get("rho") or 0.8224)
    judge_compile_tok_s = float(judge_eval.get("compile_tok_per_sec") or 11273.4)

    default_teacher_status = "`v2-clean-b4` (`b4-dpo`) teacher + `arvedo/nate-judge` (`v4.0-r2` NVFP4) live"
    raw_teacher_status = str(train_stats.get("teacher_status") or "").strip()
    if (
        not raw_teacher_status
        or "Teacher LIVE" in raw_teacher_status
        or "finalizing quality judge" in raw_teacher_status
    ):
        teacher_status = default_teacher_status
    else:
        teacher_status = raw_teacher_status

    contrib_label = "1 contributor" if n_contributors == 1 else f"{n_contributors} contributors"
    enr_contrib_label = (
        "1 contributor" if n_enr_contributors == 1 else f"{n_enr_contributors} contributors"
    )

    if enr_total_units > 0:
        enr_pct = 100.0 * enr_units_merged / enr_total_units
        enr_vol_cell = (
            f"{enr_units_merged:,} / {enr_total_units:,} units "
            f"({enr_rows_accepted:,} / {enr_unit_rows:,} rows)"
        )
        enr_prog_cell = f"`{_bar(enr_pct)}` ({enr_contrib_label})"
        enr_bullet = (
            f"- **Wave-8B enrichment (`enrichment_needed/units/`):** "
            f"{enr_units_merged:,} / {enr_total_units:,} units merged "
            f"({enr_rows_accepted:,} / {enr_unit_rows:,} rows, {enr_contrib_label})."
        )
    elif enr_raw_rows > 0:
        enr_vol_cell = f"{enr_raw_rows:,} diverted rows queued ({enr_units_merged:,} community units merged)"
        enr_prog_cell = f"Open via `librememo-enrich` ({enr_contrib_label})"
        enr_bullet = (
            f"- **Wave-8B enrichment (`enrichment_needed/`):** "
            f"{enr_raw_rows:,} diverted blind `ZERO_OP` rows queued "
            f"({enr_units_merged:,} community units merged, {enr_contrib_label})."
        )
    else:
        enr_vol_cell = f"{enr_units_merged:,} units merged ({enr_rows_accepted:,} rows)"
        enr_prog_cell = enr_contrib_label
        enr_bullet = (
            f"- **Wave-8B enrichment (`enrichment_needed/`):** "
            f"{enr_units_merged:,} units merged ({enr_rows_accepted:,} rows, {enr_contrib_label})."
        )

    preview_target_b = 10.0
    full_target_b = 30.0
    packed_preview_pct = 100.0 * packed_tokens_b / preview_target_b
    trained_preview_pct = 100.0 * trained_tokens_b / preview_target_b
    full_pct = 100.0 * trained_tokens_b / full_target_b

    progress_md = "\n".join([
        "# LibreMemo V2 Progress",
        "",
        "Live snapshot of our dataset generation and pretraining progress for our experimental LibreMemo 1.8B model. Updated automatically every 6 hours from public Hugging Face metadata.",
        "",
        "![LibreMemo V2 — Experimental Overview & Live Progress](docs/assets/status_overview.svg)",
        "",
        "![LibreMemo V2 — Needed vs. Collected vs. Usable Progress](docs/assets/progress_librememo.svg)",
        "",
        "![arvedo/librememo-v2-synth-factory — Live Work-Queue Progress](docs/assets/progress_synth_factory.svg)",
        "",
        "![arvedo/nate-base-v3 — 10-Pillar Composition Progress](docs/assets/progress_nate_v3.svg)",
        "",
        f"- **Pretraining (LibreMemo 1.8B):** {trained_tokens_b:.2f}B / {preview_target_b:.1f}B tokens toward the public architecture preview ({full_target_b:.0f}B full pretraining run).",
        f"- **Packed batches (`batch_01..batch_{packed_batches:02d}`):** {packed_tokens_b:.2f}B real tokens ready.",
        f"- **Synthetic factory:** {factory_tokens / 1e9:.2f}B est. tokens across {factory_pkgs:,} merged packages ({contrib_label}).",
        enr_bullet,
        "",
        f"Updated: {now_utc}",
        "",
        "| Stream | Current Volume | Progress | Link |",
        "| :--- | :---: | :--- | :--- |",
        f"| Packed training dataset (`batch_01..batch_{packed_batches:02d}`) | {packed_tokens_b:.2f}B real tokens ({packed_batches} × 1B batches) | `{_bar(packed_preview_pct)}` to 10B preview | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |",
        f"| LibreMemo 1.8B pretraining | {trained_tokens_b:.2f}B / 10.0B preview (30B full) | `{_bar(trained_preview_pct)}` ({full_pct:.1f}% of 30B) | Architecture preview checkpoint at 10B tokens |",
        f"| Synthetic specialist factory (`pkg >= 1000`) | {factory_tokens / 1e9:.2f}B est. tokens ({factory_pkgs:,} pkgs, {factory_rows:,} rows) | {contrib_label} | [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) |",
        f"| Wave-8B blind-chat enrichment | {enr_vol_cell} | {enr_prog_cell} | [`enrichment_needed/`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory/tree/main/enrichment_needed) |",
        f"| Filtered specialist split | {clean_spec_tokens_b:.2f}B est. tokens ({clean_spec_rows:,} rows) | Deduplicated & linted | [`arvedo/librememo-v2-training-data`](https://huggingface.co/datasets/arvedo/librememo-v2-training-data) |",
        f"| General multilingual / STEM corpus (`V2` -> `V3`) | {nate_tokens_b:.2f}B est. (`V2`, {v2_shards} shards) + `V3` ({v3_shards_label}) | Dynamic `V2` (`B01`–`B{packed_batches:02d}`); `V3` curating w/ `nate-judge` | [`arvedo/nate-base-v2`](https://huggingface.co/datasets/arvedo/nate-base-v2) · [`nate-base-v3`](https://huggingface.co/datasets/arvedo/nate-base-v3) |",
        f"| Teacher & quality judge | {teacher_status} | `v2-clean-b4` & `nate-judge` (`rho={judge_rho:.4f}`) live | [`Hy-Memory-30B-A3B`](https://huggingface.co/arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4) · [`nate-judge`](https://huggingface.co/arvedo/nate-judge) |",
        "",
        "## Specialist Token Targets",
        "- **10B preview (`B01`–`B10`):** needs 6.16B real specialist tokens",
        "- **16B (`B01`–`B16`):** needs 11.35B real specialist tokens",
        "- **30B (`B01`–`B30`):** needs 23.63B real specialist tokens",
        "",
        "## Roadmap",
        f"1. **Phase 1 — Teacher `v2-clean-b4` (`b4-dpo`) & Quality Judge v4 (`arvedo/nate-judge`) live (current):** `v2-clean-b4` (`b4-dpo`) is released across NVFP4, GGUF, and MLX-4bit (~93.9% live `standard` factory acceptance) alongside the Apache-2.0 `arvedo/nate-judge` (`pplx-decider-flash-v1.3` 4.21B SM_120 NVFP4, Round 2 `rho={judge_rho:.4f}`, `compile` `{judge_compile_tok_s:,.1f} tok/s`).",
        f"2. **Phase 2 — Full-scale community generation & `nate-base-v3` curation:** Scale synthetic generation through [`arvedo/librememo-v2-synth-factory`](https://huggingface.co/datasets/arvedo/librememo-v2-synth-factory) using `v2-clean-b4` and community Wave-8B enrichment (`librememo-enrich`), while [`arvedo/nate-judge`](https://huggingface.co/arvedo/nate-judge) curates [`arvedo/nate-base-v3`](https://huggingface.co/datasets/arvedo/nate-base-v3) ({v3_pools_label}, `50B` target, plus eventual V2 consolidation).",
        "3. **Phase 3 — 10B-token architecture preview:** Publish a first public preview checkpoint of `LibreMemo_1.8B_E312.7M-642.0M` (`DDPLQwen4ExpForCausalLM`) once pretraining passes 10 billion tokens.",
        "4. **Phase 4 — 30B milestone, experimental post-training & 60B / 90B scaling:** Reach 30B pretraining tokens, run a small experimental post-training pass to evaluate the prototype, and then continue scaling pretraining on to 60B and 90B tokens.",
        "",
        "![LibreMemo V2 Ecosystem & Data Flow](docs/assets/ecosystem_pipeline.svg)",
        "",
    ])
    svg_txt = _render_status_overview_svg(
        trained_b=trained_tokens_b,
        packed_b=packed_tokens_b,
        packed_n=packed_batches,
        spec_b=clean_spec_tokens_b,
        rows_n=clean_spec_rows,
        shards_n=clean_spec_shards,
        pkgs_n=clean_spec_pkgs,
        langs_n=clean_spec_langs,
        stats_updated=stats_updated,
    )
    nate_total_b = nate_tokens_b + v3_tokens_b
    active_collection_target_b, active_macro_shares = select_librememo_target_and_shares(
        clean_spec_tokens_b,
        nate_total_b,
        packed_b=packed_tokens_b,
        trained_b=trained_tokens_b,
    )
    librememo_svg = render_librememo_svg(
        specialist_b=clean_spec_tokens_b,
        nate_base_b=nate_total_b,
        factory_b=factory_tokens / 1e9,
        enr_units_merged=enr_units_merged,
        enr_total_units=enr_total_units,
        packed_b=packed_tokens_b,
        trained_b=trained_tokens_b,
        active_target_b=active_collection_target_b,
        updated_utc=now_utc,
        macro_shares=active_macro_shares,
    )
    nate_v3_svg = render_nate_v3_svg(
        collected_by_pillar=v3_stats["by_pillar_b"],
        active_target_b=float(v3_stats["active_target_b"]),
        updated_utc=now_utc,
        total_shards=int(v3_stats["total_shards"]),
        total_rows=v3_rows,
        admitted_pools=v3_total_pools,
    )
    synth_factory_svg = render_synth_factory_svg(
        std_done=factory_queue["std_done"],
        std_total=factory_queue["std_total"],
        long_done=factory_queue["long_done"],
        long_total=factory_queue["long_total"],
        ultra_done=factory_queue["ultra_done"],
        ultra_total=factory_queue["ultra_total"],
        enr_done=enr_units_merged,
        enr_total=enr_total_units,
        factory_b=factory_tokens / 1e9,
        factory_rows=factory_rows,
        n_contributors=n_contributors,
        enr_rows_accepted=enr_rows_accepted,
        enr_unit_rows=enr_unit_rows,
        updated_utc=now_utc,
    )
    dist_svg = (
        _render_training_data_distribution_svg(
            train_stats,
            fallback_rows=clean_spec_rows,
            fallback_tok_b=clean_spec_tokens_b,
            fallback_shards=clean_spec_shards,
            fallback_pkgs=clean_spec_pkgs,
            stats_updated=stats_updated,
        )
        if train_stats.get("by_op") and train_stats.get("by_language")
        else ""
    )
    if not args.dry_run:
        assets_dir = REPO_ROOT / "docs" / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        write_svg_if_changed(assets_dir / "progress_librememo.svg", librememo_svg)
        write_svg_if_changed(assets_dir / "progress_synth_factory.svg", synth_factory_svg)
        write_svg_if_changed(assets_dir / "progress_nate_v3.svg", nate_v3_svg)

        progress_fp = REPO_ROOT / "PROGRESS.md"
        if not progress_fp.is_file() or _strip_utc_lines(progress_fp.read_text(encoding="utf-8")) != _strip_utc_lines(progress_md):
            progress_fp.write_text(progress_md, encoding="utf-8", newline="\n")

        overview_fp = assets_dir / "status_overview.svg"
        if not overview_fp.is_file() or _strip_utc_lines(overview_fp.read_text(encoding="utf-8")) != _strip_utc_lines(svg_txt):
            overview_fp.write_text(svg_txt, encoding="utf-8", newline="\n")

        if dist_svg:
            dist_fp = assets_dir / "training_data_distribution.svg"
            if not dist_fp.is_file() or _strip_utc_lines(dist_fp.read_text(encoding="utf-8")) != _strip_utc_lines(dist_svg):
                dist_fp.write_text(dist_svg, encoding="utf-8", newline="\n")

        eco_fp = assets_dir / "ecosystem_pipeline.svg"
        if eco_fp.is_file():
            eco_old = eco_fp.read_text(encoding="utf-8")
            eco_new = _update_ecosystem_pipeline_svg(
                eco_old,
                nate_v2_b=nate_tokens_b,
                v2_shards=v2_shards,
                packed_batches=packed_batches,
                v3_shards=v3_shards,
                v3_tokens_b=v3_tokens_b,
                spec_b=clean_spec_tokens_b,
                spec_rows=clean_spec_rows,
                spec_shards=clean_spec_shards,
                packed_b=packed_tokens_b,
                trained_b=trained_tokens_b,
            )
            if eco_new != eco_old:
                eco_fp.write_text(eco_new, encoding="utf-8", newline="\n")

    mode_tag = "PROGRESS DRY-RUN OK" if args.dry_run else "PROGRESS OK"
    print(
        f"[{mode_tag}] factory={factory_tokens/1e9:.3f}B ({factory_pkgs} pkgs), "
        f"enrich={enr_units_merged}/{enr_total_units} units ({enr_rows_accepted} rows, raw_q={enr_raw_rows}, est={enr_est_tokens}), "
        f"packed={packed_tokens_b:.2f}B, trained={trained_tokens_b:.2f}B, v2_shards={v2_shards}, "
        f"v3_shards={v3_shards} ({v3_tokens_b:.3f}B via {v3_stats['source']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
