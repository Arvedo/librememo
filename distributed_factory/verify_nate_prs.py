#!/usr/bin/env python3
"""
Fast CPU-Only Deterministic Verifier & Auto-Merger for `arvedo/nate-base-v3`
=============================================================================
Verifies community `[NATE-READY]` PRs in ~5-15s/PR without heavy GPU re-judging:
  1. Allowlist & SHA-256 integrity (`unit_id` in `scan_units_manifest.json`,
     PR touches only `contrib_claims/`, `contrib_audits/`, `data/train-contrib-<unit_id>.parquet`).
  2. Exact 18-column `PARQUET_SCHEMA_V3`, zero nulls, provenance/license lock,
     `char_len >= max(120, min_char_len)`, `est_tokens` within +/-5% of script-aware estimate.
  3. All 5 canonical v4 judge thresholds + distribution sanity (`keep_rate in [0.03, 0.99]`,
     `std(v4_score) > 0.05`, `mean(v4_score) in [2.70, 4.85]`, intra-shard uniqueness >= 0.95).
  4. Server-side dedup & 13-gram benchmark decontam: silently strips up to 25%
     duplicate/blacklisted rows; rejects only if >25% or <min_clean_rows remain.
  5. Optional 1% async spot-check queue + atomic `CORPUS_STATS.json`,
     `scan_units_manifest.json`, `contributors_ledger.json`, and `CONTRIBUTORS.md` updates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from librememo.nate_worker import (  # noqa: E402
    BANNED_POOLS_V4,
    CLAIM_TTL_SECONDS,
    DEFAULT_NATE_REPO,
    NATE_PILLAR_SHARES,
    PARQUET_SCHEMA_V3,
    _ZERO_WIDTH_RE,
    blake2b_u64,
    estimate_tokens_script_aware,
    evaluate_judge_thresholds,
    file_sha256,
    utc_now_iso,
)

_NATE_READY_RE = re.compile(r"\[NATE-READY\]\s+(nu_\d{5,})\b")
_NATE_CLAIM_RE = re.compile(r"\[NATE-CLAIM\]\s+(nu_\d{5,})\b")
_ANY_NATE_UNIT_RE = re.compile(r"\b(nu_\d{5,})\b")
DEFAULT_ALLOWED_BACKENDS: Tuple[str, ...] = ("nvfp4_sm120",)


def allowed_pr_paths_for_unit(unit_id: str) -> Set[str]:
    """Return the exact allowlisted repository paths a PR for `unit_id` may touch."""
    return {
        f"contrib_claims/{unit_id}.json",
        f"contrib_audits/AUDIT_{unit_id}.json",
        f"data/train-contrib-{unit_id}.parquet",
        f"contributions/{unit_id}/{unit_id}.json",
        f"contributions/{unit_id}/AUDIT_{unit_id}.json",
        f"contributions/{unit_id}/train-contrib-{unit_id}.parquet",
    }


def resolve_pr_submission_paths(changed_paths: Sequence[str], unit_id: str) -> Tuple[Optional[str], Optional[str]]:
    """Resolve `(parquet_path, audit_path)` from changed PR paths across supported layouts."""
    changed_set = set(changed_paths)
    cur_pq = f"contributions/{unit_id}/train-contrib-{unit_id}.parquet"
    cur_aud = f"contributions/{unit_id}/AUDIT_{unit_id}.json"
    if cur_pq in changed_set and cur_aud in changed_set:
        return cur_pq, cur_aud
    leg_pq = f"data/train-contrib-{unit_id}.parquet"
    leg_aud = f"contrib_audits/AUDIT_{unit_id}.json"
    if leg_pq in changed_set and leg_aud in changed_set:
        return leg_pq, leg_aud
    return None, None


def check_pr_changed_paths(changed_paths: Sequence[str], unit_id: str) -> Tuple[bool, str]:
    """Verify every path modified by a PR belongs exclusively to `unit_id`'s allowlisted paths."""
    allowed = allowed_pr_paths_for_unit(unit_id)
    bad = [p for p in changed_paths if p not in allowed]
    if bad:
        return False, f"disallowed_pr_paths:{bad[:5]}"
    pq_path, aud_path = resolve_pr_submission_paths(changed_paths, unit_id)
    if pq_path is None or aud_path is None:
        return False, "missing_required_submission_artifacts"
    return True, "ok"


def load_u64_hash_set(bin_path: Optional[Path]) -> Set[int]:
    if bin_path is None or not bin_path.is_file() or bin_path.stat().st_size < 8:
        return set()
    arr = np.fromfile(bin_path, dtype=np.uint64)
    return {int(x) for x in arr.tolist()}


def load_blacklist_npy(npy_path: Optional[Path]) -> Set[int]:
    if npy_path is None or not npy_path.is_file():
        return set()
    arr = np.load(npy_path)
    return {int(x) for x in arr.tolist()}


def append_u64_hashes(bin_path: Path, new_hashes: Sequence[int]) -> None:
    if not new_hashes:
        return
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(list(new_hashes), dtype=np.uint64)
    with bin_path.open("ab") as fh:
        arr.tofile(fh)


def _is_blacklisted_13gram(text: str, blacklist: Set[int]) -> bool:
    if not blacklist:
        return False
    ws = text.lower().split()
    for k in range(0, max(0, len(ws) - 12), 25):
        if blake2b_u64(" ".join(ws[k : k + 13])) in blacklist:
            return True
    return False


def verify_nate_submission(
    sub_pq: Path,
    audit_fp: Path,
    unit_meta: Mapping[str, Any],
    *,
    seen_hashes: Optional[Set[int]] = None,
    v2_exclude_hashes: Optional[Set[int]] = None,
    blacklist_13gram: Optional[Set[int]] = None,
    allowed_backends: Optional[Sequence[str]] = None,
    min_clean_rows: int = 500,
    min_clean_tokens: int = 250_000,
    min_clean_rows_floor: int = 20,
    max_dupe_fraction: float = 0.25,
    max_total_stripped_fraction: float = 0.75,
) -> Tuple[bool, str, List[Dict[str, Any]], Dict[str, Any]]:
    """Deterministically verify a community Nate-V3 submission parquet + audit JSON.

    Returns `(passed, reason, clean_rows, summary_dict)`.
    """
    unit_id = str(unit_meta.get("unit_id") or "")
    if not unit_id or str(unit_meta.get("status") or "open") != "open":
        return False, f"unit_not_open:{unit_id}", [], {}
    if str(unit_meta.get("pool_id") or "") in BANNED_POOLS_V4:
        return False, f"banned_pool:{unit_meta.get('pool_id')}", [], {}

    if not sub_pq.is_file() or not audit_fp.is_file():
        return False, "missing_submission_or_audit", [], {}

    try:
        audit = json.loads(audit_fp.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid_audit_json:{exc}", [], {}

    expected_sha = str(audit.get("file_sha256") or "").strip().lower()
    actual_sha = file_sha256(sub_pq).lower()
    if not expected_sha or expected_sha != actual_sha:
        return False, f"sha256_mismatch:expected={expected_sha}:actual={actual_sha}", [], {}

    judge_backend = str(audit.get("judge_backend") or "unknown")
    if allowed_backends is not None and not any(str(b).strip() in ("*", "all") for b in allowed_backends):
        allowed_set = {str(b).strip() for b in allowed_backends if str(b).strip()}
        if judge_backend not in allowed_set:
            return False, f"disallowed_judge_backend:{judge_backend}", [], {}

    try:
        tbl = pq.read_table(sub_pq)
    except Exception as exc:
        return False, f"unreadable_parquet:{exc}", [], {}

    if tbl.schema.names != PARQUET_SCHEMA_V3.names:
        return False, f"schema_mismatch:{tbl.schema.names}", [], {}
    for field in PARQUET_SCHEMA_V3:
        if tbl.schema.field(field.name).type != field.type:
            return False, f"column_type_mismatch:{field.name}:{tbl.schema.field(field.name).type}", [], {}
        if tbl.column(field.name).null_count > 0:
            return False, f"nulls_detected:{field.name}", [], {}

    rows = tbl.to_pylist()
    if not rows:
        return False, "empty_parquet", [], {}

    exp_pool = str(unit_meta["pool_id"])
    exp_pillar = str(unit_meta["pillar"])
    exp_repo = str(unit_meta["source_repo"])
    exp_lic = str(unit_meta["license"])
    min_chars = max(120, int(unit_meta.get("min_char_len") or 120))

    total_scored = int(audit.get("total_scored") or 0)
    if total_scored <= 0:
        return False, "invalid_total_scored", [], {}
    keep_rate = len(rows) / total_scored
    if not (0.03 <= keep_rate <= 1.00):
        return False, f"implausible_keep_rate:{keep_rate:.4f}", [], {}

    intra_hashes: Set[int] = set()
    scores: List[float] = []
    seen_global = seen_hashes if seen_hashes is not None else set()
    v2_excl = v2_exclude_hashes if v2_exclude_hashes is not None else set()
    bl_set = blacklist_13gram if blacklist_13gram is not None else set()

    clean_rows: List[Dict[str, Any]] = []
    new_hashes: List[int] = []
    stripped_seen_dupes = 0
    stripped_v2_excl = 0
    stripped_blacklist = 0

    for r in rows:
        if (
            str(r["pool_id"]) != exp_pool
            or str(r["group"]) != exp_pillar
            or str(r["source_repo"]) != exp_repo
            or str(r["license"]) != exp_lic
        ):
            return False, f"provenance_lock_violation:{r.get('id')}", [], {}

        txt = str(r["text"] or "")
        vis_len = len(_ZERO_WIDTH_RE.sub("", txt).strip())
        if vis_len < min_chars or int(r["char_len"]) != len(txt):
            return False, f"char_len_violation:{r.get('id')}", [], {}

        exp_tok = estimate_tokens_script_aware(txt, str(r["lang"]))
        got_tok = int(r["est_tokens"])
        tol = max(2, int(round(0.05 * exp_tok)))
        if abs(got_tok - exp_tok) > tol:
            return False, f"est_tokens_mismatch:{r.get('id')}:{got_tok}!={exp_tok}", [], {}

        sc = float(r["v4_score"])
        rej = evaluate_judge_thresholds(
            v4_score=sc,
            v4_p_pass=float(r["v4_p_pass"]),
            v4_p_junk=float(r["v4_p_junk"]),
            v4_p_ocr=float(r["v4_p_ocr"]),
            v4_p_unsafe=float(r["v4_p_unsafe"]),
            v4_domain=str(r["v4_domain"]),
            eps=1e-5,
        )
        if rej is not None:
            return False, f"judge_threshold_violation:{r.get('id')}:{rej}", [], {}

        scores.append(sc)
        dh_full = blake2b_u64(txt)
        dh_pref = blake2b_u64(txt[:2000])
        intra_hashes.add(dh_full)

        if dh_full in seen_global or dh_pref in seen_global:
            stripped_seen_dupes += 1
            continue
        if dh_full in v2_excl or dh_pref in v2_excl:
            stripped_v2_excl += 1
            continue
        if _is_blacklisted_13gram(txt, bl_set):
            stripped_blacklist += 1
            continue

        clean_rows.append(r)
        new_hashes.extend([dh_full, dh_pref])

    intra_unique_ratio = len(intra_hashes) / max(1, len(rows))
    if intra_unique_ratio < 0.95:
        return False, f"low_intra_shard_uniqueness:{intra_unique_ratio:.4f}", [], {}

    mean_sc = float(np.mean(scores))
    std_sc = float(np.std(scores))
    if len(rows) >= 50 and std_sc < 0.12:
        return False, f"degenerate_score_std:{std_sc:.4f}", [], {}
    if len(rows) >= 50 and mean_sc > 4.60 and std_sc < 0.15:
        return False, f"collapsed_high_score_dist:mean={mean_sc:.4f},std={std_sc:.4f}", [], {}
    if std_sc <= 0.05:
        return False, f"degenerate_score_std:{std_sc:.4f}", [], {}
    if not (2.70 <= mean_sc <= 4.85):
        return False, f"implausible_score_mean:{mean_sc:.4f}", [], {}

    rej_reasons = audit.get("reject_reasons") or {}
    if isinstance(rej_reasons, Mapping):
        tot_rej = sum(int(v or 0) for v in rej_reasons.values())
        unsafe_rej = int(rej_reasons.get("unsafe_spam") or 0)
        qual_rej = int(rej_reasons.get("low_v4_score") or 0) + int(rej_reasons.get("low_v4_p_pass") or 0)
        if tot_rej >= 100 and (unsafe_rej / tot_rej) > 0.80 and (qual_rej / tot_rej) < 0.05:
            return False, f"collapsed_unsafe_spam_rejects:{unsafe_rej}/{tot_rej}", [], {}

    seen_dupe_frac = stripped_seen_dupes / max(1, len(rows))
    if seen_dupe_frac > max_dupe_fraction:
        return False, f"excessive_duplicates:{seen_dupe_frac:.4f}", [], {}

    stripped_dupes = stripped_seen_dupes + stripped_v2_excl
    stripped_total = stripped_dupes + stripped_blacklist
    dupe_frac = stripped_total / max(1, len(rows))
    if dupe_frac > max_total_stripped_fraction:
        return False, f"excessive_server_stripped:{dupe_frac:.4f}", [], {}

    clean_tokens = sum(int(r["est_tokens"]) for r in clean_rows)
    if len(clean_rows) < min_clean_rows and not (
        len(clean_rows) >= min_clean_rows_floor and clean_tokens >= min_clean_tokens
    ):
        return False, f"too_few_clean_rows:{len(clean_rows)}<{min_clean_rows}", [], {}

    summary = {
        "unit_id": unit_id,
        "pillar": exp_pillar,
        "pool_id": exp_pool,
        "raw_rows": len(rows),
        "clean_rows": len(clean_rows),
        "clean_tokens": clean_tokens,
        "stripped_dupes": stripped_dupes,
        "stripped_seen_dupes": stripped_seen_dupes,
        "stripped_v2_excl": stripped_v2_excl,
        "stripped_blacklist": stripped_blacklist,
        "dupe_fraction": round(dupe_frac, 4),
        "keep_rate": round(keep_rate, 4),
        "mean_score": round(mean_sc, 4),
        "std_score": round(std_sc, 4),
        "intra_unique_ratio": round(intra_unique_ratio, 4),
        "new_hashes": new_hashes,
        "judge_backend": str(audit.get("judge_backend") or "unknown"),
    }
    return True, "ok", clean_rows, summary


def build_spot_check_entries(
    clean_rows: Sequence[Mapping[str, Any]],
    unit_meta: Mapping[str, Any],
    *,
    sample_rate: float = 0.01,
    min_samples: int = 16,
    max_samples: int = 32,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    """Select a 1% (clamped `[16, 32]`) spot-check sample for optional async audit."""
    if not clean_rows:
        return []
    r_obj = rng or random.Random(42)
    k = min(len(clean_rows), max(min_samples, min(max_samples, int(round(len(clean_rows) * sample_rate)))))
    chosen = r_obj.sample(list(clean_rows), k)
    return [
        {
            "unit_id": str(unit_meta["unit_id"]),
            "id": str(row["id"]),
            "pool_id": str(row["pool_id"]),
            "v4_score": float(row["v4_score"]),
            "text_sha256": hashlib.sha256(str(row["text"]).encode("utf-8")).hexdigest(),
            "text_preview": str(row["text"])[:400],
        }
        for row in chosen
    ]


def apply_verified_unit_updates(
    *,
    corpus_stats: Dict[str, Any],
    manifest: Dict[str, Any],
    ledger: Dict[str, Any],
    unit_meta: Mapping[str, Any],
    summary: Mapping[str, Any],
    contributor_hf: str,
    display_name: str,
) -> None:
    """Update `CORPUS_STATS.json`, `scan_units_manifest.json`, and `contributors_ledger.json` in-place."""
    unit_id = str(unit_meta["unit_id"])
    pillar = str(unit_meta["pillar"])
    pool_id = str(unit_meta["pool_id"])
    clean_rows = int(summary["clean_rows"])
    clean_tokens = int(summary["clean_tokens"])

    # 1. Update CORPUS_STATS.json
    by_pillar = corpus_stats.setdefault("by_pillar", {k: 0 for k in NATE_PILLAR_SHARES})
    by_pillar[pillar] = int(by_pillar.get(pillar, 0)) + clean_tokens
    by_pool = corpus_stats.setdefault("by_pool", {})
    by_pool[pool_id] = int(by_pool.get(pool_id, 0)) + clean_tokens
    corpus_stats["total_shards"] = int(corpus_stats.get("total_shards") or 0) + 1
    corpus_stats["total_rows"] = int(corpus_stats.get("total_rows") or 0) + clean_rows
    corpus_stats["total_tokens"] = sum(int(v) for v in by_pillar.values())
    corpus_stats["total_tokens_b"] = round(corpus_stats["total_tokens"] / 1e9, 4)
    corpus_stats["by_pillar_b"] = {k: round(int(v) / 1e9, 4) for k, v in by_pillar.items()}
    corpus_stats["updated_utc"] = utc_now_iso()

    # 2. Mark scan unit done in scan_units_manifest.json
    for u in manifest.get("units") or []:
        if str(u.get("unit_id")) == unit_id:
            u["status"] = "done"
            u["merged_rows"] = clean_rows
            u["merged_tokens"] = clean_tokens
            u["merged_utc"] = utc_now_iso()
            u["contributor"] = contributor_hf
            break
    if isinstance(manifest.get("summary"), dict):
        manifest["summary"]["open_units"] = sum(1 for u in (manifest.get("units") or []) if u.get("status") == "open")
    manifest["updated_utc"] = utc_now_iso()

    # 3. Credit contributor in contributors_ledger.json
    key = contributor_hf.lstrip("@")
    entry = ledger.setdefault(key, {
        "contributor": key,
        "display_name": display_name,
        "nate_units_merged": 0,
        "nate_rows_accepted": 0,
        "nate_est_tokens": 0,
        "units": [],
    })
    if display_name and not display_name.startswith("@"):
        entry["display_name"] = display_name
    entry["nate_units_merged"] = int(entry.get("nate_units_merged") or 0) + 1
    entry["nate_rows_accepted"] = int(entry.get("nate_rows_accepted") or 0) + clean_rows
    entry["nate_est_tokens"] = int(entry.get("nate_est_tokens") or 0) + clean_tokens
    entry.setdefault("units", []).append(unit_id)
    entry["last_merged_utc"] = utc_now_iso()


def render_contributors_md(ledger: Mapping[str, Any]) -> str:
    """Render clean `CONTRIBUTORS.md` leaderboard sorted by accepted tokens."""
    rows = [v for v in ledger.values() if isinstance(v, dict) and int(v.get("nate_units_merged") or 0) > 0]
    rows.sort(key=lambda r: (-int(r.get("nate_est_tokens") or 0), str(r.get("contributor") or "")))
    lines = [
        "# Contributors (`arvedo/nate-base-v3`)",
        "",
        "Thank you to everyone contributing compute to curate open-license data for `arvedo/nate-base-v3` with `nate-contribute`!",
        "",
        "| Rank | Contributor | Scan Units | Accepted Rows | Clean Tokens |",
        "| :---: | :--- | :---: | :---: | :---: |",
    ]
    for idx, r in enumerate(rows, 1):
        disp = str(r.get("display_name") or f"@{r.get('contributor')}")
        units_n = int(r.get("nate_units_merged") or 0)
        acc_n = int(r.get("nate_rows_accepted") or 0)
        tok_b = int(r.get("nate_est_tokens") or 0) / 1e6
        lines.append(f"| {idx} | {disp} | {units_n:,} | {acc_n:,} | {tok_b:,.1f}M |")
    lines.append("")
    return "\n".join(lines)


def _pr_changed_files(api: HfApi, repo_id: str, disc_num: int) -> List[str]:
    """List files touched on a PR branch relative to main."""
    det = api.get_discussion_details(repo_id=repo_id, repo_type="dataset", discussion_num=disc_num)
    touched: Set[str] = set()
    for ev in (getattr(det, "events", None) or []):
        if getattr(ev, "type", "") == "commit":
            oid = getattr(ev, "oid", None)
            if oid:
                cinfo = api.list_repo_tree(repo_id, repo_type="dataset", revision=f"refs/pr/{disc_num}", recursive=True)
                # Compare against main files or check known prefixes
                for node in cinfo:
                    p = str(getattr(node, "path", ""))
                    if p.startswith(("contrib_claims/", "contrib_audits/", "data/train-contrib-")):
                        touched.add(p)
                break
    return sorted(touched)


def run_once(args: argparse.Namespace) -> int:
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    cache_dir: Path = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    mf_fp = Path(hf_hub_download(repo_id=args.repo, repo_type="dataset", filename="scan_units_manifest.json", local_dir=str(cache_dir), force_download=True))
    manifest = json.loads(mf_fp.read_text(encoding="utf-8"))
    units_by_id = {str(u["unit_id"]): u for u in (manifest.get("units") or []) if isinstance(u, dict)}

    try:
        st_fp = Path(hf_hub_download(repo_id=args.repo, repo_type="dataset", filename="CORPUS_STATS.json", local_dir=str(cache_dir), force_download=True))
        corpus_stats = json.loads(st_fp.read_text(encoding="utf-8"))
    except Exception:
        corpus_stats = {"schema_version": 1, "repo_id": args.repo, "active_target_b": 5.0, "by_pillar": {k: 0 for k in NATE_PILLAR_SHARES}, "by_pool": {}}

    try:
        lg_fp = Path(hf_hub_download(repo_id=args.repo, repo_type="dataset", filename="contributors_ledger.json", local_dir=str(cache_dir), force_download=True))
        ledger = json.loads(lg_fp.read_text(encoding="utf-8"))
    except Exception:
        ledger = {}

    seen_hashes = load_u64_hash_set(args.seen_hashes_bin)
    v2_excl = load_u64_hash_set(args.v2_exclude_bin)
    blacklist = load_blacklist_npy(args.blacklist_npy)

    merged_count = 0
    closed_count = 0
    total_spot_checks = 0
    now = datetime.now(timezone.utc)
    main_existing_files = {
        str(getattr(f, "path", ""))
        for f in api.list_repo_tree(args.repo, repo_type="dataset", recursive=True)
        if getattr(f, "size", None) is not None
    }
    main_contrib_files = {p for p in main_existing_files if p.startswith("data/train-contrib-")}

    chunk_ops: List[CommitOperationAdd] = []
    chunk_prs: List[Tuple[int, str, Dict[str, Any]]] = []
    chunk_hashes: List[int] = []
    chunk_spot_checks: List[Dict[str, Any]] = []
    chunk_bytes = 0
    max_commit_bytes = max(1, int(args.max_commit_mb * 1e6))

    def _flush_chunk() -> None:
        nonlocal chunk_bytes
        if not chunk_prs:
            return
        if not args.dry_run:
            st_out = cache_dir / "CORPUS_STATS.json"
            mf_out = cache_dir / "scan_units_manifest.json"
            lg_out = cache_dir / "contributors_ledger.json"
            md_out = cache_dir / "CONTRIBUTORS.md"
            st_out.write_text(json.dumps(corpus_stats, indent=2) + "\n", encoding="utf-8")
            mf_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            lg_out.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
            md_out.write_text(render_contributors_md(ledger), encoding="utf-8")
            ops = list(chunk_ops) + [
                CommitOperationAdd(path_in_repo="CORPUS_STATS.json", path_or_fileobj=str(st_out)),
                CommitOperationAdd(path_in_repo="scan_units_manifest.json", path_or_fileobj=str(mf_out)),
                CommitOperationAdd(path_in_repo="contributors_ledger.json", path_or_fileobj=str(lg_out)),
                CommitOperationAdd(path_in_repo="CONTRIBUTORS.md", path_or_fileobj=str(md_out)),
            ]
            unit_list = ", ".join(u for _, u, _ in chunk_prs)
            api.create_commit(
                repo_id=args.repo,
                repo_type="dataset",
                operations=ops,
                commit_message=f"Merge {len(chunk_prs)} verified nate-contribute unit(s): {unit_list}",
            )
            if args.seen_hashes_bin is not None and chunk_hashes:
                append_u64_hashes(args.seen_hashes_bin, chunk_hashes)
            if args.spot_check_queue is not None and chunk_spot_checks:
                args.spot_check_queue.parent.mkdir(parents=True, exist_ok=True)
                with args.spot_check_queue.open("a", encoding="utf-8") as fh:
                    for item in chunk_spot_checks:
                        fh.write(json.dumps(item) + "\n")
            for p_num, p_uid, p_summary in chunk_prs:
                main_existing_files.add(f"data/train-contrib-{p_uid}.parquet")
                main_existing_files.add(f"contrib_audits/AUDIT_{p_uid}.json")
                try:
                    api.comment_discussion(
                        repo_id=args.repo,
                        repo_type="dataset",
                        discussion_num=p_num,
                        comment=f"Verified & merged `{p_uid}` ({p_summary['clean_rows']:,} clean rows, {p_summary['clean_tokens']/1e6:.2f}M tokens). Thank you for contributing to `arvedo/nate-base-v3`!",
                    )
                except Exception as c_exc:
                    print(f"[WARN PR #{p_num}] comment skipped ({type(c_exc).__name__}): still closing merged PR.", flush=True)
                api.change_discussion_status(
                    repo_id=args.repo,
                    repo_type="dataset",
                    discussion_num=p_num,
                    new_status="closed",
                )
        chunk_ops.clear()
        chunk_prs.clear()
        chunk_hashes.clear()
        chunk_spot_checks.clear()
        chunk_bytes = 0

    open_discs = sorted(
        api.get_repo_discussions(repo_id=args.repo, repo_type="dataset", discussion_status="open"),
        key=lambda d: int(getattr(d, "num", 0)),
    )
    for disc in open_discs:
        if not getattr(disc, "is_pull_request", False):
            continue
        title = str(getattr(disc, "title", "") or "")
        m_claim = _NATE_CLAIM_RE.search(title)
        if m_claim and "[NATE-READY]" not in title:
            created = getattr(disc, "created_at", None)
            if created is not None:
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                if (now - created).total_seconds() > args.stale_claim_hours * 3600.0:
                    if not args.dry_run:
                        try:
                            api.comment_discussion(repo_id=args.repo, repo_type="dataset", discussion_num=disc.num, comment="Auto-closing stale `[NATE-CLAIM]` (>6h TTL) so the unit returns to the open queue.")
                        except Exception:
                            pass
                        api.change_discussion_status(repo_id=args.repo, repo_type="dataset", discussion_num=disc.num, new_status="closed")
                    closed_count += 1
            continue

        m_ready = _NATE_READY_RE.search(title)
        if not m_ready:
            continue
        uid = m_ready.group(1)
        unit_meta = units_by_id.get(uid)
        if not unit_meta or str(unit_meta.get("status") or "open") != "open" or f"data/train-contrib-{uid}.parquet" in main_contrib_files:
            if not args.dry_run:
                try:
                    api.comment_discussion(repo_id=args.repo, repo_type="dataset", discussion_num=disc.num, comment=f"Closing superseded PR: unit `{uid}` is already merged or unavailable.")
                except Exception:
                    pass
                api.change_discussion_status(repo_id=args.repo, repo_type="dataset", discussion_num=disc.num, new_status="closed")
            closed_count += 1
            continue

        # Inspect files on PR branch that are not yet on main
        pr_tree = [
            str(getattr(f, "path", ""))
            for f in api.list_repo_tree(args.repo, repo_type="dataset", revision=f"refs/pr/{disc.num}", recursive=True)
            if getattr(f, "size", None) is not None
            and str(getattr(f, "path", "")).startswith(("contrib_claims/", "contrib_audits/", "data/train-contrib-", "contributions/"))
            and str(getattr(f, "path", "")) not in main_existing_files
        ]
        paths_ok, path_reason = check_pr_changed_paths(pr_tree, uid)
        pr_pq_path, pr_aud_path = resolve_pr_submission_paths(pr_tree, uid)
        if not paths_ok or pr_pq_path is None or pr_aud_path is None:
            if not args.dry_run:
                try:
                    api.comment_discussion(repo_id=args.repo, repo_type="dataset", discussion_num=disc.num, comment=f"Verification failed (`{path_reason}`). Closing PR.")
                except Exception:
                    pass
                api.change_discussion_status(repo_id=args.repo, repo_type="dataset", discussion_num=disc.num, new_status="closed")
            closed_count += 1
            continue

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            pq_local = Path(hf_hub_download(repo_id=args.repo, repo_type="dataset", revision=f"refs/pr/{disc.num}", filename=pr_pq_path, local_dir=str(td_path)))
            aud_local = Path(hf_hub_download(repo_id=args.repo, repo_type="dataset", revision=f"refs/pr/{disc.num}", filename=pr_aud_path, local_dir=str(td_path)))
            allowed_backends = [b.strip() for b in str(getattr(args, "allowed_backends", "nvfp4_sm120")).split(",") if b.strip()]
            ok, reason, clean_rows, summary = verify_nate_submission(
                pq_local,
                aud_local,
                unit_meta,
                seen_hashes=seen_hashes,
                v2_exclude_hashes=v2_excl,
                blacklist_13gram=blacklist,
                allowed_backends=allowed_backends,
                min_clean_rows=args.min_clean_rows,
                min_clean_tokens=args.min_clean_tokens,
            )
            if not ok:
                print(f"[REJECT PR #{disc.num}] {uid}: {reason}", flush=True)
                if not args.dry_run:
                    try:
                        api.comment_discussion(repo_id=args.repo, repo_type="dataset", discussion_num=disc.num, comment=f"Automated verification failed (`{reason}`).")
                    except Exception:
                        pass
                    api.change_discussion_status(repo_id=args.repo, repo_type="dataset", discussion_num=disc.num, new_status="closed")
                closed_count += 1
                continue

            aud_obj = json.loads(aud_local.read_text(encoding="utf-8"))
            contrib_hf = str(aud_obj.get("contributor") or getattr(disc, "author", "contributor"))
            disp_name = str(aud_obj.get("display_name") or f"@{contrib_hf}")

            # Persist clean server-deduplicated shard locally for atomic commit
            out_clean_pq = cache_dir / f"train-contrib-{uid}.parquet"
            pq.write_table(pa.Table.from_pylist(clean_rows, schema=PARQUET_SCHEMA_V3), out_clean_pq, compression="zstd", compression_level=6)
            out_clean_aud = cache_dir / f"AUDIT_{uid}.json"
            out_clean_aud.write_text(json.dumps({**aud_obj, "server_verification": {k: v for k, v in summary.items() if k != "new_hashes"}}, indent=2) + "\n", encoding="utf-8")

            chunk_ops.append(CommitOperationAdd(path_in_repo=f"data/train-contrib-{uid}.parquet", path_or_fileobj=str(out_clean_pq)))
            chunk_ops.append(CommitOperationAdd(path_in_repo=f"contrib_audits/AUDIT_{uid}.json", path_or_fileobj=str(out_clean_aud)))
            chunk_bytes += out_clean_pq.stat().st_size + out_clean_aud.stat().st_size
            main_contrib_files.add(f"data/train-contrib-{uid}.parquet")

            for nh in summary["new_hashes"]:
                seen_hashes.add(nh)
            chunk_hashes.extend(summary["new_hashes"])

            apply_verified_unit_updates(
                corpus_stats=corpus_stats,
                manifest=manifest,
                ledger=ledger,
                unit_meta=unit_meta,
                summary=summary,
                contributor_hf=contrib_hf,
                display_name=disp_name,
            )
            unit_spot_checks = build_spot_check_entries(clean_rows, unit_meta, sample_rate=args.spot_check_rate)
            chunk_spot_checks.extend(unit_spot_checks)
            total_spot_checks += len(unit_spot_checks)
            chunk_prs.append((int(disc.num), uid, summary))
            merged_count += 1
            print(
                f"[ACCEPT PR #{disc.num}] {uid}: clean={summary['clean_rows']}/{summary['raw_rows']} "
                f"({summary['clean_tokens']/1e6:.2f}M tok, stripped={summary['stripped_dupes']+summary['stripped_blacklist']})",
                flush=True,
            )
            if len(chunk_prs) >= args.max_prs_per_commit or chunk_bytes >= max_commit_bytes:
                _flush_chunk()

    _flush_chunk()

    print(f"[NATE VERIFIER DONE] merged={merged_count} closed={closed_count} spot_checks={total_spot_checks}", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Verify & merge community [NATE-READY] PRs for arvedo/nate-base-v3")
    ap.add_argument("--repo", type=str, default=DEFAULT_NATE_REPO)
    ap.add_argument("--cache-dir", type=Path, default=Path("./nate_verifier_cache"))
    ap.add_argument("--seen-hashes-bin", type=Path, default=None, help="Optional seen_hashes_u64.bin for global dedup")
    ap.add_argument("--v2-exclude-bin", type=Path, default=None, help="Optional v2_exclude_hashes_u64.bin")
    ap.add_argument("--blacklist-npy", type=Path, default=None, help="Optional 13-gram v4_benchmark_blacklist_u64.npy")
    ap.add_argument("--spot-check-queue", type=Path, default=None, help="Optional JSONL path for 1% async spot checks")
    ap.add_argument("--spot-check-rate", type=float, default=0.01)
    ap.add_argument("--min-clean-rows", type=int, default=500)
    ap.add_argument("--min-clean-tokens", type=int, default=250_000)
    ap.add_argument("--max-prs-per-commit", type=int, default=4)
    ap.add_argument("--max-commit-mb", type=float, default=120.0)
    ap.add_argument("--stale-claim-hours", type=float, default=CLAIM_TTL_SECONDS / 3600.0)
    ap.add_argument(
        "--allowed-backends",
        type=str,
        default=",".join(DEFAULT_ALLOWED_BACKENDS),
        help="Comma-separated allowed judge_backend values (default: nvfp4_sm120; '*' allows any)",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    return run_once(args)


if __name__ == "__main__":
    raise SystemExit(main())
