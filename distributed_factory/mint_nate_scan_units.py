#!/usr/bin/env python3
"""
Read-Only Manifest & Corpus Stats Minter for `arvedo/nate-base-v3`
==================================================================
Generates:
  1. `CORPUS_STATS.json` — Live per-pillar, per-pool, and overall token/row/shard
     counters from `arvedo/nate-base-v3` (mapping legacy 7-group labels cleanly
     into the canonical 10-pillar taxonomy).
  2. `scan_units_manifest.json` — Pinned, allowlisted community scan units
     (`~15M-25M` expected kept tokens per unit) carved from disjoint upstream
     shards across all 10 unrestricted commercial open-license pillars.

Strictly read-only by default (writes staged JSONs to `--out-dir` only).
"""

from __future__ import annotations

import argparse
import fnmatch
import importlib.util
import json
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from huggingface_hub import HfApi, hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from librememo.nate_worker import (  # noqa: E402
    BANNED_POOLS_V4,
    DEFAULT_NATE_REPO,
    LEGACY_GROUP_TO_PILLAR,
    NATE_PILLAR_SHARES,
    utc_now_iso,
)

# Representative Phase-1 seed pools covering all 10 pillars (mirrors POOL_METADATA.json)
DEFAULT_PHASE1_POOL_SOURCES: Tuple[Dict[str, Any], ...] = (
    # Pillar 1: en_general_web_books (18%)
    {
        "pool_id": "fineweb_hq_en",
        "pillar": "en_general_web_books",
        "source_repo": "epfml/FineWeb-HQ",
        "license": "ODC-By-1.0",
        "license_tier": 3,
        "fmt": "parquet",
        "subpaths": ["data"],
        "lang_hint": "eng_Latn",
        "domain_profile": "prose_en",
        "format": "document",
        "est_keep_rate": 0.55,
    },
    {
        "pool_id": "hplt2_en_hq",
        "pillar": "en_general_web_books",
        "source_repo": "HPLT/HPLT2.0_cleaned",
        "license": "CC0-1.0",
        "license_tier": 1,
        "fmt": "parquet",
        "subpaths": ["eng_Latn"],
        "lang_hint": "eng_Latn",
        "domain_profile": "prose_en",
        "format": "document",
        "min_hplt_score": 6.0,
        "est_keep_rate": 0.72,
    },
    # Pillar 2: en_stem_sci_edu (12%)
    {
        "pool_id": "finepdfs_edu_en",
        "pillar": "en_stem_sci_edu",
        "source_repo": "HuggingFaceFW/finepdfs-edu",
        "license": "ODC-By-1.0",
        "license_tier": 3,
        "fmt": "parquet",
        "subpaths": ["data/eng_Latn/train"],
        "lang_hint": "eng_Latn",
        "domain_profile": "pdf_longdoc",
        "format": "document",
        "est_keep_rate": 0.62,
    },
    {
        "pool_id": "fineweb_edu_en",
        "pillar": "en_stem_sci_edu",
        "source_repo": "HuggingFaceFW/fineweb-edu",
        "license": "ODC-By-1.0",
        "license_tier": 3,
        "fmt": "parquet",
        "subpaths": ["sample/100BT"],
        "lang_hint": "eng_Latn",
        "domain_profile": "prose_en",
        "format": "document",
        "est_keep_rate": 0.78,
    },
    # Pillar 3: eu_major_prose (13%)
    {
        "pool_id": "hplt2_de",
        "pillar": "eu_major_prose",
        "source_repo": "HPLT/HPLT2.0_cleaned",
        "license": "CC0-1.0",
        "license_tier": 1,
        "fmt": "parquet",
        "subpaths": ["deu_Latn"],
        "lang_hint": "deu_Latn",
        "domain_profile": "prose_multi",
        "format": "document",
        "min_hplt_score": 5.5,
        "est_keep_rate": 0.85,
    },
    {
        "pool_id": "finepdfs_edu_de",
        "pillar": "eu_major_prose",
        "source_repo": "HuggingFaceFW/finepdfs-edu",
        "license": "ODC-By-1.0",
        "license_tier": 3,
        "fmt": "parquet",
        "subpaths": ["data/deu_Latn/train"],
        "lang_hint": "deu_Latn",
        "domain_profile": "pdf_longdoc",
        "format": "document",
        "est_keep_rate": 0.60,
    },
    {
        "pool_id": "finepdfs_edu_eu6",
        "pillar": "eu_major_prose",
        "source_repo": "HuggingFaceFW/finepdfs-edu",
        "license": "ODC-By-1.0",
        "license_tier": 3,
        "fmt": "parquet",
        "subpaths": ["data/fra_Latn/train", "data/spa_Latn/train", "data/ita_Latn/train"],
        "lang_hint": "multi_eu6",
        "domain_profile": "pdf_longdoc",
        "format": "document",
        "est_keep_rate": 0.60,
    },
    # Pillar 4: global_multi_prose (13%)
    {
        "pool_id": "industry2_zh",
        "pillar": "global_multi_prose",
        "source_repo": "BAAI/IndustryCorpus2",
        "license": "Apache-2.0",
        "license_tier": 2,
        "fmt": "parquet",
        "subpaths": ["technology_scientific_research/chinese/high", "education/chinese/high"],
        "lang_hint": "zho_Hans",
        "domain_profile": "prose_multi",
        "format": "document",
        "est_keep_rate": 0.72,
    },
    {
        "pool_id": "finepdfs_edu_global",
        "pillar": "global_multi_prose",
        "source_repo": "HuggingFaceFW/finepdfs-edu",
        "license": "ODC-By-1.0",
        "license_tier": 3,
        "fmt": "parquet",
        "subpaths": ["data/jpn_Jpan/train", "data/kor_Hang/train", "data/arb_Arab/train"],
        "lang_hint": "multi_global",
        "domain_profile": "pdf_longdoc",
        "format": "document",
        "est_keep_rate": 0.58,
    },
    # Pillar 5: finance_legal_business (4%)
    {
        "pool_id": "bundestag_v2",
        "pillar": "finance_legal_business",
        "source_repo": "threite/Bundestag-v2",
        "license": "CC0-1.0",
        "license_tier": 1,
        "fmt": "parquet",
        "subpaths": ["data"],
        "lang_hint": "deu_Latn",
        "domain_profile": "finance_legal",
        "format": "document",
        "est_keep_rate": 0.80,
    },
    {
        "pool_id": "sec_edgar_filings",
        "pillar": "finance_legal_business",
        "source_repo": "TeraflopAI/SEC-EDGAR",
        "license": "Apache-2.0",
        "license_tier": 2,
        "fmt": "root_parquet",
        "subpaths": ["10-K/*.parquet", "10-Q/*.parquet"],
        "lang_hint": "eng_Latn",
        "domain_profile": "finance_legal",
        "format": "document",
        "est_keep_rate": 0.78,
    },
    # Pillar 6: code_polyglot (14%)
    {
        "pool_id": "ultradata_stack_v3_py",
        "pillar": "code_polyglot",
        "source_repo": "openbmb/UltraData-Stack-v3-L2",
        "license": "ODC-By-1.0",
        "license_tier": 3,
        "fmt": "parquet",
        "subpaths": ["data/UltraData-Stack-v3-L2/python"],
        "lang_hint": "code_python",
        "domain_profile": "code",
        "format": "document",
        "est_keep_rate": 0.90,
    },
    {
        "pool_id": "ultradata_stack_v3_poly",
        "pillar": "code_polyglot",
        "source_repo": "openbmb/UltraData-Stack-v3-L2",
        "license": "ODC-By-1.0",
        "license_tier": 3,
        "fmt": "parquet",
        "subpaths": ["data/UltraData-Stack-v3-L2/rust", "data/UltraData-Stack-v3-L2/go", "data/UltraData-Stack-v3-L2/typescript"],
        "lang_hint": "code",
        "domain_profile": "code",
        "format": "document",
        "est_keep_rate": 0.90,
    },
    # Pillar 7: math_pretrain (9%)
    {
        "pool_id": "finemath_4plus",
        "pillar": "math_pretrain",
        "source_repo": "HuggingFaceTB/finemath",
        "license": "ODC-By-1.0",
        "license_tier": 3,
        "fmt": "parquet",
        "subpaths": ["finemath-4plus"],
        "lang_hint": "eng_Latn",
        "domain_profile": "math",
        "format": "document",
        "est_keep_rate": 0.65,
    },
    {
        "pool_id": "ultradata_math_l2",
        "pillar": "math_pretrain",
        "source_repo": "openbmb/UltraData-Math",
        "license": "Apache-2.0",
        "license_tier": 2,
        "fmt": "parquet",
        "subpaths": ["data/UltraData-Math-L2-preview"],
        "lang_hint": "eng_Latn",
        "domain_profile": "math",
        "format": "document",
        "est_keep_rate": 0.88,
    },
    # Pillar 8: chat_instruct_multi (6%)
    {
        "pool_id": "nemotron_pt_v2_chat",
        "pillar": "chat_instruct_multi",
        "source_repo": "openeurollm/Nemotron-Post-Training-Dataset-v2-decontaminated",
        "license": "CC-BY-4.0/ODC-By",
        "license_tier": 3,
        "fmt": "parquet",
        "subpaths": ["data/chat", "data/multilingual_de", "data/multilingual_fr"],
        "lang_hint": "multi",
        "domain_profile": "multiturn_dialogue",
        "format": "chat",
        "rubric_kind": "reasoning",
        "est_keep_rate": 0.88,
    },
    # Pillar 9: reasoning_cot_tools (6%)
    {
        "pool_id": "nemotron_pt_v2_en",
        "pillar": "reasoning_cot_tools",
        "source_repo": "openeurollm/Nemotron-Post-Training-Dataset-v2-decontaminated",
        "license": "CC-BY-4.0/ODC-By",
        "license_tier": 3,
        "fmt": "parquet",
        "subpaths": ["data/math", "data/code", "data/stem"],
        "lang_hint": "eng_Latn",
        "domain_profile": "reasoning_chat",
        "format": "chat",
        "rubric_kind": "reasoning",
        "est_keep_rate": 0.90,
    },
    {
        "pool_id": "openmathreasoning_concise",
        "pillar": "reasoning_cot_tools",
        "source_repo": "nvidia/OpenMathReasoning",
        "license": "CC-BY-4.0",
        "license_tier": 3,
        "fmt": "parquet",
        "subpaths": ["data"],
        "lang_hint": "eng_Latn",
        "domain_profile": "reasoning_chat",
        "format": "chat",
        "rubric_kind": "reasoning",
        "est_keep_rate": 0.92,
    },
    # Pillar 10: longctx_and_parallel (5%)
    {
        "pool_id": "finepdfs_longctx_32k",
        "pillar": "longctx_and_parallel",
        "source_repo": "HuggingFaceFW/finepdfs-edu",
        "license": "ODC-By-1.0",
        "license_tier": 3,
        "fmt": "parquet",
        "subpaths": ["data/eng_Latn/train", "data/deu_Latn/train"],
        "lang_hint": "multi_longctx",
        "domain_profile": "pdf_longdoc",
        "format": "document",
        "min_char_len": 32000,
        "est_keep_rate": 0.55,
    },
)


def _map_pillar(group_name: str, pool_id: str = "") -> str:
    pid = str(pool_id or "").strip()
    if pid == "bundestag_v2":
        return "finance_legal_business"
    if pid in ("nemotron_pt_v2_chat", "nemotron_pt_v2_multi"):
        return "chat_instruct_multi"
    if pid in ("nemotron_pt_v2_en", "openmathreasoning_concise", "opencodereasoning_concise"):
        return "reasoning_cot_tools"
    grp = str(group_name or "").strip()
    if grp in NATE_PILLAR_SHARES:
        return grp
    return LEGACY_GROUP_TO_PILLAR.get(grp, "en_general_web_books")


def _fetch_ds_server_json(endpoint: str, repo_id: str) -> Dict[str, Any]:
    url = f"https://datasets-server.huggingface.co/{endpoint}?dataset={repo_id}&config=default&split=train"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "nate-v3-minter/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}


def build_corpus_stats(
    api: HfApi,
    repo_id: str = DEFAULT_NATE_REPO,
    *,
    active_target_b: float = 5.0,
    exact_scan: bool = False,
) -> Dict[str, Any]:
    """Build live `CORPUS_STATS.json` for `repo_id` using HF metadata or optional parquet scan."""
    by_pillar: Dict[str, int] = {k: 0 for k in NATE_PILLAR_SHARES}
    by_pool: Dict[str, int] = defaultdict(int)

    shard_nodes = [
        f
        for f in api.list_repo_tree(repo_id, repo_type="dataset", path_in_repo="data", recursive=True)
        if str(getattr(f, "path", "")).endswith(".parquet")
    ]
    total_shards = len(shard_nodes)
    total_bytes = sum(int(getattr(f, "size", 0) or 0) for f in shard_nodes)

    total_rows = 0
    total_tokens = 0

    if exact_scan and shard_nodes:
        import pyarrow.parquet as pq

        for node in shard_nodes:
            fp = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=str(node.path)))
            tbl = pq.read_table(fp, columns=["group", "pool_id", "est_tokens"])
            groups = tbl.column("group").to_pylist()
            pools = tbl.column("pool_id").to_pylist()
            toks = tbl.column("est_tokens").to_pylist()
            total_rows += int(tbl.num_rows)
            for g, p, t in zip(groups, pools, toks):
                tv = int(t or 0)
                total_tokens += tv
                pk = _map_pillar(str(g or ""), str(p or ""))
                by_pillar[pk] = by_pillar.get(pk, 0) + tv
                if p:
                    by_pool[str(p)] += tv
    else:
        size_obj = _fetch_ds_server_json("size", repo_id)
        size_root = size_obj.get("size") or {}
        ds_size = size_root.get("dataset") or size_root.get("config") or size_root.get("split") or {}
        total_rows = int(ds_size.get("num_rows") or 0)

        stat_obj = _fetch_ds_server_json("statistics", repo_id)
        est_mean = 0.0
        group_freqs: Dict[str, int] = {}
        pool_freqs: Dict[str, int] = {}
        for col in stat_obj.get("statistics") or []:
            cname = col.get("column_name")
            cstats = col.get("column_statistics") or {}
            if cname == "est_tokens":
                est_mean = float(cstats.get("mean") or 0.0)
            elif cname == "group":
                group_freqs = {str(k): int(v) for k, v in (cstats.get("frequencies") or {}).items() if int(v or 0) > 0}
            elif cname == "pool_id":
                pool_freqs = {str(k): int(v) for k, v in (cstats.get("frequencies") or {}).items() if int(v or 0) > 0}

        if total_rows > 0 and est_mean > 0.0:
            total_tokens = int(round(total_rows * est_mean))
        else:
            total_tokens = int(round(total_bytes * 0.94558))

        if group_freqs:
            fsum = max(1, sum(group_freqs.values()))
            for g, cnt in group_freqs.items():
                pk = _map_pillar(g)
                by_pillar[pk] += int(round(total_tokens * (cnt / fsum)))
        elif total_tokens > 0:
            by_pillar["en_stem_sci_edu"] = total_tokens

        if pool_freqs:
            psum = max(1, sum(pool_freqs.values()))
            for p, cnt in pool_freqs.items():
                by_pool[p] = int(round(total_tokens * (cnt / psum)))

    return {
        "schema_version": 1,
        "repo_id": repo_id,
        "updated_utc": utc_now_iso(),
        "active_target_b": float(active_target_b),
        "total_shards": total_shards,
        "total_rows": total_rows,
        "total_tokens": sum(by_pillar.values()),
        "total_tokens_b": round(sum(by_pillar.values()) / 1e9, 4),
        "by_pillar": by_pillar,
        "by_pillar_b": {k: round(v / 1e9, 4) for k, v in by_pillar.items()},
        "by_pool": dict(sorted(by_pool.items())),
    }


def _load_pool_sources(
    *,
    pool_registry_path: Optional[Path] = None,
    pool_metadata: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Load allowlisted pools from `pool_registry_v4.py` if supplied, else `DEFAULT_PHASE1_POOL_SOURCES`."""
    if pool_registry_path is not None and pool_registry_path.is_file():
        spec_mod = importlib.util.spec_from_file_location("pool_registry_v4_ext", str(pool_registry_path))
        if spec_mod and spec_mod.loader:
            mod = importlib.util.module_from_spec(spec_mod)
            sys.modules[spec_mod.name] = mod
            sys.path.insert(0, str(pool_registry_path.parent))
            spec_mod.loader.exec_module(mod)
            out: List[Dict[str, Any]] = []
            for p in getattr(mod, "POOL_SPECS_V4", ()):
                if p.pool_id in BANNED_POOLS_V4 or p.admission_status in ("hold_for_retrain", "rejected"):
                    continue
                out.append({
                    "pool_id": p.pool_id,
                    "pillar": p.group,
                    "source_repo": p.repo,
                    "license": p.license_id,
                    "license_tier": p.license_tier,
                    "fmt": p.fmt,
                    "subpaths": list(p.subpaths or ()),
                    "lang_hint": p.lang_hint,
                    "domain_profile": p.domain_profile,
                    "format": p.format,
                    "rubric_kind": p.rubric_kind,
                    "min_char_len": p.min_char_len,
                    "min_hplt_score": p.min_hplt_score,
                    "est_keep_rate": 0.65,
                })
            if out:
                return out

    sources = [dict(s) for s in DEFAULT_PHASE1_POOL_SOURCES if s["pool_id"] not in BANNED_POOLS_V4]
    if pool_metadata and isinstance(pool_metadata.get("pools"), dict):
        pools_meta = pool_metadata["pools"]
        for s in sources:
            pm = pools_meta.get(s["pool_id"])
            if isinstance(pm, dict):
                s["pillar"] = str(pm.get("pillar") or s["pillar"])
                s["source_repo"] = str(pm.get("source_repo") or s["source_repo"])
                s["license"] = str(pm.get("license_id") or s["license"])
                s["license_tier"] = int(pm.get("license_tier") or s.get("license_tier") or 3)
                s["domain_profile"] = str(pm.get("domain_profile") or s["domain_profile"])
                s["format"] = str(pm.get("format") or s["format"])
    return sources


def _discover_upstream_shards(
    api: HfApi,
    source: Mapping[str, Any],
    *,
    max_files_per_pool: int = 8,
) -> Tuple[str, List[Tuple[str, str, int]]]:
    """Return `(revision_sha, [(subpath, file_path, size_bytes), ...])` for an upstream HF repo."""
    repo = str(source["source_repo"])
    if "+" in repo:
        repo = repo.split("+", 1)[0].strip()
    fmt = str(source.get("fmt") or "parquet")
    subpaths = list(source.get("subpaths") or [""])
    rev_sha = "main"
    try:
        info = api.repo_info(repo_id=repo, repo_type="dataset")
        rev_sha = str(getattr(info, "sha", "") or "main")
    except Exception:
        rev_sha = "main"

    discovered: List[Tuple[str, str, int]] = []
    if fmt == "hf_config":
        for sub in subpaths[:max_files_per_pool]:
            discovered.append((sub, sub, 250_000_000))
        return rev_sha, discovered

    for sub in subpaths:
        if len(discovered) >= max_files_per_pool:
            break
        try:
            if "*" in sub:
                prefix = sub.split("*", 1)[0].rstrip("/")
                tree = api.list_repo_tree(repo, repo_type="dataset", path_in_repo=prefix, recursive=True)
                matches = [
                    (sub, str(getattr(f, "path", "")), int(getattr(f, "size", 0) or 0))
                    for f in tree
                    if fnmatch.fnmatch(str(getattr(f, "path", "")), sub)
                ]
            else:
                tree = api.list_repo_tree(repo, repo_type="dataset", path_in_repo=sub, recursive=True)
                matches = [
                    (sub, str(getattr(f, "path", "")), int(getattr(f, "size", 0) or 0))
                    for f in tree
                    if str(getattr(f, "path", "")).endswith((".parquet", ".jsonl", ".jsonl.zst", ".json.gz"))
                ]
            matches.sort(key=lambda x: x[1])
            for m in matches:
                if len(discovered) >= max_files_per_pool:
                    break
                discovered.append(m)
        except Exception:
            continue

    return rev_sha, discovered


def mint_units_from_sources(
    sources: Sequence[Mapping[str, Any]],
    corpus_stats: Mapping[str, Any],
    *,
    shard_lookup_fn: Any,
    checkpoint_tier: str = "5B_p1",
    target_kept_tokens_per_unit: int = 20_000_000,
    units_per_pillar: int = 4,
    excluded_shards: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Mint balanced scan units across pillars prioritizing `#1 Bottleneck` deficit."""
    excl = excluded_shards or set()
    active_target_b = float(corpus_stats.get("active_target_b") or 5.0)
    by_pillar_b = corpus_stats.get("by_pillar_b") or {}

    by_pillar_sources: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for src in sources:
        if str(src.get("pool_id") or "") in BANNED_POOLS_V4:
            continue
        by_pillar_sources[str(src["pillar"])].append(src)

    units: List[Dict[str, Any]] = []
    next_idx = 1

    # Order pillars by live deficit ratio ascending (0% bottlenecks first!)
    ordered_pillars = sorted(
        NATE_PILLAR_SHARES.keys(),
        key=lambda p: (
            float(by_pillar_b.get(p, 0.0)) / max(1e-6, active_target_b * NATE_PILLAR_SHARES[p]),
            -NATE_PILLAR_SHARES[p],
        ),
    )

    for pillar in ordered_pillars:
        share = NATE_PILLAR_SHARES[pillar]
        target_b = active_target_b * share
        collected_b = float(by_pillar_b.get(pillar, 0.0))
        priority_w = round(max(0.0, target_b - collected_b) / max(1e-6, target_b), 4)
        pool_list = by_pillar_sources.get(pillar, [])
        if not pool_list:
            continue

        minted_for_pillar = 0
        for src in pool_list:
            if minted_for_pillar >= units_per_pillar:
                break
            rev_sha, candidates = shard_lookup_fn(src)
            keep_rate = float(src.get("est_keep_rate") or 0.65)
            for sub, sf_path, sz_bytes in candidates:
                if minted_for_pillar >= units_per_pillar:
                    break
                if sf_path in excl:
                    continue
                # Estimate raw tokens (~0.95 tok/compressed-parquet-byte) and slice stride to ~20M kept/unit
                est_raw_file = max(1_000_000, int(round(max(sz_bytes, 25_000_000) * 0.95)))
                est_kept_file = int(round(est_raw_file * keep_rate))
                stride = max(1, min(128, int(round(est_kept_file / max(1, target_kept_tokens_per_unit)))))
                offsets = range(min(stride, max(1, units_per_pillar - minted_for_pillar)))
                for off in offsets:
                    uid = f"nu_{next_idx:05d}"
                    next_idx += 1
                    est_raw = max(1_000_000, est_raw_file // stride)
                    est_kept = max(500_000, int(round(est_raw * keep_rate)))
                    units.append({
                        "unit_id": uid,
                        "pillar": pillar,
                        "pool_id": str(src["pool_id"]),
                        "source_repo": str(src["source_repo"]).split("+", 1)[0].strip(),
                        "source_revision": str(rev_sha),
                        "fmt": str(src.get("fmt") or "parquet"),
                        "subpath": str(sub),
                        "shard_files": [sf_path],
                        "row_stride": stride,
                        "row_offset": off,
                        "license": str(src["license"]),
                        "license_tier": int(src.get("license_tier") or 3),
                        "domain_profile": str(src.get("domain_profile") or "prose_en"),
                        "format": str(src.get("format") or "document"),
                        "rubric_kind": str(src.get("rubric_kind") or "pretrain"),
                        "min_char_len": int(src.get("min_char_len") or 120),
                        "min_hplt_score": float(src.get("min_hplt_score") or 0.0),
                        "lang_hint": str(src.get("lang_hint") or "eng_Latn"),
                        "est_raw_tokens": est_raw,
                        "est_keep_rate": round(keep_rate, 3),
                        "est_kept_tokens": est_kept,
                        "priority_weight": priority_w,
                        "checkpoint_tier": checkpoint_tier,
                        "status": "open",
                    })
                    minted_for_pillar += 1

    return {
        "schema_version": 1,
        "repo_id": str(corpus_stats.get("repo_id") or DEFAULT_NATE_REPO),
        "updated_utc": utc_now_iso(),
        "checkpoint_tier": checkpoint_tier,
        "summary": {
            "total_units": len(units),
            "open_units": sum(1 for u in units if u["status"] == "open"),
            "total_est_kept_tokens": sum(int(u["est_kept_tokens"]) for u in units),
            "pillars_covered": len({u["pillar"] for u in units}),
        },
        "units": units,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only minter for CORPUS_STATS.json and scan_units_manifest.json")
    ap.add_argument("--repo", type=str, default=DEFAULT_NATE_REPO)
    ap.add_argument("--out-dir", type=Path, default=Path("./nate_v3_staging"))
    ap.add_argument("--active-target-b", type=float, default=5.0)
    ap.add_argument("--checkpoint-tier", type=str, default="5B_p1")
    ap.add_argument("--units-per-pillar", type=int, default=4)
    ap.add_argument("--exact-scan", action="store_true", help="Read parquet columns for exact token totals")
    ap.add_argument("--pool-registry", type=Path, default=None, help="Optional path to pool_registry_v4.py")
    ap.add_argument("--exclude-shards-json", type=Path, default=None, help="Optional JSON list of upstream shard paths to exclude")
    args = ap.parse_args(argv)

    api = HfApi()
    stats = build_corpus_stats(api, args.repo, active_target_b=args.active_target_b, exact_scan=args.exact_scan)

    pool_meta: Dict[str, Any] = {}
    try:
        pm_fp = Path(hf_hub_download(repo_id=args.repo, repo_type="dataset", filename="POOL_METADATA.json"))
        pool_meta = json.loads(pm_fp.read_text(encoding="utf-8"))
    except Exception:
        pool_meta = {}

    sources = _load_pool_sources(pool_registry_path=args.pool_registry, pool_metadata=pool_meta)
    excl: Set[str] = set()
    if args.exclude_shards_json and args.exclude_shards_json.is_file():
        loaded = json.loads(args.exclude_shards_json.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            excl = {str(x) for x in loaded}

    cache_rev: Dict[str, Tuple[str, List[Tuple[str, str, int]]]] = {}

    def _lookup(src: Mapping[str, Any]) -> Tuple[str, List[Tuple[str, str, int]]]:
        key = f"{src['pool_id']}::{src['source_repo']}"
        if key not in cache_rev:
            cache_rev[key] = _discover_upstream_shards(api, src, max_files_per_pool=max(4, args.units_per_pillar))
        return cache_rev[key]

    manifest = mint_units_from_sources(
        sources,
        stats,
        shard_lookup_fn=_lookup,
        checkpoint_tier=args.checkpoint_tier,
        units_per_pillar=args.units_per_pillar,
        excluded_shards=excl,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stats_fp = args.out_dir / "CORPUS_STATS.json"
    mf_fp = args.out_dir / "scan_units_manifest.json"
    stats_fp.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    mf_fp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[MINT OK] stats={stats['total_tokens_b']:.4f}B ({stats['total_rows']:,} rows, {stats['total_shards']} shards) "
        f"| manifest={manifest['summary']['total_units']} units across {manifest['summary']['pillars_covered']} pillars "
        f"-> {args.out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
