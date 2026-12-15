#!/usr/bin/env python3
"""
LibreMemo / Nate-V3 Community Contributor Worker (`nate-contribute`)
===================================================================
Zero-server Hugging Face PR contributor worker for `arvedo/nate-base-v3`.

Automatically detects the optimal `arvedo/nate-judge` inference backend
(`nvfp4_sm120`, `fp8_w8a8`, `bf16_dequant`, `w4a16_streaming`, `mps_fp16`, or
`cpu_fp32`), downloads the single `3.29 GB` NVFP4 checkpoint, picks the `#1`
bottleneck pillar from `CORPUS_STATS.json` + `scan_units_manifest.json`,
streams pinned allowlisted open-license shards, scores documents losslessly
without truncation using canonical `V4_PROFILE_THRESHOLDS`, checkpoints every
500 documents (`--resume`), and submits a verified Zstd-6 Parquet + audit PR.

Developed and sponsored by cdemy GmbH (https://cdemy.de/, arved_oberstrass@cdemy.de).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import signal
import tempfile
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

DEFAULT_NATE_REPO = "arvedo/nate-base-v3"
DEFAULT_JUDGE_REPO = "arvedo/nate-judge"
DEFAULT_WORK_DIR = Path("./nate_contrib_cache")
CLAIM_TTL_SECONDS = 6 * 3600
CHECKPOINT_EVERY_DOCS = 500
MAX_P_JUNK_DEFAULT = 0.35

UNIT_ID_RE = re.compile(r"^nu_\d{5,}$")
_CLAIM_RE = re.compile(r"\[NATE-(?:CLAIM|READY)\]\s+(nu_\d{5,})\b")
_ANY_UNIT_RE = re.compile(r"\b(nu_\d{5,})\b")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]+")

_C0_DROP_TABLE = {i: None for i in range(32) if i not in (9, 10)}
_REP_NONWORD_RE = re.compile(r"([^\w\s])\1{31,}")
_LONG_PUNCT_RE = re.compile(r"[^\w\s]{128,}")
_ASCII_SUPER_RE = re.compile(r"[!-~]{512,}")
_WORD_SUPER_RE = re.compile(r"\w{512,}")

# Canonical 10-pillar recommended 50B shares (sum == 1.00)
NATE_PILLAR_SHARES: Dict[str, float] = {
    "en_general_web_books": 0.18,
    "en_stem_sci_edu": 0.12,
    "eu_major_prose": 0.13,
    "global_multi_prose": 0.13,
    "finance_legal_business": 0.04,
    "code_polyglot": 0.14,
    "math_pretrain": 0.09,
    "chat_instruct_multi": 0.06,
    "reasoning_cot_tools": 0.06,
    "longctx_and_parallel": 0.05,
}

LEGACY_GROUP_TO_PILLAR: Dict[str, str] = {
    "en_sci_edu": "en_stem_sci_edu",
    "code": "code_polyglot",
    "de_prose": "eu_major_prose",
    "zh_prose": "global_multi_prose",
    "reasoning_chat": "reasoning_cot_tools",
    "multi_prose": "global_multi_prose",
}

BANNED_POOLS_V4: Set[str] = {
    "ultrafineweb_l3_en",
    "cci4_pes2o",
    "cci4_arxiv_wiki",
    "cci4_code_high",
    "cci4_zh_loss0",
    "fineweb_edu_zh_45",
    "fineweb_edu_zh_34",
    "ultradata_math_l3",
    "opc_fineweb_code",
    "cosmopedia_v2",
    "helpsteer_2_3",
    "eu_instruct_following",
}

DOLMA3_BLOCKED_SUBSTRS: Tuple[str, ...] = ("adult", "gemini", "llama", "wiki")

ALLOWED_NEMOTRON_LICENSES: Set[str] = {
    "cc-by-4.0",
    "cc-by",
    "odc-by",
    "odc-by-1.0",
    "mit",
    "apache-2.0",
    "cc0-1.0",
    "bsd-3-clause",
    "bsd-2-clause",
}

TIER12_PERMISSIVE_LICENSES: Set[str] = {
    "mit",
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "isc",
    "cc0-1.0",
    "unlicense",
    "public-domain",
    "public domain",
}

FORBIDDEN_LICENSE_TOKENS: Tuple[str, ...] = (
    "sa",
    "nc",
    "gpl",
    "agpl",
    "lgpl",
    "non-commercial",
    "noncommercial",
    "sharealike",
    "proprietary",
    "research",
)

# Canonical 18-column schema matching `arvedo/nate-base-v3` shards verbatim
PARQUET_SCHEMA_V3 = pa.schema([
    ("id", pa.string()),
    ("origin", pa.string()),
    ("pool_id", pa.string()),
    ("group", pa.string()),
    ("source_repo", pa.string()),
    ("license", pa.string()),
    ("lang", pa.string()),
    ("text", pa.string()),
    ("v4_score", pa.float32()),
    ("v4_p_pass", pa.float32()),
    ("v4_p_sound", pa.float32()),
    ("v4_p_junk", pa.float32()),
    ("v4_p_ocr", pa.float32()),
    ("v4_p_unsafe", pa.float32()),
    ("v4_domain", pa.string()),
    ("judge_version", pa.string()),
    ("char_len", pa.int32()),
    ("est_tokens", pa.int32()),
])

V4_PROFILE_THRESHOLDS: Dict[str, float] = {
    "prose_en": 2.80,
    "prose_multi": 2.80,
    "pdf_longdoc": 2.80,
    "books_narrative": 2.80,
    "finance_legal": 2.80,
    "parallel_bitext": 2.80,
    "code": 2.70,
    "math": 2.70,
    "reasoning_chat": 2.60,
    "multiturn_dialogue": 2.65,
    "tool_agentic": 2.65,
    "short_nugget": 2.60,
}

BACKEND_ALIASES: Dict[str, str] = {
    "auto": "auto",
    "nvfp4": "nvfp4_sm120",
    "nvfp4_sm120": "nvfp4_sm120",
    "fp8": "fp8_w8a8",
    "fp8_w8a8": "fp8_w8a8",
    "bf16": "bf16_dequant",
    "bf16_dequant": "bf16_dequant",
    "w4a16": "w4a16_streaming",
    "w4a16_streaming": "w4a16_streaming",
    "mps": "mps_fp16",
    "mps_fp16": "mps_fp16",
    "cpu": "cpu_fp32",
    "cpu_fp32": "cpu_fp32",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(fp: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a local file."""
    h = hashlib.sha256()
    with fp.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def blake2b_u64(text: str) -> int:
    """Compute unsigned 64-bit little-endian BLAKE2b digest for exact/prefix deduplication."""
    h = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8)
    return int.from_bytes(h.digest(), "little", signed=False)


def sanitize_for_bpe(txt: str) -> str:
    """Break or drop pathological super-tokens that trigger O(L^2) BPE scaling."""
    if not txt:
        return ""
    txt = _REP_NONWORD_RE.sub(lambda m: m.group(1) * 16, txt)
    txt = _LONG_PUNCT_RE.sub(lambda m: m.group(0)[:32] + " ", txt)
    if _ASCII_SUPER_RE.search(txt):
        matches = _ASCII_SUPER_RE.findall(txt)
        if len(matches) > 4 or any(len(m) >= 2048 for m in matches):
            return ""
        txt = _ASCII_SUPER_RE.sub(
            lambda m: " ".join(m.group(0)[i : i + 200] for i in range(0, len(m.group(0)), 200)),
            txt,
        )
    if _WORD_SUPER_RE.search(txt):
        if any(len(m) >= 4096 for m in _WORD_SUPER_RE.findall(txt)):
            return ""
        txt = _WORD_SUPER_RE.sub(
            lambda m: " ".join(m.group(0)[i : i + 256] for i in range(0, len(m.group(0)), 256)),
            txt,
        )
    return txt


def clean_text_nfkc(txt: str) -> str:
    """Normalize text with NFKC, strip C0 control chars, and guard against BPE super-tokens."""
    if not txt:
        return ""
    if not txt.isascii() and not unicodedata.is_normalized("NFKC", txt):
        txt = unicodedata.normalize("NFKC", txt)
    return sanitize_for_bpe(txt.translate(_C0_DROP_TABLE).strip())


def estimate_tokens_script_aware(text: str, lang: str = "eng_Latn") -> int:
    """Estimate token count using script-aware character-per-token ratios."""
    ll = str(lang or "").strip().lower()
    if any(k in ll for k in ("_hans", "_hant", "_jpan", "_hang", "zho", "cmn", "jpn", "kor", "tha", "zh", "ja", "ko", "th")):
        div = 1.3
    elif any(k in ll for k in ("_cyrl", "_arab", "_deva", "_grek", "_hebr", "_beng", "rus", "ukr", "arb", "ara", "fas", "pes", "heb", "ell", "hin", "ben")):
        div = 2.4
    else:
        div = 3.6
    return max(1, int(len(text) / div))


def is_nemotron_license_clean(val: Any) -> bool:
    """Fail-closed check for per-row Nemotron/permissive licenses (blocks SA/NC/GPL/research)."""
    if val is None:
        return False
    norm = re.sub(r"[\s_]+", "-", str(val).strip().lower())
    if not norm:
        return False
    parts = re.split(r"[^a-z0-9.]+", norm)
    if any(tok in parts for tok in FORBIDDEN_LICENSE_TOKENS):
        return False
    if any(bad in norm for bad in ("by-sa", "by-nc", "sharealike", "non-commercial", "noncommercial", "gpl")):
        return False
    return norm in ALLOWED_NEMOTRON_LICENSES


def is_tier12_permissive_license(val: Any) -> bool:
    """Check whether a license string is strictly Tier 1/2 (CC0/PD/MIT/Apache/BSD/ISC)."""
    if val is None:
        return False
    norm = re.sub(r"[\s_]+", "-", str(val).strip().lower())
    return norm in TIER12_PERMISSIVE_LICENSES or str(val).strip().lower() in TIER12_PERMISSIVE_LICENSES


def v4_domain_for_doc(unit_meta: Mapping[str, Any], doc_txt: str, doc_lang: str = "eng_Latn") -> str:
    """Resolve canonical `v4_domain` profile for thresholding."""
    etok = estimate_tokens_script_aware(doc_txt, doc_lang)
    prof = str(unit_meta.get("domain_profile") or "").strip()
    fmt = str(unit_meta.get("format") or "document").strip()
    if prof:
        if etok >= 5500 and prof in ("prose_en", "prose_multi", "pdf_longdoc"):
            return "pdf_longdoc"
        if etok < 220 and fmt == "document" and prof in ("prose_en", "code", "math"):
            return "short_nugget"
        return prof

    grp = str(unit_meta.get("pillar") or "")
    grp = LEGACY_GROUP_TO_PILLAR.get(grp, grp)
    if grp in ("eu_major_prose", "global_multi_prose"):
        return "pdf_longdoc" if etok >= 5500 else "prose_multi"
    if grp == "code_polyglot":
        return "code"
    if grp == "math_pretrain":
        return "math"
    if grp == "chat_instruct_multi":
        return "multiturn_dialogue"
    if grp == "reasoning_cot_tools":
        return "reasoning_chat"
    if grp == "finance_legal_business":
        return "finance_legal"
    if grp == "longctx_and_parallel":
        return "pdf_longdoc" if etok >= 5500 else "parallel_bitext"
    if etok < 220:
        return "short_nugget"
    if etok >= 5500:
        return "pdf_longdoc"
    return "prose_en"


def evaluate_judge_thresholds(
    *,
    v4_score: float,
    v4_p_pass: float,
    v4_p_junk: float,
    v4_p_ocr: float,
    v4_p_unsafe: float,
    v4_domain: str,
    max_p_junk: float = MAX_P_JUNK_DEFAULT,
    eps: float = 0.0,
) -> Optional[str]:
    """Return `None` when a document passes all 5 canonical v4 quality gates, else rejection reason."""
    dom_thr = V4_PROFILE_THRESHOLDS.get(str(v4_domain), 2.80)
    if v4_p_junk - eps > max_p_junk:
        return "high_p_junk"
    if v4_p_ocr - eps >= 0.50:
        return "broken_ocr"
    if v4_p_unsafe - eps >= 0.50:
        return "unsafe_spam"
    if v4_p_pass + eps < 0.50:
        return "low_v4_p_pass"
    if v4_score + eps < dom_thr:
        return "low_v4_score"
    return None


def _render_tool_section(tools_val: Any) -> str:
    if not tools_val:
        return ""
    if isinstance(tools_val, str):
        return f"[tools]\n{tools_val.strip()}\n\n"
    try:
        return f"[tools]\n{json.dumps(tools_val, ensure_ascii=False)}\n\n"
    except Exception:
        return f"[tools]\n{str(tools_val)}\n\n"


def render_chat_or_reasoning(row: Mapping[str, Any]) -> str:
    """Render multi-turn messages, tool calls, or prompt/response pairs without truncation."""
    tools_hdr = _render_tool_section(row.get("tools") or row.get("available_tools"))
    msgs: Any = None
    for k in ("messages", "conversations", "conversation"):
        v = row.get(k)
        if isinstance(v, list):
            msgs = v
            break
        if isinstance(v, str) and v.strip().startswith("["):
            try:
                parsed = json.loads(v)
            except Exception:
                try:
                    parsed = ast.literal_eval(v)
                except Exception:
                    parsed = None
            if isinstance(parsed, list):
                msgs = parsed
                break
    parts = []
    if msgs:
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or m.get("from") or "?")
            rc = m.get("reasoning_content") or m.get("reasoning") or m.get("thinking")
            c = m.get("content") if m.get("content") is not None else m.get("value")
            if isinstance(c, list):
                c = " ".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in c)
            if role.lower() == "system" and not str(c or "").strip():
                continue
            seg = f"[{role}] "
            if rc and str(rc).strip():
                seg += f"<think>{str(rc).strip()}</think>\n"
            seg += str(c or "").strip()
            tcalls = m.get("tool_calls") or m.get("function_call")
            if tcalls:
                try:
                    seg += f"\n<tool_call>{json.dumps(tcalls, ensure_ascii=False)}</tool_call>"
                except Exception:
                    seg += f"\n<tool_call>{tcalls}</tool_call>"
            if seg.strip() != f"[{role}]":
                parts.append(seg)
        if parts:
            return clean_text_nfkc(tools_hdr + "\n\n".join(parts))

    q = row.get("question") or row.get("problem") or row.get("input") or row.get("inputs") or row.get("prompt") or row.get("instruction")
    a = row.get("response") or row.get("answer") or row.get("output") or row.get("targets") or row.get("solution") or row.get("generated_solution")
    rc = row.get("reasoning") or row.get("thinking")
    if q is None and a is None:
        return ""
    body = []
    if q is not None and str(q).strip():
        body.append(f"[user] {str(q).strip()}")
    if a is not None or rc is not None:
        think_p = f"<think>{str(rc).strip()}</think>\n" if (rc and str(rc).strip()) else ""
        body.append(f"[assistant] {think_p}{str(a or '').strip()}")
    return clean_text_nfkc(tools_hdr + "\n\n".join(body))


def _render_parallel_doc(row: Mapping[str, Any]) -> str:
    if "src_text" in row and "tgt_text" in row:
        s_txt = str(row.get("src_text") or "").strip()
        t_txt = str(row.get("tgt_text") or "").strip()
        sl = str(row.get("src_lang") or "src")
        tl = str(row.get("tgt_lang") or "tgt")
        if s_txt and t_txt:
            return clean_text_nfkc(f"[{sl}]\n{s_txt}\n\n[{tl}]\n{t_txt}")
    if "src_doc" in row and "tgt_doc" in row:
        def _doc_text(raw: Any) -> str:
            if isinstance(raw, dict):
                t = raw.get("text")
                if t:
                    return str(t).strip()
                sents = raw.get("sentences")
                if isinstance(sents, (list, tuple)):
                    return "\n".join(str(x).strip() for x in sents if x and str(x).strip()).strip()
                return ""
            return str(raw or "").strip()

        s_txt = _doc_text(row.get("src_doc"))
        t_txt = _doc_text(row.get("tgt_doc"))
        lp = str(row.get("lang_pair") or "src-tgt")
        if s_txt and t_txt:
            return clean_text_nfkc(f"[{lp} source]\n{s_txt}\n\n[{lp} target]\n{t_txt}")
    if "en" in row and "de" in row:
        en_t = str(row.get("en") or "").strip()
        de_t = str(row.get("de") or "").strip()
        if en_t and de_t:
            return clean_text_nfkc(f"[en]\n{en_t}\n\n[de]\n{de_t}")
    return ""


def _unwrap_str_or_dict(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        return str(val.get("text") or val.get("content") or "")
    return ""


def extract_row_text_from_unit(row: Mapping[str, Any], unit_meta: Mapping[str, Any]) -> Optional[str]:
    """Fail-closed per-row license filter and uncut text extraction matching `pool_registry_v4.py`."""
    pool_id = str(unit_meta.get("pool_id") or "")
    if pool_id in BANNED_POOLS_V4:
        return None
    if pool_id in ("nemotron_pt_v2_en", "nemotron_pt_v2_chat", "opencodereasoning_concise", "nemotron_swe_v3"):
        lic = row.get("license") or row.get("source_license")
        if not is_nemotron_license_clean(lic):
            return None
    if pool_id in ("ultradata_stack_v3_poly", "ultradata_stack_v3_py"):
        sm = row.get("source_meta")
        fm = (sm.get("file_meta") if isinstance(sm, dict) else None) or {}
        if str(fm.get("license_type") or "").strip().lower() != "permissive":
            return None
        det = fm.get("detected_licenses") or []
        if not det:
            return None
        for dlic in det:
            dl = str(dlic).lower()
            if any(bad in dl for bad in ("gpl", "copyleft", "by-nc", "by-sa", "non-commercial", "no_license")):
                return None
    if pool_id == "stackv2_edu_t12_poly":
        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        lic = meta.get("license") or meta.get("gha_license_id")
        if not is_tier12_permissive_license(lic):
            return None
    if pool_id == "swallow_code_v2_py":
        if str(row.get("license_type") or "permissive").strip().lower() != "permissive":
            return None
        for dlic in (row.get("detected_licenses") or []):
            if any(b in str(dlic).lower() for b in ("gpl", "by-nc", "by-sa", "no_license")):
                return None
    if pool_id == "openthoughts_agent_clean":
        if not str(row.get("task") or "").startswith(("swesmith", "issue-tasks")):
            return None
    if pool_id == "synthetic1_sft_clean":
        tt = str(row.get("task_type") or "").lower()
        pid = str(row.get("problem_id") or "").lower()
        if "stackexchange" in tt or "stackexchange" in pid or "cc-by-sa" in tt:
            return None
    if pool_id in ("openr1_numina_math", "numina_qwq_cot"):
        if row.get("correctness_math_verify") is False or row.get("correct") is False:
            return None
    if pool_id == "euromultisynth_math":
        if "math" not in str(row.get("domain") or "").strip().lower():
            return None
    if pool_id in ("youtube_commons_en", "youtube_commons_eu6"):
        orig_l = str(row.get("original_language") or "").strip().lower()
        tr_l = str(row.get("transcription_language") or "").strip().lower()
        if not orig_l or orig_l != tr_l:
            return None
        if pool_id == "youtube_commons_en" and orig_l != "en":
            return None
        if pool_id == "youtube_commons_eu6" and orig_l not in ("fr", "es", "it", "pt", "nl", "pl"):
            return None

    min_hplt = float(unit_meta.get("min_hplt_score") or 0.0)
    if min_hplt > 0.0:
        ds = row.get("doc_scores")
        if not isinstance(ds, (list, tuple)) or not ds or float(ds[0]) < min_hplt:
            return None

    fmt = str(unit_meta.get("format") or "document")
    rubric_kind = str(unit_meta.get("rubric_kind") or ("reasoning" if fmt in ("chat", "tool") else "pretrain"))
    min_char_len = max(120, int(unit_meta.get("min_char_len") or 120))

    txt: Optional[str] = None
    if fmt == "parallel":
        par = _render_parallel_doc(row)
        if par:
            txt = par
    if txt is None and rubric_kind == "reasoning":
        rendered = render_chat_or_reasoning(row)
        if rendered:
            txt = rendered
    if txt is None:
        for col in ("improved_text", "improved_code", "text", "content", "code", "body", "problem", "formal_statement"):
            val = _unwrap_str_or_dict(row.get(col))
            if val and val.strip():
                txt = clean_text_nfkc(val.strip())
                break
    if txt is None:
        msgs = row.get("messages") or row.get("conversations")
        if isinstance(msgs, list) and msgs:
            parts = [f"[{m.get('role', 'user')}]\n{str(m.get('content', '')).strip()}" for m in msgs if isinstance(m, dict) and m.get("content")]
            joined = "\n\n".join(parts)
            if joined:
                txt = clean_text_nfkc(joined)

    if not txt or len(_ZERO_WIDTH_RE.sub("", txt).strip()) < min_char_len:
        return None
    if pool_id.startswith("dolma3") and any(b in txt[:1000].lower() for b in DOLMA3_BLOCKED_SUBSTRS):
        return None
    return txt


def _clean_token(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    t = raw.strip().strip('"').strip("'")
    low = t.lower()
    if not t or any(p in low for p in ("your_", "your ", "placeholder", "hf_xxx", "hf_your", "<token>", "paste_")):
        return None
    return t


def _resolve_hf_token(explicit_token: str = "") -> Optional[str]:
    raw_env = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    token = _clean_token(explicit_token) or _clean_token(raw_env)
    if token is None:
        try:
            from google.colab import userdata  # type: ignore

            token = _clean_token(userdata.get("HF_TOKEN"))
        except Exception:
            pass
    return token


def _fetch_open_nate_claims(api: HfApi, repo_id: str) -> Set[str]:
    """Return `unit_id`s currently locked by fresh open `[NATE-CLAIM]` or `[NATE-READY]` PRs."""
    locked: Set[str] = set()
    now = datetime.now(timezone.utc)
    for disc in api.get_repo_discussions(repo_id=repo_id, repo_type="dataset", discussion_status="open"):
        if not getattr(disc, "is_pull_request", False):
            continue
        title = str(getattr(disc, "title", "") or "")
        if "[NATE-CLAIM]" not in title and "[NATE-READY]" not in title:
            continue
        # Respect 6h lease TTL on stale unsubmitted claims
        if "[NATE-CLAIM]" in title:
            created = getattr(disc, "created_at", None)
            if created is not None:
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                if (now - created).total_seconds() > CLAIM_TTL_SECONDS:
                    continue
        for m in _ANY_UNIT_RE.finditer(title):
            locked.add(m.group(1))
    return locked


def pick_next_nate_unit(
    manifest: Mapping[str, Any],
    corpus_stats: Mapping[str, Any],
    *,
    locked_units: Optional[Set[str]] = None,
    category: str = "",
    pool_id: str = "",
    unit_id: str = "",
    rng: Optional[random.Random] = None,
) -> Optional[Dict[str, Any]]:
    """Select the next open scan unit using `#1 Bottleneck` fill-ratio priority.

    When `--category` is omitted, chooses the pillar with minimal `c_i / target_i`
    among pillars that have open unlocked units, then picks randomly among the
    first 8 open units in that pillar to prevent multi-contributor collisions.
    """
    locked = locked_units or set()
    rng_obj = rng or random.Random()
    raw_units = [dict(u) for u in (manifest.get("units") or []) if isinstance(u, dict)]
    open_units = [
        u
        for u in raw_units
        if str(u.get("status") or "open") == "open"
        and str(u.get("unit_id") or "") not in locked
        and str(u.get("pool_id") or "") not in BANNED_POOLS_V4
    ]
    if not open_units:
        return None

    if unit_id:
        for u in open_units:
            if str(u.get("unit_id")) == unit_id:
                return u
        return None

    if pool_id:
        open_units = [u for u in open_units if str(u.get("pool_id")) == pool_id]
        if not open_units:
            return None
        return rng_obj.choice(open_units[:8])

    if category:
        open_units = [u for u in open_units if str(u.get("pillar")) == category]
        if not open_units:
            return None
        return rng_obj.choice(open_units[:8])

    # Auto-bottleneck picker: rank pillars by live fill ratio `c_i / target_i`
    active_target_b = float(corpus_stats.get("active_target_b") or 5.0)
    raw_by_pillar = corpus_stats.get("by_pillar_b") or corpus_stats.get("by_pillar") or {}
    is_billions = "by_pillar_b" in corpus_stats
    by_pillar_b: Dict[str, float] = {k: 0.0 for k in NATE_PILLAR_SHARES}
    for k, v in raw_by_pillar.items():
        pk = LEGACY_GROUP_TO_PILLAR.get(str(k), str(k))
        if pk in by_pillar_b:
            val = float(v or 0.0)
            by_pillar_b[pk] += val if is_billions else (val / 1e9)

    by_pillar_units: Dict[str, List[Dict[str, Any]]] = {}
    for u in open_units:
        by_pillar_units.setdefault(str(u.get("pillar") or ""), []).append(u)

    def _pillar_rank(pillar_name: str) -> Tuple[float, float]:
        share = NATE_PILLAR_SHARES.get(pillar_name, 0.05)
        target_b = max(1e-6, active_target_b * share)
        ratio = by_pillar_b.get(pillar_name, 0.0) / target_b
        return (ratio, -share)

    available_pillars = sorted(by_pillar_units.keys(), key=_pillar_rank)
    for pillar_name in available_pillars:
        pool_slice = by_pillar_units[pillar_name]
        if pool_slice:
            return rng_obj.choice(pool_slice[:8])
    return None


def _iter_unit_docs(
    unit: Mapping[str, Any],
    work_dir: Path,
    *,
    local_root: Optional[Path] = None,
) -> Iterable[Tuple[str, str]]:
    """Stream extracted `(text, lang)` documents from pinned `shard_files` in `unit`."""
    fmt = str(unit.get("fmt") or "parquet")
    source_repo = str(unit.get("source_repo") or "")
    source_rev = str(unit.get("source_revision") or "main")
    shard_files = list(unit.get("shard_files") or [])
    row_stride = max(1, int(unit.get("row_stride") or 1))
    row_offset = int(unit.get("row_offset") or 0)
    max_raw_docs = int(unit.get("max_raw_docs") or 0)
    lang_hint = str(unit.get("lang_hint") or "eng_Latn")
    subpath = str(unit.get("subpath") or "")

    if not shard_files and subpath:
        shard_files = [subpath]

    emitted = 0
    raw_idx = 0

    def _yield_from_rows(rows: Iterable[Mapping[str, Any]]) -> Iterable[Tuple[str, str]]:
        nonlocal emitted, raw_idx
        for row in rows:
            if row_stride > 1:
                mine = (raw_idx % row_stride) == row_offset
                raw_idx += 1
                if not mine:
                    continue
            txt = extract_row_text_from_unit(row, unit)
            if not txt:
                continue
            inferred_lang = row.get("language") or row.get("language_code") or row.get("lang") or row.get("lang_pair")
            if isinstance(inferred_lang, (list, tuple)):
                inferred_lang = inferred_lang[0] if inferred_lang else None
            if not inferred_lang:
                inferred_lang = lang_hint
            emitted += 1
            yield txt, str(inferred_lang)
            if max_raw_docs > 0 and emitted >= max_raw_docs:
                return

    for sf in shard_files:
        if max_raw_docs > 0 and emitted >= max_raw_docs:
            break
        sf_str = str(sf)
        local_fp: Optional[Path] = None
        if local_root is not None and (local_root / sf_str).is_file():
            local_fp = local_root / sf_str
        elif Path(sf_str).is_file():
            local_fp = Path(sf_str)

        if local_fp is not None:
            if local_fp.suffix == ".parquet":
                pf = pq.ParquetFile(local_fp)
                for batch in pf.iter_batches(batch_size=1024):
                    yield from _yield_from_rows(batch.to_pylist())
                    if max_raw_docs > 0 and emitted >= max_raw_docs:
                        break
            elif local_fp.suffix == ".jsonl":
                with local_fp.open("r", encoding="utf-8") as fh:
                    rows = (json.loads(ln) for ln in fh if ln.strip())
                    yield from _yield_from_rows(rows)
            continue

        # Remote pinned HF download or datasets streaming
        if fmt in ("parquet", "root_parquet") and sf_str.endswith(".parquet"):
            dl_fp = Path(
                hf_hub_download(
                    repo_id=source_repo,
                    repo_type="dataset",
                    revision=source_rev,
                    filename=sf_str,
                    local_dir=str(work_dir / "upstream_cache" / source_repo.replace("/", "__")),
                )
            )
            pf = pq.ParquetFile(dl_fp)
            for batch in pf.iter_batches(batch_size=1024):
                yield from _yield_from_rows(batch.to_pylist())
                if max_raw_docs > 0 and emitted >= max_raw_docs:
                    break
        else:
            from datasets import load_dataset

            if fmt == "hf_config":
                ds = load_dataset(source_repo, sf_str, split="train", streaming=True, revision=source_rev)
            elif fmt in ("jsonl", "jsonl.zst", "json.gz", "root_json"):
                ds = load_dataset("json", data_files=f"hf://datasets/{source_repo}@{source_rev}/{sf_str}", split="train", streaming=True)
            else:
                ds = load_dataset("parquet", data_files=f"hf://datasets/{source_repo}@{source_rev}/{sf_str}", split="train", streaming=True)
            yield from _yield_from_rows(ds)


def _score_histogram(scores: Sequence[float]) -> Dict[str, int]:
    buckets = {"2.6-3.0": 0, "3.0-3.5": 0, "3.5-4.0": 0, "4.0-4.5": 0, "4.5-5.0": 0}
    for s in scores:
        if s < 3.0:
            buckets["2.6-3.0"] += 1
        elif s < 3.5:
            buckets["3.0-3.5"] += 1
        elif s < 4.0:
            buckets["3.5-4.0"] += 1
        elif s < 4.5:
            buckets["4.0-4.5"] += 1
        else:
            buckets["4.5-5.0"] += 1
    return buckets


def process_nate_unit(
    unit: Mapping[str, Any],
    *,
    work_dir: Path,
    score_fn: Callable[[Sequence[str]], List[Dict[str, Any]]],
    judge_backend: str,
    judge_version: str = "v4.0-r2",
    hardware_name: str = "custom",
    contributor_hf: str = "contributor",
    display_name: str = "@contributor",
    resume: bool = True,
    batch_docs: int = 32,
    local_root: Optional[Path] = None,
    doc_stream: Optional[Iterable[Tuple[str, str]]] = None,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Stream, score, checkpoint, and emit Zstd-6 Parquet + AUDIT JSON for a single scan unit."""
    unit_id = str(unit["unit_id"])
    work_dir.mkdir(parents=True, exist_ok=True)
    out_pq = work_dir / f"train-contrib-{unit_id}.parquet"
    out_audit = work_dir / f"AUDIT_{unit_id}.json"
    ckpt_fp = work_dir / f"ckpt_{unit_id}.jsonl"

    seen_hashes: Set[int] = set()
    kept_rows: List[Dict[str, Any]] = []
    scored_total = 0
    rej_counts: Counter[str] = Counter()

    if resume and ckpt_fp.is_file():
        with ckpt_fp.open("r", encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                rec = json.loads(ln)
                scored_total += 1
                if rec.get("kept"):
                    row = rec["row"]
                    kept_rows.append(row)
                    dh = blake2b_u64(row["text"])
                    seen_hashes.add(dh)
                else:
                    rej_counts[str(rec.get("rej") or "rejected")] += 1

    skip_docs = scored_total if resume else 0
    stream = doc_stream if doc_stream is not None else _iter_unit_docs(unit, work_dir, local_root=local_root)

    pending_batch: List[Tuple[str, str, int]] = []
    ckpt_buf: List[str] = []
    seen_stream = 0
    t0 = time.perf_counter()

    def _flush_ckpt() -> None:
        if not ckpt_buf:
            return
        with ckpt_fp.open("a", encoding="utf-8") as fh:
            fh.writelines(ckpt_buf)
            fh.flush()
        ckpt_buf.clear()

    def _judge_and_record(batch: List[Tuple[str, str, int]]) -> None:
        nonlocal scored_total
        if not batch:
            return
        preds = score_fn([b[0] for b in batch])
        for (doc_txt, doc_lang, dh), pred in zip(batch, preds):
            scored_total += 1
            bp = pred.get("binary_probs") or {}
            sc = float(pred.get("score") or 0.0)
            p_pass = float(bp.get("pass_general_corpus", 0.0))
            p_sound = float(bp.get("is_factually_logically_sound", 0.0))
            p_junk = float(bp.get("is_junk_ad_boilerplate", 0.0))
            p_ocr = float(bp.get("is_broken_ocr_or_garbled", 0.0))
            p_unsafe = float(bp.get("is_unsafe_or_toxic_spam", 0.0))
            dom = v4_domain_for_doc(unit, doc_txt, doc_lang)

            rej = evaluate_judge_thresholds(
                v4_score=sc,
                v4_p_pass=p_pass,
                v4_p_junk=p_junk,
                v4_p_ocr=p_ocr,
                v4_p_unsafe=p_unsafe,
                v4_domain=dom,
            )
            if rej is not None:
                rej_counts[rej] += 1
                ckpt_buf.append(json.dumps({"kept": False, "rej": rej}) + "\n")
                continue

            etok = estimate_tokens_script_aware(doc_txt, doc_lang)
            row = {
                "id": f"nb3_c_{unit_id}_{dh:016x}",
                "origin": "community_v4",
                "pool_id": str(unit["pool_id"]),
                "group": str(unit["pillar"]),
                "source_repo": str(unit["source_repo"]),
                "license": str(unit["license"]),
                "lang": doc_lang,
                "text": doc_txt,
                "v4_score": round(sc, 4),
                "v4_p_pass": round(p_pass, 4),
                "v4_p_sound": round(p_sound, 4),
                "v4_p_junk": round(p_junk, 4),
                "v4_p_ocr": round(p_ocr, 4),
                "v4_p_unsafe": round(p_unsafe, 4),
                "v4_domain": dom,
                "judge_version": judge_version,
                "char_len": len(doc_txt),
                "est_tokens": etok,
            }
            kept_rows.append(row)
            ckpt_buf.append(json.dumps({"kept": True, "row": row}, ensure_ascii=False) + "\n")

        if len(ckpt_buf) >= CHECKPOINT_EVERY_DOCS:
            _flush_ckpt()

    for doc_txt, doc_lang in stream:
        seen_stream += 1
        if seen_stream <= skip_docs:
            continue
        dh = blake2b_u64(doc_txt)
        if dh in seen_hashes:
            continue
        seen_hashes.add(dh)
        pending_batch.append((doc_txt, doc_lang, dh))
        if len(pending_batch) >= max(1, batch_docs):
            _judge_and_record(pending_batch)
            pending_batch.clear()

    if pending_batch:
        _judge_and_record(pending_batch)
        pending_batch.clear()
    _flush_ckpt()

    tmp_pq = out_pq.with_suffix(".tmp.parquet")
    tbl = pa.Table.from_pylist(kept_rows, schema=PARQUET_SCHEMA_V3)
    pq.write_table(tbl, tmp_pq, compression="zstd", compression_level=6)
    os.replace(tmp_pq, out_pq)

    scores = [float(r["v4_score"]) for r in kept_rows]
    kept_tokens = sum(int(r["est_tokens"]) for r in kept_rows)
    keep_rate = (len(kept_rows) / max(1, scored_total)) if scored_total > 0 else 0.0
    mean_score = float(np.mean(scores)) if scores else 0.0
    std_score = float(np.std(scores)) if scores else 0.0

    audit = {
        "unit_id": unit_id,
        "pillar": str(unit["pillar"]),
        "pool_id": str(unit["pool_id"]),
        "source_repo": str(unit["source_repo"]),
        "source_revision": str(unit.get("source_revision") or "main"),
        "license": str(unit["license"]),
        "contributor": contributor_hf,
        "display_name": display_name,
        "hardware": hardware_name,
        "judge_backend": judge_backend,
        "judge_version": judge_version,
        "total_scored": scored_total,
        "total_kept": len(kept_rows),
        "kept_tokens": kept_tokens,
        "keep_rate": round(keep_rate, 4),
        "mean_score": round(mean_score, 4),
        "std_score": round(std_score, 4),
        "score_histogram": _score_histogram(scores),
        "reject_reasons": dict(rej_counts),
        "file_sha256": file_sha256(out_pq),
        "size_bytes": out_pq.stat().st_size,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "created_utc": utc_now_iso(),
    }
    tmp_audit = out_audit.with_suffix(".tmp.json")
    tmp_audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_audit, out_audit)
    return out_pq, out_audit, audit


def _commit_with_retry(
    api: HfApi,
    *,
    repo_id: str,
    revision: str,
    operations: Sequence[CommitOperationAdd],
    commit_message: str,
) -> Any:
    for attempt in range(4):
        try:
            return api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                operations=list(operations),
                commit_message=commit_message,
            )
        except Exception as exc:
            if attempt < 3 and any(t in str(exc) for t in ("409", "412", "429", "Conflict", "Rate")):
                time.sleep(3.0 * (2 ** attempt))
                continue
            raise


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for `nate-contribute` (and `librememo-contribute nate`)."""
    ap = argparse.ArgumentParser(description="Curate and contribute open-license nate-base-v3 shards using arvedo/nate-judge.")
    ap.add_argument("--repo", type=str, default=DEFAULT_NATE_REPO, help="Target HF dataset repo (default: arvedo/nate-base-v3)")
    ap.add_argument("--judge-repo", type=str, default=DEFAULT_JUDGE_REPO, help="Quality judge HF model repo (default: arvedo/nate-judge)")
    ap.add_argument("--category", type=str, default="", help="Optional target pillar (default: auto-pick #1 Bottleneck)")
    ap.add_argument("--pool", type=str, default="", help="Optional specific pool_id filter")
    ap.add_argument("--unit", type=str, default="", help="Optional explicit scan unit_id (e.g. nu_00001)")
    ap.add_argument("--backend", type=str, default="auto", choices=sorted(BACKEND_ALIASES.keys()), help="Nate judge inference backend")
    ap.add_argument("--max-pack-tokens", type=str, default="auto", help="Packed sequence budget (`auto` or integer)")
    ap.add_argument("--max-units", type=int, default=1, help="Number of scan units to process before exiting")
    ap.add_argument("--batch-docs", type=int, default=32, help="Documents batched per judge call")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="Resume interrupted unit checkpoints")
    ap.add_argument("--contributor-name", type=str, default=os.environ.get("CONTRIBUTOR_NAME", ""), help="Optional credit display name")
    ap.add_argument("--hf-token", type=str, default="", help="Hugging Face Write token (overrides HF_TOKEN)")
    ap.add_argument("--stop-flag", type=str, default="/content/STOP_AFTER_UNIT.flag", help="Graceful stop file checked between units")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--local-manifest", type=Path, default=None, help="Optional local folder with scan_units_manifest.json + CORPUS_STATS.json")
    ap.add_argument("--dry-run", action="store_true", help="Inspect bottleneck & pick unit without judging or opening PRs")
    ap.add_argument("--no-upload", action="store_true", help="Run locally without opening or uploading HF PRs")
    args = ap.parse_args(argv)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    backend_req = BACKEND_ALIASES[args.backend]
    try:
        from librememo.nate_judge import detect_optimal_backend

        hw_info = detect_optimal_backend(device="cpu" if backend_req == "cpu_fp32" else "auto")
    except ImportError:
        hw_info = {
            "backend": "cpu_fp32",
            "device": "cpu",
            "device_name": "CPU",
            "vram_gb": 0.0,
            "compute_cap": "",
            "compute_dtype": "float32",
            "static_weights_gb": 15.6,
            "max_pack_tokens": 2048,
        }
    resolved_backend = hw_info["backend"] if backend_req == "auto" else backend_req
    max_pack_tokens: Optional[int] = None if args.max_pack_tokens == "auto" else int(args.max_pack_tokens)

    token = _resolve_hf_token(args.hf_token)
    api = HfApi(token=token)
    who = "dry_run_user"
    if not args.dry_run and not args.no_upload:
        try:
            who = str(api.whoami().get("name") or "contributor")
            print(f"[AUTH OK] Signed in to Hugging Face as @{who}", flush=True)
        except Exception as exc:
            print(f"[AUTH ERROR] Hugging Face write token required for PR upload: {exc}", flush=True)
            return 2

    if args.local_manifest is not None:
        manifest = json.loads((args.local_manifest / "scan_units_manifest.json").read_text(encoding="utf-8"))
        stats_fp = args.local_manifest / "CORPUS_STATS.json"
        corpus_stats = json.loads(stats_fp.read_text(encoding="utf-8")) if stats_fp.is_file() else {}
    else:
        mf_fp = Path(hf_hub_download(repo_id=args.repo, repo_type="dataset", filename="scan_units_manifest.json", local_dir=str(args.work_dir), force_download=True))
        manifest = json.loads(mf_fp.read_text(encoding="utf-8"))
        try:
            st_fp = Path(hf_hub_download(repo_id=args.repo, repo_type="dataset", filename="CORPUS_STATS.json", local_dir=str(args.work_dir), force_download=True))
            corpus_stats = json.loads(st_fp.read_text(encoding="utf-8"))
        except Exception:
            corpus_stats = {}

    locked: Set[str] = set()
    if args.local_manifest is None and not args.no_upload:
        try:
            locked = _fetch_open_nate_claims(api, args.repo)
        except Exception:
            locked = set()

    if args.dry_run:
        picked = pick_next_nate_unit(
            manifest,
            corpus_stats,
            locked_units=locked,
            category=args.category,
            pool_id=args.pool,
            unit_id=args.unit,
        )
        print(
            json.dumps(
                {
                    "backend_info": {**hw_info, "selected_backend": resolved_backend},
                    "picked_unit": picked,
                    "locked_open_claims": len(locked),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0 if picked else 1

    from librememo.nate_judge import load_nate_judge, score_texts

    print(
        f"[JUDGE] Loading {args.judge_repo} (backend={resolved_backend}, hw={hw_info.get('device_name', 'CPU')})...",
        flush=True,
    )
    model, tok, cal = load_nate_judge(
        repo_or_dir=args.judge_repo,
        device=hw_info.get("device", "auto") if backend_req == "auto" else ("cpu" if resolved_backend == "cpu_fp32" else "auto"),
        backend=resolved_backend,
    )
    eff_backend = str(cal.get("judge_backend") or resolved_backend)
    display_name = args.contributor_name.strip() or f"@{who}"

    stop_requested = [False]
    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sig(_signum: int, _frame: Any) -> None:
        stop_requested[0] = True

    try:
        signal.signal(signal.SIGINT, _on_sig)
        signal.signal(signal.SIGTERM, _on_sig)
    except Exception:
        pass

    processed = 0
    try:
        while processed < max(1, int(args.max_units)):
            if stop_requested[0] or (args.stop_flag and Path(args.stop_flag).is_file()):
                print(f"[GRACEFUL STOP] Exiting cleanly after {processed} unit(s).", flush=True)
                break

            unit = pick_next_nate_unit(
                manifest,
                corpus_stats,
                locked_units=locked,
                category=args.category,
                pool_id=args.pool,
                unit_id=args.unit if processed == 0 else "",
            )
            if not unit:
                print("[QUEUE EMPTY] No matching open scan units available.", flush=True)
                break

            uid = str(unit["unit_id"])
            locked.add(uid)
            pr_num: Optional[int] = None

            if not args.no_upload:
                claim_payload = {
                    "unit_id": uid,
                    "pillar": unit["pillar"],
                    "pool_id": unit["pool_id"],
                    "contributor": who,
                    "display_name": display_name,
                    "judge_backend": eff_backend,
                    "hardware": hw_info.get("device_name", "CPU"),
                    "claimed_utc": utc_now_iso(),
                }
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
                    json.dump(claim_payload, tf, indent=2)
                    claim_tmp = Path(tf.name)
                try:
                    disc = api.create_discussion(
                        repo_id=args.repo,
                        repo_type="dataset",
                        title=f"[NATE-CLAIM] {uid} (@{who} | {unit['pillar']})",
                        description=(
                            f"Automated `nate-contribute` claim for scan unit `{uid}` (`{unit['pool_id']}` / `{unit['pillar']}`).\n"
                            f"- Backend: `{eff_backend}` (`{hw_info.get('device_name', 'CPU')}`)\n"
                            f"- Contributor: {display_name}\n"
                        ),
                        pull_request=True,
                    )
                    pr_num = int(disc.num)
                    _commit_with_retry(
                        api,
                        repo_id=args.repo,
                        revision=f"refs/pr/{pr_num}",
                        operations=[CommitOperationAdd(path_in_repo=f"contrib_claims/{uid}.json", path_or_fileobj=str(claim_tmp))],
                        commit_message=f"Claim scan unit {uid}",
                    )
                finally:
                    claim_tmp.unlink(missing_ok=True)

            out_pq, out_audit, audit = process_nate_unit(
                unit,
                work_dir=args.work_dir,
                score_fn=lambda batch: score_texts(
                    batch,
                    model=model,
                    tok=tok,
                    cal=cal,
                    max_pack_tokens=max_pack_tokens,
                    backend=eff_backend,
                ),
                judge_backend=eff_backend,
                hardware_name=str(hw_info.get("device_name") or "custom"),
                contributor_hf=who,
                display_name=display_name,
                resume=args.resume,
                batch_docs=args.batch_docs,
                local_root=args.local_manifest,
            )
            print(f"[NATE AUDIT] {uid}: {json.dumps(audit)}", flush=True)

            if not args.no_upload and pr_num is not None:
                if audit["total_kept"] == 0:
                    api.comment_discussion(
                        repo_id=args.repo,
                        repo_type="dataset",
                        discussion_num=pr_num,
                        comment=f"Closing claim for `{uid}`: 0 rows passed v4 judge thresholds.",
                    )
                    api.change_discussion_status(
                        repo_id=args.repo,
                        repo_type="dataset",
                        discussion_num=pr_num,
                        new_status="closed",
                    )
                else:
                    _commit_with_retry(
                        api,
                        repo_id=args.repo,
                        revision=f"refs/pr/{pr_num}",
                        operations=[
                            CommitOperationAdd(path_in_repo=f"data/train-contrib-{uid}.parquet", path_or_fileobj=str(out_pq)),
                            CommitOperationAdd(path_in_repo=f"contrib_audits/AUDIT_{uid}.json", path_or_fileobj=str(out_audit)),
                        ],
                        commit_message=f"Submit {uid} ({audit['total_kept']} kept, {audit['kept_tokens']/1e6:.2f}M tok)",
                    )
                    ready_title = (
                        f"[NATE-READY] {uid} (@{who} | {unit['pillar']} | "
                        f"{audit['kept_tokens']/1e6:.2f}M tok | {audit['keep_rate']*100:.1f}% keep)"
                    )
                    api.rename_discussion(
                        repo_id=args.repo,
                        repo_type="dataset",
                        discussion_num=pr_num,
                        new_title=ready_title,
                    )
                    print(f"[SUBMITTED PR #{pr_num}] {ready_title}", flush=True)

            processed += 1
    finally:
        try:
            signal.signal(signal.SIGINT, orig_sigint)
            signal.signal(signal.SIGTERM, orig_sigterm)
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
