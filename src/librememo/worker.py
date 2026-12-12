#!/usr/bin/env python3
"""
LibreMemo V2 Distributed Contributor Worker (Zero-Server HF PR Protocol)
========================================================================
Runs against ANY OpenAI-compatible local inference server (`vllm serve`,
`llama-server --jinja`, or `mlx_lm.server`) and contributes validated synthetic
LibreChat Memory + 28-Language Title rows to `arvedo/librememo-v2-synth-factory`.

Hard Rules Enforced:
  - NEVER passes `max_tokens`, `max_output_tokens`, `max_completion_tokens`,
    or thinking-length limits.
  - Self-balancing tier selection: high-VRAM nodes (>=40 GB) claim `longctx/`
    packages first; smaller-VRAM nodes (<=24 GB) claim `standard/` only (never
    truncating prompts).
  - Resumable every 25 rows (`--resume`); validates `meta_text_leaks == 0`,
    `gate_6a_zero_op`, expected ops, `validKeys`, and script match before PR upload.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import difflib
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download
from requests.adapters import HTTPAdapter

DEFAULT_REPO = "arvedo/librememo-v2-synth-factory"
CLAIM_TTL_SECONDS = 12 * 3600

OUT_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("request_sha256", pa.string()),
    ("pkg_id", pa.string()),
    ("tier", pa.string()),
    ("task", pa.string()),
    ("origin_group", pa.string()),
    ("sim_kind", pa.string()),
    ("language", pa.string()),
    ("schema_mode", pa.string()),
    ("reasoning_effort", pa.string()),
    ("memorization_effort", pa.string()),
    ("expected_op_kind", pa.string()),
    ("messages", pa.string()),
    ("thought", pa.string()),
    ("tool_calls", pa.string()),
    ("answer_body", pa.string()),
    ("source", pa.string()),
    ("char_len", pa.int32()),
    ("est_tokens", pa.int32()),
])

REJECTED_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("request_sha256", pa.string()),
    ("pkg_id", pa.string()),
    ("tier", pa.string()),
    ("task", pa.string()),
    ("origin_group", pa.string()),
    ("sim_kind", pa.string()),
    ("language", pa.string()),
    ("schema_mode", pa.string()),
    ("reasoning_effort", pa.string()),
    ("memorization_effort", pa.string()),
    ("expected_op_kind", pa.string()),
    ("expect_zero_op", pa.bool_()),
    ("valid_keys_json", pa.string()),
    ("existing_map_json", pa.string()),
    ("messages_json", pa.string()),
    ("tools_json", pa.string()),
    ("reject_reason", pa.string()),
    ("raw_content", pa.string()),
    ("raw_thought", pa.string()),
    ("raw_tool_calls_json", pa.string()),
    ("finish_reason", pa.string()),
    ("source", pa.string()),
    ("est_input_tokens", pa.int32()),
])

SNAKE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{1,50}$")
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_TOOL_CALLS_WRAP_RE = re.compile(r"</?tool_calls>\s*", re.DOTALL)
_HY_ARG_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)
_CLAIM_RE = re.compile(r"\[(?:CLAIM|READY)\]\s+(pkg_[SL]\d{4,5})\b")
_ANY_PKG_RE = re.compile(r"\b(pkg_[SL]\d{4,5})\b")

_TLS = threading.local()


def _get_session(pool_size: int) -> requests.Session:
    """Return a thread-local `requests.Session` sized for `pool_size` concurrent calls."""
    s = getattr(_TLS, "sess", None)
    if s is None:
        s = requests.Session()
        ad = HTTPAdapter(pool_connections=max(16, pool_size), pool_maxsize=max(32, pool_size + 16))
        s.mount("http://", ad)
        s.mount("https://", ad)
        _TLS.sess = s
    return s


def _expected_script(lang: str) -> str:
    """Map a language code to its expected Unicode script bucket."""
    lg = (lang or "en").lower()
    if lg == "zh":
        return "cjk"
    if lg == "ja":
        return "jp"
    if lg == "ko":
        return "ko"
    if lg in ("ru", "uk", "bg"):
        return "cyrillic"
    if lg == "ar":
        return "arabic"
    if lg == "hi":
        return "devanagari"
    if lg == "el":
        return "greek"
    return "latin"


def _detect_script(text: str) -> str:
    """Detect the dominant non-Latin script present in `text`, defaulting to `latin`."""
    if re.search(r"[\u3040-\u30ff]", text):
        return "jp"
    if re.search(r"[\uac00-\ud7af\u1100-\u11ff]", text):
        return "ko"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "cjk"
    if re.search(r"[\u0400-\u04ff]", text):
        return "cyrillic"
    if re.search(r"[\u0600-\u06ff]", text):
        return "arabic"
    if re.search(r"[\u0900-\u097f]", text):
        return "devanagari"
    if re.search(r"[\u0370-\u03ff]", text):
        return "greek"
    return "latin"


def validate_response_row(job: Dict[str, Any], msg: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate a single teacher model response against schema, effort, key, and script gates."""
    raw_content = (msg.get("content") or "").strip()
    thought = (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
    parsed_tcs = list(msg.get("tool_calls") or [])

    rest = raw_content
    mt = _THINK_RE.search(rest)
    if mt:
        if not thought:
            thought = mt.group(1).strip()
        rest = (rest[: mt.start()] + rest[mt.end() :]).strip()
    elif "</think>" in rest and "<think>" not in rest:
        # Prompt ended with <think> (Hy-Memory template) and server returned raw continuation
        pre_t, post_t = rest.split("</think>", 1)
        if not thought:
            thought = pre_t.strip()
        rest = post_t.strip()

    if "<think>" in rest or "</think>" in rest:
        return None, "think_tag_leak"
    if job["reasoning_effort"] == "none" and thought:
        return None, "reff_none_has_thought"
    if job["reasoning_effort"] != "none" and len(thought) < 6:
        return None, "reff_missing_thought"

    raw_items: List[Dict[str, Any]] = []
    if parsed_tcs:
        for tc in parsed_tcs:
            fn = tc.get("function") or tc
            raw_items.append({"name": fn.get("name"), "arguments": fn.get("arguments")})
    else:
        for m in _TOOL_CALL_RE.finditer(rest):
            inner = m.group(1).strip()
            if inner.startswith("{"):
                try:
                    raw_items.append(json.loads(inner))
                except Exception:
                    return None, "bad_inline_tool_json"
            elif "<arg_key>" in inner or "<tool_sep>" in inner:
                # Native HY-V3 XML format: <tool_call>fn_name<tool_sep><arg_key>k</arg_key><arg_value>v</arg_value></tool_call>
                head = inner.split("<tool_sep>", 1)[0] if "<tool_sep>" in inner else inner.split("<arg_key>", 1)[0]
                fn_name = head.strip()
                pairs = _HY_ARG_RE.findall(inner)
                args_dict = {k.strip(): v.strip() for k, v in pairs}
                raw_items.append({"name": fn_name, "arguments": args_dict})
            else:
                return None, "bad_inline_tool_call"
        rest = _TOOL_CALL_RE.sub("", rest)
        rest = _TOOL_CALLS_WRAP_RE.sub("", rest).strip()

    tcalls: List[Dict[str, Any]] = []
    if job["task"] == "librechat_title":
        if raw_items:
            return None, "title_has_tool_call"
        _TITLE_BAD_SUF_RE = re.compile(
            r"(?i)((?:[ \t]*[-–—:|/][ \t]*|[ \t]+|^)(?<!\w)("
            r"title\s+summary|title\s+request|title\s+prompt|title\s+inquiry|title\s+response"
            r"|title\s+summariz\w*|conversation\s+title|chat\s+title|session\s+title"
            r"|titel\s*zusammenfassung|titel\s*anfrage|titelanfrage"
            r"))[\s.!?:;\"'”’\])]*$"
        )
        _TITLE_META_ONLY_RE = re.compile(
            r"(?i)^(?:title\s+summariz\w*.*|title\s+(?:summary|request|only)|(?:concise|short|brief|conversation|chat)\s+title|titel\s*(?:zusammenfassung|anfrage))$"
        )
        if job["schema_mode"] == "title_struct":
            try:
                parsed = json.loads(rest)
            except Exception:
                return None, "title_bad_json"
            ttl = str(parsed.get("title") or "").strip()
            lg_out = str(parsed.get("language") or "").strip()
            if not isinstance(parsed, dict) or not (2 <= len(ttl) <= 120) or not lg_out:
                return None, "title_struct_fields"
            if _TITLE_META_ONLY_RE.match(ttl):
                return None, "title_meta_echo"
            m_suf = _TITLE_BAD_SUF_RE.search(ttl)
            if m_suf:
                ttl = ttl[: m_suf.start(1)].rstrip(" \t-–—:|/")
                if len(ttl) < 2 or _TITLE_META_ONLY_RE.match(ttl):
                    return None, "title_meta_echo"
                parsed["title"] = ttl
                rest = json.dumps(parsed, ensure_ascii=False)
            title_check_txt = ttl
        else:
            low = rest.lower()
            if not (2 <= len(rest) <= 120):
                return None, "title_bad_len"
            if any(low.startswith(p) for p in ("sure", "here is", "title:", "titel:", "título:", "titulo:", "titre:", "titolo:", "certainly", "of course")):
                return None, "title_chatty_prefix"
            if _TITLE_META_ONLY_RE.match(rest):
                return None, "title_meta_echo"
            m_suf = _TITLE_BAD_SUF_RE.search(rest)
            if m_suf:
                rest = rest[: m_suf.start(1)].rstrip(" \t-–—:|/")
                if len(rest) < 2 or _TITLE_META_ONLY_RE.match(rest):
                    return None, "title_meta_echo"
            title_check_txt = rest
        exp_sc = _expected_script(job["language"])
        got_sc = _detect_script(title_check_txt)
        if exp_sc != "latin" and not (got_sc == exp_sc or (exp_sc == "jp" and got_sc in ("jp", "cjk"))):
            return None, f"title_script_mismatch:{got_sc}!={exp_sc}"
    else:
        ex_map: Dict[str, str] = json.loads(job["existing_map_json"])
        vkeys = json.loads(job["valid_keys_json"])
        vset = set(vkeys) if vkeys else None
        seen_keys: Set[str] = set()

        for obj in raw_items:
            name = obj.get("name")
            args = obj.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    return None, "bad_tool_args_json"
            if name not in ("set_memory", "delete_memory") or not isinstance(args, dict):
                return None, "invalid_tool_name"
            key = str(args.get("key") or "").strip()
            if not key or not SNAKE_KEY_RE.match(key):
                return None, "invalid_key_format"
            if vset and key not in vset:
                return None, "validkeys_violation"
            if key in seen_keys:
                return None, "duplicate_tool_key"
            seen_keys.add(key)

            if name == "delete_memory":
                if key.lower() not in ex_map:
                    return None, "delete_nonexistent_key"
                tcalls.append({"name": "delete_memory", "arguments": {"key": key}})
            else:
                val = " ".join(str(args.get("value") or "").strip().split())
                if len(val) < 12:
                    return None, "short_set_value"
                if key.lower() in ex_map:
                    old_val = ex_map[key.lower()]
                    sim_r = difflib.SequenceMatcher(None, old_val.lower(), val.lower()).ratio()
                    echo_thresh = 0.97 if len(old_val) >= 160 else 0.92
                    if val.lower() == old_val.lower() or sim_r >= echo_thresh:
                        return None, "verbatim_echo_overwrite"
                tcalls.append({"name": "set_memory", "arguments": {"key": key, "value": val}})

        if rest != "":
            return None, "memory_nonempty_body"

        exp_kind = job["expected_op_kind"]
        has_del = any(tc["name"] == "delete_memory" for tc in tcalls)
        has_set = any(tc["name"] == "set_memory" for tc in tcalls)

        if bool(job["expect_zero_op"]) or exp_kind == "ZERO_OP" or job["memorization_effort"] == "none":
            if len(tcalls) != 0:
                return None, "gate_6a_false_positive_tool_call"
        elif exp_kind == "DELETE" and not has_del:
            return None, "missed_expected_delete"
        elif exp_kind == "DEL_PLUS_SET" and not (has_del and has_set):
            return None, "missed_expected_del_plus_set"
        elif exp_kind == "PARTIAL_DELETE_SET" and not (
            has_set and any(tc["arguments"]["key"].lower() in ex_map for tc in tcalls if tc["name"] == "set_memory")
        ):
            return None, "missed_expected_partial_delete_set"
        elif exp_kind == "TOKEN_LIMIT_EVICT":
            _strict_evict = "_evict_hard" in str(job.get("sim_kind") or "").lower()
            if not _strict_evict:
                _m_rem = re.search(r"Remaining capacity:\s*(\d+)\s*tokens", str(job.get("messages_json") or ""))
                if _m_rem and int(_m_rem.group(1)) <= 10:
                    _strict_evict = True
            if _strict_evict:
                if not (has_del and has_set):
                    return None, "missed_expected_del_plus_set_evict"
            elif not tcalls:
                return None, "missed_expected_token_limit_op"
        elif exp_kind == "SET" and not has_set:
            return None, "missed_expected_set"

    asst_msg: Dict[str, Any] = {"role": "assistant", "content": rest}
    if thought:
        asst_msg["reasoning_content"] = thought
    if tcalls:
        asst_msg["tool_calls"] = [{"type": "function", "function": tc} for tc in tcalls]

    msgs = json.loads(job["messages_json"]) + [asst_msg]
    msg_json = json.dumps(msgs, ensure_ascii=False)
    clen = len(msg_json)
    return {
        "id": job["job_id"],
        "request_sha256": job["request_sha256"],
        "pkg_id": job["pkg_id"],
        "tier": job["tier"],
        "task": job["task"],
        "origin_group": job["origin_group"],
        "sim_kind": job["sim_kind"],
        "language": job["language"],
        "schema_mode": job["schema_mode"],
        "reasoning_effort": job["reasoning_effort"],
        "memorization_effort": job["memorization_effort"],
        "expected_op_kind": job["expected_op_kind"],
        "messages": msg_json,
        "thought": thought,
        "tool_calls": json.dumps(tcalls, ensure_ascii=False),
        "answer_body": rest,
        "source": job["source"],
        "char_len": clen,
        "est_tokens": max(1, int(clen / 3.6)),
    }, None


def _extract_pr_claimed_pkgs(api: HfApi, repo_id: str, pr_num: int, title: str, main_claims: Optional[Set[str]] = None) -> Set[str]:
    """Return every pkg_id claimed by an open PR (supports both single-pkg and multi-pkg PRs)."""
    found: Set[str] = set()
    m = _CLAIM_RE.search(title or "")
    first_pkg = m.group(1) if m else None
    if first_pkg:
        found.add(first_pkg)

    is_multi = (".." in (title or "")) or ("pkgs" in (title or "").lower())
    if not is_multi:
        return found

    # 1. Fast path: read batch_pkgs from the lead claim JSON inside refs/pr/{pr_num}
    if first_pkg:
        try:
            cfp = hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=f"refs/pr/{pr_num}",
                filename=f"claims/{first_pkg}.json",
            )
            meta = json.loads(Path(cfp).read_text(encoding="utf-8"))
            bp = meta.get("batch_pkgs")
            if isinstance(bp, list) and bp:
                found.update(str(p) for p in bp if _ANY_PKG_RE.fullmatch(str(p)))
                return found
        except Exception:
            pass

    # 2. Fallback: diff claims/ tree on refs/pr/{pr_num} against main
    try:
        pr_claims = {
            Path(f.path).name[:-5]
            for f in api.list_repo_tree(repo_id, repo_type="dataset", revision=f"refs/pr/{pr_num}", path_in_repo="claims", recursive=False)
            if Path(f.path).name.startswith("pkg_") and Path(f.path).name.endswith(".json")
        }
        if main_claims is not None:
            found.update(pr_claims - main_claims)
        else:
            found.update(pr_claims)
    except Exception:
        pass

    # 3. Final fallback: expand pkg_SXXXX..pkg_SYYYY range in title if present (4 or 5 digits)
    rm = re.search(r"(pkg_([SL]))(\d{4,5})\.\.(pkg_([SL]))(\d{4,5})", title or "")
    if rm and rm.group(2) == rm.group(5):
        prefix = rm.group(1)
        lo, hi = int(rm.group(3)), int(rm.group(6))
        if 0 <= hi - lo <= 200:
            for idx in range(lo, hi + 1):
                found.add(f"{prefix}{idx:04d}")
    else:
        found.update(_ANY_PKG_RE.findall(title or ""))
    return found


def _active_claimed_pkgs(api: HfApi, repo_id: str) -> Tuple[Set[str], Set[str]]:
    """Return `(completed_pkg_ids, active_claimed_pkg_ids)` from HF submissions and open PRs."""
    done: Set[str] = set()
    claimed: Set[str] = set()
    main_claims: Optional[Set[str]] = None
    now_ts = datetime.now(timezone.utc).timestamp()

    try:
        for f in api.list_repo_tree(repo_id, repo_type="dataset", path_in_repo="submissions", recursive=True):
            name = Path(f.path).name
            if name.startswith("pkg_") and name.endswith(".parquet"):
                done.add(name[:-len(".parquet")])
    except Exception as exc:
        if "404" not in str(exc) and "Not Found" not in str(exc) and "EntryNotFound" not in type(exc).__name__:
            raise

    open_prs = list(
        api.get_repo_discussions(repo_id=repo_id, repo_type="dataset", discussion_type="pull_request", discussion_status="open")
    )
    has_multi = any((".." in (d.title or "") or "pkgs" in (d.title or "").lower()) for d in open_prs)
    if has_multi:
        try:
            main_claims = {
                Path(f.path).name[:-5]
                for f in api.list_repo_tree(repo_id, repo_type="dataset", path_in_repo="claims", recursive=False)
                if Path(f.path).name.startswith("pkg_") and Path(f.path).name.endswith(".json")
            }
        except Exception:
            main_claims = set()

    for disc in open_prs:
        title = disc.title or ""
        m = _CLAIM_RE.search(title)
        if not m:
            continue
        is_ready = "[READY]" in title
        created = getattr(disc, "created_at", None)
        age_s = (now_ts - created.timestamp()) if created else 0.0
        if is_ready or age_s < CLAIM_TTL_SECONDS:
            claimed.update(_extract_pr_claimed_pkgs(api, repo_id, disc.num, title, main_claims=main_claims))

    return done, claimed


def _claim_lock():
    """Cross-process file lock so pipelined workers on the same GPU never double-claim."""
    import contextlib

    @contextlib.contextmanager
    def _cm():
        try:
            import fcntl

            lock_fp = Path("/tmp/librememo_claim.lock")
            with lock_fp.open("a+") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            yield

    return _cm()


def _pkg_num(pkg_id: str) -> int:
    m = re.search(r"pkg_[SL](\d+)", str(pkg_id))
    return int(m.group(1)) if m else -1


def _resolve_worker_focus_state(
    focus_bands_csv: str,
    focus_share: float,
    focus_until_utc: str,
    focus_tier: str,
) -> Dict[str, Any]:
    """Check whether time-bounded wave-band/tier focus mode is active (auto-reverts after focus_until_utc)."""
    bands = {x.strip().upper() for x in (focus_bands_csv or "").split(",") if x.strip()}
    share = max(0.0, min(1.0, float(focus_share or 0.0)))
    ftier = (focus_tier or "").strip()
    until_s = (focus_until_utc or "").strip()
    expired = False
    rem_h: Optional[float] = None
    if until_s:
        try:
            iso = until_s[:-1] + "+00:00" if until_s.endswith("Z") else until_s
            until_dt = datetime.fromisoformat(iso)
            if until_dt.tzinfo is None:
                until_dt = until_dt.replace(tzinfo=timezone.utc)
            rem_s = (until_dt.astimezone(timezone.utc) - datetime.now(timezone.utc)).total_seconds()
            expired = rem_s <= 0.0
            rem_h = round(max(0.0, rem_s / 3600.0), 2)
        except Exception as exc:
            print(f"[FOCUS WARN] Could not parse --focus-until-utc='{until_s}' ({exc}); ignoring expiry.", flush=True)
    active = (not expired) and (bool(ftier) or (share > 0.0 and bool(bands)))
    return {
        "active": active,
        "expired": expired,
        "bands": bands,
        "share": share if active else 0.0,
        "focus_tier": ftier if active else "",
        "until_utc": until_s,
        "remaining_hours": rem_h,
    }


def _pick_and_claim_packages(
    api: HfApi,
    repo_id: str,
    manifest: Dict[str, Any],
    tier_pref: str,
    explicit_pkg: Optional[str],
    meta: Dict[str, Any],
    *,
    batch_packages: int = 1,
    max_pkg_avg_tokens: int = 0,
    target_std_share: float = 0.60,
    schedule_mode: str = "balanced_waves",
    avoid_longctx_loops: bool = True,
    allow_ultra_longctx: bool = False,
    batch_idx: int = 1,
    focus_bands: str = "",
    focus_share: float = 0.0,
    focus_until_utc: str = "",
    focus_tier: str = "",
    dry_run: bool = False,
) -> Tuple[List[Dict[str, Any]], Optional[int]]:
    """Select an unclaimed batch of request packages and open an atomic HF `[CLAIM]` PR."""
    with _claim_lock():
        done, claimed = _active_claimed_pkgs(api, repo_id)
        pkgs = list(manifest["packages"])

        if explicit_pkg:
            wanted = [p.strip() for p in explicit_pkg.split(",") if p.strip()]
            pkg_by_id = {p["pkg_id"]: p for p in pkgs}
            chosen_list: List[Dict[str, Any]] = []
            for wid in wanted:
                assert wid in pkg_by_id, f"Package {wid} not found in manifest"
                chosen_list.append(pkg_by_id[wid])
        else:
            # Exclude legacy < 1000 Hy-Memory-Base packages automatically
            clean_pkgs = [p for p in pkgs if _pkg_num(p["pkg_id"]) >= 1000]
            avail = [p for p in clean_pkgs if p["pkg_id"] not in done and p["pkg_id"] not in claimed]
            if max_pkg_avg_tokens > 0:
                avail = [
                    p for p in avail
                    if (int(p.get("est_input_tokens") or 0) // max(1, int(p.get("num_jobs") or 1))) <= max_pkg_avg_tokens
                ]
            std_avail = [p for p in avail if p["tier"] == "standard"]
            long_avail = [p for p in avail if p["tier"] == "longctx"]

            fstate = _resolve_worker_focus_state(focus_bands, focus_share, focus_until_utc, focus_tier)
            ultra_bands = {str(b).upper() for b in (fstate.get("bands") or [])}
            ultra_allowed = bool(allow_ultra_longctx) or (not avoid_longctx_loops) or any(b.startswith(("L25", "L35")) for b in ultra_bands)
            if not ultra_allowed:
                def _is_ultra_lc(p: Dict[str, Any]) -> bool:
                    b = _pkg_num(p["pkg_id"]) // 1000
                    avg_t = int(p.get("est_input_tokens") or 0) // max(1, int(p.get("num_jobs") or 1))
                    max_t = int(p.get("max_input_tokens") or 0)
                    return (25 <= b <= 29) or (35 <= b <= 39) or max_t > 36000 or avg_t > 36000
                long_avail = [p for p in long_avail if not _is_ultra_lc(p)]
                avail = [p for p in avail if p["tier"] != "longctx" or not _is_ultra_lc(p)]
            if fstate["expired"] and (focus_bands or focus_tier):
                print(
                    f"[FOCUS-MODE EXPIRED -> NORMAL] Window ended ({fstate['until_utc']}); "
                    f"reverted to normal tier={tier_pref} and balanced_waves.",
                    flush=True,
                )
            eff_tier_pref = fstate["focus_tier"] if (fstate["active"] and fstate["focus_tier"]) else tier_pref
            effective_tier = eff_tier_pref
            if eff_tier_pref == "balanced":
                std_done_tok = sum(int(p.get("est_input_tokens") or 0) for p in clean_pkgs if p["pkg_id"] in done and p["tier"] == "standard")
                long_done_tok = sum(int(p.get("est_input_tokens") or 0) for p in clean_pkgs if p["pkg_id"] in done and p["tier"] == "longctx")
                tot_done_tok = std_done_tok + long_done_tok
                cur_std_share = (std_done_tok / tot_done_tok) if tot_done_tok > 0 else 0.0
                if cur_std_share < target_std_share and std_avail:
                    effective_tier = "standard"
                elif long_avail:
                    effective_tier = "longctx"
                else:
                    effective_tier = "standard"
                print(
                    f"[SCHEDULER balanced] done_std={std_done_tok/1e6:.1f}M ({cur_std_share*100:.1f}% < target {target_std_share*100:.0f}%) "
                    f"done_long={long_done_tok/1e6:.1f}M -> picking tier={effective_tier}",
                    flush=True,
                )
            elif eff_tier_pref == "standard_first":
                effective_tier = "standard" if std_avail else "longctx"
            elif eff_tier_pref == "longctx_first":
                effective_tier = "longctx" if long_avail else "standard"

            if effective_tier == "standard":
                pool = std_avail
            elif effective_tier == "longctx":
                pool = long_avail
            else:
                pool = avail

            if not pool:
                print(
                    f"[QUEUE DONE] No available unclaimed packages for tier={tier_pref} "
                    f"(done={len(done)}, claimed={len(claimed)}).",
                    flush=True,
                )
                return [], None

            if pool[0]["tier"] == "longctx" and avoid_longctx_loops and max_pkg_avg_tokens == 0:
                safe_long = [
                    p for p in pool
                    if not (5 <= (_pkg_num(p["pkg_id"]) // 1000) <= 6)
                    or (int(p.get("est_input_tokens") or 0) // max(1, int(p.get("num_jobs") or 1))) <= 26000
                ]
                if safe_long:
                    pool = safe_long

            req_k = max(1, int(batch_packages))
            if pool[0]["tier"] == "longctx":
                eff_k = min(req_k, 2, len(pool))
            else:
                eff_k = min(req_k, len(pool))

            if schedule_mode == "balanced_waves":
                tier_name = pool[0]["tier"]
                band_total: Dict[int, int] = {}
                band_done: Dict[int, int] = {}
                for p in clean_pkgs:
                    if p["tier"] != tier_name:
                        continue
                    b = _pkg_num(p["pkg_id"]) // 1000
                    band_total[b] = band_total.get(b, 0) + 1
                    if p["pkg_id"] in done or p["pkg_id"] in claimed:
                        band_done[b] = band_done.get(b, 0) + 1
                by_band: Dict[int, List[Dict[str, Any]]] = {}
                for p in pool:
                    b = _pkg_num(p["pkg_id"]) // 1000
                    by_band.setdefault(b, []).append(p)
                tier_prefix = "L" if tier_name == "longctx" else "S"
                candidate_bands = sorted(by_band.keys())
                mode_tag = "wave"
                if fstate["active"] and fstate["share"] > 0.0 and fstate["bands"]:
                    foc_bands = [
                        b for b in candidate_bands
                        if f"{tier_prefix}{b}" in fstate["bands"] or str(b) in fstate["bands"]
                    ]
                    norm_bands = [b for b in candidate_bands if b not in foc_bands]
                    # Deterministic Bresenham 70/30 cadence (starts immediately on focus at batch_idx=1)
                    bi = max(1, int(batch_idx))
                    pick_focus = round(bi * fstate["share"]) > round((bi - 1) * fstate["share"])
                    if pick_focus and foc_bands:
                        candidate_bands = foc_bands
                        mode_tag = f"wave FOCUS {int(round(fstate['share']*100))}% (rem={fstate['remaining_hours']}h)"
                    elif (not pick_focus) and norm_bands:
                        candidate_bands = norm_bands
                        mode_tag = f"wave BASELINE {int(round((1.0-fstate['share'])*100))}% (rem={fstate['remaining_hours']}h)"
                chosen_band = min(
                    candidate_bands,
                    key=lambda b: (band_done.get(b, 0) / max(1, band_total.get(b, 1)), b),
                )
                band_pool = sorted(by_band[chosen_band], key=lambda p: _pkg_num(p["pkg_id"]))
                eff_k = min(eff_k, len(band_pool))
                print(
                    f"[SCHEDULER {mode_tag}] tier={tier_name} band={tier_prefix}{chosen_band}xxx "
                    f"({band_done.get(chosen_band, 0)}/{band_total.get(chosen_band, 0)} done/claimed, avail={len(band_pool)}, k={eff_k})",
                    flush=True,
                )
                if eff_k == 1:
                    chosen_list = [random.choice(band_pool[: min(8, len(band_pool))])]
                else:
                    aligned = [s for s in range(0, len(band_pool) - eff_k + 1, eff_k)][:8]
                    start = random.choice(aligned) if aligned else 0
                    chosen_list = band_pool[start : start + eff_k]
            else:
                if eff_k == 1:
                    chosen_list = [random.choice(pool[: min(8, len(pool))])]
                else:
                    tail_starts = [s for s in range(len(pool) - eff_k, -1, -eff_k)][:5]
                    start = random.choice(tail_starts) if tail_starts else 0
                    chosen_list = pool[start : start + eff_k]

        if dry_run:
            return chosen_list, None

        batch_ids = [c["pkg_id"] for c in chosen_list]
        now_iso = datetime.now(timezone.utc).isoformat()
        ops: List[CommitOperationAdd] = []
        for c in chosen_list:
            claim_obj = {
                **meta,
                "pkg_id": c["pkg_id"],
                "tier": c["tier"],
                "batch_size": len(chosen_list),
                "batch_pkgs": batch_ids,
                "claimed_at_utc": now_iso,
                "ttl_hours": CLAIM_TTL_SECONDS // 3600,
            }
            ops.append(
                CommitOperationAdd(
                    path_in_repo=f"claims/{c['pkg_id']}.json",
                    path_or_fileobj=(json.dumps(claim_obj, indent=2) + "\n").encode("utf-8"),
                )
            )

        if len(chosen_list) == 1:
            commit_msg = f"Claim {batch_ids[0]}"
            pr_title = f"[CLAIM] {batch_ids[0]} (@{meta['contributor']})"
        else:
            commit_msg = f"Claim {batch_ids[0]}..{batch_ids[-1]} ({len(chosen_list)} pkgs)"
            pr_title = f"[CLAIM] {batch_ids[0]}..{batch_ids[-1]} ({len(chosen_list)} pkgs | @{meta['contributor']})"

        pr = api.create_commit(
            repo_id=repo_id,
            repo_type="dataset",
            operations=ops,
            commit_message=commit_msg,
            create_pr=True,
        )
        pr_num: Optional[int] = None
        pr_url = getattr(pr, "pr_url", "") or ""
        m = re.search(r"/discussions/(\d+)", str(pr_url))
        if m:
            pr_num = int(m.group(1))
            api.rename_discussion(
                repo_id=repo_id,
                repo_type="dataset",
                discussion_num=pr_num,
                new_title=pr_title,
            )
        tot_jobs = sum(int(c.get("num_jobs", 0)) for c in chosen_list)
        if len(chosen_list) == 1:
            print(f"[CLAIMED] {batch_ids[0]} (tier={chosen_list[0]['tier']}, jobs={tot_jobs}) PR #{pr_num}", flush=True)
        else:
            print(
                f"[CLAIMED BATCH] {batch_ids[0]}..{batch_ids[-1]} ({len(chosen_list)} pkgs, tier={chosen_list[0]['tier']}, jobs={tot_jobs}) PR #{pr_num}",
                flush=True,
            )
        # Brief pause before releasing local lock so HF discussions index reflects the new [CLAIM]
        time.sleep(2.0)
        return chosen_list, pr_num


def _pick_and_claim_package(
    api: HfApi,
    repo_id: str,
    manifest: Dict[str, Any],
    tier_pref: str,
    explicit_pkg: Optional[str],
    meta: Dict[str, Any],
    dry_run: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[int]]:
    chosen_list, pr_num = _pick_and_claim_packages(
        api, repo_id, manifest, tier_pref, explicit_pkg, meta, batch_packages=1, dry_run=dry_run
    )
    return (chosen_list[0] if chosen_list else None), pr_num


def _build_rejected_row(job: Dict[str, Any], err: str, raw_meta: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": str(job["job_id"]),
        "request_sha256": str(job["request_sha256"]),
        "pkg_id": str(job["pkg_id"]),
        "tier": str(job["tier"]),
        "task": str(job["task"]),
        "origin_group": str(job["origin_group"]),
        "sim_kind": str(job["sim_kind"]),
        "language": str(job["language"]),
        "schema_mode": str(job["schema_mode"]),
        "reasoning_effort": str(job["reasoning_effort"]),
        "memorization_effort": str(job["memorization_effort"]),
        "expected_op_kind": str(job["expected_op_kind"]),
        "expect_zero_op": bool(job.get("expect_zero_op", False)),
        "valid_keys_json": str(job.get("valid_keys_json") or "null"),
        "existing_map_json": str(job.get("existing_map_json") or "{}"),
        "messages_json": str(job["messages_json"]),
        "tools_json": str(job.get("tools_json") or "[]"),
        "reject_reason": str(err),
        "raw_content": str(raw_meta.get("raw_content") or ""),
        "raw_thought": str(raw_meta.get("raw_thought") or ""),
        "raw_tool_calls_json": json.dumps(raw_meta.get("raw_tool_calls") or [], ensure_ascii=False),
        "finish_reason": str(raw_meta.get("finish_reason") or ""),
        "source": str(job["source"]),
        "est_input_tokens": int(job.get("est_input_tokens") or max(1, int(len(str(job["messages_json"])) / 3.6))),
    }


def _call_one(
    job: Dict[str, Any],
    api_url: str,
    model_name: str,
    api_key: str,
    workers: int,
    timeout: float,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], Dict[str, Any]]:
    sess = _get_session(workers)
    msgs = json.loads(job["messages_json"])
    tools = json.loads(job["tools_json"])
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": msgs,
        "temperature": 0.6,
        "top_p": 0.95,
        "repetition_penalty": 1.05,
        # Compliance: NEVER pass max_tokens / max_completion_tokens / thinking caps
        "chat_template_kwargs": {"reasoning_effort": job["reasoning_effort"]},
    }
    if tools:
        payload["tools"] = tools

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        resp = sess.post(api_url, json=payload, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            return None, f"http_{resp.status_code}", {}
        data = resp.json()
        choice = data["choices"][0]
        msg = choice["message"]
        raw_meta = {
            "raw_content": (msg.get("content") or ""),
            "raw_thought": (msg.get("reasoning") or msg.get("reasoning_content") or ""),
            "raw_tool_calls": list(msg.get("tool_calls") or []),
            "finish_reason": str(choice.get("finish_reason") or ""),
        }
        row, err = validate_response_row(job, msg)
        return row, err, raw_meta
    except requests.Timeout:
        return None, "http_timeout", {}
    except Exception as exc:
        return None, f"err:{type(exc).__name__}", {}


def _write_pkg_artifacts(
    state: Dict[str, Any],
    work_dir: Path,
    elapsed_s: float,
    *,
    batch_size: int = 1,
    pkg_span_s: Optional[float] = None,
) -> Tuple[Path, Path, Optional[Path], Dict[str, Any]]:
    """Write accepted, rejected, and audit artifacts for one finished package."""
    pkg_meta = state["pkg_meta"]
    pkg_id = pkg_meta["pkg_id"]
    accepted = state["accepted"]
    rejected_rows = state["rejected_rows"]
    reasons = state["reasons"]
    total_jobs = state["total_jobs"]

    out_pq = work_dir / f"{pkg_id}.parquet"
    out_audit = work_dir / f"AUDIT_{pkg_id}.json"
    out_rej_pq: Optional[Path] = None
    pa_tbl = pa.Table.from_pylist(accepted, schema=OUT_SCHEMA)
    pq.write_table(pa_tbl, out_pq, compression="zstd")
    if rejected_rows:
        out_rej_pq = work_dir / f"REJECTED_{pkg_id}.parquet"
        pq.write_table(pa.Table.from_pylist(rejected_rows, schema=REJECTED_SCHEMA), out_rej_pq, compression="zstd")

    tot_tok = sum(int(r["est_tokens"]) for r in accepted)
    zero_rows = [r for r in accepted if r["expected_op_kind"] == "ZERO_OP"]
    exec_zero_rows = [r for r in accepted if r.get("task") == "librechat_memory" and str(r.get("tool_calls") or "[]") == "[]" and str(r.get("answer_body") or "") == ""]
    blind_nat_zero_rows = [r for r in exec_zero_rows if r.get("expected_op_kind") == "NATURAL"]
    del_rows = [r for r in accepted if r["expected_op_kind"] in ("DELETE", "DEL_PLUS_SET")]
    att_ops = state.get("attempted_ops") or Counter()
    att_effs = state.get("attempted_efforts") or Counter()
    acc_ops = Counter(str(r.get("expected_op_kind") or "") for r in accepted)
    acc_effs = Counter(str(r.get("reasoning_effort") or "") for r in accepted)
    per_op_accept_pct = {
        k: round(100.0 * acc_ops.get(k, 0) / v, 1)
        for k, v in sorted(att_ops.items())
        if v > 0
    }
    per_effort_accept_pct = {
        k: round(100.0 * acc_effs.get(k, 0) / v, 1)
        for k, v in sorted(att_effs.items())
        if v > 0
    }
    audit = {
        "pkg_id": pkg_id,
        "tier": pkg_meta["tier"],
        "teacher_version": str(state.get("teacher_version") or "v2-clean-b4"),
        "total_attempted": total_jobs,
        "total_accepted": len(accepted),
        "total_rejected_saved": len(rejected_rows),
        "accept_rate_pct": round(100.0 * len(accepted) / max(1, total_jobs), 2),
        "est_tokens_total": tot_tok,
        "zero_op_purity": f"{len(zero_rows)}/{len(zero_rows)}",
        "executed_zero_op_rows": len(exec_zero_rows),
        "blind_natural_zero_op_rows": len(blind_nat_zero_rows),
        "delete_ops": len(del_rows),
        "op_counts": dict(acc_ops),
        "per_op_accept_pct": per_op_accept_pct,
        "per_effort_accept_pct": per_effort_accept_pct,
        "reject_reasons": dict(reasons),
        "elapsed_s": round(max(0.01, elapsed_s), 2),
        "batch_size": batch_size,
    }
    if pkg_span_s is not None:
        audit["pkg_span_s"] = round(max(0.01, pkg_span_s), 2)
    out_audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return out_pq, out_audit, out_rej_pq, audit


def _commit_with_retry(api: HfApi, **kwargs: Any) -> Any:
    last_exc: Optional[Exception] = None
    attempt = 0
    max_normal_attempts = 4
    max_429_attempts = 20
    while True:
        try:
            return api.create_commit(**kwargs)
        except Exception as exc:
            last_exc = exc
            err_s = str(exc)
            is_429 = ("429" in err_s) or ("Too Many Requests" in err_s) or ("rate limit" in err_s.lower())
            attempt += 1
            if is_429:
                if attempt > max_429_attempts:
                    break
                retry_after = None
                resp = getattr(exc, "response", None)
                if resp is not None:
                    ra = resp.headers.get("Retry-After")
                    if ra and str(ra).isdigit():
                        retry_after = float(ra)
                wait_s = retry_after if retry_after is not None else min(300.0, 60.0 * attempt)
                print(
                    f"  [HF 429 RATE-LIMIT RETRY {attempt}/{max_429_attempts}] {type(exc).__name__}: {err_s[:180]} (sleep {wait_s:.0f}s)",
                    flush=True,
                )
                time.sleep(wait_s)
            else:
                if attempt >= max_normal_attempts:
                    break
                wait_s = 3.0 * (2 ** (attempt - 1))
                print(
                    f"  [HF COMMIT RETRY {attempt}/{max_normal_attempts}] {type(exc).__name__}: {err_s[:180]} (sleep {wait_s:.0f}s)",
                    flush=True,
                )
                time.sleep(wait_s)
    assert last_exc is not None
    raise last_exc


def _run_package_batch(
    pkg_items: List[Tuple[Dict[str, Any], Path]],
    work_dir: Path,
    *,
    api_url: str,
    model_name: str,
    api_key: str,
    workers: int,
    limit: int,
    timeout: float,
    resume: bool,
    on_package_done: Optional[Any] = None,
    teacher_version: str = "v2-clean-b4",
) -> Dict[str, Tuple[Path, Path, Optional[Path], Dict[str, Any]]]:
    """Execute 1..K packages in a single unified ThreadPoolExecutor.

    Jobs are submitted in package-sequential FIFO order so earlier packages
    complete rapidly and trigger incremental PR commits (`on_package_done`)
    while the remaining packages keep the GPU 100% saturated across slow tails.
    `elapsed_s` per package is recorded as the exact non-overlapping wall-time
    delta since the previous package completed (summing to exact batch wall time).
    """
    states: Dict[str, Dict[str, Any]] = {}
    all_pending: List[Dict[str, Any]] = []
    batch_size = len(pkg_items)

    for pkg_meta, req_parquet in pkg_items:
        pkg_id = pkg_meta["pkg_id"]
        tbl = pq.read_table(req_parquet)
        jobs = tbl.to_pylist()
        for j in jobs:
            j["pkg_id"] = pkg_id
        if limit > 0:
            jobs = jobs[:limit]

        ckpt_jsonl = work_dir / f"{pkg_id}.ckpt.jsonl"
        done_ids: Set[str] = set()
        accepted: List[Dict[str, Any]] = []
        rejected_rows: List[Dict[str, Any]] = []
        reasons: Counter = Counter()

        if resume and ckpt_jsonl.is_file():
            with ckpt_jsonl.open("r", encoding="utf-8") as ck_in:
                for ln in ck_in:
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    reason = str(rec.get("reason") or "")
                    # Retry transient server/network failures on resume instead of caching them forever
                    if not rec.get("ok") and (reason.startswith("err:") or reason == "http_timeout" or reason.startswith("http_5")):
                        continue
                    done_ids.add(rec["job_id"])
                    if rec.get("ok") and rec.get("row"):
                        accepted.append(rec["row"])
                    elif reason:
                        reasons[reason] += 1
                        if rec.get("rejected_row"):
                            rejected_rows.append(rec["rejected_row"])

        pending = [j for j in jobs if j["job_id"] not in done_ids]
        states[pkg_id] = {
            "pkg_meta": pkg_meta,
            "total_jobs": len(jobs),
            "pending_total": len(pending),
            "done_ids": done_ids,
            "accepted": accepted,
            "rejected_rows": rejected_rows,
            "reasons": reasons,
            "attempted_ops": Counter(str(j.get("expected_op_kind") or "") for j in jobs),
            "attempted_efforts": Counter(str(j.get("reasoning_effort") or "") for j in jobs),
            "buf_lines": [],
            "done_new": 0,
            "ckpt_jsonl": ckpt_jsonl,
            "first_dispatch_t": None,
            "finalized": False,
            "teacher_version": teacher_version,
        }
        all_pending.extend(pending)

    tot_jobs_all = sum(s["total_jobs"] for s in states.values())
    tot_resumed_all = sum(len(s["done_ids"]) for s in states.values())
    if batch_size == 1:
        only_id = pkg_items[0][0]["pkg_id"]
        print(
            f"[RUN {only_id}] total={tot_jobs_all} resumed={tot_resumed_all} pending={len(all_pending)} workers={workers}",
            flush=True,
        )
    else:
        ids = [pm["pkg_id"] for pm, _ in pkg_items]
        print(
            f"[RUN BATCH {ids[0]}..{ids[-1]}] pkgs={batch_size} total={tot_jobs_all} "
            f"resumed={tot_resumed_all} pending={len(all_pending)} workers={workers}",
            flush=True,
        )

    t0 = time.perf_counter()
    prev_finish_t = t0
    results: Dict[str, Tuple[Path, Path, Optional[Path], Dict[str, Any]]] = {}

    # Finalize any already-100%-resumed packages immediately
    for pkg_meta, _ in pkg_items:
        pid = pkg_meta["pkg_id"]
        st = states[pid]
        if st["pending_total"] == 0 and not st["finalized"]:
            st["finalized"] = True
            res = _write_pkg_artifacts(st, work_dir, 0.01, batch_size=batch_size, pkg_span_s=0.01)
            results[pid] = res
            if on_package_done is not None:
                on_package_done(pid, *res)

    if not all_pending:
        return results

    lock = threading.Lock()
    batch_done_new = 0
    pkgs_finished_n = len(results)

    def _call_wrapped(job: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], Dict[str, Any]]:
        st = states[job["pkg_id"]]
        if st["first_dispatch_t"] is None:
            st["first_dispatch_t"] = time.perf_counter()
        return _call_one(job, api_url, model_name, api_key, workers, timeout)

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_call_wrapped, j): j for j in all_pending}
        for fut in cf.as_completed(futs):
            j = futs[fut]
            pid = j["pkg_id"]
            row, err, raw_meta = fut.result()
            finalize_payload = None
            with lock:
                batch_done_new += 1
                st = states[pid]
                st["done_new"] += 1
                if row is not None:
                    st["accepted"].append(row)
                    st["buf_lines"].append(json.dumps({"job_id": j["job_id"], "ok": True, "row": row}, ensure_ascii=False) + "\n")
                else:
                    err_s = err or "unknown"
                    st["reasons"][err_s] += 1
                    is_transport_err = err_s.startswith("err:") or err_s.startswith("http_")
                    if not is_transport_err:
                        rej_row = _build_rejected_row(j, err_s, raw_meta)
                        st["rejected_rows"].append(rej_row)
                        st["buf_lines"].append(
                            json.dumps({"job_id": j["job_id"], "ok": False, "reason": err_s, "rejected_row": rej_row}, ensure_ascii=False) + "\n"
                        )
                    else:
                        st["buf_lines"].append(json.dumps({"job_id": j["job_id"], "ok": False, "reason": err_s}, ensure_ascii=False) + "\n")

                pkg_done_new = st["done_new"]
                pkg_complete = (pkg_done_new == st["pending_total"])
                should_flush_pkg = (
                    pkg_done_new in (1, 5, 10)
                    or pkg_done_new % 25 == 0
                    or pkg_complete
                )
                if should_flush_pkg and st["buf_lines"]:
                    with st["ckpt_jsonl"].open("a", encoding="utf-8") as ck_fh:
                        ck_fh.writelines(st["buf_lines"])
                        ck_fh.flush()
                    st["buf_lines"].clear()

                elapsed_now = max(1e-3, time.perf_counter() - t0)
                if batch_size == 1:
                    if should_flush_pkg:
                        rate = batch_done_new / elapsed_now
                        tot_done = len(st["done_ids"]) + pkg_done_new
                        acc_pct = 100.0 * len(st["accepted"]) / max(1, tot_done)
                        top_rej = dict(st["reasons"].most_common(3)) if st["reasons"] else {}
                        print(
                            f"  [{pid}] {tot_done}/{st['total_jobs']} | acc={len(st['accepted'])} ({acc_pct:.1f}%) | "
                            f"rej_saved={len(st['rejected_rows'])} | {rate:.2f} req/s | rej={top_rej}",
                            flush=True,
                        )
                else:
                    if batch_done_new in (10, 50) or batch_done_new % 100 == 0 or pkg_complete or batch_done_new == len(all_pending):
                        rate = batch_done_new / elapsed_now
                        tot_acc_all = sum(len(s["accepted"]) for s in states.values())
                        tot_done_all = tot_resumed_all + batch_done_new
                        acc_pct = 100.0 * tot_acc_all / max(1, tot_done_all)
                        pkg_tot_done = len(st["done_ids"]) + pkg_done_new
                        print(
                            f"  [BATCH {pkgs_finished_n}/{batch_size} pkgs | {tot_done_all}/{tot_jobs_all}] "
                            f"acc={tot_acc_all} ({acc_pct:.1f}%) | {rate:.2f} req/s | latest={pid}({pkg_tot_done}/{st['total_jobs']})",
                            flush=True,
                        )

                if pkg_complete and not st["finalized"]:
                    st["finalized"] = True
                    now_t = time.perf_counter()
                    wall_delta_s = max(0.01, now_t - prev_finish_t)
                    prev_finish_t = now_t
                    span_s = max(0.01, now_t - (st["first_dispatch_t"] or t0))
                    pkgs_finished_n += 1
                    res = _write_pkg_artifacts(st, work_dir, wall_delta_s, batch_size=batch_size, pkg_span_s=span_s)
                    results[pid] = res
                    finalize_payload = (pid, res)

            if finalize_payload is not None and on_package_done is not None:
                f_pid, f_res = finalize_payload
                on_package_done(f_pid, *f_res)

    return results


def _run_package(
    pkg_meta: Dict[str, Any],
    req_parquet: Path,
    work_dir: Path,
    *,
    api_url: str,
    model_name: str,
    api_key: str,
    workers: int,
    limit: int,
    timeout: float,
    resume: bool,
) -> Tuple[Path, Path, Optional[Path], Dict[str, Any]]:
    res_map = _run_package_batch(
        [(pkg_meta, req_parquet)],
        work_dir,
        api_url=api_url,
        model_name=model_name,
        api_key=api_key,
        workers=workers,
        limit=limit,
        timeout=timeout,
        resume=resume,
    )
    return res_map[pkg_meta["pkg_id"]]


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for `librememo-contribute` (and `enrich` / `nate` subcommands)."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "enrich":
        try:
            from librememo.enricher import main as enricher_main
        except ImportError:
            from librememo_enricher import main as enricher_main  # type: ignore[no-redef]
        return enricher_main(raw_argv[1:])
    if raw_argv and raw_argv[0] == "nate":
        from librememo.nate_worker import main as nate_main

        return nate_main(raw_argv[1:])

    ap = argparse.ArgumentParser(description="LibreMemo V2 Distributed Contributor Worker")
    ap.add_argument("--repo", type=str, default=DEFAULT_REPO)
    ap.add_argument("--api-url", type=str, default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", type=str, default="hy-memory-v2-clean")
    ap.add_argument("--api-key", type=str, default="")
    ap.add_argument("--tier", choices=["balanced", "standard_first", "longctx_first", "longctx", "standard", "any"], default="standard")
    ap.add_argument("--target-std-share", type=float, default=float(os.environ.get("LM_TARGET_STD_SHARE", "0.60")), help="Target standard-tier token share when --tier balanced")
    ap.add_argument("--schedule-mode", choices=["balanced_waves", "legacy_tail"], default=os.environ.get("LM_SCHEDULE_MODE", "balanced_waves"))
    ap.add_argument("--focus-bands", type=str, default=os.environ.get("LM_FOCUS_BANDS", ""), help="Optional comma-separated high-priority wave bands (e.g. 'S1,S2,L4')")
    ap.add_argument("--focus-share", type=float, default=float(os.environ.get("LM_FOCUS_SHARE", "0.0") or "0.0"), help="Fraction of batches drawn from --focus-bands while focus window is active (e.g. 0.70; 0.0 = normal)")
    ap.add_argument("--focus-until-utc", type=str, default=os.environ.get("LM_FOCUS_UNTIL_UTC", ""), help="ISO-8601 UTC expiry after which focus mode automatically reverts to normal (e.g. 2026-12-09T17:00:00Z)")
    ap.add_argument("--focus-tier", type=str, default=os.environ.get("LM_FOCUS_TIER", ""), help="Optional temporary --tier override while focus window is active (reverts to --tier after expiry)")
    ap.add_argument("--avoid-longctx-loops", action=argparse.BooleanOptionalAction, default=(os.environ.get("LM_AVOID_LONGCTX_LOOPS", "1") != "0"), help="Deprioritize >26k L_5xxx/L_6xxx packages prone to v2-clean-b2 thinking timeouts")
    ap.add_argument("--allow-ultra-longctx", action=argparse.BooleanOptionalAction, default=(os.environ.get("LM_ALLOW_ULTRA_LONGCTX", "0") == "1"), help="Allow claiming 64k-115k ultra-LongCtx packages (L25xxx..L29xxx, L35xxx..L39xxx); requires >=131k ctx")
    ap.add_argument("--dry-run-pick", action="store_true", help="Inspect manifest + HF PRs and print selected package slice without calling inference server or opening a PR")
    ap.add_argument("--pkg", type=str, default=None, help="Explicit package ID (e.g. pkg_S0001)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-packages", type=int, default=1, help="Total maximum packages to process across all PRs")
    ap.add_argument("--batch-packages", type=int, default=1, help="Pack up to K packages into 1 single PR (amortizes slow tails & reduces PR/commit clutter; auto-capped at 2 for longctx)")
    ap.add_argument("--commit-every", type=int, default=0, help="HF upload cadence within a batch: 0 = 1 atomic commit at batch end (recommended to stay well under HF 128 commits/hr limit); N > 0 = commit every N finished packages")
    ap.add_argument("--max-pkg-avg-tokens", type=int, default=0, help="Optional filter: skip manifest packages whose avg est_input_tokens/job exceeds this limit (0 = no filter)")
    ap.add_argument("--stop-flag", type=str, default="/content/STOP_AFTER_BATCH.flag", help="If this file exists before claiming the next PR batch, exit cleanly with code 0")
    ap.add_argument("--limit", type=int, default=0, help="Limit jobs per package (for dry-run tests)")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--work-dir", type=Path, default=Path("./librememo_worker_cache"))
    ap.add_argument("--hardware", type=str, default="custom")
    ap.add_argument("--quant-format", type=str, default="unknown")
    ap.add_argument("--contributor-name", type=str, default=os.environ.get("CONTRIBUTOR_NAME", ""), help="Optional display name for CONTRIBUTORS.md credit (defaults to @hf_username)")
    ap.add_argument("--teacher-version", type=str, default=os.environ.get("LM_TEACHER_VERSION", "v2-clean-b4"), help="Teacher version tag recorded in AUDIT_*.json")
    ap.add_argument("--hf-token", type=str, default="", help="Optional Hugging Face Write token (overrides HF_TOKEN env var)")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-upload", action="store_true", help="Skip creating/updating HF Pull Requests (local dry-run)")
    ap.add_argument("--no-upload-rejected", action="store_true", help="Do not attach rejected/REJECTED_<pkg>.parquet to HF PR")
    ap.add_argument("--local-manifest", type=Path, default=None, help="Optional local factory directory for offline/dry-run test")
    args = ap.parse_args(raw_argv)

    args.work_dir.mkdir(parents=True, exist_ok=True)

    def _clean_token(raw: Optional[str]) -> Optional[str]:
        if not raw:
            return None
        t = raw.strip().strip('"').strip("'")
        low = t.lower()
        if not t or any(p in low for p in ("your_", "your ", "placeholder", "hf_xxx", "hf_your", "<token>", "paste_")):
            return None
        return t

    raw_env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    token = _clean_token(args.hf_token) or _clean_token(raw_env_tok)
    if token is None:
        try:
            from google.colab import userdata  # type: ignore
            token = _clean_token(userdata.get("HF_TOKEN"))
        except Exception:
            pass
    if raw_env_tok and not _clean_token(raw_env_tok):
        print("[WARN] Ignoring placeholder HF_TOKEN environment variable; trying saved HF login / Colab Secrets.", flush=True)
        os.environ.pop("HF_TOKEN", None)
        os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)

    api = HfApi(token=token)
    who = "dry_run_user"
    if not args.no_upload:
        try:
            who = str(api.whoami().get("name") or "contributor")
            print(f"[AUTH OK] Signed in to Hugging Face as @{who}", flush=True)
        except Exception as exc:
            print(
                "\n[AUTH ERROR] Hugging Face authentication failed (401 Unauthorized).\n"
                "  Cause: HF_TOKEN is missing, expired, or set to a placeholder string.\n"
                "  Fix:\n"
                "    1. Create a Write token at https://huggingface.co/settings/tokens (starts with hf_...)\n"
                "    2. In Colab, add it under left-sidebar Secrets (key icon) as HF_TOKEN + enable Notebook access,\n"
                "       OR run:  import os, getpass; os.environ['HF_TOKEN'] = getpass.getpass('HF token: ').strip()\n"
                "    3. Or pass --hf-token hf_... directly (or --no-upload for an offline dry-run).\n"
                f"  Details: {exc}",
                flush=True,
            )
            return 2

    # Preflight check on local OpenAI-compatible inference server BEFORE claiming any HF PR!
    if not args.dry_run_pick:
        models_url = args.api_url.rsplit("/chat/completions", 1)[0] + "/models"
        try:
            r_chk = requests.get(models_url, headers={"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}, timeout=5)
            if r_chk.status_code != 200:
                raise RuntimeError(f"HTTP {r_chk.status_code}")
        except Exception as exc:
            print(
                f"\n[SERVER ERROR] Local inference server is NOT reachable at {models_url} ({exc}).\n"
                "  librememo-contribute (librememo_worker.py) requires a running local OpenAI-compatible server\n"
                "  (llama-server, vllm serve, or mlx_lm.server). Run `librememo-detect-hw` for exact setup\n"
                "  commands, see https://github.com/Arvedo/librememo, or open notebooks/LibreMemo_V2_Colab_Worker.ipynb.\n",
                flush=True,
            )
            return 3

    if args.local_manifest:
        mf_path = args.local_manifest / "manifest.json"
        manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    else:
        mf_local = hf_hub_download(
            repo_id=args.repo,
            repo_type="dataset",
            filename="manifest.json",
            local_dir=str(args.work_dir),
            force_download=True,
        )
        manifest = json.loads(Path(mf_local).read_text(encoding="utf-8"))

    pkgs_processed = 0
    batch_idx = 0
    while pkgs_processed < args.max_packages:
        if args.stop_flag and Path(args.stop_flag).is_file():
            print(f"[GRACEFUL STOP] Found stop flag {args.stop_flag}; exiting cleanly after {pkgs_processed} packages.", flush=True)
            break

        remaining = args.max_packages - pkgs_processed
        this_batch_k = max(1, min(int(args.batch_packages), remaining))
        pkg_id_target = args.pkg if (args.pkg and batch_idx == 0) else None
        batch_idx += 1

        if args.local_manifest and not args.dry_run_pick:
            pkgs = manifest["packages"]
            if pkg_id_target:
                wanted = [p.strip() for p in pkg_id_target.split(",") if p.strip()]
                pkg_by_id = {p["pkg_id"]: p for p in pkgs}
                chosen_list = [pkg_by_id[w] for w in wanted]
            else:
                chosen_list = pkgs[pkgs_processed : pkgs_processed + this_batch_k]
            if not chosen_list:
                break
            pr_num = None
            pkg_items = [(c, args.local_manifest / c["path"]) for c in chosen_list]
        else:
            if batch_idx > 1:
                try:
                    mf_local = hf_hub_download(
                        repo_id=args.repo,
                        repo_type="dataset",
                        filename="manifest.json",
                        local_dir=str(args.work_dir),
                        force_download=True,
                    )
                    manifest = json.loads(Path(mf_local).read_text(encoding="utf-8"))
                except Exception as exc:
                    print(f"[WARN] Could not refresh manifest.json ({exc}); using cached copy.", flush=True)
            display_name = args.contributor_name.strip() or f"@{who}"
            meta = {"contributor": who, "display_name": display_name, "hardware": args.hardware, "quant_format": args.quant_format, "model": args.model}
            chosen_list, pr_num = _pick_and_claim_packages(
                api,
                args.repo,
                manifest,
                args.tier,
                pkg_id_target,
                meta,
                batch_packages=this_batch_k,
                max_pkg_avg_tokens=args.max_pkg_avg_tokens,
                target_std_share=args.target_std_share,
                schedule_mode=args.schedule_mode,
                avoid_longctx_loops=args.avoid_longctx_loops,
                allow_ultra_longctx=args.allow_ultra_longctx,
                batch_idx=batch_idx,
                focus_bands=args.focus_bands,
                focus_share=args.focus_share,
                focus_until_utc=args.focus_until_utc,
                focus_tier=args.focus_tier,
                dry_run=(args.no_upload or args.dry_run_pick),
            )
            if args.dry_run_pick:
                print(f"[DRY-RUN PICK] {[c['pkg_id'] for c in chosen_list]} (tier={chosen_list[0]['tier'] if chosen_list else None})")
                return 0
            if not chosen_list:
                break
            pkg_items = [
                (c, Path(hf_hub_download(repo_id=args.repo, repo_type="dataset", filename=c["path"], local_dir=str(args.work_dir))))
                for c in chosen_list
            ]

        uploaded_audits: Dict[str, Dict[str, Any]] = {}
        failed_audits: Dict[str, Dict[str, Any]] = {}
        pending_commit_items: List[Tuple[str, Path, Path, Optional[Path], Dict[str, Any]]] = []
        upload_errors: List[str] = []
        upload_futs: List[cf.Future] = []
        upload_ex = cf.ThreadPoolExecutor(max_workers=1)
        commit_every = max(0, int(args.commit_every))

        def _commit_pkg_chunk(
            chunk: List[Tuple[str, Path, Path, Optional[Path], Dict[str, Any]]],
            extra_del_ops: Optional[List[Any]] = None,
        ) -> None:
            ops: List[Any] = []
            for pid, out_pq, out_audit, out_rej_pq, _audit in chunk:
                ops.append(CommitOperationAdd(path_in_repo=f"submissions/{pid}.parquet", path_or_fileobj=str(out_pq)))
                ops.append(CommitOperationAdd(path_in_repo=f"audits/AUDIT_{pid}.json", path_or_fileobj=str(out_audit)))
                if out_rej_pq is not None and out_rej_pq.is_file() and not args.no_upload_rejected:
                    ops.append(
                        CommitOperationAdd(path_in_repo=f"rejected/REJECTED_{pid}.parquet", path_or_fileobj=str(out_rej_pq))
                    )
            if extra_del_ops:
                ops.extend(extra_del_ops)
            if not ops:
                return
            pids = [c[0] for c in chunk]
            tot_acc_c = sum(int(c[4]["total_accepted"]) for c in chunk)
            tot_att_c = sum(int(c[4]["total_attempted"]) for c in chunk)
            tot_tok_c = sum(int(c[4]["est_tokens_total"]) for c in chunk)
            msg = (
                f"Submit {pids[0]} ({tot_acc_c}/{tot_att_c} accepted)"
                if len(pids) == 1
                else f"Submit {len(pids)} pkgs ({pids[0]}..{pids[-1]} | {tot_acc_c}/{tot_att_c} accepted)"
            )
            _commit_with_retry(
                api,
                repo_id=args.repo,
                repo_type="dataset",
                revision=f"refs/pr/{pr_num}",
                operations=ops,
                commit_message=msg,
            )
            print(
                f"[COMMITTED PR #{pr_num}] {', '.join(pids)} ({tot_acc_c}/{tot_att_c} acc, "
                f"{tot_tok_c/1e6:.2f}M tok, {len(pids)} pkg(s) in 1 commit)",
                flush=True,
            )

        def _on_pkg_done(pid: str, out_pq: Path, out_audit: Path, out_rej_pq: Optional[Path], audit: Dict[str, Any]) -> None:
            print(f"[LOCAL AUDIT] {pid}: {json.dumps(audit)}", flush=True)
            tot_att = int(audit["total_attempted"])
            tot_acc = int(audit["total_accepted"])
            acc_pct = float(audit["accept_rate_pct"])
            min_acc_pct = 30.0 if str(pid).startswith("pkg_L") else 45.0
            http_to = int((audit.get("reject_reasons") or {}).get("http_timeout", 0))
            non_to_acc_pct = 100.0 * tot_acc / max(1, tot_att - http_to)
            timeout_rescued = (
                str(pid).startswith("pkg_L")
                and tot_acc >= 40
                and acc_pct >= 16.0
                and http_to >= 40
                and non_to_acc_pct >= 29.0
            )
            if tot_acc == 0 or (tot_att >= 20 and acc_pct < min_acc_pct and not timeout_rescued):
                failed_audits[pid] = audit
                print(
                    f"[WARN PACKAGE FAILED] Refusing to push {pid} with accept_rate={acc_pct}% "
                    f"(min={min_acc_pct}%, {tot_acc}/{tot_att}), rej={json.dumps(audit['reject_reasons'])}",
                    flush=True,
                )
                return
            uploaded_audits[pid] = audit
            if not args.no_upload and pr_num is not None:
                pending_commit_items.append((pid, out_pq, out_audit, out_rej_pq, audit))
                if commit_every > 0 and len(pending_commit_items) >= commit_every:
                    chunk = list(pending_commit_items)
                    pending_commit_items.clear()
                    upload_futs.append(upload_ex.submit(_commit_pkg_chunk, chunk))

        try:
            _run_package_batch(
                pkg_items,
                args.work_dir,
                api_url=args.api_url,
                model_name=args.model,
                api_key=args.api_key,
                workers=args.workers,
                limit=args.limit,
                timeout=args.timeout,
                resume=args.resume,
                on_package_done=_on_pkg_done,
                teacher_version=args.teacher_version,
            )
            if not args.no_upload and pr_num is not None and (pending_commit_items or (failed_audits and uploaded_audits)):
                del_ops = [CommitOperationDelete(path_in_repo=f"claims/{fpid}.json") for fpid in sorted(failed_audits)]
                chunk = list(pending_commit_items)
                pending_commit_items.clear()
                upload_futs.append(upload_ex.submit(_commit_pkg_chunk, chunk, del_ops if uploaded_audits else None))
            for uf in upload_futs:
                try:
                    uf.result()
                except Exception as exc:
                    upload_errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            upload_ex.shutdown(wait=True)

        pkgs_processed += len(chosen_list)

        if upload_errors:
            print(f"[UPLOAD ERROR] Failed PR #{pr_num} upload commits: {upload_errors}", flush=True)
            return 5

        if not uploaded_audits:
            print(
                f"\n[ABORT UPLOAD] Zero valid packages in batch ({list(failed_audits.keys())}). "
                "Check /content/server.log or your inference server configuration.",
                flush=True,
            )
            if not args.no_upload and pr_num is not None:
                try:
                    api.comment_discussion(
                        repo_id=args.repo,
                        repo_type="dataset",
                        discussion_num=pr_num,
                        comment=(
                            f"Worker aborted before `[READY]`: all `{len(chosen_list)}` claimed package(s) failed "
                            f"local quality sanity check (`{list(failed_audits.keys())}`). Closing claim so they return to the open queue."
                        ),
                    )
                    api.change_discussion_status(
                        repo_id=args.repo,
                        repo_type="dataset",
                        discussion_num=pr_num,
                        new_status="closed",
                    )
                    print(f"[CLOSED CLAIM PR #{pr_num}] Returned {len(chosen_list)} package(s) to queue.", flush=True)
                except Exception as exc:
                    print(f"[WARN] Could not close PR #{pr_num}: {exc}", flush=True)
            return 4

        if not args.no_upload and pr_num is not None:
            ok_ids = [c["pkg_id"] for c in chosen_list if c["pkg_id"] in uploaded_audits]
            tot_acc = sum(int(uploaded_audits[p]["total_accepted"]) for p in ok_ids)
            tot_att = sum(int(uploaded_audits[p]["total_attempted"]) for p in ok_ids)
            tot_tok = sum(int(uploaded_audits[p]["est_tokens_total"]) for p in ok_ids)
            if len(ok_ids) == 1:
                ready_title = f"[READY] {ok_ids[0]} (@{who} | {tot_acc}/{tot_att} acc | {tot_tok/1e6:.2f}M tok)"
            else:
                ready_title = f"[READY] {ok_ids[0]}..{ok_ids[-1]} ({len(ok_ids)} pkgs | @{who} | {tot_acc}/{tot_att} acc | {tot_tok/1e6:.2f}M tok)"
            api.rename_discussion(
                repo_id=args.repo,
                repo_type="dataset",
                discussion_num=pr_num,
                new_title=ready_title,
            )
            print(f"[UPLOADED PR #{pr_num}] Marked {ready_title}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
