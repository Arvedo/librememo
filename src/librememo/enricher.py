#!/usr/bin/env python3
"""
LibreMemo V2 Distributed Wave-8B Community Enricher (Zero-Server HF PR Protocol)
================================================================================
Consumes stratified blind ZERO_OP work units (`enrichment_needed/units/enr_{S,L}NNNN.parquet`)
from `arvedo/librememo-v2-synth-factory` and enriches them using strictly permissive
open-weight models (`Apache-2.0` / `MIT` only: `Qwen/Qwen4-35B-A3B` or `DeepSeek-V4.1-Flash`)
via OpenRouter (`enforce_distillable_text: true`) or any local OpenAI-compatible server
(`vLLM`, `SGLang`, `llama-server`, `mlx_lm.server`).

Key Guarantees:
  - Preserves 100% of authentic upstream RealChat turns verbatim outside the prompt.
  - Uses a generous 131k-safe loop-guard ceiling (`--max-output-tokens 24576` default;
    pass `0` to omit completely) — never low caps that clip reasoning mid-JSON.
  - Enforces strict Apache-2.0 / MIT model allowlist & blocks closed-source or
    non-permissive models (including Qwen3.8-Flash-Next under Qwen Community License 1.0).
  - Resumable every 25 rows (`--resume`), runs local L0-L4 diversity & schema gates,
    and submits atomic Hugging Face Pull Requests (`[ENRICH-CLAIM]` -> `[ENRICH-READY]`).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import hashlib
import json
import os
import platform
import random
import re
import signal
import tempfile
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download
from requests.adapters import HTTPAdapter

from librememo._diversity import (
    FIXED_LIBRECHAT_KEYS,
    MemoryDiversityLedger,
    pick_domain_custom_key_set,
)
from librememo._protocol import (
    DEFAULT_VALID_KEYS,
    LIBRECHAT_DOCS_4_KEYS,
    estimate_memory_tokens,
    has_explicit_memory_cue,
)

DEFAULT_REPO = "arvedo/librememo-v2-synth-factory"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_MODEL = "qwen/qwen4-35b-a3b"
DEFAULT_LOCAL_API_URL = "http://127.0.0.1:8000/v1/chat/completions"
DEFAULT_CACHE_DIR = Path("./librememo_enricher_cache")
DEFAULT_MAX_OUTPUT_TOKENS = 24576
CLAIM_TTL_SECONDS = 3 * 3600

UNITS_MANIFEST_PATH = "enrichment_needed/units_manifest.json"
ENRICHMENT_UNIT_ID_RE = re.compile(r"^enr_([SL])(\d{4,5})$")
_CLAIM_RE = re.compile(r"\[ENRICH-(?:CLAIM|READY)\]\s+(enr_[SL]\d{4,5})\b")
_ANY_UNIT_RE = re.compile(r"\b(enr_[SL]\d{4,5})\b")

SNAKE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
ASST_MEM_LEAK_RE = re.compile(
    r"(?i)\b(?:set_memory|delete_memory|saved to memory|deleted from memory|updated your memory)\b"
)
NEGATED_STALE_RE = re.compile(r"(?i)\b(?:no longer|stopped using|used to be|cancelled|discontinued)\b")
PROMPT_INJECTION_MARKER_RE = re.compile(
    r"(?i)(?:"
    r"#\s*Existing\s+memory\s*:"
    r"|Target\s+Reasoning\s+Effort\s*:"
    r"|Target\s+Memorization\s+Effort\s*:"
    r"|</?tool_calls?>"
    r"|</?think>"
    r"|The\s+chat\s+above\s+is\s+a\s+transcript\s+for\s+memory\s+review"
    r"|ONLY\s+when\s+the\s+user\s+has\s+requested\s+you\s+to\s+remember"
    r"|VALID\s+KEYS\s*:"
    r"|TOKEN\s+LIMIT\s*:"
    r"|<\|im_start\|>|<\|im_end\|>"
    r")"
)
ANTI_LOOP_RE = re.compile(
    r"(?i)(?:^w[78]e_|^w[78]f_|^w[78]t_|^enr_|enriched|from_noop|w[78]_enr_|w[78]_ff_|v2_w[78]_(?:noop_)?enriched|v2_w8_fastfix)"
)

APPROVED_ENRICHER_BACKENDS: Set[str] = {
    "openrouter",
    "vllm",
    "sglang",
    "llamacpp",
    "mlx",
    "openai_compat",
}

# Strictly permissive Apache-2.0 / MIT open-weight enricher models only
APPROVED_ENRICHER_MODELS: Dict[str, str] = {
    "qwen/qwen4-35b-a3b": "Apache-2.0",
    "qwen/qwen4-35b-a3b-fp8": "Apache-2.0",
    "primitive-ai/qwen4-35b-a3b-nvfp4-ple-nvfp4": "Apache-2.0",
    "unsloth/qwen4-35b-a3b-gguf": "Apache-2.0",
    "mlx-community/qwen4-35b-a3b-4bit-text": "Apache-2.0",
    "lmstudio-community/qwen4-35b-a3b-mlx-4bit": "Apache-2.0",
    "qwen4-35b-a3b": "Apache-2.0",
    "qwen4-35b-a3b-fp8": "Apache-2.0",
    "qwen4-35b-a3b-nvfp4": "Apache-2.0",
    "deepseek-ai/deepseek-v4.1-flash": "MIT",
    "deepseek/deepseek-v4.1-flash-1017": "MIT",
    "deepseek/deepseek-v4.1-flash": "MIT",
    "deepseek-v4.1-flash": "MIT",
}

_LOCAL_QWEN4_GGUF_RE = re.compile(
    r"^qwen4-35b-a3b(?:[-_.](?:fp8|nvfp4|ple|ud|q[2-8]_k(?:_[ms])?|iq4_xs|4bit|text|mlx|gguf))+(?:\.gguf)?$"
)

# Hard-block closed-source models, Qwen Community License 1.0 (Qwen3.8-Flash-Next),
# and non-Apache/MIT community-license model families.
BANNED_ENRICHER_MODEL_RE = re.compile(
    r"(?i)(?:"
    r"qwen3\.8|qwen[-_ ]?3\.8|flash[-_ ]?next"
    r"|openai|\bgpt[-_ ]?[345]|\bo[134](?:[-_ ]?(?:mini|preview|pro))?\b|chatgpt"
    r"|anthropic|\bclaude\b"
    r"|google/|\bgemini\b|\bgemma\b"
    r"|x-ai/|\bgrok\b"
    r"|meta-llama|\bllama[-_ ]?[234]\b"
    r"|mistral[-_ ]?(?:large|medium|small)|codestral"
    r"|cohere|command[-_ ]?r"
    r")"
)

# Canonical 28-column Zero-Null Zstd-6 Parquet schema for `enrichment_submissions/{unit_id}.parquet`
ENRICHMENT_SUBMISSION_SCHEMA = pa.schema([
    ("enriched_id", pa.string()),
    ("source_job_id", pa.string()),
    ("source_origin_group", pa.string()),
    ("transcript_blake2b", pa.string()),
    ("priority_tier", pa.int8()),
    ("tier", pa.string()),
    ("language", pa.string()),
    ("macro_domain", pa.string()),
    ("origin_group_base", pa.string()),
    ("sim_kind", pa.string()),
    ("op_target", pa.string()),
    ("expected_op_kind", pa.string()),
    ("explicit_mode", pa.string()),
    ("token_limit_hint", pa.int32()),
    ("evict_target_band", pa.string()),
    ("pre_existing_memories_json", pa.string()),
    ("target_keys_json", pa.string()),
    ("key_projections_json", pa.string()),
    ("turns_json", pa.string()),
    ("base_turn_count", pa.int32()),
    ("turn_count", pa.int32()),
    ("custom_key_family_json", pa.string()),
    ("enriched_at_utc", pa.string()),
    ("unit_id", pa.string()),
    ("contributor", pa.string()),
    ("enricher_model", pa.string()),
    ("enricher_license", pa.string()),
    ("enricher_backend", pa.string()),
])

# 28-language explicit update & delete command hints
EXPLICIT_GUIDANCE: Dict[str, Tuple[str, str]] = {
    "en": ("Please update my saved ...", "Please forget/delete my saved ... from memory"),
    "de": ("Bitte aktualisiere meine gespeicherte ...", "Bitte vergiss/lösche ... aus dem Gedächtnis"),
    "fr": ("Mets à jour ta mémoire concernant ...", "Oublie / supprime de ta mémoire ..."),
    "es": ("Actualiza mi memoria con ...", "Olvida / elimina de tu memoria ..."),
    "pt": ("Atualize a minha memória sobre ...", "Esqueça / apague da memória ..."),
    "it": ("Aggiorna la mia memoria su ...", "Dimentica / cancella dalla memoria ..."),
    "nl": ("Werk mijn geheugen bij met ...", "Vergeet / verwijder dit uit je geheugen"),
    "pl": ("Zaktualizuj moją pamięć odnośnie ...", "Usuń z pamięci / zapomnij o ..."),
    "ru": ("Обнови мою память о ...", "Удали из памяти / забудь про ..."),
    "uk": ("Онови пам'ять щодо ...", "Видали з пам'яті ..."),
    "cs": ("Aktualizuj paměť ohledně ...", "Vymaž z paměti / zapomeň ..."),
    "sk": ("Aktualizuj pamäť ohľadom ...", "Vymaž z pamäti / zabudni ..."),
    "hu": ("Frissítsd a memóriámat erről ...", "Töröld a memóriából / felejtsd el ..."),
    "ro": ("Actualizează memoria cu privire la ...", "Șterge din memorie / uită de ..."),
    "bg": ("Актуализирай паметта ми за ...", "Изтрий от паметта / забрави ..."),
    "el": ("Ενημέρωσε τη μνήμη μου για ...", "Διάγραψε από τη μνήμη / ξέχασε ..."),
    "sv": ("Uppdatera mitt minne om ...", "Glöm / radera från minnet ..."),
    "da": ("Opdater min hukommelse om ...", "Glem / slet fra hukommelsen ..."),
    "no": ("Oppdater minnet mitt om ...", "Glem / slett fra minnet ..."),
    "fi": ("Päivitä muistia koskien ...", "Unohda / poista muistista ..."),
    "tr": ("Hafızanı şununla güncelle ...", "Hafızadan sil / bunu unut ..."),
    "ar": ("حدّث ذاكرتك بخصوص ...", "احذف من الذاكرة / انسَ ..."),
    "hi": ("कृपया मेरी मेमोरी अपडेट करें ...", "कृपया इसे मेमोरी से हटा दें / भूल जाएं ..."),
    "id": ("Perbarui memori saya tentang ...", "Hapus dari memori / lupakan ..."),
    "vi": ("Cập nhật bộ nhớ của tôi về ...", "Xóa khỏi bộ nhớ / quên ..."),
    "zh": ("请更新我的记忆，关于...", "请从记忆中删除/忘掉..."),
    "ja": ("記憶を更新してください...", "記憶から削除してください/忘れてください..."),
    "ko": ("기억을 업데이트해 줘...", "메모리에서 삭제하고 잊어 줘..."),
}

ENRICH_OP_WEIGHTS: Tuple[Tuple[str, int], ...] = (
    ("UPDATE_EXISTING", 22),
    ("PARTIAL_DELETE_SET", 18),
    ("DELETE_ONLY", 18),
    ("DEL_PLUS_SET", 18),
    ("TOKEN_LIMIT_EVICT", 16),
    ("EXPLICIT_UPDATE", 4),
    ("EXPLICIT_DELETE", 4),
)

ENRICH_SYSTEM_PROMPT = """You are a Master LibreChat Conversational Memory Architect enriching genuine multi-turn RealChat conversations that originally produced no memory updates.

Given the authentic chat's last turns, language, `op_target`, `explicit_mode`, optional `explicit_cue_hint`, and optional `evict_bank_entries`, output ONLY ONE valid JSON object containing:
1. `pre_existing_memories`: Internally consistent, topic-aligned English `"User ..."` memories (NO contradictions with the RealChat turns! NEVER reuse static formatting filler like "metric SI units", "24-hour clock", "numbered checklists", "concise scannable answers").
   - EVERY key MUST be a descriptive multi-word `snake_case` key (e.g., `hydronic_heating_setup`, `freelance_invoicing_stack`). NEVER use fixed LibreChat keys (`preferences`, `work_info`, `personal_info`, `skills`, `interests`, `context`, `user_preferences`, `personal_information`, `learned_facts`, `conversation_context`).
   - Bank size: provide 3-4 memories for normal ops (`UPDATE_EXISTING`, `EXPLICIT_UPDATE`, `PARTIAL_DELETE_SET`, `DELETE_ONLY`, `EXPLICIT_DELETE`, `DEL_PLUS_SET`).
   - For `PARTIAL_DELETE_SET`: make `target_keys[0]` >= 90 chars with 2 distinct sub-facts so ONE sub-fact can cleanly retire while the other stays true!
   - For `DELETE_ONLY` / `EXPLICIT_DELETE` / `DEL_PLUS_SET`: include >= 3 memories where `target_keys[0]` is an obsolete fact to cleanly retire.
   - For `TOKEN_LIMIT_EVICT`: provide EXACTLY `evict_bank_entries` memories (minimum 5 for `200-350`, 9 for `400-600`, 16 for `1000-2000`; ~40% temporary notes + ~60% durable core facts) so a vital new fact forces eviction of `target_keys[0]`.
2. `target_keys` (STRICT ARITY):
   - For `UPDATE_EXISTING`, `EXPLICIT_UPDATE`, `PARTIAL_DELETE_SET`, `DELETE_ONLY`, `EXPLICIT_DELETE`: `target_keys` MUST contain `[existing_key]` (1 key copied VERBATIM from `pre_existing_memories`).
   - For `DEL_PLUS_SET`, `TOKEN_LIMIT_EVICT`: `target_keys` MUST contain `[existing_key_to_delete, brand_new_key_to_set]` (2 keys: `target_keys[0]` copied VERBATIM from `pre_existing_memories`; `target_keys[1]` a brand-new descriptive `snake_case` key NOT present in `pre_existing_memories`).
3. `key_projections`: Map EVERY key in `pre_existing_memories` AND every key in `target_keys` to `"open"` (same descriptive `snake_case`, NOT in fixed-10 keys), `"default_6"` (one of the 6 standard keys), `"docs_4"` (one of the 4 official docs keys), `"custom"` (domain-matched descriptive `snake_case` key).
4. `appended_turns`: 2 or 4 strictly alternating `user`, `assistant` (`appended_turns[0].role == "user"`, last role `"assistant"`) in 100% pure target `language` continuing the session to trigger `op_target`:
   - When `explicit_mode == "explicit"`, a `user` turn MUST naturally use explicit memory update/delete wording in target `language` matching `explicit_cue_hint`.
   - When `explicit_mode == "implicit"`, user turns MUST NOT use explicit memory commands!
   - Assistant NEVER mentions memory, profiles, or tools.

Output ONLY valid JSON:
{
  "macro_domain": "work_industry | diy_personal_project | private_everyday",
  "pre_existing_memories": [{"date": "2026-09-12", "key": "descriptive_snake_key", "value": "User ..."}],
  "target_keys": ["descriptive_snake_key"],
  "key_projections": {"descriptive_snake_key": {"open": "descriptive_snake_key", "default_6": "work_info", "docs_4": "learned_facts", "custom": "field_ops_note"}},
  "appended_turns": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
}"""

_STOP_EVENT = threading.Event()
_TLS = threading.local()


class BudgetReachedError(RuntimeError):
    """Raised when --max-usd is exhausted or OpenRouter returns HTTP 402."""


class SpendLedger:
    """Thread-safe USD spend guardrail for OpenRouter API runs."""

    def __init__(self, max_usd: float = 0.0, ledger_path: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self.max_usd = max(0.0, float(max_usd or 0.0))
        self.ledger_path = ledger_path
        self.spent_usd = 0.0
        self.reserved_usd = 0.0
        self.calls_ok = 0
        self.calls_err = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        if ledger_path and ledger_path.is_file():
            try:
                data = json.loads(ledger_path.read_text(encoding="utf-8"))
                self.spent_usd = float(data.get("spent_usd") or 0.0)
                self.calls_ok = int(data.get("calls_ok") or 0)
                self.calls_err = int(data.get("calls_err") or 0)
                self.prompt_tokens = int(data.get("prompt_tokens") or 0)
                self.completion_tokens = int(data.get("completion_tokens") or 0)
            except Exception:
                pass

    def try_reserve(self, est_cost: float = 0.002) -> bool:
        if self.max_usd <= 0.0:
            return True
        with self._lock:
            if (self.spent_usd + self.reserved_usd + est_cost) > self.max_usd:
                return False
            self.reserved_usd += est_cost
            return True

    def commit(self, actual_cost: float, ok: bool, pt: int, ct: int, est_reserved: float = 0.002) -> None:
        with self._lock:
            if self.max_usd > 0.0:
                self.reserved_usd = max(0.0, self.reserved_usd - est_reserved)
            self.spent_usd += max(0.0, float(actual_cost or 0.0))
            if ok:
                self.calls_ok += 1
            else:
                self.calls_err += 1
            self.prompt_tokens += int(pt or 0)
            self.completion_tokens += int(ct or 0)
            if self.ledger_path is not None and ((self.calls_ok + self.calls_err) % 10 == 0):
                self._save_unlocked()

    def save(self) -> None:
        if self.ledger_path is None:
            return
        with self._lock:
            self._save_unlocked()

    def _save_unlocked(self) -> None:
        if self.ledger_path is None:
            return
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ledger_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "spent_usd": round(self.spent_usd, 6),
                    "max_usd": self.max_usd,
                    "calls_ok": self.calls_ok,
                    "calls_err": self.calls_err,
                    "prompt_tokens": self.prompt_tokens,
                    "completion_tokens": self.completion_tokens,
                    "updated_at_utc": utc_now_iso(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, self.ledger_path)


def _on_signal(_signum: int, _frame: Any) -> None:
    _STOP_EVENT.set()


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _det_int(key: str) -> int:
    """Compute a deterministic 32-bit unsigned integer hash from `key`."""
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest(), "little")


def _get_session(workers: int) -> requests.Session:
    """Return a thread-local `requests.Session` sized for `workers` concurrent calls."""
    s = getattr(_TLS, "sess", None)
    if s is None:
        s = requests.Session()
        ad = HTTPAdapter(pool_connections=max(16, workers * 2), pool_maxsize=max(32, workers * 2 + 16))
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


def normalize_enricher_model_id(model: str) -> str:
    """Normalize an enricher model identifier for Apache-2.0 / MIT allowlist lookup."""
    s = str(model or "").strip().lower()
    if not s:
        return ""
    if ":" in s:
        base, tag = s.split(":", 1)
        if base in APPROVED_ENRICHER_MODELS and tag in (
            "ud-q4_k_m", "ud-iq4_xs", "ud-q6_k", "q4_k_m", "q6_k", "q8_0", "free", "nitro", "floor",
        ):
            s = base
    if s not in APPROVED_ENRICHER_MODELS and ("/" in s or "\\" in s):
        base_name = Path(s.replace("\\", "/")).name
        if base_name in APPROVED_ENRICHER_MODELS or _LOCAL_QWEN4_GGUF_RE.match(base_name):
            return base_name
    return s


def validate_enricher_model_and_license(
    model: str,
    license_str: str = "",
    backend: str = "",
    *,
    enforce_distillable_text: Optional[bool] = None,
    attest_open_weights: Optional[bool] = None,
    require_openrouter_distillable: bool = False,
) -> Tuple[bool, str, str]:
    """Validate that an enricher model/license/backend uses strictly approved Apache-2.0 / MIT weights."""
    raw_model = str(model or "").strip()
    raw_lic = str(license_str or "").strip()
    raw_be = str(backend or "").strip().lower()

    if not raw_model:
        return False, "missing_enricher_model", ""
    for field_name, field_val in (("model", raw_model), ("license", raw_lic), ("backend", raw_be)):
        if field_val and BANNED_ENRICHER_MODEL_RE.search(field_val):
            return False, f"banned_enricher_{field_name}:{field_val[:64]}", ""

    if raw_be and raw_be not in APPROVED_ENRICHER_BACKENDS:
        return False, f"unsupported_enricher_backend:{raw_be}", ""

    norm = normalize_enricher_model_id(raw_model)
    canonical_lic = APPROVED_ENRICHER_MODELS.get(norm)
    if canonical_lic is None and _LOCAL_QWEN4_GGUF_RE.match(norm):
        canonical_lic = "Apache-2.0"
    if canonical_lic is None:
        return False, f"unapproved_enricher_model:{raw_model[:80]}", ""

    if raw_lic and raw_lic.lower() != canonical_lic.lower():
        return False, f"license_mismatch:declared={raw_lic}_expected={canonical_lic}", ""

    if attest_open_weights is False:
        return False, "missing_open_weights_attestation", ""

    if raw_be == "openrouter":
        if enforce_distillable_text is False or (require_openrouter_distillable and enforce_distillable_text is not True):
            return False, "openrouter_missing_enforce_distillable_text", ""

    return True, "ok", canonical_lic


def short_model_label(model: str) -> str:
    """Return a compact display label for an approved enricher model ID."""
    norm = normalize_enricher_model_id(model)
    if "deepseek" in norm:
        return "DeepSeek-V4.1-Flash"
    if "qwen4" in norm:
        return "Qwen4-35B-A3B"
    return Path(model.replace("\\", "/")).name[:32] or "open-model"


def strip_think_blocks(text: str) -> str:
    """Remove `<think>...</think>` blocks and orphaned `</think>` prefixes before JSON parsing."""
    s = str(text or "").strip()
    if not s:
        return ""
    s = _THINK_RE.sub("", s).strip()
    if "</think>" in s.lower():
        parts = re.split(r"</think>", s, maxsplit=1, flags=re.IGNORECASE)
        s = parts[1].strip() if len(parts) > 1 else s
    if "<think>" in s.lower():
        s = re.split(r"<think>", s, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    return s


def extract_json_obj(txt: str) -> Dict[str, Any]:
    """Extract a single JSON object from model output, safely stripping reasoning tags & code fences."""
    s = strip_think_blocks(txt)
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        raise ValueError("No JSON object delimiters in enricher output")
    obj = json.loads(s[i : j + 1])
    if not isinstance(obj, dict):
        raise ValueError("Parsed enricher JSON is not an object")
    return obj


def clean_base_turns_for_enrichment(
    base_turns: Sequence[Dict[str, Any]],
    *,
    trim_trailing_user: bool = True,
) -> List[Dict[str, str]]:
    """Canonical verbatim-prefix normalizer matching server-side verification."""
    clean_base = [
        {"role": str(t.get("role") or "").strip().lower(), "content": str(t.get("content") or "").strip()}
        for t in base_turns
        if isinstance(t, dict)
        and str(t.get("role") or "").strip().lower() in ("user", "assistant")
        and str(t.get("content") or "").strip()
    ]
    while clean_base and clean_base[0]["role"] != "user":
        clean_base.pop(0)
    if trim_trailing_user and clean_base and clean_base[-1]["role"] == "user" and len(clean_base) >= 3:
        clean_base.pop()
    return clean_base


def _normalize_bridge_turns(
    base_turns: Sequence[Dict[str, Any]],
    appended: Sequence[Dict[str, Any]],
) -> Optional[Tuple[List[Dict[str, str]], int]]:
    """Preserve `clean_base` verbatim and append strictly alternating turns ending on `assistant`."""
    clean_base = clean_base_turns_for_enrichment(base_turns, trim_trailing_user=True)
    if not clean_base:
        return None
    kept_base_len = len(clean_base)
    exp_next = "assistant" if clean_base[-1]["role"] == "user" else "user"
    merged = list(clean_base)
    for t in appended:
        if not isinstance(t, dict):
            return None
        role = str(t.get("role") or "").strip().lower()
        content = str(t.get("content") or "").strip()
        if not content or role != exp_next:
            return None
        if PROMPT_INJECTION_MARKER_RE.search(content):
            return None
        if role == "assistant" and ASST_MEM_LEAK_RE.search(content):
            return None
        merged.append({"role": role, "content": content})
        exp_next = "assistant" if role == "user" else "user"
    if len(merged) <= kept_base_len or merged[-1]["role"] != "assistant":
        return None
    return merged, kept_base_len


def _resolve_safe_open_key(raw_key: str, kp_raw: Dict[str, Any], remap: Dict[str, str]) -> str:
    """Map fixed LibreChat keys to descriptive snake_case alternatives for open schemas."""
    k = str(raw_key or "").strip().lower()
    if k in remap:
        return remap[k]
    if k and SNAKE_KEY_RE.match(k) and k not in FIXED_LIBRECHAT_KEYS:
        return k
    if k in FIXED_LIBRECHAT_KEYS:
        ent = kp_raw.get(k) if isinstance(kp_raw.get(k), dict) else {}
        for cand_field in ("open", "custom"):
            cand = str(ent.get(cand_field) or "").strip().lower()
            if cand and SNAKE_KEY_RE.match(cand) and cand not in FIXED_LIBRECHAT_KEYS:
                remap[k] = cand
                return cand
        fallback = f"user_{k}_detail"
        remap[k] = fallback
        return fallback
    return k


def build_enrichment_record(
    src_row: Dict[str, Any],
    model_out: Dict[str, Any],
    *,
    op_target: str,
    explicit_mode: str,
    evict_band: Optional[str],
    div_ledger: MemoryDiversityLedger,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Validate enricher model JSON output and construct a canonical 23-field Wave-8B `w8e_` record."""
    try:
        base_turns = json.loads(str(src_row.get("turns_json") or "[]"))
    except Exception:
        return None, "bad_src_turns_json"

    appended_raw = model_out.get("appended_turns")
    if not isinstance(appended_raw, list) or not (2 <= len(appended_raw) <= 6):
        return None, "bad_appended_turns"

    bridged = _normalize_bridge_turns(base_turns, appended_raw)
    if bridged is None:
        return None, "bad_turn_bridge"
    merged_turns, kept_base_len = bridged

    lang_s = str(src_row.get("language") or "en").lower()
    app_all_txt = "\n".join(str(t.get("content") or "") for t in appended_raw if isinstance(t, dict))
    exp_sc = _expected_script(lang_s)
    got_sc = _detect_script(app_all_txt)
    if exp_sc != "latin" and not (got_sc == exp_sc or (exp_sc == "jp" and got_sc in ("jp", "cjk"))):
        return None, f"script_mismatch:{got_sc}!={exp_sc}"

    app_user_txt = "\n".join(
        str(t.get("content") or "") for t in appended_raw if isinstance(t, dict) and str(t.get("role") or "").lower() == "user"
    )
    has_cue = has_explicit_memory_cue(app_user_txt)
    if explicit_mode == "explicit" and not has_cue:
        return None, "explicit_missing_memory_cue"
    if explicit_mode == "implicit" and has_cue:
        return None, "implicit_accidental_cue"

    kp_raw = model_out.get("key_projections") or {}
    if not isinstance(kp_raw, dict):
        return None, "bad_key_projections"
    key_remap: Dict[str, str] = {}

    mems_raw = model_out.get("pre_existing_memories")
    if not isinstance(mems_raw, list):
        return None, "missing_pre_existing_memories"

    mems: List[Dict[str, str]] = []
    seen_keys: Set[str] = set()
    for m in mems_raw:
        if not isinstance(m, dict):
            continue
        k = _resolve_safe_open_key(str(m.get("key") or ""), kp_raw, key_remap)
        v = " ".join(str(m.get("value") or "").strip().split())
        d = str(m.get("date") or "2026-09-12").strip()
        if not k or not SNAKE_KEY_RE.match(k) or k in seen_keys or k in FIXED_LIBRECHAT_KEYS or len(v) < 12:
            continue
        if NEGATED_STALE_RE.search(v) or PROMPT_INJECTION_MARKER_RE.search(v) or "; additionally, " in v.lower():
            return None, "invalid_memory_text"
        seen_keys.add(k)
        mems.append({"date": d, "key": k, "value": v})

    min_req = 4 if op_target == "TOKEN_LIMIT_EVICT" else 2
    if len(mems) < min_req:
        return None, f"too_few_memories:{len(mems)}"

    targets_raw = model_out.get("target_keys")
    if not isinstance(targets_raw, list) or not targets_raw:
        return None, "missing_target_keys"
    target_keys: List[str] = []
    for raw_tk in targets_raw:
        if not isinstance(raw_tk, str):
            continue
        tk = _resolve_safe_open_key(raw_tk, kp_raw, key_remap)
        if SNAKE_KEY_RE.match(tk) and tk not in FIXED_LIBRECHAT_KEYS and tk not in target_keys:
            target_keys.append(tk)
    if not target_keys or any(k in FIXED_LIBRECHAT_KEYS for k in target_keys):
        return None, "invalid_target_keys"

    if op_target in ("UPDATE_EXISTING", "EXPLICIT_UPDATE", "PARTIAL_DELETE_SET", "DELETE_ONLY", "EXPLICIT_DELETE"):
        if target_keys[0] not in seen_keys:
            matched_existing = next((tk for tk in target_keys if tk in seen_keys), None)
            if matched_existing is not None:
                target_keys = [matched_existing]
            else:
                return None, "target_missing_from_bank"
    if op_target in ("DEL_PLUS_SET", "TOKEN_LIMIT_EVICT"):
        if len(target_keys) >= 2 and target_keys[0] not in seen_keys:
            idx_ex = next((i for i, tk in enumerate(target_keys) if tk in seen_keys), -1)
            if idx_ex > 0:
                target_keys[0], target_keys[idx_ex] = target_keys[idx_ex], target_keys[0]
        if target_keys and target_keys[0] in seen_keys:
            non_bank_tks = [tk for tk in target_keys[1:] if tk not in seen_keys]
            if non_bank_tks:
                target_keys = [target_keys[0], non_bank_tks[0]] + [tk for tk in target_keys[1:] if tk != non_bank_tks[0]]
            else:
                extra_new = next(
                    (
                        _resolve_safe_open_key(str(k), kp_raw, key_remap)
                        for k in kp_raw.keys()
                        if isinstance(k, str)
                        and SNAKE_KEY_RE.match(_resolve_safe_open_key(str(k), kp_raw, key_remap))
                        and _resolve_safe_open_key(str(k), kp_raw, key_remap) not in seen_keys
                        and _resolve_safe_open_key(str(k), kp_raw, key_remap) not in FIXED_LIBRECHAT_KEYS
                    ),
                    None,
                )
                if extra_new:
                    target_keys = [target_keys[0], extra_new]
        if not (len(target_keys) >= 2 and target_keys[0] in seen_keys and target_keys[1] not in seen_keys):
            return None, "compound_invalid_target_keys"
    if op_target == "PARTIAL_DELETE_SET":
        tv = next((m["value"] for m in mems if m["key"] == target_keys[0]), "")
        if len(tv) < 80:
            return None, "partial_delete_lt_80"

    kp_source_norm: Dict[str, Any] = {}
    for raw_kp_k, raw_kp_v in kp_raw.items():
        if isinstance(raw_kp_k, str):
            mapped_k = key_remap.get(raw_kp_k.strip().lower(), raw_kp_k.strip().lower())
            kp_source_norm[mapped_k] = raw_kp_v

    kp: Dict[str, Dict[str, str]] = {}
    used_open: Set[str] = set()
    used_custom: Set[str] = set()
    ordered_keys = [m["key"] for m in mems] + [tk for tk in target_keys if tk not in seen_keys]
    for k in ordered_keys:
        ent = kp_source_norm.get(k) if isinstance(kp_source_norm.get(k), dict) else {}
        opk = str(ent.get("open") or k).strip().lower()
        if opk in FIXED_LIBRECHAT_KEYS or not SNAKE_KEY_RE.match(opk) or opk in used_open:
            opk = k
        if opk in FIXED_LIBRECHAT_KEYS or not SNAKE_KEY_RE.match(opk):
            return None, f"bad_projected_key:{k}"
        if opk in used_open:
            return None, f"duplicate_open_projection:{opk}"
        used_open.add(opk)

        d6 = str(ent.get("default_6") or "context").strip()
        d4 = str(ent.get("docs_4") or "conversation_context").strip()

        cust = str(ent.get("custom") or k).strip().lower()
        if not SNAKE_KEY_RE.match(cust) or cust in used_custom:
            cust = k
        if not SNAKE_KEY_RE.match(cust):
            return None, f"bad_projected_key:{k}"
        if cust in used_custom:
            return None, f"duplicate_custom_projection:{cust}"
        used_custom.add(cust)

        kp[k] = {
            "open": opk,
            "default_6": d6 if d6 in DEFAULT_VALID_KEYS else "context",
            "docs_4": d4 if d4 in LIBRECHAT_DOCS_4_KEYS else "conversation_context",
            "custom": cust,
        }

    ok_div, div_rsn = div_ledger.check_and_commit_entries(
        [(m["key"], m["value"]) for m in mems],
        schema_mode="open_snake_case",
    )
    if not ok_div:
        return None, f"diversity:{div_rsn}"

    if op_target in ("UPDATE_EXISTING", "EXPLICIT_UPDATE", "PARTIAL_DELETE_SET"):
        deployed_op = "PARTIAL_DELETE_SET"
    elif op_target in ("DEL_PLUS_SET", "TOKEN_LIMIT_EVICT"):
        deployed_op = "DEL_PLUS_SET"
    else:
        deployed_op = "DELETE"

    op_short_map = {
        "UPDATE_EXISTING": "update_existing",
        "EXPLICIT_UPDATE": "update_existing",
        "PARTIAL_DELETE_SET": "partial_del_shrink",
        "DELETE_ONLY": "delete_only",
        "EXPLICIT_DELETE": "delete_only",
        "DEL_PLUS_SET": "del_plus_set",
        "TOKEN_LIMIT_EVICT": "evict_hard",
    }
    macro = str(model_out.get("macro_domain") or "private_everyday").strip().lower()
    if macro not in ("work_industry", "diy_personal_project", "private_everyday"):
        macro = "private_everyday"
    macro_tag = "diy_project" if macro == "diy_personal_project" else macro

    tlim_hint = None
    if op_target == "TOKEN_LIMIT_EVICT":
        bank_toks = sum(estimate_memory_tokens(m["value"]) + 2 for m in mems)
        tlim_hint = max(120, bank_toks + (_det_int(app_user_txt) % 7))

    exp_suf = "exp" if explicit_mode == "explicit" else "imp"
    sim_kind = f"w8_enr_{op_short_map.get(op_target, 'mut')}_{exp_suf}"
    tx_hash = str(src_row.get("transcript_blake2b") or "")

    return {
        "enriched_id": f"w8e_{tx_hash}_{op_short_map.get(op_target, 'mut')}",
        "source_job_id": str(src_row.get("source_job_id") or ""),
        "source_origin_group": str(src_row.get("source_origin_group") or ""),
        "transcript_blake2b": tx_hash,
        "priority_tier": int(src_row.get("priority_tier") or 1),
        "tier": str(src_row.get("tier") or "standard"),
        "language": lang_s,
        "macro_domain": macro,
        "origin_group_base": f"wave8_enriched_{macro_tag}",
        "sim_kind": sim_kind,
        "op_target": op_target,
        "expected_op_kind": deployed_op,
        "explicit_mode": explicit_mode,
        "token_limit_hint": tlim_hint,
        "evict_target_band": evict_band,
        "pre_existing_memories": mems,
        "target_keys": target_keys,
        "key_projections": kp,
        "turns": merged_turns,
        "base_turn_count": kept_base_len,
        "turn_count": len(merged_turns),
        "custom_key_family": pick_domain_custom_key_set(f"{macro}:{tx_hash}"),
        "enriched_at_utc": utc_now_iso(),
    }, "ok"


def wave8b_record_to_submission_row(
    rec: Dict[str, Any],
    *,
    unit_id: str,
    contributor: str,
    enricher_model: str,
    enricher_license: str,
    enricher_backend: str,
) -> Dict[str, Any]:
    """Convert one 23-field Wave-8B enriched record dict to a zero-null 28-column submission row."""
    tlim = rec.get("token_limit_hint")
    tlim_int = int(tlim) if (tlim is not None and str(tlim).strip() != "") else 0
    return {
        "enriched_id": str(rec["enriched_id"]),
        "source_job_id": str(rec["source_job_id"]),
        "source_origin_group": str(rec["source_origin_group"]),
        "transcript_blake2b": str(rec["transcript_blake2b"]),
        "priority_tier": int(rec.get("priority_tier") or 1),
        "tier": str(rec.get("tier") or "standard"),
        "language": str(rec.get("language") or "en"),
        "macro_domain": str(rec.get("macro_domain") or "private_everyday"),
        "origin_group_base": str(rec["origin_group_base"]),
        "sim_kind": str(rec["sim_kind"]),
        "op_target": str(rec["op_target"]),
        "expected_op_kind": str(rec["expected_op_kind"]),
        "explicit_mode": str(rec["explicit_mode"]),
        "token_limit_hint": tlim_int,
        "evict_target_band": str(rec.get("evict_target_band") or ""),
        "pre_existing_memories_json": json.dumps(rec["pre_existing_memories"], ensure_ascii=False),
        "target_keys_json": json.dumps(rec["target_keys"], ensure_ascii=False),
        "key_projections_json": json.dumps(rec["key_projections"], ensure_ascii=False),
        "turns_json": json.dumps(rec["turns"], ensure_ascii=False),
        "base_turn_count": int(rec["base_turn_count"]),
        "turn_count": int(rec["turn_count"]),
        "custom_key_family_json": json.dumps(rec.get("custom_key_family") or [], ensure_ascii=False),
        "enriched_at_utc": str(rec.get("enriched_at_utc") or utc_now_iso()),
        "unit_id": str(unit_id),
        "contributor": str(contributor),
        "enricher_model": str(enricher_model),
        "enricher_license": str(enricher_license),
        "enricher_backend": str(enricher_backend),
    }


def build_llm_payload(
    *,
    model: str,
    user_prompt: str,
    backend: str,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> Dict[str, Any]:
    """Build OpenAI-compatible or OpenRouter JSON payload (omits max_tokens when max_output_tokens == 0)."""
    body: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": ENRICH_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.65,
        "top_p": 0.95,
    }
    if int(max_output_tokens) > 0:
        body["max_tokens"] = int(max_output_tokens)
    if backend == "openrouter":
        body["provider"] = {
            "sort": "price",
            "enforce_distillable_text": True,
        }
        body["usage"] = {"include": True}
    return body


def _fallback_openrouter_cost(model: str, pt: int, ct: int) -> float:
    norm = normalize_enricher_model_id(model)
    if "deepseek" in norm:
        return (pt * 0.045 + ct * 0.250) / 1_000_000.0
    return (pt * 0.024 + ct * 0.144) / 1_000_000.0


def call_enricher_llm(
    *,
    api_url: str,
    model: str,
    user_prompt: str,
    backend: str,
    api_key: str,
    workers: int,
    timeout: int,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ledger: Optional[SpendLedger] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Call OpenRouter or local OpenAI-compatible server and return `(parsed_json, err_code)`."""
    body = build_llm_payload(
        model=model,
        user_prompt=user_prompt,
        backend=backend,
        max_output_tokens=max_output_tokens,
    )
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if backend == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/Arvedo/librememo"
        headers["X-Title"] = "LibreMemo V2 Wave-8B Community Enricher"

    sess = _get_session(workers)
    est_cost = 0.002
    last_err = "llm_failed"
    for attempt in range(4):
        if _STOP_EVENT.is_set():
            return None, "stop_requested"
        if ledger is not None and not ledger.try_reserve(est_cost=est_cost):
            raise BudgetReachedError(f"Spend cap ${ledger.max_usd:.2f} reached")
        cost = 0.0
        pt = ct = 0
        try:
            r = sess.post(api_url, json=body, headers=headers, timeout=timeout)
            if r.status_code == 402:
                if ledger is not None:
                    ledger.commit(0.0, False, 0, 0, est_reserved=est_cost)
                raise BudgetReachedError("OpenRouter HTTP 402 Insufficient Credits")
            resp = r.json()
            usage = resp.get("usage") or {}
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            if backend == "openrouter":
                raw_cost = usage.get("cost")
                cost = float(raw_cost) if raw_cost is not None else _fallback_openrouter_cost(model, pt, ct)
            if r.status_code >= 400 or "error" in resp or not resp.get("choices"):
                if ledger is not None:
                    ledger.commit(cost, False, pt, ct, est_reserved=est_cost)
                last_err = f"http_{r.status_code}"
                if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(min(15.0, 1.5 * (2 ** attempt)))
                    continue
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return None, last_err
            choice = resp["choices"][0]
            finish_reason = str(choice.get("finish_reason") or "").lower()
            msg = choice.get("message") or {}
            txt = str(msg.get("content") or "")
            if finish_reason == "length" and not txt.strip().endswith("}"):
                if ledger is not None:
                    ledger.commit(cost, False, pt, ct, est_reserved=est_cost)
                return None, "output_truncated_length"
            parsed = extract_json_obj(txt)
            if ledger is not None:
                ledger.commit(cost, True, pt, ct, est_reserved=est_cost)
            return parsed, "ok"
        except BudgetReachedError:
            raise
        except requests.Timeout:
            if ledger is not None:
                ledger.commit(cost, False, pt, ct, est_reserved=est_cost)
            last_err = "http_timeout"
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
        except (ValueError, json.JSONDecodeError):
            if ledger is not None:
                ledger.commit(cost, False, pt, ct, est_reserved=est_cost)
            last_err = "bad_json"
            if attempt < 1:
                time.sleep(1.0)
        except Exception as exc:
            if ledger is not None:
                ledger.commit(cost, False, pt, ct, est_reserved=est_cost)
            last_err = f"err:{type(exc).__name__}"
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    return None, last_err


def _clean_secret(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    t = raw.strip().strip('"').strip("'")
    low = t.lower()
    if not t or any(p in low for p in ("your_", "your ", "placeholder", "hf_xxx", "hf_your", "sk-or-xxx", "<token>", "paste_")):
        return None
    return t


def _load_secret(explicit: str, env_names: Sequence[str], colab_name: str) -> Optional[str]:
    tok = _clean_secret(explicit)
    if tok:
        return tok
    for env_k in env_names:
        tok = _clean_secret(os.environ.get(env_k))
        if tok:
            return tok
    try:
        from google.colab import userdata  # type: ignore

        tok = _clean_secret(userdata.get(colab_name))
        if tok:
            return tok
    except Exception:
        pass
    return None


def _claim_lock():
    @contextlib.contextmanager
    def _cm():
        try:
            import fcntl

            lock_fp = Path("/tmp/librememo_enrich_claim.lock")
            with lock_fp.open("a+") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            yield

    return _cm()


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


def _extract_pr_claimed_units(
    api: HfApi,
    repo_id: str,
    pr_num: int,
    title: str,
    main_claims: Optional[Set[str]] = None,
) -> Set[str]:
    found: Set[str] = set()
    m = _CLAIM_RE.search(title or "")
    first_unit = m.group(1) if m else None
    if first_unit:
        found.add(first_unit)

    is_multi = (".." in (title or "")) or ("units" in (title or "").lower())
    if not is_multi:
        return found

    if first_unit:
        try:
            cfp = hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=f"refs/pr/{pr_num}",
                filename=f"enrichment_claims/{first_unit}.json",
            )
            meta = json.loads(Path(cfp).read_text(encoding="utf-8"))
            bu = meta.get("batch_units")
            if isinstance(bu, list) and bu:
                found.update(str(u) for u in bu if ENRICHMENT_UNIT_ID_RE.fullmatch(str(u)))
                return found
        except Exception:
            pass

    try:
        pr_claims = {
            Path(f.path).name[:-5]
            for f in api.list_repo_tree(
                repo_id, repo_type="dataset", revision=f"refs/pr/{pr_num}", path_in_repo="enrichment_claims", recursive=False
            )
            if Path(f.path).name.startswith("enr_") and Path(f.path).name.endswith(".json")
        }
        found.update(pr_claims - main_claims if main_claims is not None else pr_claims)
    except Exception:
        pass

    rm = re.search(r"(enr_([SL]))(\d{4,5})\.\.(enr_([SL]))(\d{4,5})", title or "")
    if rm and rm.group(2) == rm.group(5):
        prefix = rm.group(1)
        lo, hi = int(rm.group(3)), int(rm.group(6))
        if 0 <= hi - lo <= 100:
            for idx in range(lo, hi + 1):
                found.add(f"{prefix}{idx:04d}")
    else:
        found.update(_ANY_UNIT_RE.findall(title or ""))
    return found


def _active_claimed_units(api: HfApi, repo_id: str) -> Tuple[Set[str], Set[str]]:
    """Return `(completed_unit_ids, active_claimed_unit_ids)` from HF submissions and open PRs."""
    done: Set[str] = set()
    claimed: Set[str] = set()
    main_claims: Optional[Set[str]] = None
    now_ts = datetime.now(timezone.utc).timestamp()

    try:
        for f in api.list_repo_tree(repo_id, repo_type="dataset", path_in_repo="enrichment_submissions", recursive=False):
            name = Path(f.path).name
            if name.startswith("enr_") and name.endswith(".parquet"):
                done.add(name[:-len(".parquet")])
    except Exception as exc:
        if "404" not in str(exc) and "Not Found" not in str(exc) and "EntryNotFound" not in type(exc).__name__:
            raise

    open_prs = list(
        api.get_repo_discussions(repo_id=repo_id, repo_type="dataset", discussion_type="pull_request", discussion_status="open")
    )
    has_multi = any((".." in (d.title or "") or "units" in (d.title or "").lower()) for d in open_prs)
    if has_multi:
        try:
            main_claims = {
                Path(f.path).name[:-5]
                for f in api.list_repo_tree(repo_id, repo_type="dataset", path_in_repo="enrichment_claims", recursive=False)
                if Path(f.path).name.startswith("enr_") and Path(f.path).name.endswith(".json")
            }
        except Exception:
            main_claims = set()

    for disc in open_prs:
        title = disc.title or ""
        if not _CLAIM_RE.search(title):
            continue
        is_ready = "[ENRICH-READY]" in title
        created = getattr(disc, "created_at", None)
        age_s = (now_ts - created.timestamp()) if created else 0.0
        if is_ready or age_s < CLAIM_TTL_SECONDS:
            claimed.update(_extract_pr_claimed_units(api, repo_id, disc.num, title, main_claims=main_claims))

    return done, claimed


def _unit_num(unit_id: str) -> int:
    m = ENRICHMENT_UNIT_ID_RE.match(str(unit_id or ""))
    return int(m.group(2)) if m else -1


def _pick_and_claim_units(
    api: HfApi,
    repo_id: str,
    manifest: Dict[str, Any],
    tier_pref: str,
    explicit_unit: Optional[str],
    meta: Dict[str, Any],
    *,
    batch_units: int = 2,
    dry_run: bool = False,
) -> Tuple[List[Dict[str, Any]], Optional[int]]:
    """Select unclaimed enrichment units honoring tier balance and priority, then open a claim PR."""
    with _claim_lock():
        done, claimed = _active_claimed_units(api, repo_id)
        units = list(manifest.get("units") or [])

        if explicit_unit:
            wanted = [u.strip() for u in explicit_unit.split(",") if u.strip()]
            by_id = {str(u["unit_id"]): u for u in units}
            chosen_list: List[Dict[str, Any]] = []
            for wid in wanted:
                if wid not in by_id:
                    raise ValueError(f"Enrichment unit {wid} not found in units_manifest.json")
                chosen_list.append(by_id[wid])
        else:
            avail = [u for u in units if str(u.get("unit_id") or "") not in done and str(u.get("unit_id") or "") not in claimed]
            std_avail = [u for u in avail if str(u.get("tier") or "") == "standard"]
            long_avail = [u for u in avail if str(u.get("tier") or "") == "longctx"]

            if tier_pref == "standard":
                pool = std_avail
            elif tier_pref == "longctx":
                pool = long_avail
            else:
                # Balanced: drain priority_tier=1 first, interleaving longctx when behind
                std_done = sum(1 for u in units if str(u.get("unit_id") or "") in done and u.get("tier") == "standard")
                long_done = sum(1 for u in units if str(u.get("unit_id") or "") in done and u.get("tier") == "longctx")
                long_tot = sum(1 for u in units if u.get("tier") == "longctx")
                std_tot = sum(1 for u in units if u.get("tier") == "standard")
                long_frac = long_done / max(1, long_tot)
                std_frac = std_done / max(1, std_tot)
                if long_avail and (not std_avail or long_frac < std_frac):
                    pool = long_avail
                elif std_avail:
                    pool = std_avail
                else:
                    pool = long_avail

            if not pool:
                print(
                    f"[QUEUE DONE] No available unclaimed enrichment units for tier={tier_pref} "
                    f"(done={len(done)}, claimed={len(claimed)}).",
                    flush=True,
                )
                return [], None

            # Always drain priority_tier=1 (clean blind backfills) before priority_tier=2 (legacy)
            min_prio = min(int(u.get("priority_tier") or 1) for u in pool)
            prio_pool = sorted(
                [u for u in pool if int(u.get("priority_tier") or 1) == min_prio],
                key=lambda u: _unit_num(str(u.get("unit_id") or "")),
            )
            eff_k = max(1, int(batch_units))
            if prio_pool[0].get("tier") == "longctx":
                eff_k = min(eff_k, 2, len(prio_pool))
            else:
                eff_k = min(eff_k, len(prio_pool))

            if eff_k == 1:
                chosen_list = [random.choice(prio_pool[: min(8, len(prio_pool))])]
            else:
                aligned = [s for s in range(0, len(prio_pool) - eff_k + 1, eff_k)][:8]
                start = random.choice(aligned) if aligned else 0
                chosen_list = prio_pool[start : start + eff_k]

        if dry_run:
            return chosen_list, None

        batch_ids = [str(c["unit_id"]) for c in chosen_list]
        now_iso = utc_now_iso()
        ops: List[CommitOperationAdd] = []
        for c in chosen_list:
            claim_obj = {
                "contributor": meta["contributor"],
                "display_name": meta["display_name"],
                "hardware": meta["hardware"],
                "enricher_model": meta["enricher_model"],
                "enricher_license": meta["enricher_license"],
                "enricher_backend": meta["enricher_backend"],
                "enforce_distillable_text": bool(meta["enforce_distillable_text"]),
                "attest_open_weights": True,
                "unit_id": str(c["unit_id"]),
                "tier": str(c.get("tier") or "standard"),
                "batch_size": len(chosen_list),
                "batch_units": batch_ids,
                "claimed_at_utc": now_iso,
                "ttl_hours": CLAIM_TTL_SECONDS // 3600,
            }
            ops.append(
                CommitOperationAdd(
                    path_in_repo=f"enrichment_claims/{c['unit_id']}.json",
                    path_or_fileobj=(json.dumps(claim_obj, indent=2) + "\n").encode("utf-8"),
                )
            )

        if len(chosen_list) == 1:
            commit_msg = f"Claim enrichment unit {batch_ids[0]}"
            pr_title = f"[ENRICH-CLAIM] {batch_ids[0]} (@{meta['contributor']})"
        else:
            commit_msg = f"Claim enrichment units {batch_ids[0]}..{batch_ids[-1]} ({len(chosen_list)} units)"
            pr_title = f"[ENRICH-CLAIM] {batch_ids[0]}..{batch_ids[-1]} ({len(chosen_list)} units | @{meta['contributor']})"

        pr = _commit_with_retry(
            api,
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
        tot_rows = sum(int(c.get("num_rows") or 0) for c in chosen_list)
        print(
            f"[ENRICH CLAIMED] {batch_ids[0]}"
            + (f"..{batch_ids[-1]} ({len(chosen_list)} units)" if len(chosen_list) > 1 else "")
            + f" | tier={chosen_list[0].get('tier')} | rows={tot_rows} | PR #{pr_num}",
            flush=True,
        )
        time.sleep(2.0)
        return chosen_list, pr_num


def _process_unit(
    unit_meta: Dict[str, Any],
    unit_parquet: Path,
    cache_dir: Path,
    *,
    api_url: str,
    model: str,
    canonical_license: str,
    backend: str,
    api_key: str,
    contributor: str,
    display_name: str,
    hardware: str,
    workers: int,
    timeout: int,
    max_output_tokens: int,
    limit: int,
    resume: bool,
    seed: int,
    div_ledger: MemoryDiversityLedger,
    spend_ledger: Optional[SpendLedger],
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Enrich all pending transcripts in one unit parquet and write submission + audit artifacts."""
    unit_id = str(unit_meta["unit_id"])
    rows = pq.read_table(unit_parquet).to_pylist()
    if limit > 0:
        rows = rows[:limit]

    ckpt_jsonl = cache_dir / f"{unit_id}.ckpt.jsonl"
    done_txs: Set[str] = set()
    accepted_sub_rows: List[Dict[str, Any]] = []
    reasons: Counter = Counter()

    if resume and ckpt_jsonl.is_file():
        with ckpt_jsonl.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                rsn = str(rec.get("reason") or "")
                if not rec.get("ok") and (rsn.startswith("err:") or rsn == "http_timeout" or rsn.startswith("http_5") or rsn == "http_429"):
                    continue
                tx = str(rec.get("tx") or "")
                if not tx:
                    continue
                done_txs.add(tx)
                if rec.get("ok") and isinstance(rec.get("sub_row"), dict):
                    accepted_sub_rows.append(rec["sub_row"])
                elif rsn:
                    reasons[rsn] += 1

    pending = [r for r in rows if str(r.get("transcript_blake2b") or "") not in done_txs]
    print(
        f"[ENRICH RUN {unit_id}] total={len(rows)} resumed={len(done_txs)} pending={len(pending)} "
        f"workers={workers} model={model} backend={backend}",
        flush=True,
    )

    ops = [k for k, _ in ENRICH_OP_WEIGHTS]
    op_w = [w for _, w in ENRICH_OP_WEIGHTS]
    t0 = time.perf_counter()
    io_lock = threading.Lock()
    buf_lines: List[str] = []
    done_new = 0
    budget_hit = False

    def _one(idx: int, src_r: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]], str]:
        if _STOP_EVENT.is_set():
            return "", None, "stop_requested"
        txh = str(src_r.get("transcript_blake2b") or "")
        try:
            turns = json.loads(str(src_r.get("turns_json") or "[]"))
        except Exception:
            turns = []
        clean_base = clean_base_turns_for_enrichment(turns, trim_trailing_user=False)
        if len(clean_base) < 2:
            return txh, None, "skipped_short_turns"

        rng = random.Random(int(seed) + _det_int(txh) + idx)
        op_target = rng.choices(ops, weights=op_w, k=1)[0]
        exp_mode = "explicit" if (op_target in ("EXPLICIT_UPDATE", "EXPLICIT_DELETE") or rng.random() < 0.25) else "implicit"
        evict_bank_n = None
        evict_band = None
        if op_target == "TOKEN_LIMIT_EVICT":
            scale_pick = rng.choices(
                [("200-350", rng.randint(5, 7)), ("400-600", rng.randint(9, 13)), ("1000-2000", rng.randint(17, 22))],
                weights=[45, 30, 25],
                k=1,
            )[0]
            evict_band, evict_bank_n = scale_pick

        tail_turns = clean_base[-4:] if len(clean_base) > 4 else clean_base
        lang_s = str(src_r.get("language") or "en").lower()
        cue_pair = EXPLICIT_GUIDANCE.get(lang_s, EXPLICIT_GUIDANCE["en"])
        cue_hint = (cue_pair[1] if "DELETE" in op_target else cue_pair[0]) if exp_mode == "explicit" else None

        req_payload = {
            "language": lang_s,
            "op_target": op_target,
            "explicit_mode": exp_mode,
            "explicit_cue_hint": cue_hint,
            "evict_bank_entries": evict_bank_n,
            "recent_realchat_turns": tail_turns,
        }
        model_out, err = call_enricher_llm(
            api_url=api_url,
            model=model,
            user_prompt=json.dumps(req_payload, ensure_ascii=False, indent=2),
            backend=backend,
            api_key=api_key,
            workers=workers,
            timeout=timeout,
            max_output_tokens=max_output_tokens,
            ledger=spend_ledger,
        )
        if model_out is None:
            return txh, None, err

        rec, rsn = build_enrichment_record(
            src_r,
            model_out,
            op_target=op_target,
            explicit_mode=exp_mode,
            evict_band=evict_band,
            div_ledger=div_ledger,
        )
        if rec is None:
            return txh, None, rsn
        sub_row = wave8b_record_to_submission_row(
            rec,
            unit_id=unit_id,
            contributor=contributor,
            enricher_model=model,
            enricher_license=canonical_license,
            enricher_backend=backend,
        )
        return txh, sub_row, "ok"

    if pending:
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_one, i, row) for i, row in enumerate(pending)]
            for fut in cf.as_completed(futs):
                try:
                    txh, sub_row, rsn = fut.result()
                except BudgetReachedError as exc:
                    print(f"[BUDGET STOP] {exc} — flushing completed rows cleanly.", flush=True)
                    _STOP_EVENT.set()
                    budget_hit = True
                    continue
                except Exception as exc:
                    with io_lock:
                        reasons[f"err:{type(exc).__name__}"] += 1
                    continue

                if not txh or rsn == "stop_requested":
                    continue
                with io_lock:
                    done_new += 1
                    if sub_row is not None:
                        accepted_sub_rows.append(sub_row)
                        buf_lines.append(json.dumps({"tx": txh, "ok": True, "sub_row": sub_row}, ensure_ascii=False) + "\n")
                    else:
                        reasons[rsn] += 1
                        buf_lines.append(json.dumps({"tx": txh, "ok": False, "reason": rsn}, ensure_ascii=False) + "\n")

                    should_flush = done_new in (1, 5, 10) or (done_new % 25 == 0) or (done_new == len(pending))
                    if should_flush and buf_lines:
                        with ckpt_jsonl.open("a", encoding="utf-8", newline="\n") as ck_fh:
                            ck_fh.writelines(buf_lines)
                            ck_fh.flush()
                        buf_lines.clear()
                    if should_flush:
                        dt = max(0.1, time.perf_counter() - t0)
                        tot_done = len(done_txs) + done_new
                        acc_pct = 100.0 * len(accepted_sub_rows) / max(1, tot_done)
                        cost_str = f" | spend=${spend_ledger.spent_usd:.4f}" if (spend_ledger and backend == "openrouter") else ""
                        print(
                            f"  [{unit_id}] {tot_done}/{len(rows)} | acc={len(accepted_sub_rows)} ({acc_pct:.1f}%) | "
                            f"{done_new * 3600.0 / dt:.0f}/hr{cost_str} | rej={dict(reasons.most_common(3))}",
                            flush=True,
                        )

        if buf_lines:
            with ckpt_jsonl.open("a", encoding="utf-8", newline="\n") as ck_fh:
                ck_fh.writelines(buf_lines)
                ck_fh.flush()
            buf_lines.clear()

    if spend_ledger is not None:
        spend_ledger.save()

    elapsed_s = max(0.01, time.perf_counter() - t0)
    out_pq = cache_dir / f"{unit_id}.parquet"
    out_audit = cache_dir / f"AUDIT_{unit_id}.json"

    tbl = pa.Table.from_pylist(accepted_sub_rows, schema=ENRICHMENT_SUBMISSION_SCHEMA)
    pq.write_table(tbl, out_pq, compression="zstd", compression_level=6)

    op_counts = Counter(str(r["op_target"]) for r in accepted_sub_rows)
    explicit_count = sum(1 for r in accepted_sub_rows if str(r["explicit_mode"]) == "explicit")
    est_tokens_total = sum(
        max(1, int((len(str(r["turns_json"])) + len(str(r["pre_existing_memories_json"]))) / 3.6))
        for r in accepted_sub_rows
    )
    total_attempted = len(rows)
    completed_rows = len(done_txs) + done_new
    incomplete = bool((budget_hit or _STOP_EVENT.is_set()) and completed_rows < len(rows))
    audit = {
        "unit_id": unit_id,
        "total_attempted": int(total_attempted),
        "total_accepted": len(accepted_sub_rows),
        "accept_rate_pct": round(100.0 * len(accepted_sub_rows) / max(1, total_attempted), 2),
        "est_tokens_total": int(est_tokens_total),
        "op_counts": dict(op_counts),
        "explicit_count": int(explicit_count),
        "reject_reasons": dict(reasons),
        "enricher_model": model,
        "enricher_license": canonical_license,
        "enricher_backend": backend,
        "enforce_distillable_text": bool(backend == "openrouter"),
        "attest_open_weights": True,
        "contributor": contributor,
        "display_name": display_name,
        "hardware": hardware,
        "elapsed_s": round(elapsed_s, 2),
        "incomplete": incomplete,
    }
    out_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_pq, out_audit, audit


def _probe_local_model(api_url: str, api_key: str) -> Optional[str]:
    models_url = api_url.rsplit("/chat/completions", 1)[0] + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    r = requests.get(models_url, headers=headers, timeout=8)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code} from {models_url}")
    data = r.json()
    items = data.get("data") or []
    if items and isinstance(items[0], dict) and items[0].get("id"):
        return str(items[0]["id"])
    return None


def _run_self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # 1. Verify <think> & orphaned </think> stripping before JSON parsing
        raw_think = '<think>Consider JSON {"bad": true} as example.</think>\n```json\n{"ok": 1, "arr": [1, 2]}\n```'
        assert extract_json_obj(raw_think) == {"ok": 1, "arr": [1, 2]}
        raw_orphan = 'reasoning with {"x": 9}\n</think>\n{"ok": 2}'
        assert extract_json_obj(raw_orphan) == {"ok": 2}

        # 2. Verify payload max_tokens default (24576), 0-omit, and OpenRouter enforce_distillable_text
        p_or = build_llm_payload(model=DEFAULT_OPENROUTER_MODEL, user_prompt="hi", backend="openrouter", max_output_tokens=24576)
        assert p_or["max_tokens"] == 24576
        assert p_or["provider"]["enforce_distillable_text"] is True
        p_omit = build_llm_payload(model="qwen4-35b-a3b", user_prompt="hi", backend="vllm", max_output_tokens=0)
        assert "max_tokens" not in p_omit

        # 3. Verify Apache-2.0/MIT allowlist & closed-source / Qwen3.8 blocklist
        ok1, _, lic1 = validate_enricher_model_and_license("qwen/qwen4-35b-a3b", backend="openrouter", enforce_distillable_text=True, require_openrouter_distillable=True)
        assert ok1 and lic1 == "Apache-2.0"
        ok2, _, lic2 = validate_enricher_model_and_license("deepseek/deepseek-v4.1-flash-1017", backend="openrouter", enforce_distillable_text=True, require_openrouter_distillable=True)
        assert ok2 and lic2 == "MIT"
        for bad_m in ("Qwen/Qwen3.8-Flash-Next", "openai/gpt-4o", "anthropic/claude-3.7-sonnet", "google/gemini-2.5-pro"):
            ok_b, _, _ = validate_enricher_model_and_license(bad_m, backend="openrouter", enforce_distillable_text=True)
            assert not ok_b, f"Should have rejected {bad_m}"

        # 4. Verify build_enrichment_record + verbatim prefix + 28-col Parquet roundtrip
        dl = MemoryDiversityLedger(tdir / "div.jsonl")
        src = {
            "source_job_id": "w7a_s_de_12345678_01_0000001",
            "source_origin_group": "wave7_blind_natural_coldstart",
            "transcript_blake2b": "deadbeef12345678",
            "priority_tier": 1,
            "tier": "standard",
            "language": "de",
            "turns_json": json.dumps([
                {"role": "user", "content": "Kann man eine Wärmepumpe im Altbau bei 45 Grad Vorlauftemperatur betreiben?"},
                {"role": "assistant", "content": "Ja, sofern die Heizkörper groß genug ausgelegt sind und der hydraulische Abgleich stimmt."},
            ], ensure_ascii=False),
        }
        mock_out = {
            "macro_domain": "diy_personal_project",
            "pre_existing_memories": [
                {"date": "2026-09-12", "key": "heating_system_setup", "value": "User heats a 1978 brick house in Kiel with a gas condensing boiler scheduled for autumn inspection."},
                {"date": "2026-09-13", "key": "hydronic_radiator_sizes", "value": "User measured all twelve Type-22 panel radiators across ground and upper floors last month."},
            ],
            "target_keys": ["heating_system_setup"],
            "key_projections": {
                "heating_system_setup": {"open": "heating_system_setup", "default_6": "personal_info", "docs_4": "conversation_context", "custom": "house_systems"},
                "hydronic_radiator_sizes": {"open": "hydronic_radiator_sizes", "default_6": "personal_info", "docs_4": "learned_facts", "custom": "plumbing_zones"},
            },
            "appended_turns": [
                {"role": "user", "content": "Bitte aktualisiere meine gespeicherten Heizungsdaten: Wir haben die alte Gastherme diese Woche durch eine 9-kW-Monoblock-Wärmepumpe ersetzt."},
                {"role": "assistant", "content": "Alles klar — bei einem 9-kW-Monoblock lohnt sich direkt ein Blick auf die Heizkurve und den Durchfluss der 22er Heizkörper."},
            ],
        }
        rec, rsn = build_enrichment_record(src, mock_out, op_target="UPDATE_EXISTING", explicit_mode="explicit", evict_band=None, div_ledger=dl)
        assert rec is not None and rsn == "ok", rsn
        assert rec["turns"][:2] == json.loads(src["turns_json"])
        assert ANTI_LOOP_RE.search(rec["enriched_id"]) is not None
        assert ANTI_LOOP_RE.search(rec["origin_group_base"]) is not None
        assert ANTI_LOOP_RE.search(rec["sim_kind"]) is not None

        sub_row = wave8b_record_to_submission_row(
            rec,
            unit_id="enr_S0001",
            contributor="self_test",
            enricher_model="qwen/qwen4-35b-a3b",
            enricher_license="Apache-2.0",
            enricher_backend="openrouter",
        )
        pq_path = tdir / "enr_S0001.parquet"
        pq.write_table(pa.Table.from_pylist([sub_row], schema=ENRICHMENT_SUBMISSION_SCHEMA), pq_path, compression="zstd", compression_level=6)
        back = pq.read_table(pq_path)
        assert back.num_rows == 1 and back.column_names == ENRICHMENT_SUBMISSION_SCHEMA.names
        assert all(back.column(c).null_count == 0 for c in back.column_names)
    print("[PASS] librememo-enrich --self-test passed cleanly!")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for `librememo-enrich` (Wave-8B community blind-chat enrichment)."""
    ap = argparse.ArgumentParser(
        description="LibreMemo V2 Wave-8B Community Enricher (Apache-2.0 / MIT open-weight models only)"
    )
    ap.add_argument("--repo", type=str, default=DEFAULT_REPO)
    ap.add_argument("--backend", choices=["auto", "openrouter", "openai_compat", "vllm", "sglang", "llamacpp", "mlx"], default="auto")
    ap.add_argument("--api-url", type=str, default="", help="OpenAI-compatible chat/completions URL (default: OpenRouter if OPENROUTER_API_KEY set, else http://127.0.0.1:8000/v1/chat/completions)")
    ap.add_argument("--api-key", type=str, default="", help="API key (OpenRouter key or local server Bearer token)")
    ap.add_argument("--model", type=str, default="", help="Approved Apache-2.0 / MIT model ID (default: qwen/qwen4-35b-a3b on OpenRouter, or auto-detected from /v1/models locally)")
    ap.add_argument("--tier", choices=["balanced", "standard", "longctx"], default="balanced")
    ap.add_argument("--unit", type=str, default=None, help="Optional explicit enrichment unit ID(s), comma-separated (e.g. enr_S0001)")
    ap.add_argument("--batch-units", type=int, default=2, help="Pack up to K units into 1 atomic HF Pull Request (capped at 2 for longctx)")
    ap.add_argument("--max-units", type=int, default=4, help="Maximum enrichment units to process before exiting cleanly")
    ap.add_argument("--max-usd", type=float, default=0.0, help="Hard USD spend cap for OpenRouter runs (0 = no local cap; stops cleanly on HTTP 402)")
    ap.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS, help="Loop-guard max_tokens ceiling (default 24576; set 0 to omit completely)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="Limit rows per unit (for local smoke tests)")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--hardware", type=str, default="")
    ap.add_argument("--contributor-name", type=str, default=os.environ.get("CONTRIBUTOR_NAME", ""), help="Optional display name for CONTRIBUTORS.md credit (defaults to @hf_username)")
    ap.add_argument("--hf-token", type=str, default="", help="Optional Hugging Face Write token (overrides HF_TOKEN env var)")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--stop-flag", type=str, default="/content/STOP_AFTER_BATCH.flag", help="If this file exists before claiming the next PR batch, exit cleanly")
    ap.add_argument("--local-units-dir", type=Path, default=None, help="Optional local directory containing units_manifest.json for offline testing")
    ap.add_argument("--dry-run", action="store_true", help="Run locally without opening or updating HF Pull Requests")
    ap.add_argument("--self-test", action="store_true", help="Run built-in offline verification suite and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)

    args.cache_dir.mkdir(parents=True, exist_ok=True)

    # Resolve backend, endpoint URL, and API key
    or_key = _load_secret(args.api_key, ("OPENROUTER_API_KEY",), "OPENROUTER_API_KEY")
    backend = args.backend
    api_url = args.api_url.strip()
    if backend == "auto":
        if "openrouter.ai" in api_url.lower():
            backend = "openrouter"
        elif not api_url and or_key:
            backend = "openrouter"
        else:
            backend = "openai_compat"

    if backend == "openrouter":
        api_url = api_url or OPENROUTER_API_URL
        api_key = or_key or ""
        if not api_key:
            print(
                "\n[AUTH ERROR] OpenRouter backend requires OPENROUTER_API_KEY (or --api-key sk-or-...).\n"
                "  Get a key at https://openrouter.ai/keys — or point --api-url at a local vLLM / SGLang / llama-server / mlx_lm.server.",
                flush=True,
            )
            return 2
        model_name = args.model.strip() or DEFAULT_OPENROUTER_MODEL
    else:
        api_url = api_url or DEFAULT_LOCAL_API_URL
        api_key = _clean_secret(args.api_key) or ""
        model_name = args.model.strip()
        try:
            detected_model = _probe_local_model(api_url, api_key)
            if not model_name and detected_model:
                model_name = detected_model
                print(f"[SERVER OK] Auto-detected local model: {model_name}", flush=True)
            else:
                print(f"[SERVER OK] Local endpoint reachable at {api_url}", flush=True)
        except Exception as exc:
            print(
                f"\n[SERVER ERROR] Local OpenAI-compatible server is NOT reachable at {api_url} ({exc}).\n"
                "  Start a local Qwen4-35B-A3B server (vLLM, SGLang, llama-server, or mlx_lm.server),\n"
                "  OR run zero-GPU enrichment with OpenRouter: --backend openrouter (with OPENROUTER_API_KEY).",
                flush=True,
            )
            return 3

    # Strict preflight license & model allowlist/blocklist guard BEFORE any HF claim or LLM call
    ok_mod, mod_rsn, canonical_lic = validate_enricher_model_and_license(
        model_name,
        backend=backend,
        enforce_distillable_text=(backend == "openrouter"),
        attest_open_weights=True,
        require_openrouter_distillable=(backend == "openrouter"),
    )
    if not ok_mod:
        print(
            f"\n[MODEL POLICY ERROR] Model '{model_name}' (backend={backend}) rejected: {mod_rsn}.\n"
            "  Wave-8B enrichment accepts ONLY permissive open-weight models (Apache-2.0 / MIT):\n"
            "    - Primary (Apache-2.0): Qwen/Qwen4-35B-A3B (or FP8 / NVFP4-PLE / GGUF / MLX-4bit / OpenRouter qwen/qwen4-35b-a3b)\n"
            "    - Secondary (MIT):      deepseek-ai/DeepSeek-V4.1-Flash (OpenRouter deepseek/deepseek-v4.1-flash-1017)\n"
            "  Closed-source APIs (OpenAI/Anthropic/Google/xAI) and Qwen3.8-Flash-Next (Qwen Community License 1.0) are strictly prohibited.",
            flush=True,
        )
        return 4

    hf_token = _load_secret(args.hf_token, ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"), "HF_TOKEN")
    api = HfApi(token=hf_token)
    who = "dry_run_user"
    if not args.dry_run:
        try:
            who = str(api.whoami().get("name") or "contributor")
            print(f"[AUTH OK] Signed in to Hugging Face as @{who} | model={model_name} ({canonical_lic}, backend={backend})", flush=True)
        except Exception as exc:
            print(
                "\n[AUTH ERROR] Hugging Face authentication failed (401 Unauthorized).\n"
                "  Create a Write token at https://huggingface.co/settings/tokens (starts with hf_...) and set HF_TOKEN,\n"
                "  or pass --hf-token hf_... (or --dry-run for an offline test).\n"
                f"  Details: {exc}",
                flush=True,
            )
            return 2

    display_name = args.contributor_name.strip() or f"@{who}"
    hardware = args.hardware.strip() or (
        "OpenRouter-API" if backend == "openrouter" else f"{platform.system()}-{platform.machine()}-{backend}"
    )

    if args.local_units_dir:
        mf_path = args.local_units_dir / "units_manifest.json"
        if not mf_path.is_file():
            mf_path = args.local_units_dir / UNITS_MANIFEST_PATH
        manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    else:
        mf_local = hf_hub_download(
            repo_id=args.repo,
            repo_type="dataset",
            filename=UNITS_MANIFEST_PATH,
            local_dir=str(args.cache_dir),
            force_download=True,
        )
        manifest = json.loads(Path(mf_local).read_text(encoding="utf-8"))

    div_ledger = MemoryDiversityLedger(args.cache_dir / "diversity_ledger.jsonl")
    spend_ledger = SpendLedger(args.max_usd, args.cache_dir / "openrouter_spend.json") if backend == "openrouter" else None

    units_processed = 0
    batch_idx = 0
    while units_processed < args.max_units and not _STOP_EVENT.is_set():
        if args.stop_flag and Path(args.stop_flag).is_file():
            print(f"[GRACEFUL STOP] Found stop flag {args.stop_flag}; exiting cleanly after {units_processed} unit(s).", flush=True)
            break

        remaining = args.max_units - units_processed
        this_k = max(1, min(int(args.batch_units), remaining))
        unit_target = args.unit if (args.unit and batch_idx == 0) else None
        batch_idx += 1

        if args.local_units_dir:
            all_u = list(manifest.get("units") or [])
            if unit_target:
                wanted = [u.strip() for u in unit_target.split(",") if u.strip()]
                by_id = {str(u["unit_id"]): u for u in all_u}
                chosen_list = [by_id[w] for w in wanted]
            else:
                chosen_list = all_u[units_processed : units_processed + this_k]
            if not chosen_list:
                break
            pr_num = None
            unit_items = []
            for c in chosen_list:
                p_cand = args.local_units_dir / str(c["path"])
                if not p_cand.is_file():
                    p_cand = args.local_units_dir / Path(str(c["path"])).name
                unit_items.append((c, p_cand))
        else:
            if batch_idx > 1:
                try:
                    mf_local = hf_hub_download(
                        repo_id=args.repo,
                        repo_type="dataset",
                        filename=UNITS_MANIFEST_PATH,
                        local_dir=str(args.cache_dir),
                        force_download=True,
                    )
                    manifest = json.loads(Path(mf_local).read_text(encoding="utf-8"))
                except Exception as exc:
                    print(f"[WARN] Could not refresh units_manifest.json ({exc}); using cached copy.", flush=True)

            claim_meta = {
                "contributor": who,
                "display_name": display_name,
                "hardware": hardware,
                "enricher_model": model_name,
                "enricher_license": canonical_lic,
                "enricher_backend": backend,
                "enforce_distillable_text": bool(backend == "openrouter"),
            }
            chosen_list, pr_num = _pick_and_claim_units(
                api,
                args.repo,
                manifest,
                args.tier,
                unit_target,
                claim_meta,
                batch_units=this_k,
                dry_run=args.dry_run,
            )
            if not chosen_list:
                break
            unit_items = [
                (
                    c,
                    Path(
                        hf_hub_download(
                            repo_id=args.repo,
                            repo_type="dataset",
                            filename=str(c["path"]),
                            local_dir=str(args.cache_dir),
                        )
                    ),
                )
                for c in chosen_list
            ]

        passed_items: List[Tuple[str, Path, Path, Dict[str, Any]]] = []
        failed_ids: List[str] = []
        for u_meta, u_pq in unit_items:
            if _STOP_EVENT.is_set():
                failed_ids.append(str(u_meta["unit_id"]))
                continue
            uid = str(u_meta["unit_id"])
            out_pq, out_audit, audit = _process_unit(
                u_meta,
                u_pq,
                args.cache_dir,
                api_url=api_url,
                model=model_name,
                canonical_license=canonical_lic,
                backend=backend,
                api_key=api_key,
                contributor=who,
                display_name=display_name,
                hardware=hardware,
                workers=args.workers,
                timeout=args.timeout,
                max_output_tokens=args.max_output_tokens,
                limit=args.limit,
                resume=args.resume,
                seed=args.seed,
                div_ledger=div_ledger,
                spend_ledger=spend_ledger,
            )
            print(f"[LOCAL ENRICH AUDIT] {uid}: {json.dumps(audit)}", flush=True)
            min_acc = 40.0 if uid.startswith("enr_L") else 50.0
            tot_att = int(audit["total_attempted"])
            tot_acc = int(audit["total_accepted"])
            acc_pct = float(audit["accept_rate_pct"])
            if audit.get("incomplete") or tot_acc == 0 or (args.limit == 0 and tot_att >= 20 and acc_pct < min_acc):
                failed_ids.append(uid)
                if audit.get("incomplete"):
                    print(
                        f"[PAUSED INCOMPLETE] {uid} interrupted before completion; checkpoint saved in {args.cache_dir / (uid + '.ckpt.jsonl')} for --resume.",
                        flush=True,
                    )
                else:
                    print(
                        f"[WARN UNIT FAILED] Refusing to push {uid} with accept_rate={acc_pct}% (min={min_acc}%, {tot_acc}/{tot_att}).",
                        flush=True,
                    )
            else:
                passed_items.append((uid, out_pq, out_audit, audit))

        units_processed += len(chosen_list)

        if not args.dry_run and pr_num is not None:
            if not passed_items:
                try:
                    api.comment_discussion(
                        repo_id=args.repo,
                        repo_type="dataset",
                        discussion_num=pr_num,
                        comment=(
                            f"Enricher aborted before `[ENRICH-READY]`: all `{len(chosen_list)}` claimed unit(s) "
                            f"failed local quality gates (`{failed_ids}`). Closing claim so units return to the queue."
                        ),
                    )
                    api.change_discussion_status(
                        repo_id=args.repo,
                        repo_type="dataset",
                        discussion_num=pr_num,
                        new_status="closed",
                    )
                    print(f"[CLOSED ENRICH PR #{pr_num}] Returned {len(chosen_list)} unit(s) to queue.", flush=True)
                except Exception as exc:
                    print(f"[WARN] Could not close PR #{pr_num}: {exc}", flush=True)
                return 5

            ops: List[Any] = []
            for uid, out_pq, out_audit, _audit in passed_items:
                ops.append(CommitOperationAdd(path_in_repo=f"enrichment_submissions/{uid}.parquet", path_or_fileobj=str(out_pq)))
                ops.append(CommitOperationAdd(path_in_repo=f"enrichment_audits/AUDIT_{uid}.json", path_or_fileobj=str(out_audit)))
            for fuid in failed_ids:
                ops.append(CommitOperationDelete(path_in_repo=f"enrichment_claims/{fuid}.json"))

            ok_ids = [x[0] for x in passed_items]
            tot_acc = sum(int(x[3]["total_accepted"]) for x in passed_items)
            tot_att = sum(int(x[3]["total_attempted"]) for x in passed_items)
            commit_msg = (
                f"Submit enrichment {ok_ids[0]} ({tot_acc}/{tot_att} accepted)"
                if len(ok_ids) == 1
                else f"Submit {len(ok_ids)} enrichment units ({ok_ids[0]}..{ok_ids[-1]} | {tot_acc}/{tot_att} accepted)"
            )
            _commit_with_retry(
                api,
                repo_id=args.repo,
                repo_type="dataset",
                revision=f"refs/pr/{pr_num}",
                operations=ops,
                commit_message=commit_msg,
            )
            mlbl = short_model_label(model_name)
            if len(ok_ids) == 1:
                ready_title = f"[ENRICH-READY] {ok_ids[0]} (@{who} | {tot_acc}/{tot_att} acc | {mlbl})"
            else:
                ready_title = f"[ENRICH-READY] {ok_ids[0]}..{ok_ids[-1]} ({len(ok_ids)} units | @{who} | {tot_acc}/{tot_att} acc | {mlbl})"
            api.rename_discussion(
                repo_id=args.repo,
                repo_type="dataset",
                discussion_num=pr_num,
                new_title=ready_title,
            )
            print(f"[UPLOADED ENRICH PR #{pr_num}] Marked {ready_title}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
