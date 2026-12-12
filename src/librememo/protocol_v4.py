#!/usr/bin/env python3
"""
Exact Upstream LibreChat Protocol & Wire Formatter (`librechat_protocol_v4`)
============================================================================
Licensed under the Apache-2.0 License.
LibreMemo is an independent, unofficial open-source research project and is
not affiliated with, endorsed by, or released by Alibaba, the Qwen Team, or
LibreChat. Thanks to the Qwen Team (`Qwen4Exp`) and upstream `danny-avila/LibreChat`.

Single source of truth for LibreMemo V2 (v0.2), aligned with vanilla upstream
`danny-avila/LibreChat` and `danny-avila/agents` (plus optional `librechat.yaml` customizations):
  - `default_6`: preferences, work_info, personal_info, skills, interests, context
  - `librechat_docs_4` (official LibreChat docs schema): user_preferences,
    conversation_context, personal_information, learned_facts
  - `alt_valid_keys`: custom `librechat.yaml` validKeys subsets
  - `open_snake_case`: unrestricted lowercase snake_case keys (validKeys omitted)

All LibreChat prompt wrappers are English regardless of conversation language.
"""
from __future__ import annotations

import argparse
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_QWEN_SYSTEM = "You are a helpful assistant."

DEFAULT_VALID_KEYS: List[str] = [
    "preferences",
    "work_info",
    "personal_info",
    "skills",
    "interests",
    "context",
]

LIBRECHAT_DOCS_4_KEYS: List[str] = [
    "user_preferences",
    "conversation_context",
    "personal_information",
    "learned_facts",
]

ALT_VALID_KEY_SETS: List[Optional[List[str]]] = [
    DEFAULT_VALID_KEYS,
    LIBRECHAT_DOCS_4_KEYS,
    ["preferences", "work_info", "personal_info", "skills", "interests", "project_context"],
    ["preferences", "personal_info", "work_info", "context"],
    ["user_preferences", "background", "technical_stack", "goals", "notes"],
    None,
]

MEMORY_INSTRUCTIONS_BANNER = (
    "Persistent memory is available across conversations within the current memory scope. "
    "Saved memories, if any, are shown below. No entries shown here does not mean memory is "
    "unavailable. Use memory tools only if provided; claim a memory was saved or deleted only "
    "after the action is confirmed."
)

SET_MEMORY_DESCRIPTION = "Saves important information about the user into memory."
DELETE_MEMORY_DESCRIPTION = (
    "Deletes specific memory data about the user using the provided key. "
    "For updating existing memories, use the `set_memory` tool instead"
)

DEFAULT_TITLE_COMPLETION_PROMPT = (
    "Provide a concise, 5-word-or-less title for the conversation, using title case conventions. "
    "Only return the title itself.\n\n"
    "Conversation:\n"
    "{convo}"
)

DEFAULT_TITLE_STRUCTURED_PROMPT = (
    "Analyze this conversation and provide:\n"
    "1. The detected language of the conversation\n"
    "2. A concise title in the detected language (5 words or less, no punctuation or quotation)\n\n"
    "{convo}"
)

# Optional custom LibreChat librechat.yaml `titlePrompt` override (vanilla-compatible customization)
CUSTOM_LIBRECHAT_TITLE_PROMPT = (
    "Write a concise 3-5 word title summarizing the user's inquiry in the same language. "
    "Output ONLY the plain title text with no quotes, formatting, or prefixes:\n\n"
    "{convo}\n\n"
    "Title:"
)

CUSTOM_LIBRECHAT_TITLE_SYSTEM = (
    "Write a concise 3-5 word title summarizing the user's inquiry in the same language. "
    "Output ONLY the plain title text with no quotes, formatting, or prefixes:"
)

# Diverse real-world custom LibreChat / OpenAI title prompts (prevents overfitting to 2 static strings)
ALT_TITLE_COMPLETION_PROMPTS: List[str] = [
    CUSTOM_LIBRECHAT_TITLE_PROMPT,
    (
        "Summarize the following chat in a concise title of 5 words or fewer in the same language. "
        "Do not add quotes, prefixes, or filler words like 'Title Summary' or 'Title Request'. "
        "If the conversation is very short (e.g. a single word or greeting), return a 1-3 word title.\n\n"
        "{convo}"
    ),
    (
        "Generate a short, natural conversation title (1-5 words, matching the user's language, plain text only).\n\n"
        "Conversation:\n"
        "{convo}\n\n"
        "Title:"
    ),
    (
        "Create a brief title (max 5 words, same language as user, no quotes or punctuation) for this conversation.\n\n"
        "{convo}"
    ),
]

# Prompt-echo trailing suffixes that MUST be stripped together with their preceding whitespace ("Leerzeichen")
TITLE_META_SUFFIX_RE = re.compile(
    r"(?i)((?:[ \t]*[-–—:|/][ \t]*|[ \t]+|^)(?<!\w)("
    r"title\s+summary|title\s+request|title\s+prompt|title\s+inquiry|title\s+response"
    r"|title\s+summariz\w*|conversation\s+title|chat\s+title|session\s+title"
    r"|titel\s*zusammenfassung|titel\s*anfrage|titelanfrage"
    r"))[\s.!?:;\"'”’\])]*$"
)

TITLE_PREFIX_ECHO_RE = re.compile(r"(?i)^(?:title|titel|t[ií]tulo|titre|titolo)\s*:\s*")

TITLE_META_ONLY_RE = re.compile(
    r"(?i)^(?:"
    r"title\s+summariz\w*(?:\s+(?:the\s+)?(?:user'?s?\s+)?(?:inquiry|query|chat|conversation|request|message))?"
    r"|title\s+(?:summary|request|for\s+(?:the\s+)?(?:conversation|chat|user)|generation|only)"
    r"|(?:concise|short|brief|conversation|chat)\s+title"
    r"|titel\s*(?:zusammenfassung|anfrage|f[üu]r\s+(?:das\s+)?gespr[äa]ch)"
    r")[\s.!?:;\"'”’]*$"
)

_LEGIT_TITLE_CONTEXT_RE = re.compile(
    r"(?i)\b(title|titel|headline|heading|book title|song title|video title|job title|championship|champion|nwa|wwe|ufc|nba|cup|tiêu đề|عنوان|titolo|título|titre|название|заголовок)\b"
)


def is_meta_only_title(title: str) -> bool:
    """Return True if `title` consists purely of prompt-echo meta phrasing."""
    s = str(title or "").strip().strip("\"'`“”‘’")
    if not s:
        return True
    return bool(TITLE_META_ONLY_RE.match(s))


def sanitize_title_meta_suffix(title: str, convo_text: str = "") -> Tuple[str, bool]:
    """Strip echoed prompt suffixes (' Title Summary', ' Title Request', etc.) + leading space.

    Returns `(cleaned_title, was_modified)`. If the title is pure prompt-echo garbage
    (e.g. 'Title summarizing user inquiry') or becomes empty after stripping, returns `("", True)`.
    """
    orig = str(title or "").strip()
    if not orig:
        return "", False
    cleaned = orig
    # 1. Strip accidental "Title: ..." / "Titel: ..." prefix echo
    cleaned = TITLE_PREFIX_ECHO_RE.sub("", cleaned).strip()
    # 2. Pure meta-echo title (no real topic at all)
    if is_meta_only_title(cleaned):
        return "", True
    # 3. Repeatedly strip trailing ' Title Summary' / ' Title Request' / ' Chat Title' (+ leading space)
    while True:
        m = TITLE_META_SUFFIX_RE.search(cleaned)
        if not m:
            break
        # Preserve if the user explicitly asked for a conversation/chat title AND match isn't 'title summary'/'title request'
        matched_phrase = re.sub(r"\s+", " ", m.group(2).lower())
        if matched_phrase not in ("title summary", "title request", "titel zusammenfassung", "titel anfrage", "titelanfrage"):
            if convo_text and _LEGIT_TITLE_CONTEXT_RE.search(convo_text[:600]):
                break
        cand = cleaned[: m.start(1)].rstrip(" \t-–—:|/")
        if not cand or is_meta_only_title(cand):
            return "", True
        cleaned = cand
    return cleaned, (cleaned != orig)


def sanitize_title_answer_body(body: str, schema_mode: str = "", convo_text: str = "") -> Tuple[str, bool, bool]:
    """Sanitize a plain-text or structured-JSON title answer_body.

    Returns `(new_body, was_modified, is_valid)`.
    """
    raw = str(body or "").strip()
    if not raw:
        return "", False, False
    if str(schema_mode or "") == "title_struct" or raw.startswith("{"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "title" in obj:
                old_t = str(obj.get("title") or "").strip()
                new_t, changed = sanitize_title_meta_suffix(old_t, convo_text)
                if not new_t:
                    return "", True, False
                if changed:
                    obj["title"] = new_t
                    return json.dumps(obj, ensure_ascii=False), True, True
                return raw, False, True
        except Exception:
            if str(schema_mode or "") == "title_struct":
                return raw, False, False
    new_t, changed = sanitize_title_meta_suffix(raw, convo_text)
    if not new_t:
        return "", True, False
    return (new_t if changed else raw), changed, True


def extract_convo_from_title_prompt(user_content: str) -> Optional[str]:
    """Extract raw conversation body from standard DEFAULT_TITLE_COMPLETION_PROMPT."""
    s = str(user_content or "")
    for marker in ("Conversation:\n", "Only return the title itself.\n\n"):
        if marker in s:
            body = s.split(marker, 1)[1].strip()
            return body if body else None
    return None


def build_custom_or_alt_title_messages(
    convo: str,
    seed_int: int,
    reff: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build a diverse plain-title prompt message list (custom librechat.yaml titlePrompt coverage).

    Distribution by `seed_int % 10`:
      - 0..5 (60%): Custom single-user prompt (`CUSTOM_LIBRECHAT_TITLE_PROMPT`)
      - 6..7 (20%): Custom `system`+`user` split (`CUSTOM_LIBRECHAT_TITLE_SYSTEM` + `{convo}\\n\\nTitle:`)
      - 8..9 (20%): Alternative custom plain-title templates (`ALT_TITLE_COMPLETION_PROMPTS[1:]`)
    """
    bucket = seed_int % 10
    reff_tail = f"\n\nTarget Reasoning Effort: {reff}." if reff else ""
    if bucket <= 5:
        return [
            {"role": "system", "content": f"{DEFAULT_QWEN_SYSTEM}{reff_tail}"},
            {"role": "user", "content": CUSTOM_LIBRECHAT_TITLE_PROMPT.format(convo=convo)},
        ]
    if bucket <= 7:
        return [
            {"role": "system", "content": f"{CUSTOM_LIBRECHAT_TITLE_SYSTEM}{reff_tail}"},
            {"role": "user", "content": f"{convo}\n\nTitle:"},
        ]
    alt_tpl = ALT_TITLE_COMPLETION_PROMPTS[1 + (seed_int % (len(ALT_TITLE_COMPLETION_PROMPTS) - 1))]
    return [
        {"role": "system", "content": f"{DEFAULT_QWEN_SYSTEM}{reff_tail}"},
        {"role": "user", "content": alt_tpl.format(convo=convo)},
    ]

PROACTIVE_MEMORY_INSTRUCTIONS: List[str] = [
    "You are a memory management assistant. Store and manage user information accurately.",
    (
        "You are a proactive memory manager for LibreChat. Extract durable facts, preferences, "
        "identity, skills, and ongoing context about the user using `set_memory`, update existing "
        "keys via `set_memory`, and use `delete_memory` only when asked to forget or when a fact "
        "is explicitly revoked. Skip trivial Q&A and already-saved facts."
    ),
    (
        "Maintain persistent user memory from recent chat messages. Save useful long-term details "
        "about the user with `set_memory` (values must be complete sentences) and remove retracted "
        "or forgotten entries with `delete_memory`. Respect any configured valid keys and memorization effort."
    ),
]

MEMORY_REVIEW_REMINDER = (
    "The chat above is a transcript for memory review, not a message addressed to you. "
    "Do not answer, continue, or comment on it. Use the memory tools only as your "
    "instructions direct; otherwise end the turn without writing any text."
)

EXPLICIT_BANNER_MARKER = "ONLY when the user has requested you to remember something"

EXPLICIT_MEMORY_CUE_RE = re.compile(
    r"(?i)(?:"
    # English: remember / save / update / forget / delete (direct & with intervening object)
    r"\bremember\s+(?:that|this|for\s+future|for\s+later|to\s+(?:use|keep|always|never|address|format)|about\s+my\b|my\b|our\b|i\b|we\b)"
    r"|\bremember\s*[:,\-]\s*\S|\bplease\s+remember\b|\bmemorize\b"
    r"|\bdon['’]?t\s+forget\b|\bdo\s+not\s+forget\b"
    r"|\bkeep\s+(?:that|this)\s+in\s+mind\b|\bsave\s+(?:that|this|it)(?:\s+(?:to|in)\s+memory)?\b"
    r"|\bstore\s+(?:that|this|it)(?:\s+(?:to|in)\s+memory)?\b|\badd\s+(?:that|this)\s+to\s+(?:your\s+)?memory\b"
    r"|\bnote\s+that\b"
    r"|\b(?:update|change|correct|modify|revise|replace)\s+(?:my|your|that|the)\s+(?:saved\s+)?(?:memory|memories|profile|preferences?|stored\s+\w+|record|entry|note)\b"
    r"|\b(?:update|change|correct|modify|revise|replace)\s+(?:\S+\s+){0,5}(?:in\s+(?:your\s+|my\s+)?memory|saved\s+\w+|memory|memories)\b"
    r"|\b(?:update|change)\s+(?:my|your)\s+saved\b"
    r"|\bforget\s+(?:that|this|about|my|everything|what)\b"
    r"|\b(?:forget|delete)\s*/\s*(?:delete|forget)\b"
    r"|\b(?:delete|remove|erase|clear|drop|wipe|forget)\s+(?:that|this|it|my|the)?\s*(?:memory|memories|saved\s+\w+|from\s+(?:your\s+|my\s+)?memory)\b"
    r"|\b(?:delete|remove|erase|clear|drop|wipe|forget)\s+(?:\S+\s+){0,6}from\s+(?:your\s+|my\s+)?memory\b"
    # German (de)
    r"|\bmerk(?:e)?\s+dir\b|\bmerke[:,\s]|\bspeicher(?:e|n)?\s+(?:das|dir|es|bitte|in\s+memory)?\b"
    r"|\bbehalt(?:e)?\s+(?:das|dir)\b|\bvergiss\s+nicht\b"
    r"|\b(?:vergiss|lösche?)\s*/\s*(?:lösche?|vergiss)\b"
    r"|\bvergiss\s+(?:das|bitte|alles|meine)\b"
    r"|\b(?:lösch\w*|entfern\w*|vergiss)\s+(?:\S+\s+){0,6}(?:aus\s+(?:dem\s+|deinem\s+|meinem\s+)?(?:gedächtnis|memory)|die\s+erinnerung|meine\s+erinnerung)\b"
    r"|\b(?:aktualisier\w*|änder\w*|korrigier\w*)\s+(?:\S+\s+){0,4}(?:gespeicherte\w*|erinnerung\w*|gedächtnis|memory|präferenz\w*)\b"
    r"|\bnicht\s+mehr\s+merken\b|\bin\s+memory\s+(?:speichern|merken|ablegen|aktualisieren|löschen)\b"
    # French (fr)
    r"|\bsouviens[-\s]toi\b|\brappelle[-\s]toi\b|\bn['’]oublie\s+pas\b|\bmémorise\b"
    r"|\b(?:mets|mettre)\s+[àa]\s+jour\s+(?:\S+\s+){0,3}m[ée]moire\b"
    r"|\b(?:modifie|change|corrige)\s+(?:\S+\s+){0,3}m[ée]moire\b"
    r"|\benregistre\s+(?:ça|cela|le)\s+(?:dans\s+(?:ta\s+)?m[ée]moire|pour\s+l['’]avenir)\b"
    r"|\b(?:oublie|supprime|efface)\s+(?:\S+\s+){0,5}(?:de\s+(?:ta\s+)?m[ée]moire|ma\s+m[ée]moire|ce\s+souvenir)\b"
    r"|\b(?:oublie|supprime|efface)\s+(?:ça|cela)\b"
    # Spanish (es), Portuguese (pt) & Italian (it)
    r"|\b(?:recuerda|acu[ée]rdate)\s+(?:de\s+|que\s+)\b|\bno\s+olvides\b|\bmemoriza\b"
    r"|\b(?:actualiza|cambia|corrige)\s+(?:\S+\s+){0,3}memoria\b"
    r"|\b(?:guarda|almacena)\s+(?:eso|esto)\s+en\s+(?:tu\s+)?memoria\b"
    r"|\b(?:olvida|borra|elimina)\s+(?:\S+\s+){0,5}(?:de\s+(?:tu\s+)?memoria|mi\s+memoria)\b"
    r"|\b(?:lembra|lembre-se)\s+(?:disso|que)\b|\bn[ãa]o\s+esquec\w+\b"
    r"|\b(?:atualiza|atualize|muda|mude)\s+(?:\S+\s+){0,3}mem[óo]ria\b"
    r"|\b(?:esque[çc]a|esquece|apaga|apague)\s+(?:\S+\s+){0,5}(?:da\s+mem[óo]ria|minha\s+mem[óo]ria)\b"
    r"|\b(?:ricorda|ricordati)\b|\bnon\s+dimenticare\b"
    r"|\b(?:aggiorna|cambia|correggi)\s+(?:\S+\s+){0,3}memoria\b"
    r"|\b(?:dimentica|cancella|elimina)\s+(?:\S+\s+){0,5}(?:dalla\s+memoria|la\s+memoria|questo)\b"
    # Dutch (nl) & Nordic (sv, da, no, fi)
    r"|\bonthoud\s+(?:dit|dat)\b|\bvergeet\s+niet\b"
    r"|\b(?:werk|pas)\s+(?:\S+\s+){0,3}(?:geheugen|voorkeur)\s+(?:bij|aan)\b"
    r"|\b(?:vergeet|verwijder|wis)\s+(?:\S+\s+){0,5}uit\s+(?:het\s+|je\s+|mijn\s+)?geheugen\b"
    r"|\b(?:kom\s+ih[åa]g|minns|gl[öo]m\s+inte|husk|glem\s+ikke|muista|[äa]l[äa]\s+unohda)\b"
    r"|\b(?:uppdatera|opdater|oppdater|p[äa]ivit[äa])\s+(?:\S+\s+){0,4}(?:minne\w*|hukommelse\w*|muisti\w*)\b"
    r"|\b(?:gl[öo]m|glem|slett?|radera|poista|unohda)\s+(?:\S+\s+){0,5}(?:fr[åa]n\s+minnet|fra\s+(?:minnet|hukommelsen)|muistista)\b"
    r"|\b(?:gl[öo]m|glem|slett?|radera|poista|unohda)\s+(?:det|dette|detta|se)\b"
    # Polish (pl), Czech (cs), Slovak (sk), Hungarian (hu), Romanian (ro)
    r"|\b(?:zapami[ęe]taj|nie\s+zapomnij|zaktualizuj\s+(?:\S+\s+){0,3}pami[ęe][ćc]|usu[ńn]\s+(?:\S+\s+){0,4}z\s+pami[ęe]ci|zapomnij\s+o)\b"
    r"|\b(?:zapamatuj\s+si|pamatuj\s+si|nezapome[ňn]|nezabudni|zapam[äa]taj\s+si|aktualizuj\s+(?:\S+\s+){0,3}pam[ěäe][ťt]|(?:sma[žz]|vyma[žz]|odstra[ňn])\s+(?:\S+\s+){0,4}z\s+pam[ěäe]ti|zapome[ňn]|zabudni)\b"
    r"|\b(?:jegyezd\s+meg|ne\s+felejtsd|friss[íi]tsd\s+(?:\S+\s+){0,3}mem[óo]ri[áa]\w*|t[öo]r[öo]ld\s+(?:\S+\s+){0,4}mem[óo]ri[áa]\w*|felejtsd\s+el)\b"
    r"|\b(?:re[țt]ine|nu\s+uita|actualizeaz[ăa]\s+(?:\S+\s+){0,3}memoria|[șs]terge\s+(?:\S+\s+){0,4}din\s+memorie|uit[ăa]\s+(?:asta|de))\b"
    # Russian (ru), Ukrainian (uk), Bulgarian (bg), Greek (el)
    r"|(?:запомни|не\s+забудь|сохрани\s+(?:в\s+памяти|это)|обнови\s+(?:\S+\s+){0,3}память|измени\s+в\s+памяти|удали\s+(?:\S+\s+){0,4}из\s+памяти|забудь\s+(?:это|об|про))"
    r"|(?:запам['’]?ятай|не\s+забудь|збережи\s+в\s+пам['’]?яті|онови\s+(?:\S+\s+){0,3}пам['’]?ять|видали\s+(?:\S+\s+){0,4}з\s+пам['’]?яті)"
    r"|(?:запомни|не\s+забравяй|актуализирай\s+(?:\S+\s+){0,3}паметта|изтрий\s+(?:\S+\s+){0,4}от\s+паметта|забрави\s+това)"
    r"|(?:θυμήσου|να\s+θυμάσαι|μην\s+ξεχάσεις|ενημέρωσε\s+(?:\S+\s+){0,3}μνήμη|διάγραψε\s+(?:\S+\s+){0,4}από\s+τη\s+μνήμη|ξέχασε\s+αυτό)"
    # Turkish (tr), Indonesian (id), Vietnamese (vi)
    r"|\b(?:hat[ıi]rla|unutma|haf[ıi]za\w*\s+(?:\S+\s+){0,5}g[üu]ncelle|haf[ıi]zadan\s+(?:\S+\s+){0,4}sil|haf[ıi]zan[ıi]\s+sil|bunu\s+unut)\b"
    r"|\b(?:ingat(?:\s+ini|\s+itu)?|jangan\s+lupa|perbarui\s+(?:\S+\s+){0,3}memori|hapus\s+(?:\S+\s+){0,4}dari\s+memori|lupakan\s+(?:itu|ini))\b"
    r"|\b(?:h[ãa]y\s+nh[ớo]|đ[ừu]ng\s+qu[êe]n|c[ậa]p\s+nh[ậa]t\s+(?:\S+\s+){0,3}b[ộo]\s+nh[ớo]|x[óo]a\s+(?:\S+\s+){0,4}kh[ỏo]i\s+b[ộo]\s+nh[ớo]|qu[êe]n\s+(?:c[áa]i\s+)?đ[óo])\b"
    # Arabic (ar) & Hindi (hi)
    r"|(?:تذكر|تذكّر|لا\s+تنس|احفظ\s+(?:هذا|في\s+الذاكرة)|حدّ?ث\s+(?:ذاكرتك|الذاكرة|ما\s+تتذكره|معلوماتي)|تحديث\s+(?:ذاكرتك|الذاكرة)|(?:احذف|امسح|أزل)\s+(?:\S+\s+){0,6}(?:من\s+)?(?:الذاكرة|ذاكرتك)|انسَ?\s+(?:هذا|ذلك|ما|أمر|موضوع|كل))"
    r"|(?:याद\s+रख|भूलना\s+मत|मेमोरी\s+(?:से\s+(?:हटा|मिटा|डिलीट)|में\s+(?:सेव|जोड़|सहेज|अपडेट|बदल)|(?:को\s+)?(?:अपडेट|बदल|हटा|डिलीट|साफ))|इसे\s+भूल\s+जा|भूल\s+जा(?:एं|ओ|ना))"
    # CJK: Chinese (zh), Japanese (ja), Korean (ko)
    r"|(?:请?记住|别忘了|记下来|保存到记忆|更新(?:我的)?记忆|修改(?:我的)?记忆|删除(?:这条)?记忆|(?:从|在)记忆中?(?:删除|移除|清除|更新|修改|保存)|(?:删除|更新|修改|忘掉|忘记)(?:我|你)?(?:的|这条|关于)?[^。！？\n]{0,12}记忆|忘掉(?:这个|那个)|忘记(?:这个|我的))"
    r"|(?:覚えて(?:おいて|ください)|忘れないで|記憶(?:に保存|を更新|を変更|から削除|を消して)|記憶から[^。！？\n]{0,12}(?:削除|消し)|メモリ(?:から削除|を更新|に保存)|忘れて(?:ください)?)"
    r"|(?:기억해\s*줘|기억해주세요|잊지\s*마|메모리에\s*저장|메모리(?:에서\s*(?:삭제|지워|제거)|를?\s*(?:업데이트|수정|변경)|에\s*저장)|기억(?:에서\s*(?:삭제|지워|제거)|을?\s*(?:업데이트|수정|변경|삭제|지워))|잊어\s*줘|잊어버려)"
    r")"
)


def has_explicit_only_instructions(system_text: str) -> bool:
    """Return True if `system_text` carries explicit-only memory trigger instructions."""
    txt = str(system_text or "")
    return EXPLICIT_BANNER_MARKER in txt or "DO NOT use any memory tools" in txt


def has_explicit_memory_cue(text: str) -> bool:
    """Return True if `text` contains an explicit 28-language remember/update/delete cue."""
    return bool(EXPLICIT_MEMORY_CUE_RE.search(str(text or "")))


def format_memory_review_user_message(content: str) -> str:
    """Append `MEMORY_REVIEW_REMINDER` idempotently to a memory-review transcript."""
    txt = str(content or "").rstrip()
    if MEMORY_REVIEW_REMINDER in txt:
        return txt
    if not txt:
        return MEMORY_REVIEW_REMINDER
    return f"{txt}\n\n{MEMORY_REVIEW_REMINDER}"


def get_librechat_title_tool(mode: str = "structured") -> List[Dict[str, Any]]:
    """Return the OpenAI-compatible `title` tool schema for completion or structured mode."""
    m = str(mode or "structured").strip().lower()
    if m in ("completion", "title_comp", "titleonly", "title_only"):
        return [
            {
                "type": "function",
                "function": {
                    "name": "title",
                    "description": "Provide a concise, 5-word-or-less title for the conversation, using title case conventions.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {
                                "type": "string",
                                "description": "The concise 5-word-or-less conversation title.",
                            },
                        },
                        "required": ["title"],
                    },
                },
            }
        ]
    return [
        {
            "type": "function",
            "function": {
                "name": "title",
                "description": "Analyze this conversation and extract the primary language and a concise 5-word-or-less title.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "language": {
                            "type": "string",
                            "description": "The primary language of the conversation (e.g., English, German, Spanish).",
                        },
                        "title": {
                            "type": "string",
                            "description": "The concise 5-word-or-less title in the conversation's language.",
                        },
                    },
                    "required": ["language", "title"],
                },
            },
        }
    ]


def format_title_prompt(convo: str, mode: str = "structured") -> str:
    """Format a conversation transcript using the standard LibreChat title prompt."""
    m = str(mode or "structured").strip().lower()
    if m in ("completion", "title_comp", "titleonly", "title_only"):
        return DEFAULT_TITLE_COMPLETION_PROMPT.format(convo=convo)
    return DEFAULT_TITLE_STRUCTURED_PROMPT.format(convo=convo)


def canonicalize_reasoning_effort(val: Optional[str]) -> Optional[str]:
    """Normalize reasoning effort aliases to canonical `none|xlow|low|medium|high|xhigh` or `None`."""
    if val is None:
        return None
    s = str(val).strip().lower()
    if not s or s in ("omitted", "unset", "default"):
        return None
    if s in ("none", "no_think", "off", "disabled", "false"):
        return "none"
    if s in ("xlow", "extra-low", "extra_low", "minimal", "min"):
        return "xlow"
    if s == "low":
        return "low"
    if s in ("medium", "med", "normal"):
        return "medium"
    if s == "high":
        return "high"
    if s in ("xhigh", "extra-high", "extra_high", "max"):
        return "xhigh"
    return "medium"


def canonicalize_memorization_effort(val: Optional[str]) -> Optional[str]:
    """Normalize memorization effort aliases to canonical `none|low|medium|high|xhigh` or `None`."""
    if val is None:
        return None
    s = str(val).strip().lower()
    if not s or s in ("omitted", "unset", "default"):
        return None
    if s in ("none", "off"):
        return "none"
    if s in ("low", "minimal", "min", "xlow"):
        return "low"
    if s in ("medium", "med"):
        return "medium"
    if s == "high":
        return "high"
    if s in ("xhigh", "extra-high", "extra_high", "max", "all"):
        return "xhigh"
    return "medium"


def estimate_memory_tokens(text: str) -> int:
    """Approximate LibreChat token count for a memory entry string."""
    s = (text or "").strip()
    if not s:
        return 0
    return max(4, int(len(s) / 4) + 2)


def normalize_memory_key(raw_key: Optional[str], valid_keys: Optional[Sequence[str]] = None) -> str:
    """Map an arbitrary or aliased memory key onto the configured `valid_keys` schema."""
    s = str(raw_key or "context").strip().lower()
    alias = {
        "preference": "preferences",
        "preferences": "preferences",
        "user_preferences": "user_preferences",
        "work": "work_info",
        "work_info": "work_info",
        "career": "work_info",
        "personal": "personal_info",
        "personal_info": "personal_info",
        "personal_information": "personal_information",
        "profile": "personal_info",
        "user_profile": "personal_info",
        "skill": "skills",
        "skills": "skills",
        "learned_facts": "learned_facts",
        "interest": "interests",
        "interests": "interests",
        "hobby": "interests",
        "hobbies": "interests",
        "context": "context",
        "conversation_context": "conversation_context",
        "project": "context",
        "project_context": "context",
    }
    canon = alias.get(s, s)
    if valid_keys:
        vk_list = list(valid_keys)
        if canon in vk_list:
            return canon
        # Classify unknown descriptive snake_case keys semantically before mapping
        if s not in alias:
            if any(w in s for w in ("prefer", "style", "comm", "diet", "allerg", "lactose", "gluten", "vegan", "unit", "caffeine", "sleep")):
                canon = "preferences"
            elif any(w in s for w in ("work", "job", "career", "occup", "office", "company", "shift", "schedule", "client", "accountant", "engineer", "trainer", "glazier", "underwrit", "monitor")):
                canon = "work_info"
            elif any(w in s for w in ("personal", "house", "family", "spouse", "toddler", "partner", "home", "apart", "pet", "cat", "dog", "bird", "hen", "aquarium", "health", "living")):
                canon = "personal_info"
            elif any(w in s for w in ("skill", "tech", "stack", "tool", "software", "repair", "workshop", "calibrat", "edit", "device", "code", "certif", "licen")):
                canon = "skills"
            elif any(w in s for w in ("interest", "hobby", "hobbies", "garden", "sport", "rowing", "tennis", "sketch", "collect", "ceramic", "botan", "parkour", "music")):
                canon = "interests"
            elif any(w in s for w in ("context", "trip", "plan", "exam", "project", "commute", "transport", "bike", "cycling", "van", "scooter", "rail", "note", "goal", "audit")):
                canon = "context"
        # Semantic mapping into librechat_docs_4 (official LibreChat docs schema)
        if set(vk_list) == set(LIBRECHAT_DOCS_4_KEYS):
            if canon in ("preferences", "user_preferences"):
                return "user_preferences"
            if canon in ("personal_info", "personal_information"):
                return "personal_information"
            if canon in ("skills", "interests", "work_info", "learned_facts", "technical_stack", "background"):
                return "learned_facts"
            return "conversation_context"
        # Mapping into default_6 or alt_valid_keys
        if canon == "user_preferences" and "preferences" in vk_list:
            return "preferences"
        if canon == "personal_information" and "personal_info" in vk_list:
            return "personal_info"
        if canon == "conversation_context" and "context" in vk_list:
            return "context"
        if canon == "learned_facts":
            for cand in ("skills", "work_info", "interests", "notes"):
                if cand in vk_list:
                    return cand
        if canon == "context" and "project_context" in vk_list:
            return "project_context"
        if canon == "preferences" and "user_preferences" in vk_list:
            return "user_preferences"
        if canon == "personal_info" and "background" in vk_list:
            return "background"
        if canon == "skills" and "technical_stack" in vk_list:
            return "technical_stack"
        if canon == "interests" and "goals" in vk_list:
            return "goals"
        if canon == "context" and "notes" in vk_list:
            return "notes"
        return vk_list[0]
    return canon if canon else "context"


def get_librechat_memory_tools(valid_keys: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """Build OpenAI-compatible `set_memory` and `delete_memory` tool schemas."""
    vk = list(valid_keys) if valid_keys else []
    has_vk = len(vk) > 0
    vk_joined = ", ".join(vk)
    return [
        {
            "type": "function",
            "function": {
                "name": "set_memory",
                "description": SET_MEMORY_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "key": {
                            "type": "string",
                            "description": (
                                f"The key of the memory value. Must be one of: {vk_joined}"
                                if has_vk
                                else "The key identifier for this memory"
                            ),
                        },
                        "value": {
                            "type": "string",
                            "description": "Value MUST be a complete sentence that fully describes relevant user information.",
                        },
                    },
                    "required": ["key", "value"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "delete_memory",
                "description": DELETE_MEMORY_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "key": {
                            "type": "string",
                            "description": (
                                f"The key of the memory to delete. Must be one of: {vk_joined}"
                                if has_vk
                                else "The key identifier of the memory to delete"
                            ),
                        },
                    },
                    "required": ["key"],
                },
            },
        },
    ]


def get_default_memory_instructions(
    valid_keys: Optional[Sequence[str]] = None,
    token_limit: Optional[int] = None,
) -> str:
    """Build LibreChat's default explicit-only memory system instructions."""
    vk = list(valid_keys) if valid_keys else []
    vk_block = f"\nVALID KEYS: {', '.join(vk)}" if vk else ""
    tl_block = f"\nTOKEN LIMIT: Maximum {token_limit} tokens across all memory values." if token_limit else ""
    return (
        "Use the `set_memory` tool to save important information about the user, "
        "but ONLY when the user has requested you to remember something.\n\n"
        "The `delete_memory` tool should only be used in two scenarios:\n"
        "  1. When the user explicitly asks to forget or remove specific information\n"
        "  2. When updating existing memories, use the `set_memory` tool instead of deleting and re-adding the memory.\n\n"
        "1. ONLY use memory tools when the user requests memory actions with phrases like:\n"
        '   - "Remember [that] [I]..."\n'
        '   - "Don\'t forget [that] [I]..."\n'
        '   - "Please remember..."\n'
        '   - "Store this..."\n'
        '   - "Forget [that] [I]..."\n'
        '   - "Delete the memory about..."\n\n'
        "2. NEVER store information just because the user mentioned it in conversation.\n\n"
        "3. NEVER use memory tools when the user asks you to use other tools or invoke tools in general.\n\n"
        "4. Memory tools are ONLY for memory requests, not for general tool usage.\n\n"
        "5. If the user doesn't ask you to remember or forget something, DO NOT use any memory tools.\n\n"
        f"{vk_block}\n\n"
        f"{tl_block}\n\n"
        "When in doubt, and the user hasn't asked to remember or forget anything, END THE TURN IMMEDIATELY."
    )


def format_existing_memories_block(
    entries: Optional[Sequence[Dict[str, Any]]] = None,
    token_limit: Optional[int] = None,
    default_date: str = "2026-10-18",
) -> str:
    """Render `# Memory Status:` and `# Existing memory:` blocks matching LibreChat wire format."""
    items = list(entries or [])
    if items:
        lines: List[str] = []
        total_toks = 0
        for idx, item in enumerate(items):
            date_s = str(item.get("date") or default_date)
            key_s = str(item.get("key") or "context")
            val_s = str(item.get("value") or "").strip()
            tok_n = int(item.get("tokens") or estimate_memory_tokens(val_s))
            total_toks += tok_n
            show_tok = bool(token_limit) or bool(item.get("show_tokens", False))
            tok_info = f" [{tok_n} tokens]" if show_tok else ""
            lines.append(f'{idx + 1}. [{date_s}]. ["key": "{key_s}"]{tok_info}. ["value": "{val_s}"]')
        mem_str = "\n\n".join(lines)
    else:
        total_toks = 0
        mem_str = ""

    rendered_mem = mem_str if mem_str else ("No existing memories" if token_limit else "")

    if token_limit:
        rem = max(int(token_limit) - total_toks, 0)
        return (
            f"# Memory Status:\n"
            f"Current memory usage: {total_toks} tokens\n"
            f"Token limit: {int(token_limit)} tokens\n"
            f"Remaining capacity: {rem} tokens\n\n"
            f"# Existing memory:\n{rendered_mem}"
        )
    return f"# Existing memory:\n{rendered_mem}"


def check_token_limit_headroom(entries: Sequence[Dict[str, Any]], token_limit: Optional[int]) -> Tuple[int, Optional[int], bool]:
    """Compute `(used_tokens, remaining_tokens, fits)` against `token_limit`."""
    total = sum(int(e.get("tokens") or estimate_memory_tokens(str(e.get("value") or ""))) for e in entries)
    if not token_limit:
        return total, None, True
    rem = int(token_limit) - total
    return total, rem, rem >= 0


def _run_self_test() -> None:
    sample_entries = [
        {"date": "2026-10-05", "key": "user_preferences", "value": "User prefers concise code snippets.", "tokens": 10},
        {"date": "2026-11-12", "key": "personal_information", "value": "User lives in Berlin.", "tokens": 8},
    ]

    # 1. Verify librechat_docs_4 (official LibreChat docs)
    blk_4 = format_existing_memories_block(sample_entries, token_limit=2000)
    assert "# Memory Status:\nCurrent memory usage: 18 tokens\nToken limit: 2000 tokens\nRemaining capacity: 1982 tokens" in blk_4
    assert '[10 tokens]' in blk_4
    tools_4 = get_librechat_memory_tools(LIBRECHAT_DOCS_4_KEYS)
    assert "user_preferences, conversation_context, personal_information, learned_facts" in tools_4[0]["function"]["parameters"]["properties"]["key"]["description"]
    instr_4 = get_default_memory_instructions(LIBRECHAT_DOCS_4_KEYS, token_limit=2000)
    assert "VALID KEYS: user_preferences, conversation_context, personal_information, learned_facts" in instr_4
    assert "TOKEN LIMIT: Maximum 2000 tokens" in instr_4

    # 2. Verify key normalization across all 4 schema modes
    assert normalize_memory_key("hobbies", LIBRECHAT_DOCS_4_KEYS) == "learned_facts"
    assert normalize_memory_key("interests", LIBRECHAT_DOCS_4_KEYS) == "learned_facts"
    assert normalize_memory_key("preferences", LIBRECHAT_DOCS_4_KEYS) == "user_preferences"
    assert normalize_memory_key("personal_info", LIBRECHAT_DOCS_4_KEYS) == "personal_information"
    assert normalize_memory_key("context", LIBRECHAT_DOCS_4_KEYS) == "conversation_context"
    assert normalize_memory_key("user_preferences", DEFAULT_VALID_KEYS) == "preferences"
    assert normalize_memory_key("personal_information", DEFAULT_VALID_KEYS) == "personal_info"
    assert normalize_memory_key("custom_hobby_key", None) == "custom_hobby_key"

    # 3. Verify token limit headroom
    used, rem, ok = check_token_limit_headroom(sample_entries, 2000)
    assert used == 18 and rem == 1982 and ok

    # 4. Verify MEMORY_REVIEW_REMINDER, explicit banner/cue guards, and title helpers
    msg_with_rem = format_memory_review_user_message("I live in Munich.")
    assert MEMORY_REVIEW_REMINDER in msg_with_rem
    assert format_memory_review_user_message(msg_with_rem) == msg_with_rem  # idempotent
    assert has_explicit_only_instructions(instr_4) is True
    assert has_explicit_only_instructions(PROACTIVE_MEMORY_INSTRUCTIONS[1]) is False
    assert has_explicit_memory_cue("Please remember that I am vegetarian.") is True
    assert has_explicit_memory_cue("Merk dir bitte, dass ich keinen Kaffee mag.") is True
    assert has_explicit_memory_cue("Please update my saved schedule in memory.") is True
    assert has_explicit_memory_cue("Aktualisiere meine gespeicherten Präferenzen.") is True
    assert has_explicit_memory_cue("Mets à jour ta mémoire sur mon travail.") is True
    assert has_explicit_memory_cue("Actualiza mi memoria con el nuevo horario.") is True
    assert has_explicit_memory_cue("Обнови мою память: я переехал.") is True
    assert has_explicit_memory_cue("请更新我的记忆，我已经换工作了。") is True
    assert has_explicit_memory_cue("記憶を更新してください。") is True
    assert has_explicit_memory_cue("기억을 업데이트해 줘.") is True
    assert has_explicit_memory_cue("تذكر أنني انتقلت إلى برلين.") is True
    assert has_explicit_memory_cue("कृपया इसे मेमोरी अपडेट करें।") is True
    assert has_explicit_memory_cue("Zapamiętaj proszę ten adres.") is True
    assert has_explicit_memory_cue("Explain how Kubernetes Ingress works.") is False
    assert has_explicit_memory_cue("How do I delete a git branch cleanly?") is False
    assert has_explicit_memory_cue("Can you update this Python function to handle None?") is False
    assert has_explicit_memory_cue("Remember when we went to Paris in 2019?") is False
    assert has_explicit_memory_cue("I forgot my umbrella on the train and need RAM memory stats.") is False
    assert has_explicit_memory_cue("Please delete this file from the repository.") is False
    # 28-language filled-in explicit update & delete coverage
    _28l_samples = [
        ("Please update my saved address in memory.", "Please delete my old office address from memory."),
        ("Bitte aktualisiere meine gespeicherte Adresse.", "Bitte lösche meine alte Adresse aus dem Gedächtnis."),
        ("Mets à jour ta mémoire sur mon poste.", "Supprime mon ancienne adresse de ta mémoire."),
        ("Actualiza mi memoria con mi nuevo horario.", "Elimina mi dirección anterior de tu memoria."),
        ("Atualize a minha memória sobre meu trabalho.", "Apague meu endereço antigo da memória."),
        ("Aggiorna la mia memoria sul mio ufficio.", "Cancella il mio vecchio indirizzo dalla memoria."),
        ("Werk mijn geheugen bij met mijn nieuwe rol.", "Verwijder mijn oude adres uit je geheugen."),
        ("Zaktualizuj moją pamięć odnośnie pracy.", "Usuń mój stary adres z pamięci."),
        ("Обнови мою память о новом адресе.", "Удали мой старый адрес из памяти."),
        ("Онови пам'ять щодо моєї роботи.", "Видали стару адресу з пам'яті."),
        ("Aktualizuj paměť ohledně nové práce.", "Vymaž starou adresu z paměti."),
        ("Aktualizuj pamäť ohľadom novej práce.", "Vymaž starú adresu z pamäti."),
        ("Frissítsd a memóriámat a munkámról.", "Töröld a régi címemet a memóriából."),
        ("Actualizează memoria cu privire la rol.", "Șterge adresa veche din memorie."),
        ("Актуализирай паметта ми за адреса.", "Изтрий стария ми адрес от паметта."),
        ("Ενημέρωσε τη μνήμη μου για τη δουλειά.", "Διάγραψε την παλιά διεύθυνση από τη μνήμη."),
        ("Uppdatera mitt minne om mitt jobb.", "Radera min gamla adress från minnet."),
        ("Opdater min hukommelse om mit arbejde.", "Slet min gamle adresse fra hukommelsen."),
        ("Oppdater minnet mitt om jobben min.", "Slett den gamle adressen fra minnet."),
        ("Päivitä muistia koskien työtäni.", "Poista vanha osoitteeni muistista."),
        ("Hafızanı yeni görevimle güncelle.", "Eski adresimi hafızadan sil."),
        ("حدّث ذاكرتك بخصوص عملي الجديد.", "احذف عنواني القديم من الذاكرة."),
        ("कृपया मेरी मेमोरी अपडेट करें।", "कृपया मेरा पुराना पता मेमोरी से हटा दें।"),
        ("Perbarui memori saya tentang pekerjaan.", "Hapus alamat lama saya dari memori."),
        ("Cập nhật bộ nhớ của tôi về công việc.", "Xóa địa chỉ cũ khỏi bộ nhớ."),
        ("请更新我的记忆，关于我的新工作。", "请从记忆中删除我的旧地址。"),
        ("仕事について記憶を更新してください。", "古い住所を記憶から削除してください。"),
        ("내 직업 기억을 업데이트해 줘.", "내 옛 주소를 메모리에서 삭제해 줘."),
    ]
    for _u_txt, _d_txt in _28l_samples:
        assert has_explicit_memory_cue(_u_txt) is True, f"Missed explicit update: {_u_txt}"
        assert has_explicit_memory_cue(_d_txt) is True, f"Missed explicit delete: {_d_txt}"
    t_comp = get_librechat_title_tool("completion")
    t_struct = get_librechat_title_tool("structured")
    assert t_comp[0]["function"]["parameters"]["required"] == ["title"]
    assert t_struct[0]["function"]["parameters"]["required"] == ["language", "title"]
    assert "Conversation:" in format_title_prompt("User: Hi\nAssistant: Hello", "completion")
    assert "Analyze this conversation" in format_title_prompt("User: Hi\nAssistant: Hello", "structured")

    # 5. Verify title meta-suffix sanitizer ('Title Summary' / 'Title Request' + leading space)
    assert sanitize_title_meta_suffix("Test 123 Title Summary") == ("Test 123", True)
    assert sanitize_title_meta_suffix("Chess Website Title Request") == ("Chess Website", True)
    assert sanitize_title_meta_suffix("Math Problem Title Request") == ("Math Problem", True)
    assert sanitize_title_meta_suffix("Title: Test123") == ("Test123", True)
    assert sanitize_title_meta_suffix("Title summarizing user inquiry") == ("", True)
    assert sanitize_title_meta_suffix("Robot Obedience Chat Title") == ("Robot Obedience", True)
    assert sanitize_title_meta_suffix("Pull Request Review") == ("Pull Request Review", False)
    assert sanitize_title_meta_suffix("Sketchbook Subtitle Request") == ("Sketchbook Subtitle Request", False)
    assert sanitize_title_meta_suffix("Supply Chain Executive Title") == ("Supply Chain Executive Title", False)
    sb_j, ch_j, ok_j = sanitize_title_answer_body('{"language": "English", "title": "Math Problem Title Request"}', "title_struct")
    assert ok_j and ch_j and json.loads(sb_j)["title"] == "Math Problem"
    assert extract_convo_from_title_prompt(format_title_prompt("User: test123", "completion")) == "User: test123"

    print("[PASS] librechat_docs_4 (official docs) wire format & tokenLimit=2000")
    print("[PASS] default_6, alt_valid_keys, open_snake_case key mapping")
    print("[PASS] token_limit headroom checker")
    print("[PASS] MEMORY_REVIEW_REMINDER, explicit banner/cue helpers & title tool schemas")
    print("[PASS] Title meta-suffix sanitizer & custom title prompt builder")
    print("[SELF-TEST OK] LibreChat protocol v4 verified cleanly!")


def main() -> None:
    """CLI entry point for `protocol_v4` (`--self-test`)."""
    parser = argparse.ArgumentParser(description="LibreChat Protocol v4 helper & self-test")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        _run_self_test()


if __name__ == "__main__":
    main()
