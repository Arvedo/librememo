#!/usr/bin/env python3
"""Minimal pure-stdlib LibreChat memory protocol helpers for LibreMemo V2."""

from __future__ import annotations

import re
from typing import List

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

# 28-language explicit memory save/update/delete cue detector (vanilla LibreChat compatible)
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


def estimate_memory_tokens(text: str) -> int:
    """Approximate LibreChat token count for a single memory value string."""
    s = (text or "").strip()
    if not s:
        return 0
    return max(4, int(len(s) / 4) + 2)


def has_explicit_memory_cue(text: str) -> bool:
    """Return True if `text` contains an explicit 28-language remember/update/delete cue."""
    return bool(EXPLICIT_MEMORY_CUE_RE.search(str(text or "")))
