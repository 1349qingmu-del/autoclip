"""Unified bilingual (ZH/EN/JA) discourse rule library for Editorial Clip Engine v2.

Single source of truth for:
- Inline noise tag stripping (`[music]`, `[laughter]`, `[applause]`, etc.)
- Question clause detection (with self-rhetorical tag exclusion)
- Topic-pivot opener detection
- Syntactically dangling EOF clause detection
- Short backchannel utterance detection
- Show intro/outro & subscribe CTA detection
- Zero-dependency Traditional->Simplified ZH + quote normalization

All patterns are generalized lexical/syntactic rules; no case-specific phrases.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from backend.pipeline.editorial_v2.ts_characters import _TRAD_TO_SIMP_TABLE

# ---------------------------------------------------------------------------
# Inline noise tags ([music], [laughter], [applause], etc.)
# ---------------------------------------------------------------------------
_MUSIC_TAG_RE = re.compile(
    r"(?:"
    r"[\[\(（【]\s*(?:music|background\s+music|bgm|singing|song|intro\s+music|outro\s+music"
    r"|音乐|音樂|背景音乐|背景音樂|歌声|歌聲|片头曲|片尾曲|音楽|ミュージック)\s*[\]\)）】]"
    r"|♪[^♪]{0,80}♪|♪+"
    r")",
    re.IGNORECASE,
)

_LAUGHTER_TAG_RE = re.compile(
    r"[\[\(（【]\s*(?:laughter|laughing|laughs|chuckles?|giggles?|applause|cheering|clapping"
    r"|笑声|笑聲|大笑|轻笑|掌声|掌聲|鼓掌|欢呼|歡呼|笑い|拍手)\s*[\]\)）】]",
    re.IGNORECASE,
)

_GENERIC_NOISE_TAG_RE = re.compile(
    r"[\[\(（【]\s*(?:inaudible|unintelligible|crosstalk|silence|sighs?|coughs?|clears?\s+throat"
    r"|noise|static|beep|bleep|sfx|sound\s+effect|foreign|speaking\s+\w+"
    r"|静音|靜音|杂音|雜音|叹气|嘆氣|咳嗽|音效)\s*[\]\)）】]",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Speaker markers (>>, -, Speaker:)
# ---------------------------------------------------------------------------
_EXPLICIT_CHEVRON_RE = re.compile(r"^\s*>>+\s*")
_EXPLICIT_DASH_RE = re.compile(r"^\s*[-—–]\s+(?=\S)")
_EXPLICIT_NAMED_SPEAKER_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9 _.-]{0,24}|[\u4e00-\u9fff]{1,6})\s*[:：]\s+(?=\S)"
)
_NON_SPEAKER_PREFIXES = frozenset({
    "http", "https", "note", "tip", "warning", "example", "eg", "ie", "vs",
    "chapter", "part", "step", "question", "answer",
})

# ---------------------------------------------------------------------------
# Question detection (ZH / EN / JA) + rhetorical tag exclusion
# ---------------------------------------------------------------------------
_RHETORICAL_TAG_EN_RE = re.compile(
    r"(?:,\s*|\s+)(?:you\s+know|ya\s+know|right|isn't\s+it|aren't\s+they|don't\s+you\s+think"
    r"|wouldn't\s+you\s+say|huh|okay|ok)\s*\?[\"'”」』]*\s*$",
    re.IGNORECASE,
)

_RHETORICAL_TAG_ZH_RE = re.compile(
    r"(?:[，,]\s*)?(?:对吧|對吧|是吧|是不是呢|对不对呢|對不對呢|对不对呀|對不對呀|不是吗|不是嗎)\s*[？?\"'”」』]*\s*$"
)

_RHETORICAL_TAG_JA_RE = re.compile(
    r"(?:ですよね|じゃないですか|ね)\s*[？?」』]*\s*$"
)

_PUNCTUATED_QUESTION_RE = re.compile(r"[?？][\"'”」』]*\s*$")

_JA_QUESTION_END_RE = re.compile(
    r"(?:ですか|ますか|でしょうか|ませんか|でしたか|ましたか|のか|かな)[」』\"']?\s*$"
)

_ZH_QUESTION_END_RE = re.compile(r"(?:吗|嗎|呢)[」』\"']?\s*$")

_ZH_LEXICAL_QUESTION_RE = re.compile(
    r"(?:"
    r"哪一(?:年|天|个|個|位|次|场|場|部|首|段|集|种|種)|哪个|哪個|哪里|哪裡|哪儿|哪兒"
    r"|(?<!这就是)(?<!這就是)(?<!那是)(?<!正是)(?<!明白)(?<!知道)(?<!理解)为什么(?!不呢|说起来)"
    r"|(?<!这就是)(?<!這就是)(?<!那是)(?<!正是)(?<!明白)(?<!知道)(?<!理解)為什麼(?!不呢|說起來)"
    r"|(?<!不管)(?<!无论)(?<!無論)(?<!不知道)(?<!不管你)怎么(?:样|樣|看|办|辦|会|會|理解|想|评价|評價)"
    r"|(?<!不管)(?<!无论)(?<!無論)(?<!不知道)(?<!不管你)怎麼(?:样|樣|看|办|辦|会|會|理解|想|评价|評價)"
    r"|(?:到底|究竟)?是什么(?:原因|让你|讓你|契机|契機|感觉|感覺|意思|时候|時候)?"
    r"|(?:到底|究竟)?是什麼(?:原因|让你|讓你|契机|契機|感觉|感覺|意思|时候|時候)?"
    r"|有哪些|是不是(?!呢)|有没有|有沒有|会不会|會不會|对不对(?!呢|呀)|對不對(?!呢|呀)"
    r"|可不可以|能不能|可否|能否|多久|多少(?:年|人|钱|錢|次|个|個)?"
    r"|后来呢|後來呢|然后呢|然後呢|那你呢|您怎么看|您怎麼看|你怎么看|你怎麼看"
    r")"
)

_EN_LEXICAL_QUESTION_OPENER_RE = re.compile(
    r"^(?:(?:so|and|but|well|now|wait|actually|okay|ok)\s*,?\s+)?"
    r"(?:"
    r"(?:do|does|did|are|is|was|were|have|has|had|can|could|would|should|will|won't|don't|didn't|isn't|aren't)\s+"
    r"(?:you|we|they|it|that|this|there|he|she|anybody|anyone|people)\b"
    r"|(?:what|why|how|when|where|who|which)\s+"
    r"(?:do|does|did|are|is|was|were|have|has|had|can|could|would|should|will|'s|'re|'d)\b"
    r"|(?:what|which)\s+\w+\s+(?:do|does|did|are|is|was|were|can|could|would|should|will)\b"
    r")",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")
_EN_STUTTER_DEDUPE_RE = re.compile(r"\b([A-Za-z]+)(?:\s+\1)+\b", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Topic-pivot openers (ZH / EN / JA)
# ---------------------------------------------------------------------------
_TOPIC_PIVOT_OPENER_RE = re.compile(
    r"^(?:(?:so|and|now|okay|ok|alright|well)\s*,?\s+)?"
    r"(?:"
    r"another\s+(?:version|question|angle|thing|aspect|topic|side|point|area)\s+(?:of\s+this|is|here|for|to)\b"
    r"|moving\s+on\s+to\b|let(?:'s|\s+us)\s+(?:move\s+on|shift\s+to|switch\s+to|talk\s+about\s+another)\b"
    r"|shifting\s+gears?\b|switching\s+gears?\b|switching\s+topics?\b|changing\s+the\s+subject\b"
    r"|on\s+a\s+different\s+(?:note|topic)\b|(?:my\s+)?next\s+(?:question|topic)\b"
    r"|接下来(?:我们|我們|想|来|來)?(?:聊聊|谈谈|談談|看看|进入|進入|问|問)?"
    r"|接下來(?:我们|我們|想|来|來)?(?:聊聊|谈谈|談談|看看|进入|進入|问|問)?"
    r"|另外(?:一个|一個|还有|還有)(?:问题|問題|话题|話題|角度|方面|维度|維度)?"
    r"|说到这个|說到這個|说到这里|說到這裡"
    r"|换个(?:话题|話題|角度)|換個(?:话题|話題|角度)"
    r"|下一个(?:问题|問題|话题|話題)|下一個(?:问题|問題|话题|話題)"
    r"|再问(?:一个|一個|您一个|您一個)|再問(?:一个|一個|您一个|您一個)"
    r"|次の質問|話題を変えて|別の話題|もう一つの質問"
    r")",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Dangling EOF clauses (generalized syntactic rules, zero case-specific phrases)
# ---------------------------------------------------------------------------
_DANGLING_PUNCT_RE = re.compile(r"(?:\.{2,}|…|[,，、;；:：—\-])\s*$")

# Strict EN function words that cannot grammatically end a clause even if followed by stray punctuation
_DANGLING_EN_STRICT_RE = re.compile(
    r"\b(?:the|a|an|and|or|but|because|although|though|unless|until|since|whereas"
    r"|your|my|our|their|his|her|its|which|who|whom|whose|into|onto|from|between|through)\s*[,;:\-—]*$",
    re.IGNORECASE,
)

# EN prepositions/auxiliaries/conjunctions that are dangling when there is no terminal sentence punctuation (.?!)
_DANGLING_EN_UNPUNCT_RE = re.compile(
    r"\b(?:to|of|for|with|at|by|in|on|about|as|if|when|while|that|than|so|like"
    r"|is|are|was|were|be|been|being|have|has|had|do|does|did|will|would|shall|should|can|could|may|might|must"
    r"|not|very|just)\s*$",
    re.IGNORECASE,
)

_DANGLING_ZH_RE = re.compile(
    r"(?:"
    r"(?:因为|因為|所以|但是|不过|不過|而且|如果|虽然|雖然|或者|以及|并且|並且|还是|還是|然而|然后|然後"
    r"|把|被|跟|和|与|與|从|從|向|往|对于|對於|关于|關於|给|給|让|讓|使|正在|开始|開始|成为|成為|变成|變成|是一个|是一個|有一个|有一個)\s*$"
    r"|^(?:因为|因為|如果|虽然|雖然|尽管|儘管|当|當)[^，。！？,\.!\?]{0,10}(?:我|你|他|她|它|我们|我們|你们|你們|他们|他們|大家|这个|這個|那个|那個)\s*$"
    r"|(?:把|一个|一個|一种|一種|那些|这些|這些|某个|某個|某种|某種|非常|很|更)[^，。！？,\.!\?]{1,8}[的之]\s*$"
    r"|[地得着著之而且则則]\s*$"
    r")"
)

_TERMINAL_PUNCT_RE = re.compile(r"[.?!。？！][\"'”」』]*\s*$")

# ---------------------------------------------------------------------------
# Backchannels (<= 1.6s, <= 3 words)
# ---------------------------------------------------------------------------
_BACKCHANNEL_EN = frozenset({
    "yeah", "yes", "yep", "yup", "yea", "ya", "right", "mhm", "mm", "hmm", "hm",
    "uh", "uh-huh", "uh huh", "mm-hmm", "mm hmm", "okay", "ok", "sure", "true",
    "totally", "exactly", "indeed", "wow", "oh", "ah", "aha", "huh", "nice",
    "cool", "great", "interesting", "amazing", "crazy", "wild", "got it", "i see",
    "fair enough", "makes sense", "for sure", "of course", "100%", "100 percent",
    "yeah yeah", "right right", "no way", "totally agree", "i agree", "thank you",
    "thanks",
})

_BACKCHANNEL_CJK = frozenset({
    "嗯", "嗯嗯", "嗯嗯嗯", "对", "對", "对对", "對對", "对对对", "是的", "是",
    "好", "好的", "明白", "没错", "沒錯", "确实", "確實", "哈哈", "哈哈哈",
    "哦", "喔", "啊", "行", "可以", "了解", "真的", "是吗", "是嗎", "对呀", "對呀",
    "はい", "うん", "ええ", "そうですね", "なるほど", "わかります", "そう",
})

# ---------------------------------------------------------------------------
# Intro / Outro / Subscribe CTA patterns
# ---------------------------------------------------------------------------
_INTRO_OUTRO_RE = re.compile(
    r"(?:"
    r"welcome\s+(?:back\s+)?to\s+(?:the|our|this|another)\b"
    r"|thanks?\s+for\s+(?:watching|listening|tuning\s+in|joining)\b"
    r"|thank\s+you\s+(?:so\s+much\s+)?for\s+(?:watching|listening|tuning\s+in)\b"
    r"|hit\s+(?:that|the)\s+like(?:\s+and\s+sub(?:scribe)?)?\b"
    r"|like\s+and\s+sub(?:scribe)?\b|don't\s+forget\s+to\s+subscribe\b"
    r"|subscribe\s+to\s+(?:the|our|my)\s+channel\b"
    r"|(?:today's|our)\s+guest\s+(?:today\s+)?is\b|joining\s+us\s+today\b"
    r"|see\s+you\s+(?:all\s+)?in\s+the\s+next\s+(?:one|video|episode)\b"
    r"|check\s+out\s+the\s+link\s+in\s+the\s+description\b"
    r"|this\s+(?:video|episode)\s+is\s+sponsored\s+by\b"
    r"|欢迎(?:你|大家)?收看|歡迎(?:你|大家)?收看|欢迎来到|歡迎來到|欢迎回到|歡迎回到"
    r"|大家好[，,\s]*我是|今天的(?:聊天)?嘉宾|今天的(?:聊天)?嘉賓|本期(?:嘉宾|嘉賓)"
    r"|(?:感谢|感謝|谢谢|謝謝)(?:大家的?)?(?:收看|观看|觀看|收听|收聽)"
    r"|记得点赞|記得點讚|一键三连|一鍵三連|点赞关注|點讚關注|订阅频道|訂閱頻道|别忘了订阅|別忘了訂閱"
    r"|下期再见|下期再見|我们下期见|我們下期見"
    r"|ご視聴ありがとう|チャンネル登録|高評価|本日のゲスト"
    r")",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Stream / IRL chat lexical markers
# ---------------------------------------------------------------------------
_STREAM_CHAT_RE = re.compile(
    r"(?:"
    r"\b(?:chat|bro|bruh|y'all|yall|yo|stream|sub\s+button|donos?|w\s+chat|l\s+chat|clips?\s+that|let's\s+go)\b"
    r"|兄弟们|兄弟們|家人们|家人們|弹幕|彈幕|直播间|直播間|老铁|老鐵|刷起来|刷起來|点点关注|點點關注"
    r")",
    re.IGNORECASE,
)

_QUOTE_STRIP_RE = re.compile(r"[^\w\u4e00-\u9fff\u3040-\u30ff]+", re.UNICODE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_JA_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def to_simplified_zh(text: str) -> str:
    """Zero-dependency Traditional->Simplified Chinese character folding.

    乾隆 and 乾坤 stay. 乾脆 and 乾净 still fold to 干脆 and 干净.
    """
    if not text:
        return ""
    protected = text.replace('乾隆', '\ue000隆').replace('乾坤', '\ue000坤')
    converted = protected.translate(_TRAD_TO_SIMP_TABLE)
    return converted.replace('\ue000', '乾')


def strip_inline_noise_tags(text: str) -> tuple[str, bool, bool]:
    """Strip inline ``[music]``, ``[laughter]``, ``[applause]`` and similar noise tags.

    Returns ``(clean_text, has_music, has_laughter)``.
    """
    raw = str(text or "")
    has_music = bool(_MUSIC_TAG_RE.search(raw))
    has_laughter = bool(_LAUGHTER_TAG_RE.search(raw))
    cleaned = _MUSIC_TAG_RE.sub(" ", raw)
    cleaned = _LAUGHTER_TAG_RE.sub(" ", cleaned)
    cleaned = _GENERIC_NOISE_TAG_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, has_music, has_laughter


def has_explicit_speaker_marker(text: str) -> tuple[bool, str, str]:
    """Detect explicit turn/speaker markers (``>>``, ``- ``, ``Speaker:``).

    Returns ``(has_marker, speaker_label, stripped_text)``.
    ``speaker_label`` is non-empty only when an explicit name prefix was present.
    """
    raw = str(text or "").strip()
    if not raw:
        return False, "", ""
    if _EXPLICIT_CHEVRON_RE.match(raw):
        return True, "", _EXPLICIT_CHEVRON_RE.sub("", raw).strip()
    if _EXPLICIT_DASH_RE.match(raw):
        return True, "", _EXPLICIT_DASH_RE.sub("", raw).strip()
    m = _EXPLICIT_NAMED_SPEAKER_RE.match(raw)
    if m:
        label = m.group(1).strip()
        if label.lower() not in _NON_SPEAKER_PREFIXES and len(label.split()) <= 3:
            return True, label, raw[m.end():].strip()
    return False, "", raw


def _strip_speaker_and_noise(text: str) -> str:
    cleaned, _, _ = strip_inline_noise_tags(text)
    _, _, body = has_explicit_speaker_marker(cleaned)
    return body.strip()


def _is_rhetorical_tag(text: str) -> bool:
    return bool(
        _RHETORICAL_TAG_EN_RE.search(text)
        or _RHETORICAL_TAG_ZH_RE.search(text)
        or _RHETORICAL_TAG_JA_RE.search(text)
    )


def is_question_clause(text: str) -> bool:
    """Return True if ``text`` is (or ends with) a genuine question in ZH, EN, or JA.

    Excludes mid-monologue self-rhetorical tags such as ``", right?"``, ``", you know?"``,
    ``"对吧"``, and ``"是不是呢"``.
    """
    body = _strip_speaker_and_noise(text)
    if not body:
        return False

    # Split multi-sentence text so a statement followed by a real question
    # (e.g. "on tokens. Do you expect the power law to remain") is recognized.
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(body) if c.strip()]
    targets = [clauses[-1], body] if len(clauses) > 1 else [body]

    for idx, clause in enumerate(targets):
        if _is_rhetorical_tag(clause):
            if idx == 0:
                return False
            continue
        if _PUNCTUATED_QUESTION_RE.search(clause):
            return True
        if _JA_QUESTION_END_RE.search(clause):
            return True
        if _ZH_QUESTION_END_RE.search(clause):
            return True
        if _ZH_LEXICAL_QUESTION_RE.search(clause):
            return True
        deduped_clause = _EN_STUTTER_DEDUPE_RE.sub(r"\1", clause)
        if _EN_LEXICAL_QUESTION_OPENER_RE.search(deduped_clause):
            return True
    return False


def is_topic_pivot_opener(text: str) -> bool:
    """Return True if ``text`` opens a new topic or transitions to a next question."""
    body = _strip_speaker_and_noise(text)
    if not body:
        return False
    return bool(_TOPIC_PIVOT_OPENER_RE.search(body))


def is_dangling_eof_clause(text: str) -> bool:
    """Return True if ``text`` ends mid-clause (dangling preposition/conjunction/ellipsis)."""
    body = _strip_speaker_and_noise(text)
    if not body:
        return False
    if _DANGLING_PUNCT_RE.search(body):
        return True
    if _DANGLING_EN_STRICT_RE.search(body):
        return True
    if not _TERMINAL_PUNCT_RE.search(body):
        if _DANGLING_EN_UNPUNCT_RE.search(body):
            return True
        if _DANGLING_ZH_RE.search(body):
            return True
    return False


def is_backchannel_utterance(text: str, duration_sec: float) -> bool:
    """Return True for short listener backchannels (``<= 1.6s`` and ``<= 3`` words)."""
    if duration_sec > 1.6:
        return False
    body = _strip_speaker_and_noise(text)
    if not body:
        return True
    stripped_punct = re.sub(r"[.!?,;:。！？，、；：\"'”」』…\-—]+", " ", body).strip()
    if not stripped_punct:
        return True
    lower = re.sub(r"\s+", " ", stripped_punct).lower()
    words = lower.split()
    if len(words) > 3:
        return False
    if lower in _BACKCHANNEL_EN:
        return True
    compact = re.sub(r"\s+", "", stripped_punct)
    if compact in _BACKCHANNEL_CJK or to_simplified_zh(compact) in _BACKCHANNEL_CJK:
        return True
    return False


def is_intro_outro_monologue(text: str) -> bool:
    """Return True for show welcome, host intro, sponsor, or subscribe CTA monologues."""
    body = _strip_speaker_and_noise(text)
    if not body:
        return False
    return bool(_INTRO_OUTRO_RE.search(body))


def is_stream_chat_utterance(text: str) -> bool:
    """Return True when ``text`` contains live-stream / IRL chat interaction markers."""
    body = _strip_speaker_and_noise(text)
    if not body:
        return False
    return bool(_STREAM_CHAT_RE.search(body))


def normalize_for_quote_match(text: str) -> str:
    """Normalize text for robust cross-script quote alignment.

    Strips inline noise tags and speaker prefixes, applies NFKC + Traditional->Simplified
    Chinese folding, lowercases, and removes all punctuation and whitespace.
    """
    body = _strip_speaker_and_noise(text)
    if not body:
        return ""
    norm = unicodedata.normalize("NFKC", body)
    norm = to_simplified_zh(norm).lower()
    norm = _QUOTE_STRIP_RE.sub("", norm)
    return norm.replace("_", "")


def detect_language(texts: Sequence[str]) -> str:
    """Detect dominant transcript language: ``'zh'``, ``'ja'``, ``'en'``, or ``'other'``."""
    sample = " ".join(str(t or "") for t in texts[:400])
    if not sample.strip():
        return "other"
    kana = len(_JA_KANA_RE.findall(sample))
    cjk = len(_CJK_RE.findall(sample))
    latin = len(_LATIN_RE.findall(sample))
    if kana >= 12 or (kana > 0 and kana >= cjk * 0.25 and kana >= latin * 0.15):
        return "ja"
    if cjk >= 20 and cjk * 2 >= latin:
        return "zh"
    if latin >= 30:
        return "en"
    if cjk > 0:
        return "zh"
    if kana > 0:
        return "ja"
    if latin > 0:
        return "en"
    return "other"


__all__ = [
    "detect_language",
    "has_explicit_speaker_marker",
    "is_backchannel_utterance",
    "is_dangling_eof_clause",
    "is_intro_outro_monologue",
    "is_question_clause",
    "is_stream_chat_utterance",
    "is_topic_pivot_opener",
    "normalize_for_quote_match",
    "strip_inline_noise_tags",
    "to_simplified_zh",
]
