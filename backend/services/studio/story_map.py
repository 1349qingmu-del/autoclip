"""Subtitle story map (快速拉片).

Reads the project transcript, asks a text model for plot beats in windows, and
grounds every timestamp by aligning the model's quotes to discourse rows.
Raw start/end seconds from the model are ignored.
"""
from __future__ import annotations

import json
import logging
import math
import re
import uuid
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from backend.core.failure_codes import UserFacingError
from backend.services.studio.languages import wants_simplified_chinese
from backend.pipeline.clip_finder import WindowSize
from backend.pipeline.editorial_v2.discourse_index import (
    build_discourse_document,
    format_discourse_rows,
)
from backend.pipeline.editorial_v2.quote_aligner import align_quote_to_row

logger = logging.getLogger(__name__)

Llm = Callable[[str], str]

STORY_WINDOW = WindowSize(12 * 60, 45, 14_000, 'story')
_MAX_BEATS = 80
_SCENE_TARGET_LO = 60.0
_SCENE_TARGET_HI = 120.0
_SCENE_MIN = 20.0
_SCENE_PAUSE = 8.0
_BEAT_ROLES = frozenset({
    'hook', 'setup', 'rising', 'turn', 'climax', 'falling', 'resolution', 'aside',
})


class StoryCharacter(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(min_length=1, max_length=40)
    description: str = Field(default='', max_length=160)


class StoryBeat(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    id: str = Field(pattern=r'^[a-zA-Z0-9_-]+$', min_length=1, max_length=40)
    act: Literal['act1', 'act2', 'act3'] = 'act2'
    role: Literal['hook', 'setup', 'rising', 'turn', 'climax', 'falling', 'resolution', 'aside']
    summary: str = Field(min_length=1, max_length=240)
    key_quote: str = Field(default='', max_length=200)
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    start_row: int = Field(ge=0)
    end_row: int = Field(ge=0)
    cause_of: list[str] = Field(default_factory=list, max_length=8)
    caused_by: list[str] = Field(default_factory=list, max_length=8)
    importance: float = Field(ge=0, le=1)
    highlights: list[str] = Field(default_factory=list, max_length=3)

    @model_validator(mode='after')
    def interval(self):
        if self.end - self.start < 0.1:
            raise ValueError('情节拍点至少需要 0.1 秒')
        if self.end_row < self.start_row:
            raise ValueError('情节拍点行号无效')
        return self


class StoryMap(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    version: Literal[1] = 1
    status: Literal['idle', 'running', 'completed', 'failed'] = 'completed'
    run_id: str = ''
    source: Literal['llm', 'transcript', ''] = ''
    logline: str = Field(default='', max_length=300)
    core_conflict: str = Field(default='', max_length=200)
    characters: list[StoryCharacter] = Field(default_factory=list, max_length=8)
    beats: list[StoryBeat] = Field(default_factory=list, max_length=80)
    highlights: list[str] = Field(default_factory=list, max_length=12)
    language: str = ''
    genre: str = ''
    duration_sec: float = Field(default=0, ge=0)
    error: str = Field(default='', max_length=300)
    updated_at: str = ''


def default_llm(prompt: str, **kwargs) -> str:
    from backend.services.studio.ollama_chat import ollama_chat_if_local
    native = ollama_chat_if_local(prompt, **kwargs)
    if native is not None:
        return native
    from backend.core.llm_manager import get_llm_manager
    return get_llm_manager().call_with_retry(prompt, **kwargs)


def load_entries(project_id: str) -> list[dict[str, Any]]:
    from backend.services.publish_export import _load_srt_entries
    entries = _load_srt_entries(project_id)
    return entries if isinstance(entries, list) else []


_PLACEHOLDER_SCRIPTS = frozenset({'', '...', '整篇口播', '正文', '标题'})


def _iter_json_dicts(text: str):
    decoder = json.JSONDecoder()
    index = 0
    while index < len(text):
        start = text.find('{', index)
        if start == -1:
            return
        try:
            obj, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(obj, dict):
            yield obj
        index = start + max(end, 1)


def _useful_payload(obj: dict[str, Any]) -> bool:
    script = str(obj.get('script') or '').strip()
    if script and script not in _PLACEHOLDER_SCRIPTS and len(script) > 8:
        return True
    segments = obj.get('segments')
    if isinstance(segments, list) and any(isinstance(item, dict) and str(item.get('text') or '').strip() for item in segments):
        return True
    if obj.get('outline') or obj.get('beats') or obj.get('logline'):
        return True
    return False


def _close_truncated_json(text: str) -> str:
    """Close a JSON object that was cut off mid-list, such as an overview past the token cap."""
    start = text.find('{')
    if start < 0:
        return text
    body = text[start:]
    try:
        json.loads(body)
        return body
    except json.JSONDecodeError:
        pass
    trimmed = body
    for _ in range(max(1, len(body))):
        trimmed = re.sub(r',\s*"[^"\\]*(?:\\.[^"\\]*)*$', '', trimmed)
        trimmed = re.sub(r',\s*\{[^{}]*$', '', trimmed)
        trimmed = re.sub(r':\s*"[^"\\]*(?:\\.[^"\\]*)*$', ': ""', trimmed)
        trimmed = re.sub(r',\s*$', '', trimmed)
        opens = trimmed.count('{') - trimmed.count('}')
        brackets = trimmed.count('[') - trimmed.count(']')
        if opens < 0 or brackets < 0 or not trimmed:
            trimmed = trimmed[:-1]
            continue
        candidate = trimmed + (']' * brackets) + ('}' * opens)
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            trimmed = trimmed[:-1]
            if len(trimmed) < 2:
                break
    return body


def _parse_object_array(text: str) -> list[dict[str, Any]] | None:
    """A bare JSON array of objects. qwen3 returns verification that way."""
    stripped = (text or '').lstrip()
    if not stripped.startswith('['):
        return None
    try:
        value, _end = json.JSONDecoder().raw_decode(stripped)
    except json.JSONDecodeError:
        return None
    if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
        return value
    return None


def _parse_json(raw: str) -> dict[str, Any]:
    text = re.sub(r'<think>[\s\S]*?</think>', '', str(raw or ''), flags=re.IGNORECASE).strip()
    fenced = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
    if fenced:
        text = fenced.group(1).strip()
    array = _parse_object_array(text)
    if array is not None:
        return {'items': array}
    repaired = _close_truncated_json(text)
    found = list(_iter_json_dicts(repaired))
    if repaired != text:
        found = list(_iter_json_dicts(repaired)) or list(_iter_json_dicts(text))
    for obj in found:
        if str(obj.get('logline') or '').strip():
            return obj
    for obj in found:
        if _useful_payload(obj) and not (set(obj) <= {'name', 'description'}):
            return obj
    for obj in found:
        if not (set(obj) <= {'name', 'description'}):
            return obj
    return {}


def _importance(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.45
    if not math.isfinite(number):
        return 0.45
    return max(0.0, min(1.0, number))


def _short_list(value: Any, *, limit: int, length: int) -> list[str]:
    items = [value] if isinstance(value, str) else value if isinstance(value, list) else []
    out: list[str] = []
    for item in items:
        text = str(item or '').strip()
        if not text:
            continue
        out.append(text[:length])
        if len(out) >= limit:
            break
    return out


def _clip(value: Any, limit: int) -> str:
    return str(value or '').strip()[:limit]


_LABEL_RE = re.compile(
    r'揭示|展现|展現|推动|推動|引发|引發|暗示|埋下|对比|對比|身份与|身份與|进入高潮|進入高潮|优越|優越|特殊身份'
)


def looks_like_plot_label(text: str) -> bool:
    """A critic's label of a clip, not something a narrator would say happened."""
    return bool(_LABEL_RE.search(text or ''))


def _is_title_label(text: str) -> bool:
    """The whole summary is a short label. 引发 inside a full sentence stays."""
    raw = (text or '').strip().strip('。！？!?')
    if not raw or '，' in raw or ',' in raw or '。' in (text or ''):
        return False
    if len(_compact(raw)) > 12:
        return False
    return bool(_LABEL_RE.search(raw))


def first_spoken_event(text: str, limit: int = 80) -> str:
    for part in re.split(r'[\s。！？!?]+', text or ''):
        part = part.strip('，,、；;')
        if len(part) >= 4 and not looks_like_plot_label(part):
            return part[:limit]
    return ''


def _compact(text: str) -> str:
    return re.sub(r'\s+', '', text or '')


_FAILED_SUMMARY = '本段未能生成摘要'


def _clauses(text: str) -> list[str]:
    return [part.strip() for part in re.split(r'[。！？!?\n]+', text or '') if part.strip()]


def _clause_is_cue(clause: str, cues: list[str]) -> bool:
    compact = _compact(clause)
    if len(compact) < 2:
        return False
    for cue in cues:
        if not cue:
            continue
        if compact == cue:
            return True
        shorter = min(len(compact), len(cue))
        longer = max(len(compact), len(cue))
        if shorter >= 4 and shorter / longer >= 0.8 and (compact in cue or cue in compact):
            return True
    return False


def _is_fragment_summary(summary: str, lines: list[str]) -> bool:
    """Joined subtitle cues, or a short verbatim copy. A written sentence stays."""
    text = (summary or '').strip()
    if not text or text == _FAILED_SUMMARY:
        return text != _FAILED_SUMMARY
    if _is_title_label(text):
        return True
    compact = _compact(text)
    if len(compact) <= 3:
        return True
    cues = [_compact(line) for line in lines if _compact(line)]
    clauses = _clauses(text)
    if not clauses:
        return True
    copied = sum(1 for clause in clauses if _clause_is_cue(clause, cues))
    if copied == 0:
        return False
    if len(clauses) == 1:
        return True
    return copied / len(clauses) >= 0.5


def _simplify_text(text: str) -> str:
    from backend.pipeline.editorial_v2.discourse_rules import to_simplified_zh
    # OpenCC's character table leaves 著. In these lines it is the aspect particle 着.
    return to_simplified_zh(text or '').replace('著', '着')


def _simplify_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted = []
    for entry in entries:
        item = dict(entry)
        if item.get('text'):
            item['text'] = _simplify_text(str(item['text']))
        converted.append(item)
    return converted


def _overlap_ratio(a0: float, a1: float, b0: float, b1: float) -> float:
    shared = max(0.0, min(a1, b1) - max(a0, b0))
    shorter = max(0.1, min(a1 - a0, b1 - b0))
    return shared / shorter


def _ground_window(doc, first: int, last: int, raw_beats: Any, *, simplified: bool = False) -> list[dict[str, Any]]:
    if not isinstance(raw_beats, list):
        return []
    radius = max(8, last - first + 1)
    target = (first + last) // 2
    grounded: list[dict[str, Any]] = []
    for raw in raw_beats:
        if not isinstance(raw, dict):
            continue
        # Timestamps on the payload are intentionally unread.
        if simplified:
            for field in ('summary', 'key_quote', 'start_quote', 'end_quote'):
                if raw.get(field):
                    raw[field] = _simplify_text(str(raw.get(field)))
        start_quote = _clip(raw.get('start_quote') or raw.get('key_quote'), 200)
        end_quote = _clip(raw.get('end_quote') or raw.get('key_quote'), 200)
        key_quote = _clip(raw.get('key_quote') or start_quote, 200)
        if not start_quote and not end_quote:
            continue
        start_row, _start_score, start_ok = align_quote_to_row(
            doc, target, start_quote, search_radius=radius, is_end=False,
        )
        end_row, _end_score, end_ok = align_quote_to_row(
            doc, target, end_quote, search_radius=radius, is_end=True,
        )
        if not start_ok and key_quote:
            start_row, _start_score, start_ok = align_quote_to_row(
                doc, target, key_quote, search_radius=radius, is_end=False,
            )
        if start_ok and not end_ok:
            turn = doc.turn_for_row(start_row)
            if turn is not None:
                end_row = turn.end_row
                end_ok = True
        if not start_ok or not end_ok:
            continue
        if start_row > end_row:
            start_row, end_row = end_row, start_row
        # A match outside this window belongs to another chunk. Clamping it onto
        # the edge would invent a timestamp the quote does not support.
        if start_row < first or end_row > last:
            continue
        start = float(doc.rows[start_row].start)
        end = float(doc.rows[end_row].end)
        if end - start > 180:
            while end_row > start_row and doc.rows[end_row].end - start > 180:
                end_row -= 1
            end = float(doc.rows[end_row].end)
        if end - start < 0.8:
            turn = doc.turn_for_row(start_row)
            if turn is not None and turn.end - start >= 0.8:
                end_row = min(last, max(end_row, turn.end_row))
                end = float(doc.rows[end_row].end)
        if end - start < 0.8:
            continue
        role = str(raw.get('role') or '').strip()
        if role not in _BEAT_ROLES:
            role = 'rising'
        summary = _clip(raw.get('summary') or key_quote or start_quote, 240)
        if not summary:
            continue
        grounded.append({
            'role': role,
            'summary': summary,
            'key_quote': key_quote or start_quote,
            'start': round(start, 3),
            'end': round(end, 3),
            'start_row': int(start_row),
            'end_row': int(end_row),
            'importance': _importance(raw.get('importance')),
            'highlights': _short_list(raw.get('highlights'), limit=3, length=40),
            'cause_of': [],
            'caused_by': [],
        })
    return grounded


def _dedupe(beats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for beat in sorted(beats, key=lambda item: (-item['importance'], item['start'])):
        if any(_overlap_ratio(beat['start'], beat['end'], other['start'], other['end']) >= 0.55 for other in kept):
            continue
        kept.append(beat)
    kept.sort(key=lambda item: (item['start'], item['end']))
    return kept


def _cap(beats: list[dict[str, Any]], limit: int = _MAX_BEATS) -> list[dict[str, Any]]:
    if len(beats) <= limit:
        return beats
    ordered = sorted(beats, key=lambda item: item['start'])
    ranked = sorted(beats, key=lambda item: item['importance'], reverse=True)
    chosen: list[dict[str, Any]] = []
    seen: set[int] = set()
    for beat in (ordered[0], ordered[-1], *ranked):
        key = id(beat)
        if key in seen:
            continue
        seen.add(key)
        chosen.append(beat)
        if len(chosen) >= limit:
            break
    chosen.sort(key=lambda item: item['start'])
    return chosen


def _assign_ids(beats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not beats:
        return beats
    origin = beats[0]['start']
    span = max(0.1, beats[-1]['end'] - origin)
    for index, beat in enumerate(beats, start=1):
        pos = (beat['start'] - origin) / span
        beat['id'] = f'b{index}'
        beat['act'] = 'act1' if pos < 0.34 else 'act3' if pos > 0.67 else 'act2'
        if beat['role'] == 'rising' and beat['act'] == 'act1' and index == 1:
            beat['role'] = 'setup'
        if beat['role'] == 'rising' and beat['act'] == 'act3' and index == len(beats):
            beat['role'] = 'resolution'
    return beats


def _fallback_beats(doc) -> list[dict[str, Any]]:
    turns = [turn for turn in doc.turns if turn.role != 'backchannel_or_noise' and turn.text.strip()]
    if not turns and doc.rows:
        turns = list(doc.turns) or []
    chunks: list[list[Any]] = []
    current: list[Any] = []
    for turn in turns:
        if turn.end <= turn.start and not current:
            continue
        current.append(turn)
        if current[-1].end - current[0].start >= 25 or len(current) >= 4:
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    if not chunks and doc.rows:
        chunks = [[type('T', (), {
            'start_row': 0,
            'end_row': len(doc.rows) - 1,
            'start': doc.rows[0].start,
            'end': doc.rows[-1].end,
            'text': ' '.join(row.text for row in doc.rows),
        })()]]
    beats: list[dict[str, Any]] = []
    total = max(len(chunks), 1)
    for index, chunk in enumerate(chunks):
        start_row = int(chunk[0].start_row)
        end_row = int(chunk[-1].end_row)
        start = float(doc.rows[start_row].start)
        end = float(doc.rows[end_row].end)
        if end - start < 0.8:
            end = start + 0.8
        summary = _FAILED_SUMMARY
        if index == 0:
            role = 'setup'
        elif index == total - 1:
            role = 'resolution'
        else:
            role = 'aside'
        beats.append({
            'role': role,
            'summary': summary,
            'key_quote': '',
            'start': round(start, 3),
            'end': round(end, 3),
            'start_row': start_row,
            'end_row': end_row,
            'importance': 0.15,
            'highlights': [],
            'cause_of': [],
            'caused_by': [],
        })
    return beats


def _apply_links(beats: list[dict[str, Any]], links: Any) -> None:
    if not isinstance(links, list):
        return
    by_id = {beat['id']: beat for beat in beats}
    ids = set(by_id)
    for link in links:
        if not isinstance(link, dict):
            continue
        beat_id = str(link.get('id') or '')
        beat = by_id.get(beat_id)
        if beat is None:
            continue
        caused_by = [str(item) for item in (link.get('caused_by') or []) if str(item) in ids and str(item) != beat_id]
        cause_of = [str(item) for item in (link.get('cause_of') or []) if str(item) in ids and str(item) != beat_id]
        beat['caused_by'] = caused_by[:8]
        beat['cause_of'] = cause_of[:8]
    for beat in beats:
        for other_id in list(beat['cause_of']):
            other = by_id[other_id]
            if beat['id'] not in other['caused_by']:
                other['caused_by'].append(beat['id'])
        for other_id in list(beat['caused_by']):
            other = by_id[other_id]
            if beat['id'] not in other['cause_of']:
                other['cause_of'].append(beat['id'])
        beat['caused_by'] = beat['caused_by'][:8]
        beat['cause_of'] = beat['cause_of'][:8]


def _characters_from(raw: Any, doc) -> list[dict[str, str]]:
    found = []
    items = raw if isinstance(raw, list) else []
    for item in items:
        if isinstance(item, str):
            name, description = item.strip(), ''
        elif isinstance(item, dict):
            name = str(item.get('name') or '').strip()
            description = str(item.get('description') or '').strip()
        else:
            continue
        if not name:
            continue
        found.append({'name': name[:40], 'description': description[:160]})
        if len(found) >= 8:
            return found
    if found:
        return found
    seen: list[str] = []
    for turn in doc.turns:
        tag = str(turn.speaker_tag or '').strip()
        if tag and tag not in seen:
            seen.append(tag)
    return [{'name': name[:40], 'description': ''} for name in seen[:8]]


def _mark_failed(beat: dict[str, Any]) -> dict[str, Any]:
    failed = dict(beat)
    failed['summary'] = _FAILED_SUMMARY
    failed['highlights'] = []
    failed['importance'] = min(float(beat.get('importance') or 0.15), 0.15)
    failed['key_quote'] = ''
    return failed


def _placeholder_beat(doc, start_row: int, end_row: int, *, role: str) -> dict[str, Any] | None:
    start_row = max(0, start_row)
    end_row = min(len(doc.rows) - 1, end_row)
    if end_row < start_row:
        return None
    start = float(doc.rows[start_row].start)
    end = float(doc.rows[end_row].end)
    if end - start < 0.8:
        end = start + 0.8
    return {
        'role': role,
        'summary': _FAILED_SUMMARY,
        'key_quote': '',
        'start': round(start, 3),
        'end': round(end, 3),
        'start_row': int(start_row),
        'end_row': int(end_row),
        'importance': 0.15,
        'highlights': [],
        'cause_of': [],
        'caused_by': [],
    }


_SUPPORT_STOP = frozenset({
    '一个', '什么', '自己', '我们', '他们', '她们', '没有', '不是', '这个', '那个',
    '然后', '因为', '所以', '已经', '可以', '还是', '只是', '如果', '但是', '于是',
    '虽然', '有人', '大家', '以后', '时候', '知道', '觉得', '认为', '表示', '就是',
})


def _content_bigrams(text: str) -> set[str]:
    compact = _compact(text)
    return {
        compact[index:index + 2]
        for index in range(len(compact) - 1)
        if compact[index:index + 2] not in _SUPPORT_STOP and not compact[index:index + 2].isdigit()
    }


def _summary_supported(summary: str, lines: list[str]) -> bool:
    """A paraphrase may stay when it shares a content word with this window. A foreign scene does not."""
    if not lines:
        return True
    pool: set[str] = set()
    for line in lines:
        pool |= _content_bigrams(line)
    return bool(_content_bigrams(summary) & pool)


def _summary_ok(summary: str, lines: list[str]) -> bool:
    return bool(summary) and summary != _FAILED_SUMMARY and not _is_fragment_summary(summary, lines)


def _near_duplicate(left: str, right: str) -> bool:
    """Same wording reused for a different scene."""
    compact_left, compact_right = _compact(left), _compact(right)
    if not compact_left or not compact_right or compact_left == _compact(_FAILED_SUMMARY):
        return False
    if compact_left == compact_right:
        return True
    shorter, longer = (compact_left, compact_right) if len(compact_left) <= len(compact_right) else (compact_right, compact_left)
    if len(shorter) >= 12 and shorter in longer and len(shorter) / len(longer) >= 0.8:
        return True
    grams_left = {compact_left[index:index + 2] for index in range(len(compact_left) - 1)}
    grams_right = {compact_right[index:index + 2] for index in range(len(compact_right) - 1)}
    if not grams_left or not grams_right:
        return False
    return len(grams_left & grams_right) / min(len(grams_left), len(grams_right)) >= 0.72


def _repair_prompt(doc, first: int, last: int, *, simplified: bool) -> str:
    rows = format_discourse_rows(doc, first, last + 1)
    script = '用简体中文。\n' if simplified else ''
    return (
        '请重写这一段的剧情。只写这一时间范围内发生的事。\n'
        'summary 说明谁做了什么、发生了什么变化或冲突，至少十个字。\n'
        '不要把字幕原句用句号串起来，不要只抄短对白。\n'
        'start_quote 和 end_quote 必须从字幕里逐字抄写。\n'
        'role 只能是 hook, setup, rising, turn, climax, falling, resolution, aside 之一。\n'
        f'{script}'
        '只返回 JSON：{"beats":[{"summary":"...","key_quote":"...","start_quote":"...","end_quote":"...","role":"rising","importance":0.5,"highlights":["反转"]}]}\n\n'
        f'字幕：\n{rows}'
    )


def _ask_range(doc, first: int, last: int, caller: Llm, simplified: bool, *, depth: int = 0) -> list[dict[str, Any]]:
    if last < first:
        return []
    span = float(doc.rows[min(last, len(doc.rows) - 1)].end) - float(doc.rows[first].start)
    if depth < 1 and (last - first > 80 or span > 180):
        mid = (first + last) // 2
        if first < mid < last:
            return (
                _ask_range(doc, first, mid, caller, simplified, depth=depth + 1)
                + _ask_range(doc, mid + 1, last, caller, simplified, depth=depth + 1)
            )
    try:
        parsed = _call_json(caller, _repair_prompt(doc, first, last, simplified=simplified), required='beats')
    except Exception as exc:  # noqa: BLE001
        logger.info('story map range retry skipped (%s)', type(exc).__name__)
        return []
    lines = [doc.rows[index].text for index in range(first, last + 1)]
    kept = []
    for beat in _ground_window(doc, first, last, parsed.get('beats'), simplified=simplified):
        if _summary_ok(beat['summary'], lines):
            kept.append(beat)
    return kept


def _resolve_overlaps(beats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep beats in time order and trim a later beat that starts before the previous one ends."""
    ordered = sorted(beats, key=lambda beat: (float(beat['start']), float(beat['end'])))
    kept: list[dict[str, Any]] = []
    for beat in ordered:
        current = dict(beat)
        if not kept:
            kept.append(current)
            continue
        previous = kept[-1]
        if current['start'] >= previous['end'] - 0.05:
            kept.append(current)
            continue
        previous_failed = previous['summary'] == _FAILED_SUMMARY
        current_failed = current['summary'] == _FAILED_SUMMARY
        if previous_failed and not current_failed:
            if current['start'] - previous['start'] >= 0.8:
                previous['end'] = round(float(current['start']), 3)
                kept.append(current)
            else:
                kept[-1] = current
            continue
        if current_failed and not previous_failed:
            continue
        if current['end'] - previous['end'] >= 0.8:
            current['start'] = round(float(previous['end']), 3)
            if current['end'] - current['start'] >= 0.8:
                kept.append(current)
            continue
        if current['importance'] > previous['importance'] and current['end'] - current['start'] >= 0.8:
            if current['start'] - previous['start'] >= 0.8:
                previous['end'] = round(float(current['start']), 3)
                kept.append(current)
            else:
                kept[-1] = current
    return kept


def _fill_missing(doc, beats: list[dict[str, Any]], caller: Llm, simplified: bool) -> list[dict[str, Any]]:
    """Re-ask for a hole or a fragment. Never paste the subtitles into the summary."""
    lines = [row.text for row in doc.rows]
    repaired: list[dict[str, Any]] = []
    for beat in beats:
        if _summary_ok(beat['summary'], lines):
            repaired.append(beat)
            continue
        fresh = _ask_range(doc, int(beat['start_row']), int(beat['end_row']), caller, simplified)
        if fresh:
            repaired.extend(fresh)
        else:
            repaired.append(_mark_failed(beat))
    repaired = _resolve_overlaps(repaired)
    ordered = sorted(repaired, key=lambda beat: (int(beat['start_row']), int(beat['end_row'])))
    cursor = 0
    covered: list[dict[str, Any]] = []
    for beat in ordered:
        gap_rows = int(beat['start_row']) - cursor
        if gap_rows >= 4 and cursor < len(doc.rows):
            gap_end = int(beat['start_row']) - 1
            fresh = _ask_range(doc, cursor, gap_end, caller, simplified)
            if fresh:
                covered.extend(fresh)
            else:
                placeholder = _placeholder_beat(doc, cursor, gap_end, role='setup' if cursor == 0 else 'rising')
                if placeholder is not None:
                    covered.append(placeholder)
        covered.append(beat)
        cursor = max(cursor, int(beat['end_row']) + 1)
    if len(doc.rows) - cursor >= 4:
        fresh = _ask_range(doc, cursor, len(doc.rows) - 1, caller, simplified)
        if fresh:
            covered.extend(fresh)
        else:
            placeholder = _placeholder_beat(doc, cursor, len(doc.rows) - 1, role='resolution')
            if placeholder is not None:
                covered.append(placeholder)
    return _resolve_overlaps(covered)


_QUOTE_JUNK = re.compile(r'\[p\d+(?:\.\d+)?s\]', re.IGNORECASE)
_BAD_NAMES = frozenset({
    '对方', '我们', '他们', '她们', '自己', '大家', '什么', '这个', '那个', '同时',
    '表现', '但是', '如果', '因为', '所以', '然后', '已经', '可以', '不是', '没有',
    '一个', '这里', '那里', '开始', '最后', '还是', '只是', '于是', '虽然', '有人',
    '别人', '某人', '答案', '理科', '文科', '同时表', '表现出', '但又不', '何学',
    '应该', '应怕', '当然', '所当', '理所', '所当然', '李所当然',
    '不知', '刚刚', '就知', '个个', '在在', '好好', '谢谢', '多多',
    '回应', '个人', '才知', '子知', '知道', '觉得', '家大小姐', '大小姐',
})
_ROLE_IMPORTANCE = {
    'hook': 0.78, 'setup': 0.42, 'rising': 0.55, 'turn': 0.84,
    'climax': 0.93, 'falling': 0.48, 'resolution': 0.62, 'aside': 0.22,
}


def _clean_quote(text: str) -> str:
    cleaned = _QUOTE_JUNK.sub('', text or '')
    cleaned = re.sub(r'\s+', ' ', cleaned).strip(' ，,。')
    return cleaned[:200]


def _scene_duration(rows, first: int, last: int) -> float:
    return max(0.0, float(rows[last].end) - float(rows[first].start))


def _merge_span(spans: list[tuple[int, int]], index: int) -> list[tuple[int, int]]:
    left, right = spans[index], spans[index + 1]
    return spans[:index] + [(left[0], right[1])] + spans[index + 2:]


def scene_windows(rows) -> list[tuple[int, int]]:
    """Contiguous, non-overlapping row ranges covering the whole transcript.

    Each window aims for about one to two minutes and breaks on a long pause.
    Short windows are merged into a neighbour. Extra windows are merged, never dropped.
    """
    count = len(rows)
    if count == 0:
        return []
    spans: list[tuple[int, int]] = []
    first = 0
    while first < count:
        last = first
        while last + 1 < count:
            gap = float(rows[last + 1].start) - float(rows[last].end)
            duration = _scene_duration(rows, first, last)
            next_duration = _scene_duration(rows, first, last + 1)
            if next_duration > _SCENE_TARGET_HI and last > first:
                break
            if duration >= _SCENE_TARGET_LO and gap >= _SCENE_PAUSE:
                break
            last += 1
        spans.append((first, last))
        first = last + 1
    guard = 0
    while len(spans) > 1 and guard < count:
        guard += 1
        short = next((
            index for index, (start, end) in enumerate(spans)
            if _scene_duration(rows, start, end) < _SCENE_MIN
        ), None)
        if short is None:
            break
        spans = _merge_span(spans, short - 1 if short > 0 else 0)
    while len(spans) > _MAX_BEATS:
        pair = min(
            range(len(spans) - 1),
            key=lambda index: _scene_duration(rows, spans[index][0], spans[index + 1][1]),
        )
        spans = _merge_span(spans, pair)
    return spans


_NAME_PARTICLE = frozenset('我你的说与怎么他她它')


_LEADING_WORDS = ('于是', '所以', '然后', '不过', '可是', '但是')
_LEADING_CHARS = '但可却而并又也就才还再只都为和跟把被让向给'


def _strip_leading_joiners(token: str) -> str:
    """但荣小姐 is 荣小姐. The comma before 但 is not the start of a name."""
    name = (token or '').strip()
    changed = True
    while changed and name:
        changed = False
        for word in _LEADING_WORDS:
            if name.startswith(word) and len(name) - len(word) >= 2:
                name = name[len(word):]
                changed = True
                break
        else:
            if len(name) > 2 and name[0] in _LEADING_CHARS:
                name = name[1:]
                changed = True
    return name


def _clean_person_name(token: str) -> str:
    """A 2–3 character name, or a short 小姐/先生 title. Phrases with 我/的/说 stay out."""
    name = _strip_leading_joiners(token)
    titled = re.fullmatch(r'[\u4e00-\u9fff]{1,2}(?:小姐|先生|总|哥|姐)', name)
    plain = re.fullmatch(r'[\u4e00-\u9fff]{2,3}', name)
    if not titled and not plain:
        return ''
    if any(char in name for char in _NAME_PARTICLE):
        return ''
    if _idiom_name(name) or _noise_name(name) or _bare_relation(name) or _family_label(name):
        return ''
    if name.startswith(('家', '大', '小', '不', '就', '才', '个')):
        return ''
    if name in {'哥哥', '姐姐', '儿哥', '儿歌'} or name.endswith('们'):
        return ''
    if re.fullmatch(r'[大小这那一个家](?:哥|姐|小姐|先生|总)', name):
        return ''
    if len(name) == 2 and name[0] == name[1] and name[0] in '好个在多谢刚知':
        return ''
    if name in _BAD_NAMES or name in _NAME_STOP:
        return ''
    return name


def _names_addressed(text: str, *, limit: int = 8) -> list[str]:
    """Names used as a subject or a form of address. Unsure candidates are omitted."""
    counts: dict[str, int] = {}
    # 道 in 知道 is not a speech verb. A comma before 但 is not the start of 但荣小姐.
    boundary = f'(?:^|[，,。！？!?\\s{_LEADING_CHARS}])'
    patterns = (
        boundary + r'([\u4e00-\u9fff]{1,2}(?:小姐|先生|总|哥|姐))',
        r'(?:^|[，,。！？!?\s])([\u4e00-\u9fff]{2,3})(?:说|问|(?<!知)道|叫)',
    )
    for pattern in patterns:
        for token in re.findall(pattern, text or ''):
            name = _clean_person_name(token)
            if not name:
                continue
            counts[name] = counts.get(name, 0) + 1
    kept = [name for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])) if count >= 2]
    return kept[:limit]


def _recurring_names(rows) -> list[str]:
    blob = '\n'.join(str(getattr(row, 'text', '') or '') for row in rows)
    return _names_addressed(blob)


def _recurring_names_in(text: str) -> list[str]:
    return _names_addressed(text)


def _idiom_name(name: str) -> bool:
    """Ordinary words and pieces of 理所当然 / 应该 are not people."""
    token = (name or '').strip()
    if not token:
        return False
    if '当然' in token or token in {'应该', '应怕', '所当', '理所', '不应', '不应怕'}:
        return True
    return token in '理所当然'


def _noise_name(name: str) -> bool:
    """Filler sounds are ASR noise. A doubled name such as 摇摇 is still a person."""
    token = (name or '').strip()
    fillers = '嗯呃啊哦唔嘛咦唉哈'
    if len(token) >= 2 and len(set(token)) == 1 and token[0] in fillers:
        return True
    return any(char in fillers for char in token)


def _bare_relation(name: str) -> bool:
    return (name or '').strip() in {
        '姐姐', '妹妹', '哥哥', '弟弟', '父亲', '母亲', '爸爸', '妈妈',
        '儿子', '女儿', '爷爷', '奶奶', '丈夫', '妻子', '前夫', '前妻', '叔叔', '阿姨',
    }


def _family_label(name: str) -> bool:
    """季家 / 荣家 name a household, not a person."""
    return bool(re.fullmatch(r'[\u4e00-\u9fff]{1,2}家', (name or '').strip()))


def _window_prompt(
    doc, first: int, last: int, *, simplified: bool = False,
    names: list[str] | None = None, before: str = '', after: str = '', only_this: bool = False,
) -> str:
    rows = format_discourse_rows(doc, first, last + 1)
    script = '用简体中文写 summary，不要写繁体。\n' if simplified else ''
    people = '、'.join(names) if names else '（没有把握就不要写具体人名，用「有人」）'
    context = ''
    if only_this:
        context += '只根据这一段字幕重写。不要复述其他段，不要沿用上一次的说法。\n'
    if before or after:
        context += f'相邻字幕（不要写进摘要）：上一段末尾「{before}」下一段开头「{after}」\n'
    return (
        '你是剧情编辑。下面是连续的一段字幕，必须整段读完再写，不要只看第一句。\n'
        '找出这一段里发生的事：谁对谁做了什么，为什么，结果是什么。\n'
        'summary 只用一两句白话，写字幕里能直接看出来的事。谁做了什么要写清楚。\n'
        '动机如果字幕没说，写不确定，不要编造。不要把数字或选项（如 2B）当成人物。\n'
        '不要把字幕原句用句号串起来，不要只抄其中一行。\n'
        f'可以参考的人名：{people}。\n'
        f'{context}'
        'key_quote 从本段字幕里抄一句有信息的原话，不要带时间标记。\n'
        'role 只能是 hook, setup, rising, turn, climax, falling, resolution, aside 之一。\n'
        'importance 从 0 到 1。只有转折、高潮、开场钩子可以高于 0.7。\n'
        f'{script}'
        '只返回 JSON：{"summary":"...","key_quote":"...","role":"rising","importance":0.5,"highlights":["冲突"]}\n\n'
        f'字幕：\n{rows}'
    )


def _synth_prompt(beats: list[dict[str, Any]], *, simplified: bool = False) -> str:
    lines = []
    for beat in beats:
        lines.append(
            f"{beat['id']} | {beat['role']} | {beat['start']:.1f}-{beat['end']:.1f} | "
            f"importance {beat['importance']:.2f} | {beat['summary']} | {beat['key_quote']}"
        )
    body = '\n'.join(lines)
    return (
        '根据这些按时间排列的段落摘要，写全片概览。不要输出因果关系以外的拍点列表。\n'
        'logline 用 2 到 3 句连贯的话，按时间写开头、主要发展和后段，不要只写开头，不要逐段照抄。\n'
        'core_conflict 一句，写谁和谁对立、争的是什么。不要把威胁、计划或愿望写成已经发生的事。\n'
        '人物最多 8 个，name 必须是人名。description 写这个人是谁，不要照抄某一段摘要。\n'
        '不要写姐姐、妹妹这种关系词，也不要写季家、荣家或荣家姐姐这种称呼。\n'
        '关系只有在多段摘要里反复出现时才写。同一人的不同写法用出现最多的那一种。links 可以省略。\n'
        + ('全部用简体中文，不要写繁体。\n' if simplified else '')
        + '只返回 JSON：{"logline":"...","core_conflict":"...","characters":[{"name":"...","description":"..."}]}\n\n'
        f'拍点：\n{body}'
    )


def project_output_language(project_id: str) -> str:
    """Audience language stored on the project. Missing projects stay on the source language."""
    try:
        from backend.core.database import SessionLocal
        from backend.models.project import Project
        with SessionLocal() as db:
            project = db.get(Project, project_id)
        if project is None:
            return 'source'
        config = getattr(project, 'processing_config', None) or {}
        smart = config.get('smart_import') if isinstance(config, dict) else None
        if isinstance(smart, dict) and smart.get('language'):
            return str(smart['language'])
        return 'source'
    except Exception:  # noqa: BLE001 - story jobs still run when the project row is unreadable
        logger.debug('story language lookup skipped', exc_info=True)
        return 'source'


def _payload_ready(parsed: dict[str, Any], required: str) -> bool:
    if not parsed:
        return False
    if required == 'beats':
        return isinstance(parsed.get('beats'), list) or bool(str(parsed.get('summary') or '').strip())
    if required == 'logline':
        return bool(str(parsed.get('logline') or '').strip()) or isinstance(parsed.get('characters'), list)
    if required == 'verify':
        return isinstance(parsed.get('items'), list) or 'ok' in parsed
    return True


def _call_json(caller: Llm, prompt: str, *, required: str) -> dict[str, Any]:
    """One strict retry when the model does not return the JSON object we asked for."""
    raw = caller(prompt)
    parsed = _parse_json(raw)
    if _payload_ready(parsed, required):
        return parsed
    try:
        retried = caller(prompt + '\n上一次不是合法 JSON。只返回一个 JSON 对象，不要 Markdown，不要解释。')
    except Exception as exc:  # noqa: BLE001 - the first reply still stands
        logger.info('story map json retry skipped (%s)', type(exc).__name__)
        return parsed
    second = _parse_json(retried)
    return second if _payload_ready(second, required) else parsed


_LONG_ROWS = 300
_LONG_CHARS = 4000
_LONG_WINDOW = WindowSize(7 * 60, 40, 4500, 'story')
_LONG_MAX_CUES = 160
_LONG_OVERLAP_CUES = 12


def _split_long_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for first, last in spans:
        if last - first + 1 <= _LONG_MAX_CUES:
            out.append((first, last))
            continue
        cursor = first
        while cursor <= last:
            end = min(last, cursor + _LONG_MAX_CUES - 1)
            out.append((cursor, end))
            if end >= last:
                break
            cursor = max(cursor + 1, end - _LONG_OVERLAP_CUES + 1)
    return out


def _finish_story_text(logline: str, conflict: str, characters: list[dict[str, str]], beats: list[dict[str, Any]]) -> tuple[str, str, list[dict[str, str]], list[dict[str, Any]]]:
    logline = _simplify_text(logline)
    conflict = _simplify_text(conflict)
    for person in characters:
        person['name'] = _simplify_text(person['name'])
        person['description'] = _simplify_text(person['description'])
    for beat in beats:
        beat['summary'] = _simplify_text(str(beat.get('summary') or ''))
        beat['key_quote'] = _simplify_text(str(beat.get('key_quote') or ''))
        beat['highlights'] = [_simplify_text(item) for item in beat.get('highlights') or []]
    return logline, conflict, characters, beats


def _real_beats(beats: list[dict[str, Any]], row_lines: list[str]) -> list[dict[str, Any]]:
    return [
        beat for beat in beats
        if _summary_ok(beat['summary'], row_lines)
    ]


def _sentence(summary: str) -> str:
    return str(summary or '').strip().strip('。')


def _compose_logline(beats: list[dict[str, Any]], row_lines: list[str]) -> str:
    """Opening, one middle turn, and the ending. The middle and the ending stay."""
    real = _real_beats(beats, row_lines)
    if not real:
        return ''
    if len(real) == 1:
        text = _sentence(real[0]['summary'])[:299]
        return text + '。' if text and not text.endswith('。') else text
    middle_pool = real[1:-1]
    middle = ''
    if middle_pool:
        best = max(middle_pool, key=lambda beat: (_key_score(beat), -float(beat['start'])))
        if _key_score(best) <= 0:
            best = middle_pool[len(middle_pool) // 2]
        middle = _sentence(best['summary'])
    parts = [_sentence(real[0]['summary'])]
    if middle and middle not in parts:
        parts.append(middle)
    ending = _sentence(real[-1]['summary'])
    if ending and ending not in parts:
        parts.append(ending)
    text = '。'.join(parts[:3])[:299]
    if text and not text.endswith('。'):
        text += '。'
    return text


def _compose_conflict(beats: list[dict[str, Any]], row_lines: list[str], names: list[str] | None = None) -> str:
    """Two accepted names, or the middle turn when the sides are not reliable."""
    real = _real_beats(beats, row_lines)
    if not real:
        return '人物之间的分歧还没有从这些段落里确定。'
    clean: list[str] = []
    for name in names or []:
        kept = _clean_person_name(name)
        if kept and kept not in clean:
            clean.append(kept)
    sides = []
    for name in clean:
        if any(_same_person(name, other) for other in sides):
            continue
        sides.append(name)
    if len(sides) >= 2:
        return f'{sides[0]}与{sides[1]}的分歧贯穿全片。'[:200]
    if len(sides) == 1:
        return f'围绕{sides[0]}的分歧贯穿全片。'[:200]
    return '人物之间的分歧贯穿全片。'


def _middle_summary(real: list[dict[str, Any]]) -> str:
    if not real:
        return ''
    if len(real) < 3:
        return _sentence(real[min(1, len(real) - 1)]['summary'])
    pool = real[1:-1]
    best = max(pool, key=lambda beat: (_key_score(beat), -float(beat['start'])))
    if _key_score(best) <= 0:
        best = pool[len(pool) // 2]
    return _sentence(best['summary'])


_NAME_STOP = frozenset({
    '这个', '那个', '我们', '他们', '她们', '自己', '什么', '没有', '不是', '一个',
    '之后', '然后', '因为', '所以', '大家', '开始', '最后', '这里', '那里', '已经',
    '可以', '还是', '只是', '于是', '但是', '如果', '虽然', '决定', '离开', '真相',
    '应该', '应怕', '当然', '所当', '理所',
})


def _characters_from_beats(beats: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Only names that read as people. Word fragments are left out."""
    text = '\n'.join(
        str(beat.get('summary') or '') for beat in beats if beat.get('summary') != _FAILED_SUMMARY
    )
    return [{'name': name[:40], 'description': ''} for name in _recurring_names_in(text)]


def _payload_summary(parsed: dict[str, Any], lines: list[str]) -> dict[str, Any] | None:
    """One summary for a window. Legacy beat lists are joined, and ungrounded quotes are dropped."""
    if not isinstance(parsed, dict):
        return None
    blob = ''.join(_compact(line) for line in lines)

    def grounded(quote: str) -> bool:
        compact = _compact(quote)
        return not compact or compact in blob

    if str(parsed.get('summary') or '').strip():
        quote = str(parsed.get('key_quote') or '')
        if not grounded(quote):
            quote = ''
        return {
            'summary': str(parsed.get('summary') or '').strip(),
            'key_quote': quote,
            'role': str(parsed.get('role') or ''),
            'importance': parsed.get('importance'),
            'highlights': parsed.get('highlights') or [],
        }
    beats = parsed.get('beats')
    if not isinstance(beats, list):
        return None
    texts: list[str] = []
    role = 'rising'
    importance = None
    best = -1.0
    highlights: list[str] = []
    quote = ''
    for beat in beats:
        if not isinstance(beat, dict):
            continue
        start_quote = str(beat.get('start_quote') or beat.get('key_quote') or '')
        if start_quote and not grounded(start_quote):
            continue
        text = str(beat.get('summary') or '').strip()
        if text and _summary_ok(text, lines):
            texts.append(text.strip('。'))
        weight = _importance(beat.get('importance')) if beat.get('importance') is not None else -1.0
        if weight >= best:
            best = weight
            if beat.get('role') in _BEAT_ROLES:
                role = str(beat['role'])
            if beat.get('importance') is not None:
                importance = beat.get('importance')
            if beat.get('key_quote'):
                quote = str(beat.get('key_quote') or '')
            highlights = beat.get('highlights') or highlights
    if not texts:
        return None
    return {
        'summary': '。'.join(texts[:2]),
        'key_quote': quote if grounded(quote) else '',
        'role': role,
        'importance': importance,
        'highlights': highlights,
    }


def _middle_quote(doc, first: int, last: int) -> str:
    index = first + max(0, (last - first) // 2)
    return _clean_quote(str(doc.rows[index].text or ''))


def _beat_for_window(doc, first: int, last: int, payload: dict[str, Any] | None, *, position: str) -> dict[str, Any]:
    lines = [doc.rows[index].text for index in range(first, last + 1)]
    summary = str((payload or {}).get('summary') or '').strip()
    if not _summary_ok(summary, lines) or not _summary_supported(summary, lines):
        summary = _FAILED_SUMMARY
    role = str((payload or {}).get('role') or '')
    if role not in _BEAT_ROLES or summary == _FAILED_SUMMARY:
        role = 'setup' if position == 'first' else 'resolution' if position == 'last' else 'aside' if summary == _FAILED_SUMMARY else 'rising'
    if summary == _FAILED_SUMMARY:
        importance = 0.1
        highlights: list[str] = []
        quote = ''
    else:
        raw_importance = (payload or {}).get('importance')
        importance = _importance(raw_importance) if raw_importance is not None else _ROLE_IMPORTANCE.get(role, 0.5)
        highlights = _short_list((payload or {}).get('highlights'), limit=3, length=40)
        quote = _clean_quote(str((payload or {}).get('key_quote') or '')) or _middle_quote(doc, first, last)
    return {
        'role': role,
        'summary': summary[:240],
        'key_quote': quote,
        'start': round(float(doc.rows[first].start), 3),
        'end': round(max(float(doc.rows[last].end), float(doc.rows[first].start) + 0.8), 3),
        'start_row': int(first),
        'end_row': int(last),
        'importance': importance,
        'highlights': highlights,
        'cause_of': [],
        'caused_by': [],
    }


def _window_summary_ok(summary: str, lines: list[str], cues: list[str]) -> bool:
    return _summary_ok(summary, cues) and _summary_supported(summary, lines)


def _summarize_window(
    doc, first: int, last: int, caller: Llm, simplified: bool,
    names: list[str], before: str, after: str, *, position: str, only_this: bool = False,
) -> dict[str, Any]:
    lines = [doc.rows[index].text for index in range(first, last + 1)]
    cues = lines + [text for text in (before, after) if text]
    prompt = _window_prompt(
        doc, first, last, simplified=simplified, names=names, before=before, after=after, only_this=only_this,
    )
    try:
        parsed = _call_json(caller, prompt, required='beats')
    except Exception as exc:  # noqa: BLE001
        logger.warning('story map window skipped (%s)', type(exc).__name__)
        parsed = {}
    chosen = _payload_summary(parsed, lines)
    if chosen is None or not _window_summary_ok(str(chosen.get('summary') or ''), lines, cues):
        retry = prompt + '\n上一次的摘要不能用。请重写这一段，读完所有行再写，不要照抄任何一行。'
        try:
            parsed = _call_json(caller, retry, required='beats')
        except Exception as exc:  # noqa: BLE001
            logger.info('story map summary retry skipped (%s)', type(exc).__name__)
            parsed = {}
        chosen = _payload_summary(parsed, lines)
        if chosen is None or not _window_summary_ok(str(chosen.get('summary') or ''), lines, cues):
            chosen = None
    return _beat_for_window(doc, first, last, chosen, position=position)


def _keep_character(name: str) -> bool:
    cleaned = (name or '').strip()
    if not cleaned or cleaned in _BAD_NAMES or cleaned in _NAME_STOP or _idiom_name(cleaned):
        return False
    if _noise_name(cleaned) or _bare_relation(cleaned) or _family_label(cleaned):
        return False
    if any(char.isdigit() for char in cleaned) or '2B' in cleaned.upper():
        return False
    return True


_TURN_CUES = (
    '决定', '发现', '原来', '突然', '拒绝', '揭开', '认出', '争吵', '反转',
    '真相', '密码', '答应', '崩溃', '冲突', '嫉妒', '离开', '回来', '对质',
)


def _turn_signal(summary: str) -> int:
    return sum(1 for word in _TURN_CUES if word in (summary or ''))


def _refresh_copied_summaries(
    doc, spans: list[tuple[int, int]], beats: list[dict[str, Any]], caller: Llm,
    simplified: bool, names: list[str],
) -> list[dict[str, Any]]:
    """A summary copied from another scene is asked again, then dropped if it still is not this window."""
    refreshed = [dict(beat) for beat in beats]
    for index, beat in enumerate(refreshed):
        if beat['summary'] == _FAILED_SUMMARY:
            continue
        earlier = [item['summary'] for item in refreshed[:index] if item['summary'] != _FAILED_SUMMARY]
        if not any(_near_duplicate(beat['summary'], previous) for previous in earlier):
            continue
        first, last = spans[index]
        if index == 0:
            position = 'only' if len(spans) == 1 else 'first'
        elif index + 1 == len(spans):
            position = 'last'
        else:
            position = 'middle'
        before = '' if index == 0 else _clean_quote(str(doc.rows[spans[index - 1][1]].text or ''))
        after = '' if index + 1 == len(spans) else _clean_quote(str(doc.rows[spans[index + 1][0]].text or ''))
        fresh = _summarize_window(
            doc, first, last, caller, simplified, names, before, after, position=position, only_this=True,
        )
        lines = [doc.rows[row].text for row in range(first, last + 1)]
        exact = any(_compact(fresh['summary']) == _compact(previous) for previous in earlier)
        supported = fresh['summary'] != _FAILED_SUMMARY and _summary_supported(fresh['summary'], lines)
        # The same sentence is never shown on two scenes. A near-copy stays only when these lines support it.
        if supported and not exact:
            refreshed[index] = fresh
        else:
            refreshed[index] = _beat_for_window(doc, first, last, None, position=position)
    return refreshed


def _same_person(left: str, right: str) -> bool:
    """荣小姐 / 荣誉小姐 / 容小姐 are one person. 荣愿姐姐 is not 荣小姐."""

    def stem(name: str) -> str:
        return re.sub(r'(小姐|先生)$', '', name)

    kinship = ('姐姐', '妹妹', '哥哥', '弟弟')
    if left.endswith(kinship) or right.endswith(kinship):
        return left == right
    a, b = stem(left), stem(right)
    if not a or not b:
        return False
    titles = ('小姐', '先生')
    left_title = left.endswith(titles)
    right_title = right.endswith(titles)
    if left_title != right_title:
        return False
    if a == b or a.startswith(b) or b.startswith(a):
        return True
    if left_title and right_title and len(a) == len(b) and len(a) <= 2:
        return sum(char_a != char_b for char_a, char_b in zip(a, b)) == 1
    return False


def _group_character_variants(people: list[dict[str, str]], transcript: str = '') -> list[dict[str, str]]:
    if not people:
        return []
    parent = list(range(len(people)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index, person in enumerate(people):
        for earlier in range(index):
            if _same_person(person['name'], people[earlier]['name']):
                parent[find(index)] = find(earlier)
    groups: dict[int, list[dict[str, str]]] = {}
    for index, person in enumerate(people):
        groups.setdefault(find(index), []).append(person)
    merged: list[dict[str, str]] = []
    for group in groups.values():
        best = max(group, key=lambda item: (str(transcript).count(item['name']), len(item['name'])))
        description = next((item.get('description') or '' for item in group if item.get('description')), '')
        merged.append({'name': best['name'], 'description': description})
    return merged


_RELATION_WORDS = ('弟弟', '姐姐', '哥哥', '妹妹', '仇人', '父亲', '母亲', '儿子', '女儿', '丈夫', '妻子')


def _relationship_repeated(word: str, summaries: list[str]) -> bool:
    return sum(1 for text in summaries if word in text) >= 2


def _relation_blocked(clause: str, summaries: list[str]) -> bool:
    """Drop a relationship the beat summaries never mention. One real mention is enough."""
    return any(word in clause and not any(word in summary for summary in summaries) for word in _RELATION_WORDS)


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r'[。！？；]+', text or '') if part.strip()]


def _foreign_run(sentence: str, pool: set[str]) -> bool:
    """Three content pairs in a row that no beat summary contains, such as 血缘秘密."""
    compact = _compact(sentence)
    run = 0
    for index in range(len(compact) - 1):
        gram = compact[index:index + 2]
        if gram in pool or gram in _SUPPORT_STOP or not all('\u4e00' <= char <= '\u9fff' for char in gram):
            run = 0
            continue
        run += 1
        if run >= 3:
            return True
    return False


def _supported_by_summaries(sentence: str, summaries: list[str]) -> bool:
    """A whole sentence stays when its words are already in the beat summaries."""
    grams = _content_bigrams(sentence)
    if len(grams) < 2:
        return False
    pool: set[str] = set()
    for summary in summaries:
        pool |= _content_bigrams(summary)
    if _foreign_run(sentence, pool):
        return False
    shared = grams & pool
    return len(shared) >= 2 and len(shared) / len(grams) >= 0.4


def _clause_supported(clause: str, summaries: list[str]) -> bool:
    return _supported_by_summaries(clause, summaries)


def _ground_overview(text: str, summaries: list[str], limit: int) -> str:
    """Keep or drop whole sentences. Commas inside a sentence stay commas."""
    kept = [
        sentence.strip('。') for sentence in _sentences(text)
        if not _relation_blocked(sentence, summaries) and _supported_by_summaries(sentence, summaries)
    ]
    if not kept:
        return ''
    return '。'.join(kept)[:limit]


def _canonical_map(text: str, names: list[str]) -> dict[str, str]:
    """Map a spelling to the form that actually appears most often. Do not invent a new one."""
    pool = {name for name in names if name}
    for token in re.findall(r'[\u4e00-\u9fff]{1,3}(?:小姐|先生|姐姐|哥哥)', text or ''):
        cleaned = _clean_person_name(token)
        if cleaned:
            pool.add(cleaned)
    ordered = sorted(pool, key=len, reverse=True)
    parent = {name: name for name in ordered}

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for index, left in enumerate(ordered):
        for right in ordered[index + 1:]:
            if _same_person(left, right):
                parent[find(right)] = find(left)
    groups: dict[str, list[str]] = {}
    for name in ordered:
        groups.setdefault(find(name), []).append(name)
    mapping: dict[str, str] = {}
    for group in groups.values():
        best = max(group, key=lambda name: ((text or '').count(name), len(name)))
        for name in group:
            if name != best:
                mapping[name] = best
    return mapping


_KINSHIP_TAIL = ('姐姐', '妹妹', '哥哥', '弟弟')


def _apply_spelling(text: str, mapping: dict[str, str]) -> str:
    """Replace a whole name. 荣愿姐姐 stays a different person from 荣小姐."""
    if not text or not mapping:
        return text
    pieces = re.split(r'([。！？；])', text)
    rewritten: list[str] = []
    for piece in pieces:
        if piece in '。！？；':
            rewritten.append(piece)
            continue
        for variant in sorted(mapping, key=len, reverse=True):
            canon = mapping[variant]
            if not variant or not canon or variant == canon or variant not in piece:
                continue

            def replace(match: re.Match[str], variant: str = variant, canon: str = canon, source: str = piece) -> str:
                end = match.end()
                if source[end:end + 2] in _KINSHIP_TAIL:
                    return match.group(0)
                return canon

            piece = re.sub(re.escape(variant), replace, piece)
        rewritten.append(piece)
    return ''.join(rewritten)


def _better_prompt(batch: list[dict[str, Any]]) -> str:
    blocks = []
    for item in batch:
        spoken = '\n'.join(item['lines'])
        blocks.append(f"[{item['key']}]\n对白：\n{spoken}\n原摘要：{item['summary']}\n改写：{item['rewrite']}")
    return (
        '判断每一段里，改写是否比原摘要更符合对白。\n'
        '更符合指：谁做了什么没有说反，没有把威胁、计划或愿望写成已经发生，没有写出对白里没有的事。\n'
        '只返回 JSON 数组：[{"id":"w0","better":"rewrite"}]\n\n'
        + '\n\n'.join(blocks)
    )


def _rewrite_is_better(verdict: dict[str, Any] | None) -> bool:
    if not verdict:
        return False
    choice = str(verdict.get('better') or verdict.get('choice') or '').strip().lower()
    return choice in {'rewrite', '改写', 'new', 'b', 'second'}


def _verify_prompt(batch: list[dict[str, Any]]) -> str:
    blocks = []
    for item in batch:
        spoken = '\n'.join(item['lines'])
        blocks.append(f"[{item['key']}]\n摘要：{item['summary']}\n对白：\n{spoken}")
    return (
        '你在核对剧情摘要。每一段都有一个摘要和它自己的对白。\n'
        '判断摘要是否和这段对白一致：谁做了什么有没有说反，有没有把威胁、计划或愿望写成已经发生，有没有写对白里没有的事。\n'
        'ok 为 true 表示摘要可以留下。ok 为 false 时，rewrite 只用这段对白重写一两句，写清谁做了什么，不要逐句复述。\n'
        '只返回 JSON：{"items":[{"id":"w0","ok":true,"rewrite":""}]}\n\n'
        + '\n\n'.join(blocks)
    )


def _ordered_items(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    raw = parsed.get('items') if isinstance(parsed, dict) else None
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(parsed, dict) and ('ok' in parsed or 'better' in parsed):
        return [parsed]
    return []


def _match_checks(chunk: list[dict[str, Any]], parsed: dict[str, Any]) -> list[dict[str, Any] | None]:
    """Use ids when they line up. A batch renumbered from w0 is matched by position."""
    ordered = _ordered_items(parsed)
    keys = [str(item['key']) for item in chunk]
    ids = [str(item.get('id') or '') for item in ordered]
    by_id = {item_id: item for item_id, item in zip(ids, ordered) if item_id}
    if ids and len(ids) == len(set(ids)) and set(ids) <= set(keys):
        return [by_id.get(key) for key in keys]
    return [ordered[index] if index < len(ordered) else None for index in range(len(chunk))]


def _ok_flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {'true', 'yes', '1', '是'}
    return bool(value)


def _verify_summaries(doc, spans: list[tuple[int, int]], beats: list[dict[str, Any]], caller: Llm) -> list[dict[str, Any]]:
    """Check each summary. A rewrite replaces it only when a second check prefers the rewrite."""
    checked = [dict(beat) for beat in beats]
    batch: list[dict[str, Any]] = []
    for index, beat in enumerate(checked):
        if beat['summary'] == _FAILED_SUMMARY:
            continue
        first, last = spans[index]
        batch.append({
            'key': f'w{index}',
            'index': index,
            'summary': beat['summary'],
            'lines': [doc.rows[row].text for row in range(first, last + 1)],
        })
    for start in range(0, len(batch), 8):
        chunk = batch[start:start + 8]
        try:
            parsed = _call_json(caller, _verify_prompt(chunk), required='verify')
        except Exception as exc:  # noqa: BLE001 - an unanswered check keeps the summary
            logger.info('story map verify skipped (%s)', type(exc).__name__)
            continue
        verdicts = _match_checks(chunk, parsed)
        candidates: list[dict[str, Any]] = []
        for item, verdict in zip(chunk, verdicts):
            if verdict is None or 'ok' not in verdict or _ok_flag(verdict.get('ok')):
                continue
            rewrite = str(verdict.get('rewrite') or '').strip()
            if not rewrite or not _window_summary_ok(rewrite, item['lines'], item['lines']):
                continue
            candidates.append({**item, 'rewrite': rewrite})
        if not candidates:
            continue
        try:
            compared = _call_json(caller, _better_prompt(candidates), required='verify')
        except Exception as exc:  # noqa: BLE001
            logger.info('story map rewrite check skipped (%s)', type(exc).__name__)
            continue
        choices = _match_checks(candidates, compared)
        for item, choice in zip(candidates, choices):
            if _rewrite_is_better(choice):
                checked[item['index']]['summary'] = item['rewrite'][:240]
    return checked


_PREMISE_CUES = ('魂穿', '穿越', '重生', '穿到', '醒来', '太奶', '还活', '身份')
_FUNCTION_NEXT = frozenset('的了着过说问道叫把被让在向给和与就都也还又会要去来到是我你他她它')


def _highlight_target(beats: list[dict[str, Any]]) -> int:
    """About six moments under 25 minutes, six to eight after that."""
    if len(beats) <= 1:
        return len(beats)
    end = float(beats[-1].get('end', beats[-1]['start']))
    span = end - float(beats[0]['start'])
    target = 6 if span < 25 * 60 else 8
    return max(1, min(target, len(beats)))


def _key_score(beat: dict[str, Any]) -> float:
    """Reveals, conflicts and decisions outrank a high number on an ordinary scene."""
    summary = str(beat.get('summary') or '')
    if not summary or summary == _FAILED_SUMMARY:
        return 0.0
    score = float(_turn_signal(summary) * 2)
    if any(word in summary for word in _PREMISE_CUES):
        score += 3
    role = str(beat.get('role') or '')
    if role in ('hook', 'turn', 'climax'):
        score += 3
    elif role == 'resolution':
        score += 1
    score += min(float(beat.get('importance') or 0), 0.3)
    return score


def _muddled(beat: dict[str, Any]) -> bool:
    """Failed lines are not highlights. A long sentence with commas can still be one."""
    return not _readable_beat(beat)


def _readable_beat(beat: dict[str, Any]) -> bool:
    summary = str(beat.get('summary') or '')
    return bool(summary) and summary != _FAILED_SUMMARY


def _pick_highlights(beats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """First and last readable beats, then a spread of the turns between them."""
    if not beats:
        return []
    readable = [index for index, beat in enumerate(beats) if _readable_beat(beat)]
    if not readable:
        return []
    if len(readable) == 1:
        return [beats[readable[0]]]
    target = min(_highlight_target(beats), len(readable))
    picked = [readable[0]]
    if readable[-1] != readable[0]:
        picked.append(readable[-1])
    slots = target - len(picked)
    middle = [index for index in readable[1:-1] if not _muddled(beats[index])]
    if slots > 0 and middle:
        if len(middle) <= slots:
            picked.extend(middle)
        else:
            width = len(middle) / slots
            for slot in range(slots):
                bucket = middle[int(slot * width):int((slot + 1) * width)] or [middle[min(len(middle) - 1, int(slot * width))]]
                free = [index for index in bucket if all(abs(index - chosen) > 1 for chosen in picked)]
                pool = free or [index for index in bucket if _key_score(beats[index]) >= 2]
                if pool:
                    picked.append(max(pool, key=lambda index: (_key_score(beats[index]), -float(beats[index]['start']))))
    picked = sorted(set(picked))
    ends = {readable[0], readable[-1]}
    changed = len(beats) > 3
    while changed:
        changed = False
        for cursor in range(len(picked) - 1):
            if picked[cursor + 1] - picked[cursor] != 1:
                continue
            left, right = picked[cursor], picked[cursor + 1]
            if left in ends and right in ends:
                continue
            if left in ends:
                drop = right
            elif right in ends:
                drop = left
            elif _key_score(beats[left]) <= _key_score(beats[right]):
                drop = left
            else:
                drop = right
            picked.remove(drop)
            changed = True
            break
    while len(picked) < target:
        candidates = [
            index for index in readable
            if index not in picked and all(abs(index - chosen) > 1 for chosen in picked)
        ]
        if not candidates:
            break
        picked.append(max(candidates, key=lambda index: (_key_score(beats[index]), -float(beats[index]['start']))))
    picked.sort()
    return [beats[index] for index in picked[:target]]


def _cut_from_longer_name(name: str, text: str) -> bool:
    """季顺 is cut from 季顺英. 容日向 is cut from 容日向姐姐. 叶哥来了 stays 叶哥."""
    if len(name) < 2 or not text or name not in text:
        return False
    if len(name) == 2 and name[0] == name[1]:
        return False
    for suffix in ('小姐', '先生', '姐姐', '哥哥', '妹妹', '弟弟'):
        if not name.endswith(suffix) and (name + suffix) in text:
            return True
    if name.endswith(('小姐', '先生', '总', '哥', '姐')):
        return False
    longer: set[str] = set()
    standalone = 0
    start = 0
    while True:
        index = text.find(name, start)
        if index < 0:
            break
        end = index + len(name)
        extra = text[end] if end < len(text) else ''
        if extra and '\u4e00' <= extra <= '\u9fff' and extra not in _FUNCTION_NEXT:
            longer.add(name + extra)
        else:
            standalone += 1
        start = end
    if standalone or len(longer) != 1:
        return False
    return bool(_clean_person_name(next(iter(longer))))


def _relation_style_name(name: str) -> bool:
    """荣家姐姐 is a household label, not a person."""
    token = (name or '').strip()
    return bool(re.search(r'家(?:姐姐|妹妹|哥哥|弟弟|小姐|先生)$', token))


def _once_only_fragment(name: str, text: str) -> bool:
    """A name said once, and not a title or a doubled nickname, is treated as ASR noise."""
    if not name or text.count(name) >= 2:
        return False
    if name.endswith(('小姐', '先生', '总')):
        return False
    return not (len(name) == 2 and name[0] == name[1])


def _appears_as_name(name: str, text: str) -> bool:
    """荣小姐 inside 但荣小姐 counts. 向姐姐 inside 容日向姐姐 does not."""
    start = 0
    while True:
        index = text.find(name, start)
        if index < 0:
            return False
        prev = text[index - 1] if index else ''
        if not prev or prev in '，,。！？!? \n\t' or prev in _LEADING_CHARS:
            return True
        start = index + len(name)


_PLAIN_CHAR = frozenset('的了是不没这那也就还又都要会能把被让在和与吗呢吧啊呀我你他她它说问道叫过着到从对给')


def _plain_names(text: str) -> list[str]:
    """叶哥, 摇摇, and a three-character name that actually recurs. Ordinary words stay out."""
    found: list[str] = []
    doubled: dict[str, int] = {}
    trigrams: dict[str, int] = {}
    fourgrams: dict[str, int] = {}
    for run in re.findall(r'[\u4e00-\u9fff]+', text or ''):
        for index in range(len(run) - 1):
            if run[index] == run[index + 1]:
                token = run[index:index + 2]
                doubled[token] = doubled.get(token, 0) + 1
        for index in range(len(run) - 2):
            token = run[index:index + 3]
            trigrams[token] = trigrams.get(token, 0) + 1
        for index in range(len(run) - 3):
            token = run[index:index + 4]
            fourgrams[token] = fourgrams.get(token, 0) + 1
    for token, count in doubled.items():
        if count >= 2 and _clean_person_name(token):
            found.append(token)
    boundary = f'(?:^|[，,。！？!?\\s{_LEADING_CHARS}])'
    for token in re.findall(boundary + r'([\u4e00-\u9fff]{1,2}(?:哥|姐))', text or ''):
        cleaned = _clean_person_name(token)
        if cleaned and text.count(cleaned) >= 2:
            found.append(cleaned)
    for token, count in trigrams.items():
        if count < 2 or any(char in _PLAIN_CHAR for char in token):
            continue
        if any(token in longer and times >= count for longer, times in fourgrams.items()):
            continue
        cleaned = _clean_person_name(token)
        if cleaned:
            found.append(cleaned)
    return found


def _observed_titles(text: str) -> set[str]:
    """Every title spelling in the subtitles, including ones the address list missed."""
    found: set[str] = set()
    for token in re.findall(r'[\u4e00-\u9fff]{1,3}(?:小姐|先生|总|哥|姐)', text or ''):
        cleaned = _clean_person_name(token)
        if cleaned:
            found.add(cleaned)
    return found


def _people_mentioned(blob: str, transcript: str) -> list[str]:
    """Frequent names from simplified subtitles, summaries, and quotes. Variants share one spelling."""
    simple_transcript = _simplify_text(transcript)
    simple_blob = _simplify_text(blob)
    found = _names_addressed(f'{simple_transcript}\n{simple_blob}', limit=24)
    found.extend(_plain_names(simple_transcript))
    found.extend(_plain_names(simple_blob))
    accepted: list[str] = []
    for name in found:
        if not _appears_as_name(name, simple_transcript):
            continue
        if _cut_from_longer_name(name, simple_transcript) or _relation_style_name(name):
            continue
        if name not in accepted:
            accepted.append(name)
    observed = _observed_titles(simple_transcript) | set(accepted)
    parent = {name: name for name in accepted}

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def union(left: str, right: str) -> None:
        parent[find(left)] = find(right)

    for index, left in enumerate(accepted):
        for right in accepted[index + 1:]:
            if _same_person(left, right):
                union(left, right)
                continue
            if any(_same_person(left, spelling) and _same_person(right, spelling) for spelling in observed):
                union(left, right)
    groups: dict[str, list[str]] = {}
    for name in accepted:
        groups.setdefault(find(name), []).append(name)
    ranked: list[str] = []
    for group in groups.values():
        pool = list(group)
        for spelling in observed:
            if any(spelling == item or _same_person(spelling, item) for item in group):
                pool.append(spelling)
        best = max(set(pool), key=lambda item: (simple_transcript.count(item), len(item)))
        ranked.append(best)
    def mentions(name: str) -> int:
        return simple_transcript.count(name) + simple_blob.count(name)

    ranked.sort(key=lambda item: (-mentions(item), item))
    # Twice in the subtitles, or twice in the summaries and quotes and at least once in the subtitles.
    # A name seen only once, such as 龙总, is kept only when nothing else qualifies.
    frequent = [
        name for name in ranked
        if simple_transcript.count(name) >= 1 and mentions(name) >= 2
    ]
    return (frequent or ranked)[:6]


def _usable_description(name: str, piece: str) -> str:
    """A cut-off clause such as 但荣小姐不认 or 质问龙总 is not a description."""
    text = _strip_leading_joiners(piece.strip())
    text = text.lstrip('，, ')
    if name not in text:
        return ''
    extra = re.sub(r'[，,。！？!?\s]', '', text.replace(name, '', 1))
    if len(text) < 8 or len(extra) < 4:
        return ''
    return text[:48]


def _description_from_summaries(name: str, summaries: list[str]) -> str:
    for summary in summaries:
        if name not in summary:
            continue
        for clause in re.split(r'[，,。；]', summary):
            usable = _usable_description(name, clause)
            if usable:
                return usable
    return ''


def _pasted_description(description: str, summaries: list[str]) -> bool:
    text = (description or '').strip()
    if len(text) < 12:
        return False
    for summary in summaries:
        if text in summary or summary in text or _near_duplicate(text, summary):
            return True
    return False


def build_story_map(
    entries: list[dict[str, Any]],
    *,
    llm: Llm | None = None,
    window: WindowSize | None = None,
    language: str | None = None,
) -> StoryMap:
    """Build a story map. `llm` receives a prompt and returns text. Quotes, not timestamps, set the cuts."""
    sample = ' '.join(str(entry.get('text') or '') for entry in entries[:80])
    simplified = wants_simplified_chinese(language, sample)
    if simplified:
        entries = _simplify_entries(entries)
    doc = build_discourse_document(entries)
    if not doc.rows:
        raise UserFacingError('没有可用字幕，无法整理剧情', code='timeline_empty')
    def _with_room(prompt: str) -> str:
        try:
            return str(caller(prompt, max_tokens=2048) or '')  # type: ignore[call-arg]
        except TypeError:
            return str(caller(prompt) or '')

    caller = llm if llm is not None else default_llm
    spans = scene_windows(doc.rows)
    names = _recurring_names(doc.rows)
    collected: list[dict[str, Any]] = []
    saw_model = False
    for index, (first, last) in enumerate(spans):
        before = '' if index == 0 else _clean_quote(str(doc.rows[spans[index - 1][1]].text or ''))
        after = '' if index + 1 == len(spans) else _clean_quote(str(doc.rows[spans[index + 1][0]].text or ''))
        if index == 0:
            position = 'only' if len(spans) == 1 else 'first'
        elif index + 1 == len(spans):
            position = 'last'
        else:
            position = 'middle'
        try:
            beat = _summarize_window(
                doc, first, last, _with_room, simplified, names, before, after, position=position,
            )
        except Exception as exc:  # noqa: BLE001 - one window must not sink the map
            logger.warning('story map window skipped (%s)', type(exc).__name__)
            beat = _beat_for_window(doc, first, last, None, position=position)
        if beat['summary'] != _FAILED_SUMMARY:
            saw_model = True
        collected.append(beat)
    collected = _refresh_copied_summaries(doc, spans, collected, _with_room, simplified, names)
    source: Literal['llm', 'transcript'] = 'llm' if saw_model else 'transcript'
    collected = _assign_ids(collected)
    transcript = '\n'.join(row.text for row in doc.rows)
    summary_blob = '\n'.join(str(beat.get('summary') or '') for beat in collected)
    observed = [
        cleaned for token in re.findall(r'[\u4e00-\u9fff]{1,3}(?:小姐|先生|姐姐|哥哥)', summary_blob)
        if (cleaned := _clean_person_name(token))
    ]
    spelling = _canonical_map(transcript, names + observed)
    for beat in collected:
        beat['summary'] = _apply_spelling(str(beat.get('summary') or ''), spelling)
    summaries = [str(beat.get('summary') or '') for beat in collected if beat.get('summary') != _FAILED_SUMMARY]
    quotes = [str(beat.get('key_quote') or '') for beat in collected if beat.get('key_quote')]
    row_lines = [row.text for row in doc.rows]
    logline = _compose_logline(collected, row_lines) or '整段对白没有整理成剧情摘要。'
    if logline and not logline.endswith('。'):
        logline += '。'
    mentioned = _people_mentioned('\n'.join(summaries + quotes), transcript)
    characters = [
        {
            'name': name,
            'description': _description_from_summaries(name, summaries),
        }
        for name in mentioned
    ]
    core_conflict = _compose_conflict(collected, row_lines, [person['name'] for person in characters])
    logline, core_conflict, characters, collected = _finish_story_text(logline, core_conflict, characters, collected)
    ranked = _pick_highlights([
        beat for beat in collected
        if _summary_ok(beat['summary'], row_lines)
    ])
    payload = {
        'version': 1,
        'status': 'completed',
        'source': source,
        'logline': logline,
        'core_conflict': core_conflict,
        'characters': characters,
        'beats': collected,
        'highlights': [beat['id'] for beat in ranked[:12]],
        'language': str(doc.language or ''),
        'genre': str(doc.genre or ''),
        'duration_sec': round(float(doc.total_sec or 0), 3),
        'error': '',
    }
    return StoryMap.model_validate(payload)


def _idle() -> dict[str, Any]:
    return {
        'version': 1,
        'status': 'idle',
        'run_id': '',
        'source': '',
        'logline': '',
        'core_conflict': '',
        'characters': [],
        'beats': [],
        'highlights': [],
        'language': '',
        'genre': '',
        'duration_sec': 0,
        'error': '',
        'updated_at': '',
    }


def public_story_map(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return _idle()
    status = raw.get('status') or 'idle'
    if status != 'completed':
        view = _idle()
        view['status'] = status if status in ('idle', 'running', 'failed') else 'idle'
        view['run_id'] = str(raw.get('run_id') or '')
        view['error'] = _clip(raw.get('error'), 300)
        view['updated_at'] = str(raw.get('updated_at') or '')
        return view
    known = {name: raw.get(name) for name in StoryMap.model_fields if name in raw}
    known.setdefault('status', 'completed')
    try:
        story = StoryMap.model_validate(known)
    except ValidationError:
        view = _idle()
        view['status'] = 'failed'
        view['error'] = '剧情地图已损坏，请重新分析'
        return view
    return story.model_dump()


def _public_error(exc: BaseException) -> str:
    if isinstance(exc, UserFacingError) and str(exc).strip():
        return str(exc).strip()[:300]
    return '剧情整理没有完成，请稍后重试'


def _window_for_runtime() -> WindowSize:
    try:
        from backend.pipeline.clip_finder import window_size
        size = window_size()
    except Exception as exc:  # noqa: BLE001
        logger.debug('story map window falls back (%s)', type(exc).__name__)
        return STORY_WINDOW
    return WindowSize(
        min(float(size.seconds), STORY_WINDOW.seconds),
        min(float(size.overlap), 90.0),
        min(int(size.chars), STORY_WINDOW.chars),
        'story',
    )


def run_story_map_job(project_id: str, run_id: str) -> None:
    from backend.services.studio import store

    try:
        story = build_story_map(
            load_entries(project_id),
            llm=default_llm,
            window=_window_for_runtime(),
            language=project_output_language(project_id),
        )
        payload = story.model_dump()
        payload.update(status='completed', run_id=run_id, error='', updated_at=store.now(), instance=store.INSTANCE)
    except Exception as exc:  # noqa: BLE001 - the worker must record a terminal state
        logger.warning('story map failed (%s)', type(exc).__name__)
        payload = _idle()
        payload.update(
            status='failed',
            run_id=run_id,
            error=_public_error(exc),
            updated_at=store.now(),
            instance=store.INSTANCE,
        )

    def mutate(data):
        current = data.get('story_map') if isinstance(data.get('story_map'), dict) else {}
        if current.get('run_id') != run_id:
            return None
        data['story_map'] = payload
        return payload

    try:
        store.change(project_id, mutate)
    except Exception as exc:  # noqa: BLE001
        logger.warning('story map persist failed (%s)', type(exc).__name__)


def get_story_map(project_id: str) -> dict[str, Any]:
    from backend.services.studio import store

    data = store.read(project_id)
    raw = data.get('story_map') if isinstance(data, dict) else None
    if isinstance(raw, dict) and raw.get('status') == 'running' and raw.get('instance') not in (None, '', store.INSTANCE):
        def mutate(state):
            current = state.get('story_map') if isinstance(state.get('story_map'), dict) else {}
            if current.get('status') == 'running' and current.get('instance') != store.INSTANCE:
                current = {
                    **current,
                    'status': 'failed',
                    'error': '上次剧情整理已中断，请重新分析',
                    'instance': store.INSTANCE,
                }
                state['story_map'] = current
            return current
        raw = store.change(project_id, mutate)
    return public_story_map(raw)


def start_story_map(project_id: str) -> dict[str, Any]:
    from backend.services.studio import jobs, store

    if not load_entries(project_id):
        raise UserFacingError('没有可用字幕，无法整理剧情', code='timeline_empty')
    run_id = uuid.uuid4().hex

    def mutate(data):
        current = data.get('story_map') if isinstance(data.get('story_map'), dict) else {}
        if current.get('status') == 'running' and current.get('instance') == store.INSTANCE:
            return current
        data['story_map'] = {
            'version': 1,
            'status': 'running',
            'run_id': run_id,
            'source': '',
            'logline': '',
            'core_conflict': '',
            'characters': [],
            'beats': [],
            'highlights': [],
            'language': '',
            'genre': '',
            'duration_sec': 0,
            'error': '',
            'updated_at': store.now(),
            'instance': store.INSTANCE,
        }
        return data['story_map']

    state = store.change(project_id, mutate)
    if state.get('run_id') != run_id:
        return public_story_map(state)
    try:
        jobs.executor.submit(run_story_map_job, project_id, run_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning('story map dispatch failed (%s)', type(exc).__name__)

        def fail(data):
            current = data.get('story_map') if isinstance(data.get('story_map'), dict) else {}
            if current.get('run_id') != run_id:
                return current
            current = {**current, 'status': 'failed', 'error': '剧情整理没有启动，请重试'}
            data['story_map'] = current
            return current

        store.change(project_id, fail)
        raise UserFacingError('剧情整理没有启动，请重试') from None
    return public_story_map(state)
