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
from backend.pipeline.editorial_v2.narrative_finder import turn_aware_windows
from backend.pipeline.editorial_v2.quote_aligner import align_quote_to_row

logger = logging.getLogger(__name__)

Llm = Callable[[str], str]

STORY_WINDOW = WindowSize(12 * 60, 45, 14_000, 'story')
_MAX_BEATS = 40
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


def _parse_json(raw: str) -> dict[str, Any]:
    text = re.sub(r'<think>[\s\S]*?</think>', '', str(raw or ''), flags=re.IGNORECASE).strip()
    fenced = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
    if fenced:
        text = fenced.group(1).strip()
    found = list(_iter_json_dicts(text))
    for obj in reversed(found):
        if _useful_payload(obj):
            return obj
    if found:
        return found[-1]
    obj_at = text.find('{')
    arr_at = text.find('[')
    if obj_at == -1 or (arr_at != -1 and arr_at < obj_at):
        if arr_at == -1:
            return {}
        end = text.rfind(']')
        if end <= arr_at:
            return {}
        try:
            data = json.loads(text[arr_at:end + 1])
        except json.JSONDecodeError:
            return {}
        return {'beats': data} if isinstance(data, list) else {}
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


def first_spoken_event(text: str, limit: int = 80) -> str:
    for part in re.split(r'[\s。！？!?]+', text or ''):
        part = part.strip('，,、；;')
        if len(part) >= 4 and not looks_like_plot_label(part):
            return part[:limit]
    return ''


def _compact(text: str) -> str:
    return re.sub(r'\s+', '', text or '')


def _is_raw_fragment(summary: str, lines: list[str]) -> bool:
    """A 3–6 character copy of one subtitle, not a sentence an editor can read."""
    text = _compact(summary)
    if not text or len(text) <= 3:
        return True
    # A short subtitle copied verbatim, including a 7-character cue like 终于笑笑148.
    if len(text) <= 8 and any(_compact(line) == text for line in lines):
        return True
    return False


def _readable_excerpt(lines: list[str], *, limit: int = 80) -> str:
    """Join several cues into one readable note. Never return a 4-character scrap."""
    parts = [str(line or '').strip() for line in lines if str(line or '').strip()]
    chosen: list[str] = []
    total = 0
    for part in parts:
        if len(_compact(part)) <= 1:
            continue
        chosen.append(part)
        total += len(_compact(part))
        if total >= 16 and len(chosen) >= 2:
            break
        if len(chosen) >= 3 or total >= 36:
            break
    text = '。'.join(chosen).strip('。')
    if len(_compact(text)) < 8:
        text = '。'.join(parts[:4]).strip('。')
    if len(_compact(text)) < 8:
        text = (text + '。这一段要连着前后对白看').strip('。')
    return text[:limit]


def _simplify_text(text: str) -> str:
    from backend.pipeline.editorial_v2.discourse_rules import to_simplified_zh
    return to_simplified_zh(text or '')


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
        window_lines = [doc.rows[index].text for index in range(first, last + 1)]
        spoken_lines = [doc.rows[index].text.strip() for index in range(start_row, end_row + 1) if doc.rows[index].text.strip()]
        if looks_like_plot_label(summary) or _is_raw_fragment(summary, window_lines):
            wider = _context_lines(doc, start_row, end_row, first, last)
            summary = _readable_excerpt(wider or spoken_lines, limit=240) or summary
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


def _context_lines(doc, start_row: int, end_row: int, first: int, last: int) -> list[str]:
    lo, hi = start_row, end_row

    def lines() -> list[str]:
        return [doc.rows[index].text.strip() for index in range(lo, hi + 1) if doc.rows[index].text.strip()]

    while sum(len(_compact(line)) for line in lines()) < 16 and (lo > first or hi < last):
        if lo > first:
            lo -= 1
        if hi < last and sum(len(_compact(line)) for line in lines()) < 16:
            hi += 1
        if lo == first and hi == last:
            break
    return lines()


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
        text = ' '.join(getattr(turn, 'text', '') for turn in chunk).strip()
        pieces = [part.strip() for part in re.split(r'[。！？!?\s]+', text) if part.strip()]
        summary = _readable_excerpt(pieces or [text], limit=80) if _is_raw_fragment(text[:12], pieces) or len(_compact(text)) <= 6 else (text[:80] or f'段落 {index + 1}')
        pos = index / max(total - 1, 1)
        if index == 0:
            role = 'setup'
        elif index == total - 1:
            role = 'resolution'
        elif pos >= 0.55 and len(text) == max(len(getattr(turn, 'text', '')) for turn in chunk):
            role = 'climax'
        else:
            role = 'rising'
        duration = end - start
        importance = max(0.2, min(0.9, duration / 40))
        if role == 'climax':
            importance = min(1.0, importance + 0.15)
        beats.append({
            'role': role,
            'summary': summary[:240],
            'key_quote': text[:120],
            'start': round(start, 3),
            'end': round(end, 3),
            'start_row': start_row,
            'end_row': end_row,
            'importance': round(importance, 3),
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


def _beat_from_rows(doc, start_row: int, end_row: int, *, role: str, importance: float) -> dict[str, Any] | None:
    start_row = max(0, start_row)
    end_row = min(len(doc.rows) - 1, end_row)
    if end_row < start_row:
        return None
    start = float(doc.rows[start_row].start)
    end = float(doc.rows[end_row].end)
    if end - start < 0.8:
        return None
    spoken_lines = [doc.rows[index].text.strip() for index in range(start_row, end_row + 1) if doc.rows[index].text.strip()]
    event = _readable_excerpt(spoken_lines, limit=240)
    if not event:
        return None
    quote = doc.rows[start_row].text.strip()[:120] or event[:120]
    return {
        'role': role,
        'summary': event[:240],
        'key_quote': quote,
        'start': round(start, 3),
        'end': round(end, 3),
        'start_row': int(start_row),
        'end_row': int(end_row),
        'importance': importance,
        'highlights': [],
        'cause_of': [],
        'caused_by': [],
    }


def _cover_gaps(doc, beats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the opening and any long stretch the model skipped. Narrow highlight picks drop the setup."""
    if not doc.rows or not beats:
        return beats
    ordered = sorted(beats, key=lambda beat: (beat['start_row'], beat['end_row']))
    added: list[dict[str, Any]] = []
    cursor = 0
    for beat in ordered:
        gap = beat['start_row'] - cursor
        # The opening is easy to skip when a model only keeps highlights. Later holes must be longer.
        if gap >= (3 if cursor == 0 else 8):
            role = 'setup' if cursor == 0 else 'rising'
            weight = 0.62 if cursor == 0 else 0.4
            filler = _beat_from_rows(doc, cursor, beat['start_row'] - 1, role=role, importance=weight)
            if filler is not None:
                added.append(filler)
        cursor = max(cursor, int(beat['end_row']) + 1)
    if len(doc.rows) - cursor >= 8:
        filler = _beat_from_rows(doc, cursor, len(doc.rows) - 1, role='resolution', importance=0.4)
        if filler is not None:
            added.append(filler)
    return ordered + added


def _window_prompt(doc, first: int, last: int, *, simplified: bool = False) -> str:
    rows = format_discourse_rows(doc, first, last + 1)
    script = '用简体中文写 summary，不要写繁体。\n' if simplified else ''
    return (
        '你是剧情编辑。下面是视频字幕，每行是「行号|时间|文本」。\n'
        '找出这一窗里发生的事：谁对谁做了什么，为什么，结果是什么。\n'
        'summary 写成一句能讲给人听的话，说明谁做了什么、发生了什么变化，至少十个字。'
        '不要只抄三四字的字幕碎片。'
        '不要写「揭示」「展现」「推动」「暗示」「引发冲突」「埋下伏笔」这种评论。\n'
        '人物用字幕里的名字，不要改称主角或角色。\n'
        '如果这一窗靠近开头，第一拍必须是开场处境，谁在哪、刚发生了什么，不要跳过。\n'
        'start_quote 和 end_quote 必须从字幕里逐字抄写（各 8–40 字），key_quote 也必须是原文。\n'
        '禁止编造时间戳，禁止输出 start 或 end 秒数。\n'
        'role 只能是 hook, setup, rising, turn, climax, falling, resolution, aside 之一。\n'
        f'这一窗大约 {last - first + 1} 行，按时间写 2–6 拍，开头和转折都要在。\n'
        f'{script}'
        '只返回 JSON：{"beats":[{"summary":"...","key_quote":"...","start_quote":"...","end_quote":"...","role":"rising","importance":0.5,"highlights":["..."]}]}\n\n'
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
        '根据这些已经对齐到字幕的情节拍点，写一句 logline，用一句话写出核心冲突，列出主要人物和关系，并用拍点 id 标出因果关系。\n'
        '人物用字幕里的名字，不要写成主角或角色。logline 讲谁做了什么，不要写成评论。\n'
        'description 写这个人和谁是什么关系、在故事里起什么作用。\n'
        + ('logline、冲突和人物用简体中文，不要写繁体。\n' if simplified else '')
        + '不要发明新的拍点，不要输出时间戳。caused_by 和 cause_of 只能使用下面出现过的 id。\n'
        '只返回 JSON：{"logline":"...","core_conflict":"...","characters":[{"name":"...","description":"..."}],'
        '"links":[{"id":"b1","caused_by":[],"cause_of":["b2"]}]}\n\n'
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
        return isinstance(parsed.get('beats'), list)
    if required == 'logline':
        return bool(str(parsed.get('logline') or '').strip()) or isinstance(parsed.get('characters'), list)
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
    caller = llm or default_llm
    text_len = sum(len(getattr(row, 'text', '') or '') for row in doc.rows)
    long = len(doc.rows) > _LONG_ROWS or text_len > _LONG_CHARS
    size = _LONG_WINDOW if long else (window or STORY_WINDOW)
    spans = turn_aware_windows(doc, size)
    if long:
        spans = _split_long_spans(spans)
    collected: list[dict[str, Any]] = []
    saw_model = False
    for first, last in spans:
        try:
            parsed = _call_json(caller, _window_prompt(doc, first, last, simplified=simplified), required='beats')
        except Exception as exc:  # noqa: BLE001 - one window must not sink the map
            logger.warning('story map window skipped (%s)', type(exc).__name__)
            continue
        saw_model = True
        collected.extend(_ground_window(doc, first, last, parsed.get('beats'), simplified=simplified))
    if collected:
        collected = _cover_gaps(doc, collected)
    source: Literal['llm', 'transcript'] = 'llm'
    if not collected:
        collected = _fallback_beats(doc)
        source = 'transcript'
    collected = _assign_ids(_cap(_dedupe(collected)))
    logline = ''
    core_conflict = ''
    characters: list[dict[str, str]] = []
    synth: dict[str, Any] = {}
    if source == 'llm' and saw_model and collected:
        try:
            synth = _call_json(caller, _synth_prompt(collected, simplified=simplified), required='logline')
        except Exception as exc:  # noqa: BLE001
            logger.warning('story map synthesis skipped (%s)', type(exc).__name__)
            synth = {}
        logline = _clip(synth.get('logline'), 300)
        core_conflict = _clip(synth.get('core_conflict'), 200)
        characters = _characters_from(synth.get('characters'), doc)
        _apply_links(collected, synth.get('links'))
    else:
        characters = _characters_from([], doc)
    if not core_conflict and collected:
        lead = max(collected, key=lambda beat: (beat['importance'], beat['start']))
        core_conflict = _clip(lead.get('summary'), 200)
    logline, core_conflict, characters, collected = _finish_story_text(logline, core_conflict, characters, collected)
    if not logline and collected:
        if len(collected) == 1:
            logline = collected[0]['summary'][:300]
        else:
            logline = f"{collected[0]['summary']} {collected[-1]['summary']}"[:300]
    ranked = sorted(collected, key=lambda beat: (-beat['importance'], beat['start']))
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
