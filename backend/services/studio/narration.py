"""Style-driven narration rough cut.

One script explains the whole story. Some lines are voiceover over ducked
picture, some leave the original dialogue, and the picture ranges stay on
subtitle rows from the story map.
"""
from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from backend.core.failure_codes import UserFacingError
from backend.pipeline.editorial_v2.discourse_index import build_discourse_document
from backend.pipeline.editorial_v2.quote_aligner import align_quote_to_row
from backend.services.studio.narration_render import DUCK, TimedPiece, align_timeline, render_narrated_video, render_srt
from backend.services.studio.rough_cut import RoughCutPlan, RoughSegment, draft_from_plan
from backend.services.studio.languages import wants_simplified_chinese
from backend.services.studio.story_map import (
    StoryBeat,
    StoryMap,
    _parse_json,
    default_llm,
    first_spoken_event,
    load_entries,
    looks_like_plot_label,
    project_output_language,
    public_story_map,
)
from backend.services.studio.tts import DEFAULT_VOICE, normalize_voice, synthesize as tts_synthesize

logger = logging.getLogger(__name__)

Style = Literal['suspense', 'compact_recap', 'casual', 'deep_analysis', 'custom']
AudioMode = Literal['narration', 'original', 'mixed']
Order = Literal['chronological', 'cold_open', 'custom']

STYLE_GUIDES = {
    'suspense': '悬疑解说。开头先抛一个让人想听下去的结果或疑点，再用人物名字把原因讲出来。像在讲故事，不要写影评。',
    'compact_recap': '紧凑剧情解说。像短视频里的影视解说：用人物名字讲具体发生了什么，有钩子、有冲突、有反转。不要写成每段内容简介。',
    'casual': '轻松吐槽。像跟朋友讲刚才这部剧，可以带一点态度，只讲字幕里发生的事，不要编造。',
    'deep_analysis': '深度解说。仍然是在讲故事，顺手点出人物为什么这么做。不要写成论文，也不要给每一段下评论。',
}


class NarrationRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    style: Style = 'compact_recap'
    style_prompt: str = Field(default='', max_length=2000)
    target_duration: int = Field(default=90, ge=15, le=1800)
    order: Order = 'chronological'
    beat_ids: list[str] | None = Field(default=None, max_length=30)
    voice: str = DEFAULT_VOICE
    speed: float = Field(default=1.0, ge=0.8, le=1.3)

    @model_validator(mode='after')
    def custom_prompt(self):
        self.voice = normalize_voice(self.voice)
        if self.style == 'custom' and not self.style_prompt.strip():
            raise UserFacingError('请写一下你想要的解说风格')
        return self


class NarrationSegmentUpdate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str = Field(pattern=r'^n\d+$', min_length=2, max_length=12)
    text: str = Field(default='', max_length=800)
    audio_mode: AudioMode


class NarrationUpdate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    segments: list[NarrationSegmentUpdate] = Field(min_length=1, max_length=48)


class NarrationSegment(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    id: str = Field(pattern=r'^n\d+$')
    beat_id: str
    audio_mode: AudioMode
    text: str = Field(default='', max_length=800)
    quote: str = Field(default='', max_length=200)
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    start_row: int = Field(default=0, ge=0)
    end_row: int = Field(default=0, ge=0)
    play_start: float = Field(default=0, ge=0)
    play_end: float = Field(default=0, ge=0)
    speed: float = Field(default=1, gt=0, le=1.2)
    pad: float = Field(default=0, ge=0)
    timeline_start: float = Field(default=0, ge=0)
    timeline_end: float = Field(default=0, ge=0)
    output_duration: float = Field(default=0, ge=0)
    audio_duration: float = Field(default=0, ge=0)
    audio_rel: str = ''

    @model_validator(mode='after')
    def interval(self):
        if self.end - self.start < 0.1:
            raise ValueError('解说片段至少需要 0.1 秒')
        return self


class NarrationPlan(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    version: Literal[1] = 1
    status: Literal['idle', 'running', 'completed', 'synthesizing', 'ready', 'rendering', 'rendered', 'failed'] = 'idle'
    run_id: str = ''
    style: Style = 'compact_recap'
    style_prompt: str = ''
    target_duration: int = 90
    order: Order = 'chronological'
    voice: str = DEFAULT_VOICE
    speed: float = Field(default=1, ge=0.8, le=1.3)
    title: str = ''
    script: str = ''
    plan_source: Literal['llm', 'fallback', ''] = ''
    segments: list[NarrationSegment] = Field(default_factory=list, max_length=48)
    video_rel: str = ''
    srt_rel: str = ''
    draft_id: str = ''
    error: str = ''
    progress: int = Field(default=0, ge=0, le=100)
    message: str = ''
    updated_at: str = ''


def _guide(style: str, style_prompt: str) -> str:
    if style == 'custom':
        return style_prompt.strip()
    return STYLE_GUIDES.get(style, STYLE_GUIDES['compact_recap'])


def _spoken_script(segments: list[NarrationSegment] | list[dict]) -> str:
    lines = []
    for segment in segments:
        mode = segment.audio_mode if isinstance(segment, NarrationSegment) else segment.get('audio_mode')
        text = (segment.text if isinstance(segment, NarrationSegment) else segment.get('text') or '').strip()
        if text and mode != 'original':
            lines.append(text)
    return '\n'.join(lines)[:16000]


def spoken_bounds(target_duration: float, speed: float = 1.0) -> tuple[int, int]:
    """Chinese narration is about four characters a second. Target length is spoken text, not footage."""
    rate = max(0.8, min(1.3, float(speed or 1)))
    low = max(80, int(round(float(target_duration) * 3.9 * rate)))
    high = max(low + 40, int(round(float(target_duration) * 4.7 * rate)))
    return low, high


def spoken_len(text: str) -> int:
    return len(re.sub(r'\s+', '', text or ''))


def beats_for_narration(story: StoryMap, order: str, beat_ids: list[str] | None, *, limit: int = 40) -> list[StoryBeat]:
    """Every beat that carries the arc. Target duration does not drop connective scenes."""
    by_id = {beat.id: beat for beat in story.beats}
    if beat_ids:
        chosen = [by_id[beat_id] for beat_id in beat_ids if beat_id in by_id]
    else:
        chosen = sorted(story.beats, key=lambda beat: (beat.start, beat.end))
    if len(chosen) > limit:
        must = {0, len(chosen) - 1}
        for index, beat in enumerate(chosen):
            if beat.role in ('setup', 'hook', 'turn', 'climax', 'resolution'):
                must.add(index)
        step = (len(chosen) - 1) / max(limit - 1, 1)
        for slot in range(limit):
            must.add(min(len(chosen) - 1, int(round(slot * step))))
        ordered = sorted(must)
        if len(ordered) > limit:
            take = (len(ordered) - 1) / max(limit - 1, 1)
            ordered = sorted({ordered[min(len(ordered) - 1, int(round(slot * take)))] for slot in range(limit)})
        chosen = [chosen[index] for index in ordered]
    if order == 'cold_open' and len(chosen) > 1:
        climax = max(chosen, key=lambda beat: (beat.role == 'climax', beat.importance, -beat.start))
        chosen = [climax, *[beat for beat in chosen if beat.id != climax.id]]
    return chosen


def _spoken_clauses(text: str, limit: int = 90) -> list[str]:
    clauses = []
    for part in re.split(r'[\s。！？!?]+', text or ''):
        part = part.strip('，,、；;')
        if len(part) >= 4 and not looks_like_plot_label(part):
            clauses.append(part[:limit])
    return clauses


def _draft_event(beat: StoryBeat, footage: str, *, last: bool = False) -> str:
    """Last-resort notes. Not narration, and the plan must say so."""
    clauses = _spoken_clauses(footage, 80) or _spoken_clauses(beat.key_quote, 80) or _spoken_clauses(beat.summary, 80)
    if not clauses:
        return (beat.key_quote or beat.summary or '').strip()
    return clauses[-1] if last else clauses[0]


def _row_text(doc, start_row: int, end_row: int, limit: int) -> str:
    if doc is None or not getattr(doc, 'rows', None):
        return ''
    start_row = max(0, min(start_row, len(doc.rows) - 1))
    end_row = max(start_row, min(end_row, len(doc.rows) - 1))
    text = ' '.join(doc.rows[index].text for index in range(start_row, end_row + 1))
    return re.sub(r'\s+', ' ', text).strip()[:limit]


def _story_context(story: StoryMap, beats: list[StoryBeat], doc, *, excerpt: int) -> str:
    names = [person.name for person in story.characters if person.name and person.name not in ('主角', '角色')]
    characters = '、'.join(names) or '字幕里的人'
    blocks = [
        f'人物：{characters}',
        '下面每段是要配解说的画面。只根据字幕讲发生的事，不要复述别人写的内容提要。',
    ]
    for index, beat in enumerate(beats):
        spoken = _row_text(doc, beat.start_row, beat.end_row, excerpt)
        gap = ''
        if index + 1 < len(beats):
            gap = _row_text(doc, beat.end_row + 1, beats[index + 1].start_row - 1, max(80, excerpt // 2))
        blocks.append(
            f"{beat.id} | {beat.role} | 字幕：{spoken or beat.key_quote}"
            + (f" | 随后：{gap}" if gap else '')
        )
    return '\n'.join(blocks)


def _script_prompt(context: str, outline: list[str], style: str, style_prompt: str, order: str, low: int, high: int, *, simplified: bool) -> str:
    outline_text = '\n'.join(f'{index + 1}. {line}' for index, line in enumerate(outline))
    script = '全部用简体中文，不要出现繁体字。\n' if simplified else ''
    return (
        '只输出一个 JSON 对象，第一个字符是 {。不要解释，不要写首先。\n'
        '你在给短视频观众讲这部剧。写成一篇连贯的影视解说，一个人从头讲到尾。\n'
        '不要写成每一段画面的内容提要，不要给片段下评论。\n'
        f'风格：{_guide(style, style_prompt)}\n'
        f'{script}'
        f'口播总字数必须在 {low} 到 {high} 个字之间（不计空白）。写短了就不合格。\n'
        '按这个长度直接写完，不要在回复里数字数。\n'
        '第一句是钩子。接着交代人物是谁，再按顺序讲冲突、转折和结果。最后收住，或留一个钩子。\n'
        '用人物名字讲具体的事。转折换成你自己的说法，同一句连接词不要反复用。\n'
        '不要说「主角」或「角色」。不要写：揭示、展现、推动、暗示、埋下伏笔、引发冲突、形成对比。\n'
        '不要大段照抄字幕，也不要编造素材里没有的事。不要输出时间戳。\n'
        '只返回 JSON：{"title":"...","script":"整篇口播"}\n\n'
        f'顺序提纲（只用来定先后，不要照抄）：\n{outline_text}\n\n事实：\n{context}\n\n顺序：{order}'
    )


def _expand_prompt(previous: str, low: int, high: int, *, simplified: bool) -> str:
    script = '用简体中文。' if simplified else ''
    return (
        '只输出一个 JSON 对象，第一个字符是 {。不要解释。\n'
        f'上一条解说只有 {spoken_len(previous)} 个字，短于要求。请扩写成 {low} 到 {high} 个字，'
        '仍然是讲给观众的一整篇解说，把人物、冲突和结果讲全。不要改成内容提要，不要写揭示或展现。'
        f'{script}保持 JSON，不要编造新情节。\n\n'
        + previous
    )


def _rewrite_prompt(previous: str, problems: list[str], context: str, low: int, high: int, *, simplified: bool) -> str:
    script = '用简体中文，不要繁体。\n' if simplified else ''
    found = '\n'.join(f'- {item}' for item in problems) or '- 不像在讲故事'
    return (
        '只输出一个 JSON 对象，第一个字符是 {。不要解释，不要写首先。\n'
        '上一稿不是影视解说。请改写成解说：一篇讲给观众听的连贯口播，不要逐段介绍画面，也不要用固定套话把字幕串起来。\n'
        f'问题：\n{found}\n'
        f'{script}'
        f'口播总字数必须在 {low} 到 {high} 个字之间（不计空白）。\n'
        '按这个长度直接写完，不要在回复里数字数。\n'
        '开头是钩子，先让人知道人物是谁，再讲动机、冲突、转折和结果。连接词不要重复。\n'
        '不要写揭示、展现、暗示、埋下伏笔，不要说主角或角色。不要大段照抄字幕或上一稿。不要编造。\n'
        '只返回 JSON：{"title":"...","script":"整篇口播"}\n\n'
        f'事实：\n{context}\n\n上一稿：\n{previous}'
    )


def _ground_span(doc, beat: StoryBeat, quote: str) -> tuple[float, float, int, int, str]:
    """Prefer the quote's subtitle row. Fall back to the beat, which is already quote-aligned."""
    used = (quote or beat.key_quote or '').strip()[:200]
    if doc is None or not getattr(doc, 'rows', None):
        return beat.start, beat.end, beat.start_row, beat.end_row, used
    if not used:
        return beat.start, beat.end, beat.start_row, beat.end_row, used
    target = max(0, min(len(doc.rows) - 1, (beat.start_row + beat.end_row) // 2))
    radius = max(6, beat.end_row - beat.start_row + 4)
    row, _score, matched = align_quote_to_row(doc, target, used, search_radius=radius, is_end=False)
    if not matched:
        return beat.start, beat.end, beat.start_row, beat.end_row, used
    start_row = int(row)
    end_row = max(start_row, min(len(doc.rows) - 1, max(beat.end_row, start_row)))
    if beat.start_row <= start_row <= beat.end_row:
        start_row = beat.start_row
        end_row = beat.end_row
    start = float(doc.rows[start_row].start)
    end = float(doc.rows[end_row].end)
    if end - start < 0.4:
        end = max(end, start + 0.8)
    return round(start, 3), round(end, 3), start_row, end_row, used


def _note_recall(text: str, note: str) -> float:
    """How much of a long clip-note is copied into the spoken line. Short concrete notes are allowed."""
    def grams(value: str) -> set[str]:
        compact = re.sub(r'[\s，。！？、,.!?:：；;「」"“”]', '', value or '')
        if len(compact) < 2:
            return set()
        return {compact[i:i + 2] for i in range(len(compact) - 1)}

    note_grams = grams(note)
    if len(note_grams) < 6:
        return 0.0
    text_grams = grams(text)
    if not text_grams:
        return 0.0
    return len(note_grams & text_grams) / len(note_grams)


def _join_rows(rows: list[dict]) -> str:
    return '\n'.join(str(row.get('text') or '').strip() for row in rows if str(row.get('text') or '').strip())


def _fatal_problems(problems: list[str]) -> list[str]:
    return [item for item in problems if not item.startswith('只有') and not item.startswith('连接词')]


def _commentary_problems(text: str, beats: list[StoryBeat], footages: list[str]) -> list[str]:
    """Why this draft is not narration. Length is a retry reason, not a reason to throw the draft away."""
    problems: list[str] = []
    if spoken_len(text) < 12:
        problems.append('几乎没有口播')
    if looks_like_plot_label(text):
        problems.append('在给片段下评论，而不是讲故事')
    if '主角' in text or '角色' in text:
        problems.append('用了主角或角色，没有用人物名字')
    if any(_note_recall(text, beat.summary) >= 0.72 for beat in beats):
        problems.append('在复述内容提要')
    compact = re.sub(r'\s+', '', text or '')
    quoted = 0
    for footage in footages:
        for clause in _spoken_clauses(footage, 40):
            if len(clause) >= 8 and clause in compact:
                quoted += len(clause)
    if compact and quoted / max(len(compact), 1) >= 0.65:
        problems.append('大半是字幕原句，不是解说')
    for word in ('没想到', '这时候', '紧接着', '这事，得从头讲', '到最后才明白'):
        if text.count(word) >= 2:
            problems.append(f'连接词重复：{word}')
            break
    return problems


def _sentences(script: str) -> list[str]:
    parts = re.findall(r'[^。！？!?]+[。！？!?]?', script.strip())
    return [part.strip() for part in parts if part.strip()]


def _buckets(pieces: list[str], count: int) -> list[list[str]]:
    if count <= 1:
        return [pieces]
    if len(pieces) >= count:
        cuts = [round(index * len(pieces) / count) for index in range(count + 1)]
        return [pieces[cuts[index]:cuts[index + 1]] for index in range(count)]
    groups: list[list[str]] = [[] for _ in range(count)]
    for index, piece in enumerate(pieces):
        groups[index].append(piece)
    return groups


def _rows_from_script(script: str, beats: list[StoryBeat]) -> list[dict]:
    """Cut one commentary into the footage it was written against. The words stay the model's."""
    pieces = _sentences(script)
    guard = 0
    while pieces and len(pieces) < len(beats) and guard < len(beats) + 2:
        guard += 1
        longest = max(range(len(pieces)), key=lambda index: len(pieces[index]))
        bits = [bit.strip() for bit in re.split(r'(?<=[，,])', pieces[longest]) if bit.strip()]
        if len(bits) < 2:
            break
        pieces = pieces[:longest] + bits + pieces[longest + 1:]
    if not pieces:
        return []
    rows = []
    for beat, group in zip(beats, _buckets(pieces, len(beats))):
        text = ''.join(group).strip()
        if text:
            rows.append({'beat_id': beat.id, 'text': text[:800], 'quote': beat.key_quote})
    return rows


def _usable_rows(parsed: dict, beats: list[StoryBeat]) -> list[dict]:
    rows = parsed.get('segments') if isinstance(parsed, dict) else None
    if not isinstance(rows, list):
        return []
    known = {beat.id for beat in beats}
    found = [row for row in rows if isinstance(row, dict) and str(row.get('beat_id') or '') in known and str(row.get('text') or '').strip()]
    if len(found) < max(1, len(beats) // 2):
        return []
    return found


def _rows_from_model(parsed: dict | None, beats: list[StoryBeat]) -> list[dict]:
    data = parsed if isinstance(parsed, dict) else {}
    rows = _usable_rows(data, beats)
    script = str(data.get('script') or '').strip()
    script_rows = _rows_from_script(script, beats) if script else []
    if not rows:
        return script_rows
    if not script_rows:
        return rows
    row_text = _join_rows(rows)
    script_text = _join_rows(script_rows)
    rows_bad = bool(_fatal_problems(_commentary_problems(row_text, beats, [])))
    script_bad = bool(_fatal_problems(_commentary_problems(script_text, beats, [])))
    if rows_bad and not script_bad:
        return script_rows
    return rows


def _segments_from_rows(beats: list[StoryBeat], rows: list[dict], doc, *, simplified: bool) -> list[NarrationSegment]:
    from backend.pipeline.editorial_v2.discourse_rules import to_simplified_zh

    by_beat = {}
    for row in rows:
        if isinstance(row, dict) and str(row.get('beat_id') or '') in {beat.id for beat in beats}:
            by_beat[str(row['beat_id'])] = row
    segments: list[NarrationSegment] = []
    for index, beat in enumerate(beats):
        raw = by_beat.get(beat.id) or {}
        quote = str(raw.get('quote') or beat.key_quote or '')
        text = str(raw.get('text') or '').strip()[:800]
        if simplified:
            quote = to_simplified_zh(quote)
            text = to_simplified_zh(text)
        start, end, start_row, end_row, quote = _ground_span(doc, beat, quote)
        segments.append(NarrationSegment(
            id=f'n{index + 1}',
            beat_id=beat.id,
            audio_mode='narration',
            text=text,
            quote=quote,
            start=start,
            end=max(end, start + 0.4),
            start_row=start_row,
            end_row=end_row,
            play_start=start,
            play_end=max(end, start + 0.4),
        ))
    return segments


def build_narration_plan(
    story: StoryMap,
    entries: list[dict[str, Any]] | None,
    *,
    style: str = 'compact_recap',
    style_prompt: str = '',
    target_duration: int = 90,
    order: str = 'chronological',
    beat_ids: list[str] | None = None,
    voice: str = DEFAULT_VOICE,
    speed: float = 1.0,
    llm=None,
    language: str | None = None,
) -> NarrationPlan:
    if story.status != 'completed' or not story.beats:
        raise UserFacingError('请先整理剧情地图，再生成解说粗剪')
    chosen = beats_for_narration(story, order, beat_ids)
    if not chosen:
        raise UserFacingError('没有足够的情节拍点来生成解说')
    sample = ' '.join(str(entry.get('text') or '') for entry in (entries or [])[:80])
    sample = f'{sample} {story.logline} ' + ' '.join(beat.summary for beat in chosen[:8])
    simplified = wants_simplified_chinese(language, sample)
    if simplified and entries:
        from backend.pipeline.editorial_v2.discourse_rules import to_simplified_zh
        entries = [{**entry, 'text': to_simplified_zh(str(entry.get('text') or ''))} for entry in entries]
    doc = build_discourse_document(entries or [])
    if not doc.rows:
        doc = None
    low, high = spoken_bounds(target_duration, speed)
    excerpt = 420 if len(chosen) <= 12 else 180
    context = _story_context(story, chosen, doc, excerpt=excerpt)
    caller = llm or default_llm
    parsed: dict[str, Any] = {}
    plan_source: Literal['llm', 'fallback'] = 'llm'
    notice = ''
    footages = [_row_text(doc, beat.start_row, beat.end_row, 420) or beat.key_quote for beat in chosen]

    def assess(rows: list[dict]) -> list[str]:
        text = _join_rows(rows)
        problems = _commentary_problems(text, chosen, footages) if rows else ['没有写成解说']
        if spoken_len(text) < low:
            problems = [f'只有 {spoken_len(text)} 个字，需要 {low} 到 {high} 个字', *problems]
        return problems

    try:
        outline = []
        for beat, footage in zip(chosen, footages):
            event = first_spoken_event(footage, 40) or first_spoken_event(beat.key_quote, 40)
            if event and not looks_like_plot_label(event):
                outline.append(event)
        outline = outline[:16] or [beat.summary for beat in chosen[:16]]
        parsed = _parse_json(caller(_script_prompt(context, outline, style, style_prompt, order, low, high, simplified=simplified)))
        rows = _rows_from_model(parsed, chosen)
        if rows and spoken_len(_join_rows(rows)) < low:
            logger.info('narration plan path=llm-retry chars_below=%s target=%s-%s', spoken_len(_join_rows(rows)), low, high)
            expanded = _parse_json(caller(_expand_prompt(_join_rows(rows) + '\n\n' + context[:6000], low, high, simplified=simplified)))
            longer = _rows_from_model(expanded, chosen)
            if longer and spoken_len(_join_rows(longer)) >= spoken_len(_join_rows(rows)):
                parsed = expanded
                rows = longer
        problems = assess(rows)
        rewrites = 0
        while rows and problems and rewrites < 2:
            rewrites += 1
            logger.info('narration plan path=llm-rewrite n=%s problems=%s', rewrites, '；'.join(problems))
            again = _parse_json(caller(_rewrite_prompt(_join_rows(rows), problems, context, low, high, simplified=simplified)))
            new_rows = _rows_from_model(again, chosen)
            new_problems = assess(new_rows)
            fewer_fatal = len(_fatal_problems(new_problems)) < len(_fatal_problems(problems))
            still_commentary = bool(new_rows) and not _fatal_problems(new_problems) and spoken_len(_join_rows(new_rows)) >= spoken_len(_join_rows(rows))
            if fewer_fatal or still_commentary:
                parsed, rows, problems = again, new_rows, new_problems
                if not _fatal_problems(problems) and spoken_len(_join_rows(rows)) >= low:
                    break
            else:
                break
        if not rows or _fatal_problems(assess(rows)):
            raise ValueError('unusable narration json')
        logger.info(
            'narration plan path=%s beats=%s chars=%s',
            'llm-rewrite' if rewrites else 'llm', len(chosen), spoken_len(_join_rows(rows)),
        )
    except Exception as exc:  # noqa: BLE001 - a failed model must not look like a finished recap
        logger.warning('narration plan path=fallback reason=%s beats=%s', type(exc).__name__, len(chosen))
        plan_source = 'fallback'
        notice = '解说模型没有返回可用文案。下面是按字幕顺序留的底稿，不是成品解说，请重试或改词后再合成。'
        parsed = {'title': story.logline or '解说粗剪', 'segments': [
            {'beat_id': beat.id, 'text': _draft_event(beat, footage, last=index == len(chosen) - 1), 'quote': beat.key_quote}
            for index, (beat, footage) in enumerate(zip(chosen, footages))
        ]}
    segments = _segments_from_rows(chosen, parsed.get('segments') or _rows_from_model(parsed, chosen), doc, simplified=simplified)
    title = str((parsed or {}).get('title') or story.logline or '解说粗剪').strip()[:200] or '解说粗剪'
    if simplified:
        from backend.pipeline.editorial_v2.discourse_rules import to_simplified_zh
        title = to_simplified_zh(title)
    script = _spoken_script(segments)
    if plan_source == 'llm' and spoken_len(script) < low:
        notice = f'解说只有 {spoken_len(script)} 个字，按目标时长还偏短，可以再生成一次。'
    plan = NarrationPlan(
        status='completed',
        style=style,  # type: ignore[arg-type]
        style_prompt=style_prompt.strip()[:2000],
        target_duration=int(target_duration),
        order=order,  # type: ignore[arg-type]
        voice=normalize_voice(voice),
        speed=float(speed),
        title=title,
        script=script,
        plan_source=plan_source,
        message=notice,
        segments=segments,
    )
    return _with_preview_timeline(plan, None)


def _with_preview_timeline(plan: NarrationPlan, source_duration: float | None) -> NarrationPlan:
    pieces = []
    for segment in plan.segments:
        needed = segment.audio_duration
        if segment.audio_mode != 'original' and needed <= 0 and segment.text.strip():
            needed = max(1.2, len(segment.text) / 4.2 / max(plan.speed, 0.5))
        pieces.append({
            'start': segment.start,
            'end': segment.end,
            'needed': needed,
            'audio_mode': segment.audio_mode,
        })
    duration = source_duration or max((segment.end for segment in plan.segments), default=0)
    timed = align_timeline(pieces, duration)
    segments = []
    for segment, piece in zip(plan.segments, timed):
        segments.append(segment.model_copy(update={
            'play_start': piece.play_start,
            'play_end': max(piece.play_end, piece.play_start + 0.1),
            'speed': piece.speed,
            'pad': piece.pad,
            'timeline_start': piece.timeline_start,
            'output_duration': piece.output_duration,
            'timeline_end': round(piece.timeline_start + piece.output_duration, 3),
        }))
    return plan.model_copy(update={'segments': segments, 'script': _spoken_script(segments)})


def _idle() -> dict[str, Any]:
    return NarrationPlan(status='idle').model_dump()


def public_narration(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return _idle()
    status = raw.get('status') or 'idle'
    if status == 'idle':
        return _idle()
    allowed = {'running', 'completed', 'synthesizing', 'ready', 'rendering', 'rendered', 'failed'}
    known = {name: raw.get(name) for name in NarrationPlan.model_fields if name in raw}
    known['status'] = status if status in allowed else 'failed'
    try:
        plan = NarrationPlan.model_validate(known)
    except ValidationError:
        view = _idle()
        view['status'] = 'failed'
        view['error'] = '解说方案已损坏，请重新生成'
        return view
    payload = plan.model_dump()
    payload.pop('video_rel', None)
    payload.pop('srt_rel', None)
    payload['has_video'] = bool(raw.get('video_rel'))
    payload['has_srt'] = bool(raw.get('srt_rel'))
    for segment in payload['segments']:
        segment['has_audio'] = bool(segment.pop('audio_rel', ''))
    return payload


def _load_plan(project_id: str) -> NarrationPlan:
    from backend.services.studio import store
    raw = store.read(project_id).get('narration')
    if not isinstance(raw, dict) or raw.get('status') in (None, 'idle'):
        raise UserFacingError('请先生成解说方案')
    known = {name: raw.get(name) for name in NarrationPlan.model_fields if name in raw}
    return NarrationPlan.model_validate(known)


def _save(project_id: str, plan: NarrationPlan, *, run_id: str | None = None) -> None:
    from backend.services.studio import store
    payload = plan.model_dump()
    payload['updated_at'] = store.now()
    payload['instance'] = store.INSTANCE

    def mutate(data):
        current = data.get('narration') if isinstance(data.get('narration'), dict) else {}
        if run_id is not None and current.get('run_id') not in (None, '', run_id):
            return None
        data['narration'] = payload
        return payload

    store.change(project_id, mutate)


def _story(project_id: str) -> StoryMap:
    from backend.services.studio import store
    raw = store.read(project_id).get('story_map')
    if isinstance(raw, dict) and raw.get('status') == 'running':
        raise UserFacingError('剧情地图还在整理，完成后再生成解说')
    view = public_story_map(raw)
    if view.get('status') != 'completed':
        raise UserFacingError('请先整理剧情地图，再生成解说粗剪')
    return StoryMap.model_validate(view)


def _source_duration(project_id: str) -> float:
    from backend.services.studio import intelligence, jobs
    try:
        video = jobs.source(project_id)
        probed = float(intelligence._probe(video).get('duration') or 0)
    except (OSError, ValueError, FileNotFoundError):
        probed = 0
    return probed


def get_narration(project_id: str) -> dict[str, Any]:
    from backend.services.studio import store
    raw = store.read(project_id).get('narration')
    if isinstance(raw, dict) and raw.get('status') == 'running' and raw.get('instance') not in (None, '', store.INSTANCE):
        def mutate(state):
            current = state.get('narration') if isinstance(state.get('narration'), dict) else {}
            if current.get('status') == 'running' and current.get('instance') != store.INSTANCE:
                current = {**current, 'status': 'failed', 'error': '上次解说整理已中断，请重新生成', 'instance': store.INSTANCE}
                state['narration'] = current
            return current
        raw = store.change(project_id, mutate)
    return public_narration(raw)


def run_narration_job(project_id: str, run_id: str, request: dict) -> None:
    from backend.services.studio import store
    try:
        story = _story(project_id)
        plan = build_narration_plan(
            story,
            load_entries(project_id),
            style=request['style'],
            style_prompt=request.get('style_prompt') or '',
            target_duration=int(request['target_duration']),
            order=request['order'],
            beat_ids=request.get('beat_ids'),
            voice=request['voice'],
            speed=float(request['speed']),
            llm=default_llm,
            language=project_output_language(project_id),
        )
        plan = _with_preview_timeline(plan, _source_duration(project_id) or None)
        plan.run_id = run_id
        plan.status = 'completed'
        plan.progress = 100
        plan.message = '解说方案已生成，可以改词，再合成成片'
        plan.updated_at = store.now()
        _save(project_id, plan, run_id=run_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning('narration plan failed (%s)', type(exc).__name__)
        message = str(exc).strip() if isinstance(exc, UserFacingError) else '解说方案没有生成，请稍后重试'
        failed = NarrationPlan(status='failed', run_id=run_id, error=message[:300], message=message[:300])
        _save(project_id, failed, run_id=run_id)


def start_narration(project_id: str, request: NarrationRequest) -> dict[str, Any]:
    from backend.services.studio import jobs, store
    _story(project_id)
    run_id = uuid.uuid4().hex

    def mutate(data):
        current = data.get('narration') if isinstance(data.get('narration'), dict) else {}
        if current.get('status') in ('running', 'synthesizing', 'rendering') and current.get('instance') == store.INSTANCE:
            return current
        data['narration'] = {
            **NarrationPlan(status='running', run_id=run_id, style=request.style, style_prompt=request.style_prompt,
                            target_duration=request.target_duration, order=request.order, voice=request.voice,
                            speed=request.speed, message='正在写一条完整解说').model_dump(),
            'instance': store.INSTANCE,
            'updated_at': store.now(),
        }
        return data['narration']

    state = store.change(project_id, mutate)
    if state.get('run_id') != run_id:
        return public_narration(state)
    try:
        jobs.executor.submit(run_narration_job, project_id, run_id, request.model_dump())
    except Exception as exc:  # noqa: BLE001
        logger.warning('narration dispatch failed (%s)', type(exc).__name__)
        _save(project_id, NarrationPlan(status='failed', run_id=run_id, error='解说方案没有启动，请重试'), run_id=run_id)
        raise UserFacingError('解说方案没有启动，请重试') from None
    return public_narration(state)


def update_narration(project_id: str, body: NarrationUpdate) -> dict[str, Any]:
    plan = _load_plan(project_id)
    if plan.status in ('running', 'synthesizing', 'rendering'):
        raise UserFacingError('解说正在生成，请稍后再改')
    by_id = {segment.id: segment for segment in plan.segments}
    if [item.id for item in body.segments] and {item.id for item in body.segments} != set(by_id):
        raise UserFacingError('解说片段不完整')
    ordered: list[NarrationSegment] = []
    for index, item in enumerate(body.segments, start=1):
        current = by_id[item.id].model_copy(update={
            'text': '' if item.audio_mode == 'original' else item.text.strip()[:800],
            'audio_mode': item.audio_mode,
            'audio_rel': '',
            'audio_duration': 0,
            'id': f'n{index}',
        })
        ordered.append(current)
    plan = plan.model_copy(update={
        'segments': ordered,
        'status': 'completed',
        'video_rel': '',
        'srt_rel': '',
        'draft_id': plan.draft_id,
        'error': '',
        'progress': 100,
        'message': '解说已更新',
    })
    plan = _with_preview_timeline(plan, _source_duration(project_id) or None)
    _save(project_id, plan)
    _clear_audio(project_id)
    return public_narration(plan.model_dump())


def _clear_audio(project_id: str) -> None:
    from backend.services.studio import store
    folder = store.directory(project_id) / 'narration' / 'audio'
    if not folder.is_dir():
        return
    for path in folder.glob('*.mp3'):
        path.unlink(missing_ok=True)


def _synthesize_plan(project_id: str, plan: NarrationPlan, run_id: str) -> NarrationPlan:
    from backend.services.studio import store
    root = store.directory(project_id)
    segments: list[NarrationSegment] = []
    total = max(1, len(plan.segments))
    for index, segment in enumerate(plan.segments):
        audio_rel = ''
        duration = 0.0
        if segment.audio_mode != 'original' and segment.text.strip():
            dest = root / 'narration' / 'audio' / f'{segment.id}.mp3'
            duration = float(tts_synthesize(segment.text, plan.voice, plan.speed, dest))
            audio_rel = f'narration/audio/{segment.id}.mp3'
        segments.append(segment.model_copy(update={'audio_duration': duration, 'audio_rel': audio_rel}))
        partial = plan.model_copy(update={
            'segments': segments + list(plan.segments[index + 1:]),
            'status': 'synthesizing',
            'progress': int((index + 1) / total * 70),
            'message': f'正在合成配音 {index + 1}/{total}',
            'run_id': run_id,
        })
        _save(project_id, partial, run_id=run_id)
    plan = plan.model_copy(update={'segments': segments, 'run_id': run_id})
    return _with_preview_timeline(plan, _source_duration(project_id) or None)


def run_synthesize_job(project_id: str, run_id: str) -> None:
    try:
        plan = _load_plan(project_id)
        if plan.run_id and plan.run_id != run_id and plan.status == 'synthesizing':
            return
        ready = _synthesize_plan(project_id, plan, run_id)
        ready.status = 'ready'
        ready.progress = 100
        ready.message = '配音已合成，可以试听'
        ready.error = ''
        _save(project_id, ready, run_id=run_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning('narration synthesize failed (%s)', type(exc).__name__)
        message = str(exc).strip() if isinstance(exc, UserFacingError) else '配音没有合成，请稍后重试'
        current = _safe_plan(project_id)
        current.status = 'failed'
        current.error = message[:300]
        current.message = message[:300]
        current.run_id = run_id
        _save(project_id, current, run_id=run_id)


def _safe_plan(project_id: str) -> NarrationPlan:
    try:
        return _load_plan(project_id)
    except (UserFacingError, ValidationError):
        return NarrationPlan(status='failed')


def start_synthesize(project_id: str) -> dict[str, Any]:
    from backend.services.studio import jobs, store
    plan = _load_plan(project_id)
    if plan.status in ('running', 'synthesizing', 'rendering'):
        raise UserFacingError('解说正在生成，请稍后再试')
    if not any(segment.audio_mode != 'original' and segment.text.strip() for segment in plan.segments):
        raise UserFacingError('没有需要朗读的解说词')
    run_id = uuid.uuid4().hex
    plan.status = 'synthesizing'
    plan.run_id = run_id
    plan.progress = 1
    plan.message = '正在合成配音'
    plan.video_rel = ''
    _save(project_id, plan)
    jobs.executor.submit(run_synthesize_job, project_id, run_id)
    return public_narration({**plan.model_dump(), 'instance': store.INSTANCE})


def _pieces(plan: NarrationPlan) -> tuple[list[TimedPiece], list[str | None]]:
    pieces: list[TimedPiece] = []
    voices: list[str | None] = []
    for segment in plan.segments:
        pieces.append(TimedPiece(
            play_start=segment.play_start or segment.start,
            play_end=segment.play_end or segment.end,
            speed=segment.speed or 1,
            pad=segment.pad or 0,
            output_duration=segment.output_duration or max(0.1, (segment.play_end or segment.end) - (segment.play_start or segment.start)),
            timeline_start=segment.timeline_start,
            duck=DUCK.get(segment.audio_mode, 0.0),
        ))
        voices.append(segment.audio_rel or None)
    return pieces, voices


def run_render_job(project_id: str, run_id: str) -> None:
    from backend.services.studio import jobs, store
    try:
        plan = _load_plan(project_id)
        if not any(segment.audio_rel for segment in plan.segments):
            plan = _synthesize_plan(project_id, plan, run_id)
        plan.status = 'rendering'
        plan.run_id = run_id
        plan.progress = 80
        plan.message = '正在把解说和画面合成一条成片'
        _save(project_id, plan, run_id=run_id)
        video = jobs.source(project_id)
        root = store.directory(project_id)
        pieces, rels = _pieces(plan)
        voice_paths = [(root / rel) if rel else None for rel in rels]
        output = root / 'narration' / 'rough.mp4'
        render_narrated_video(video, pieces, voice_paths, output)
        cues = [
            (segment.timeline_start, segment.timeline_end, segment.text)
            for segment in plan.segments
            if segment.audio_mode != 'original' and segment.text.strip()
        ]
        srt_path = root / 'narration' / 'narration.srt'
        srt_path.write_text(render_srt(cues), encoding='utf-8')
        draft_id = _save_picture_draft(project_id, plan, video)
        plan.status = 'rendered'
        plan.progress = 100
        plan.video_rel = 'narration/rough.mp4'
        plan.srt_rel = 'narration/narration.srt'
        plan.draft_id = draft_id
        plan.error = ''
        plan.message = '解说成片已生成'
        _save(project_id, plan, run_id=run_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning('narration render failed (%s)', type(exc).__name__)
        message = str(exc).strip() if isinstance(exc, UserFacingError) else '解说成片没有合成完成，请稍后重试'
        current = _safe_plan(project_id)
        current.status = 'failed'
        current.error = message[:300]
        current.message = message[:300]
        current.run_id = run_id
        _save(project_id, current, run_id=run_id)


def _save_picture_draft(project_id: str, plan: NarrationPlan, video) -> str:
    from backend.services.studio import intelligence, store
    segments = []
    for segment in plan.segments:
        start = segment.play_start or segment.start
        end = segment.play_end or segment.end
        if end - start < 0.1:
            end = start + 0.1
        role = 'hook' if segment.audio_mode == 'narration' and segment.id == plan.segments[0].id else 'body'
        if segment.audio_mode == 'original':
            role = 'climax'
        segments.append(RoughSegment(
            beat_id=segment.beat_id,
            label=(segment.text or segment.quote or '片段')[:120] or '片段',
            summary=(segment.text or segment.quote or '')[:1000],
            beat_role='climax' if segment.audio_mode == 'original' else 'rising',
            scene_role=role,
            start=start,
            end=end,
        ))
    rough = RoughCutPlan(
        order=plan.order,
        target_duration=float(plan.target_duration),
        title=plan.title or '解说粗剪',
        hook=(plan.script.split('\n')[0] if plan.script else '')[:120],
        segments=segments,
    )
    draft = draft_from_plan(rough, title=plan.title or '解说粗剪')
    draft = draft.model_copy(update={'origin': 'narration'})
    probed = 0.0
    try:
        probed = float(intelligence._probe(video).get('duration') or 0)
    except (OSError, ValueError):
        probed = 0
    duration = probed if probed > 0 else max(scene.end for scene in draft.scenes)
    intelligence.validate_scenes(draft.scenes, duration)
    saved = store.save_draft(project_id, draft, create=True)
    return str(saved.get('id') or draft.id)


def start_render(project_id: str) -> dict[str, Any]:
    from backend.services.studio import jobs
    plan = _load_plan(project_id)
    if plan.status in ('running', 'synthesizing', 'rendering'):
        raise UserFacingError('解说正在生成，请稍后再试')
    if not plan.segments:
        raise UserFacingError('请先生成解说方案')
    run_id = uuid.uuid4().hex
    plan.status = 'rendering'
    plan.run_id = run_id
    plan.progress = 5
    plan.message = '正在合成配音并渲染成片'
    plan.error = ''
    _save(project_id, plan)
    jobs.render_executor.submit(run_render_job, project_id, run_id)
    return public_narration(plan.model_dump())


def _project_file(project_id: str, relative: str) -> Path:
    from backend.services.studio import store
    root = store.directory(project_id).resolve()
    path = (root / relative).resolve()
    if root not in path.parents and path != root:
        raise FileNotFoundError('文件不存在')
    if not path.is_file():
        raise FileNotFoundError('文件不存在')
    return path


def narration_audio(project_id: str, segment_id: str) -> Path:
    if not segment_id.startswith('n') or not segment_id[1:].isdigit():
        raise FileNotFoundError('文件不存在')
    plan = _load_plan(project_id)
    segment = next((item for item in plan.segments if item.id == segment_id), None)
    if segment is None or not segment.audio_rel:
        raise FileNotFoundError('旁白还没有合成')
    return _project_file(project_id, segment.audio_rel)


def narration_video(project_id: str) -> Path:
    plan = _load_plan(project_id)
    if not plan.video_rel:
        raise FileNotFoundError('解说成片还没有生成')
    return _project_file(project_id, plan.video_rel)


def narration_srt(project_id: str) -> Path:
    plan = _load_plan(project_id)
    if not plan.srt_rel:
        raise FileNotFoundError('解说字幕还没有生成')
    return _project_file(project_id, plan.srt_rel)
