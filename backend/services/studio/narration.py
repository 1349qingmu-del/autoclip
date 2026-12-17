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
from backend.services.studio.subtitle_blur import clamp_band
from backend.services.studio.rough_cut import RoughCutPlan, RoughSegment, draft_from_plan
from backend.services.studio.languages import wants_simplified_chinese
from backend.services.studio.story_map import (
    StoryBeat,
    StoryMap,
    _parse_json,
    default_llm,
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
    beat_ids: list[str] | None = Field(default=None, max_length=80)
    voice: str = DEFAULT_VOICE
    speed: float = Field(default=1.0, ge=0.8, le=1.3)
    blur_subtitles: bool = True
    blur_custom: bool = False
    blur_top: float | None = Field(default=None, ge=0, le=0.95)
    blur_height: float | None = Field(default=None, ge=0.06, le=0.4)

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
    blur_subtitles: bool | None = None
    blur_custom: bool | None = None
    blur_top: float | None = Field(default=None, ge=0, le=0.95)
    blur_height: float | None = Field(default=None, ge=0.06, le=0.4)
    voice: str | None = None
    speed: float | None = Field(default=None, ge=0.8, le=1.3)


class NarrationVoiceChoice(BaseModel):
    """Voice and speed chosen at preview or render. The script stays as written."""
    model_config = ConfigDict(extra='forbid')
    voice: str | None = None
    speed: float | None = Field(default=None, ge=0.8, le=1.3)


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
    blur_subtitles: bool = True
    blur_custom: bool = False
    blur_top: float | None = None
    blur_height: float | None = None
    blur_applied_top: float = Field(default=0, ge=0, le=1)
    blur_applied_height: float = Field(default=0, ge=0, le=1)
    blur_source: Literal['', 'detected', 'fallback', 'manual', 'off'] = ''
    blur_message: str = ''
    quality_warning: bool = False
    updated_at: str = ''

_BLUR_KEYS = ('blur_subtitles', 'blur_custom', 'blur_top', 'blur_height')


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
    if beat_ids is not None:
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


def _rows_for_chosen_beats(rows, beats: list[StoryBeat]) -> list[tuple[object, float]]:
    """Rows in narrative order. Each row is capped at its beat, so the next beat cannot pull footage across a gap."""
    used: set[int] = set()
    picked: list[tuple[object, float]] = []
    for beat in beats:
        for index, row in enumerate(rows):
            if index in used or index < beat.start_row or index > beat.end_row:
                continue
            used.add(index)
            picked.append((row, max(float(beat.end), float(row.end))))
    return picked


def _beat_windows(rows, beats: list[StoryBeat]) -> list[tuple[float, float]]:
    windows: list[tuple[float, float]] = []
    for beat in beats:
        covered = [row for index, row in enumerate(rows) if beat.start_row <= index <= beat.end_row]
        if not covered:
            continue
        lo = min(float(beat.start), *(float(row.start) for row in covered))
        hi = max(float(beat.end), *(float(row.end) for row in covered))
        windows.append((lo, hi))
    return windows


def _clamp_segments_to_windows(plan: NarrationPlan, windows: list[tuple[float, float]]) -> NarrationPlan:
    """Keep every line on the beat it was written for, including after the timeline fit."""
    if not windows or not plan.segments:
        return plan
    segments = []
    for segment in plan.segments:
        window = next((item for item in windows if item[0] - 0.05 <= segment.start <= item[1] + 0.05), None)
        if window is None:
            window = min(windows, key=lambda item: abs(item[0] - segment.start))
        lo, hi = window
        start = min(max(float(segment.start), lo), max(lo, hi - 0.1))
        end = min(max(start + 0.1, float(segment.end)), hi)
        play_start = min(max(float(segment.play_start or start), lo), max(lo, hi - 0.1))
        play_end = min(max(play_start + 0.1, float(segment.play_end or end)), hi)
        segments.append(segment.model_copy(update={
            'start': round(start, 3),
            'end': round(max(end, start + 0.1), 3),
            'play_start': round(play_start, 3),
            'play_end': round(max(play_end, play_start + 0.1), 3),
        }))
    return plan.model_copy(update={'segments': segments})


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


def _subtitle_block(rows) -> str:
    """Every subtitle, in order, including the opening the story map may have skipped."""
    lines = []
    for index, row in enumerate(rows, start=1):
        lines.append(f'{index} | {float(row.start):.1f}-{float(row.end):.1f} | {row.text}')
    return '\n'.join(lines)


def _merge_cue_rows(rows, width: int = 80):
    """Join neighboring short cues so a long transcript can fit the model context."""
    from types import SimpleNamespace
    merged = []
    bucket: list = []
    size = 0
    for row in rows:
        text = str(getattr(row, 'text', '') or '').strip()
        if not text:
            continue
        if bucket and size + len(text) > width:
            merged.append(_joined_cue(bucket))
            bucket = []
            size = 0
        bucket.append(row)
        size += len(text)
    if bucket:
        merged.append(_joined_cue(bucket))
    return merged or [SimpleNamespace(start=0, end=0, text='')]


def _joined_cue(bucket: list):
    from types import SimpleNamespace
    text = ' '.join(str(getattr(row, 'text', '') or '').strip() for row in bucket if str(getattr(row, 'text', '') or '').strip())
    return SimpleNamespace(start=float(bucket[0].start), end=float(bucket[-1].end), text=text[:240])


def _chunk_summary_rows(rows, parts: int):
    from types import SimpleNamespace
    usable = [row for row in rows if str(getattr(row, 'text', '') or '').strip()]
    if not usable:
        return []
    parts = max(1, min(parts, len(usable)))
    size = max(1, (len(usable) + parts - 1) // parts)
    out = []
    for start in range(0, len(usable), size):
        group = usable[start:start + size]
        text = ' '.join(str(getattr(row, 'text', '') or '').strip() for row in group)
        out.append(SimpleNamespace(
            start=float(group[0].start),
            end=float(group[-1].end),
            text=text[:80],
        ))
    return out


def _subtitle_block_for_prompt(rows, output_cap: int) -> str:
    """Full cues when they fit. Otherwise merge, then chunk summaries, instead of a truncated prompt."""
    from backend.services.studio.ollama_chat import active_ollama, estimate_prompt_tokens, model_context_cap
    block = _subtitle_block(rows)
    route = active_ollama()
    if route is None:
        return block
    cap = model_context_cap(route[1])

    def fits(text: str) -> bool:
        tokens = estimate_prompt_tokens(text) + 400
        return tokens + output_cap + 2048 <= cap

    if fits(block):
        return block
    tokens = estimate_prompt_tokens(block)
    logger.info('narration prompt_tokens=%s num_ctx=%s truncated=%s', tokens, cap, True)
    merged = _subtitle_block(_merge_cue_rows(rows))
    if fits(merged):
        logger.info(
            'narration prompt_tokens=%s num_ctx=%s truncated=%s',
            estimate_prompt_tokens(merged), cap, False,
        )
        return merged
    parts = 12
    condensed = merged
    while parts <= max(12, len(rows)):
        condensed = _subtitle_block(_chunk_summary_rows(rows, parts))
        if fits(condensed) or parts >= len(rows):
            break
        parts *= 2
    logger.info(
        'narration prompt_tokens=%s num_ctx=%s truncated=%s',
        estimate_prompt_tokens(condensed), cap, not fits(condensed),
    )
    return condensed


_EMPTY_TALK = ('似乎', '逐渐意识到', '或许', '改变命运', '出现转机', '十分欣赏', '故意装傻')
# A previous prompt used this other story as a style sample. qwen3 copied it into the script.
_LEAKED_EXAMPLE = ('婚礼进行到一半', '戒指当众', '她不是来结婚的', '那笔债是她弟弟')


_TASK_TAIL = '只输出第三人称解说正文。不要分析字幕，不要询问用户的需求或意图，不要提供整理、改写或通读服务。'


def _with_subtitle_tail(head: str, block: str, *, after: str = '') -> str:
    """Repeat the task after the subtitles. A rewrite's previous draft sits before that closing line."""
    body = f'{head.rstrip()}\n\n字幕：\n{block}'
    if after:
        body = f'{body}\n\n{after.rstrip()}'
    return f'{body}\n\n{_TASK_TAIL}'


def _write_prompt(block: str, style: str, style_prompt: str, low: int, high: int, *, simplified: bool) -> str:
    script = '全文使用简体中文，不要出现繁体字。\n' if simplified else ''
    head = (
        '你是短视频影视解说博主。根据下面按时间排列的全部字幕，写一篇连贯的剧情解说口播。\n'
        f'风格：{_guide(style, style_prompt)}\n'
        '开头用一句钩子。从第一行字幕讲起，不要跳过开头。交代主人公是谁、发生了什么，再按故事顺序讲清起因、冲突、转折和结果。\n'
        '用第三人称把对白改写成叙述。不要照抄字幕原句，不要把对白按顺序粘成一篇。每句都要讲一件字幕里发生的事。\n'
        '不要写空话：似乎、逐渐意识到、或许、改变命运、出现转机。不要重复同一句。\n'
        '人名必须和字幕里的一致，不要新造名字，不要编造字幕里没有的情节。\n'
        f'{script}'
        f'大约 {low} 到 {high} 个字。\n'
        '直接输出正文。不要 JSON，不要标题，不要解释。'
    )
    return _with_subtitle_tail(head, block)


def _expand_prompt(previous: str, block: str, low: int, high: int, *, simplified: bool) -> str:
    script = '用简体中文。' if simplified else ''
    head = (
        f'这篇解说只有 {spoken_len(previous)} 个字。请对照全部字幕扩写成 {low} 到 {high} 个字。\n'
        '补上开头漏掉的具体事件，再讲后面的冲突和结果。每句都要落到字幕里发生的事。\n'
        '不要写似乎、逐渐意识到、或许、改变命运。不要编造字幕里没有的情节。'
        f'{script}只输出正文。'
    )
    return _with_subtitle_tail(head, block, after=f'上一稿：\n{previous}')


def _spoken_lines_prompt(block: str, low: int, high: int, *, simplified: bool) -> str:
    """One retry when every draft is an outline or an analysis, not spoken narration."""
    script = '全文使用简体中文。\n' if simplified else ''
    head = (
        '请改成口播解说，一行一句，像在讲故事。不要提纲，不要小标题，不要分析。\n'
        '不要写似乎、可能是、暗示。不要时间码，不要【】，不要说话人名字，不要动作提示。\n'
        '用第三人称讲述字幕里的事。不要照抄字幕，不要编造字幕里没有的情节。\n'
        f'{script}'
        f'大约 {low} 到 {high} 个字。只输出正文。'
    )
    return _with_subtitle_tail(head, block)


def _plain_lines_prompt(block: str, low: int, high: int, *, simplified: bool) -> str:
    """One retry when every draft is wrapped in titles, timestamps or notes."""
    script = '全文使用简体中文。\n' if simplified else ''
    head = (
        '请只写解说口播，一行一句，不要任何格式。\n'
        '不要标题，不要小标题，不要【】，不要时间码，不要说话人名字加冒号，不要润色说明。\n'
        '用第三人称讲述字幕里的事。不要照抄字幕，不要编造字幕里没有的情节。\n'
        f'{script}'
        f'大约 {low} 到 {high} 个字。只输出正文。'
    )
    return _with_subtitle_tail(head, block)


def _rewrite_prompt(previous: str, problems: list[str], block: str, low: int, high: int, *, simplified: bool) -> str:
    script = '全文简体中文。\n' if simplified else ''
    found = '\n'.join(f'- {item}' for item in problems) or '- 不像解说'
    head = (
        '上一稿不能当解说。请改写成解说：第三人称叙述，从故事第一行讲起，把对白改写成讲述，不要照抄字幕。\n'
        f'问题：\n{found}\n'
        f'{script}'
        f'压到 {low} 到 {high} 个字。人名只使用字幕里出现过的。不要编造字幕里没有的情节。只输出正文。'
    )
    return _with_subtitle_tail(head, block, after=f'上一稿：\n{previous}')


def _fact_prompt(script: str, block: str, low: int, high: int, *, simplified: bool) -> str:
    script_rule = '改完仍用简体中文。' if simplified else ''
    return (
        '对照字幕核对下面的解说。删掉字幕里没有的情节，人名改成字幕里的写法，不要新造名字。\n'
        '仍然是第三人称解说，不要改回对白拼接。'
        f'{script_rule}大约 {low} 到 {high} 个字。只输出改正后的正文。\n\n'
        f'解说：\n{script}\n\n字幕：\n{block}'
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


def _cjk_grams(text: str) -> set[str]:
    compact = re.sub(r'[^\u4e00-\u9fff0-9A-Za-z]', '', text or '')
    if len(compact) < 2:
        return set()
    return {compact[index:index + 2] for index in range(len(compact) - 1)}


def subtitle_overlap(narration: str, source: str) -> float:
    """Share of the narration's character pairs, counted in order, that already sit in the subtitles.

    Repeated invented lines drag this down. A pasted dialogue scores near 1.
    """
    compact = re.sub(r'[^\u4e00-\u9fff0-9A-Za-z]', '', narration or '')
    if len(compact) < 2:
        return 0.0
    known = _cjk_grams(source)
    if not known:
        return 0.0
    hit = sum(1 for index in range(len(compact) - 1) if compact[index:index + 2] in known)
    return hit / (len(compact) - 1)


def _is_meta(text: str) -> bool:
    head = (text or '').strip()[:80]
    return (not head) or head.startswith('首先') or '用户要求' in head or head.startswith('{') or '不要解释' in head


def _opening_rows(rows) -> list:
    count = max(4, len(rows) // 5)
    return list(rows[:count])


def _commentary_problems(text: str, source: str, low: int, high: int, rows=None) -> list[str]:
    problems: list[str] = []
    length = spoken_len(text)
    if _is_meta(text) or length < 12:
        problems.append('没有写成解说')
        return problems
    if length < low:
        problems.append(f'只有 {length} 个字，需要 {low} 到 {high} 个字')
    if length > high:
        problems.append(f'有 {length} 个字，超过 {high}，需要压短')
    overlap = subtitle_overlap(text, source)
    if overlap >= 0.62:
        problems.append(f'大半是字幕对白拼接（重合 {overlap:.0%}）')
    if length >= 40 and overlap < 0.18:
        problems.append(f'大半对不上字幕（只有 {overlap:.0%} 能在字幕里找到），是编造')
    if any(phrase in text for phrase in _LEAKED_EXAMPLE):
        problems.append('写进了别的故事')
    if _has_repeated_sentence(text):
        problems.append('同一句反复出现')
    if looks_like_plot_label(text):
        problems.append('在给片段下评论，而不是讲故事')
    if any(phrase in text for phrase in _EMPTY_TALK):
        problems.append('空话太多，没有讲具体的事')
    first = _sentences(text)[:1]
    if first and any(token in first[0] for token in ('是一名', '是一个')) and '？' not in first[0] and '吗' not in first[0]:
        problems.append('开头没有钩子')
    if rows:
        opening = '\n'.join(getattr(row, 'text', '') or '' for row in _opening_rows(rows))
        opening_grams = _cjk_grams(opening)
        if len(opening_grams) >= 12:
            cover = len(opening_grams & _cjk_grams(text)) / len(opening_grams)
            if cover < 0.04:
                problems.append('漏了开头')
    return problems


def _sentences(script: str) -> list[str]:
    """Split on sentence ends, but not inside quotation marks."""
    opens = set('「『“')
    closes = set('」』”')
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for char in (script or '').strip():
        if char in opens:
            depth += 1
        elif char in closes:
            depth = max(0, depth - 1)
        elif char == '"':
            depth = 0 if depth else 1
        buf.append(char)
        if depth == 0 and char in '。！？!?':
            piece = ''.join(buf).strip()
            if piece:
                parts.append(piece)
            buf = []
    tail = ''.join(buf).strip()
    if tail:
        parts.append(tail)
    merged: list[str] = []
    for piece in parts:
        if merged and piece[:1] in closes:
            merged[-1] += piece
        elif merged and spoken_len(piece) < 2:
            merged[-1] += piece
        else:
            merged.append(piece)
    return [piece for piece in merged if spoken_len(piece) >= 2]


def _norm_sentence(text: str) -> str:
    return re.sub(r'[^\u4e00-\u9fff0-9A-Za-z]', '', text or '')


def _has_repeated_sentence(text: str) -> bool:
    seen: dict[str, int] = {}
    for piece in _sentences(text):
        key = _norm_sentence(piece)
        if len(key) < 8:
            continue
        seen[key] = seen.get(key, 0) + 1
        if seen[key] >= 2:
            return True
    return False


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


def _extract_prose(raw: str) -> str:
    text = re.sub(r'<think>[\s\S]*?</think>', '', str(raw or ''), flags=re.IGNORECASE).strip()
    fenced = re.search(r'```(?:json|text)?\s*([\s\S]*?)```', text)
    if fenced:
        text = fenced.group(1).strip()
    parsed = _parse_json(text)
    script = str(parsed.get('script') or '').strip()
    if script and script not in {'...', '整篇口播', '正文'}:
        text = script
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped in {'{', '}'} or stripped.startswith('```'):
            continue
        if stripped.startswith('首先') or '用户要求' in stripped:
            continue
        lines.append(stripped)
    return '\n'.join(lines).strip()


def _map_prompt(sentences: list[str], block: str) -> str:
    numbered = '\n'.join(f'{index}. {sentence}' for index, sentence in enumerate(sentences, start=1))
    return (
        '给下面每一句解说标出它讲的是哪几行字幕。按解说的先后，行号必须往后走，不能所有句子都标同一行。\n'
        '每行只写：序号 起始行-结束行。不要改解说，不要解释。\n\n'
        f'解说：\n{numbered}\n\n字幕：\n{block}'
    )


def _parse_ranges(raw: str, sentence_count: int, row_count: int) -> list[tuple[int, int]] | None:
    found: dict[int, tuple[int, int]] = {}
    for line in str(raw or '').splitlines():
        if len(re.sub(r'[^\u4e00-\u9fff]', '', line)) > 6:
            continue
        match = re.search(r'(\d+)\s*[.、]?\s*(\d+)\s*[-–~到]\s*(\d+)', line)
        if not match:
            continue
        index, start, end = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
        if index < 1 or index > sentence_count:
            continue
        start, end = sorted((start, end))
        start = min(max(1, start), row_count)
        end = min(max(start, end), row_count)
        found[index] = (start - 1, end - 1)
    if len(found) < max(1, sentence_count // 2):
        return None
    ranges: list[tuple[int, int]] = []
    last = 0
    for index in range(1, sentence_count + 1):
        if index in found:
            start, end = found[index]
            start = min(row_count - 1, max(start, last))
            end = min(row_count - 1, max(end, start))
            last = start
        else:
            start = end = last
        ranges.append((start, end))
    starts = [item[0] for item in ranges]
    if any(starts[index] < starts[index - 1] for index in range(1, len(starts))):
        return None
    if sentence_count >= 3 and row_count >= 8 and len(set(starts)) <= 1:
        return None
    # A map that never leaves the opening does not cover the story.
    if row_count >= 12 and ranges[-1][1] < int(row_count * 0.55):
        return None
    return ranges


def _band_match(sentence: str, rows, lo: int, hi: int) -> int:
    """Best row inside this story slice. A miss stays in the slice instead of jumping to the end."""
    lo = min(max(0, lo), len(rows) - 1)
    hi = min(max(lo, hi), len(rows) - 1)
    grams = _cjk_grams(sentence)
    best_index, best_score = lo, 0.0
    for index in range(lo, hi + 1):
        row_grams = _cjk_grams(getattr(rows[index], 'text', '') or '')
        score = (len(grams & row_grams) / len(grams)) if grams and row_grams else 0.0
        if score > best_score:
            best_score = score
            best_index = index
    return best_index if best_score >= 0.12 else lo


def _align_segments(
    script: str,
    rows,
    ranges: list[tuple[int, int]] | None = None,
    ceilings: list[float] | None = None,
) -> list[NarrationSegment]:
    """Place each sentence on the part of the story it tells, and keep moving forward."""
    sentences = _sentences(script)
    if not sentences or not rows:
        return []
    if len(sentences) > 40:
        sentences = sentences[:39] + [''.join(sentences[39:])]
    count = len(sentences)
    total = len(rows)
    if not ranges or len(ranges) != count:
        ranges = []
        for index in range(count):
            lo = min(total - 1, round(index * total / count))
            hi = min(total - 1, max(lo, round((index + 1) * total / count) - 1))
            if index > 0:
                lo = min(total - 1, max(lo, ranges[-1][0]))
                hi = max(hi, lo)
            chosen = _band_match(sentences[index], rows, lo, hi)
            if ranges and chosen <= ranges[-1][0] and ranges[-1][0] < total - 1:
                chosen = min(total - 1, ranges[-1][0] + 1)
            ranges.append((chosen, max(chosen, hi)))
    source_end = float(rows[-1].end)
    segments: list[NarrationSegment] = []
    for index, sentence in enumerate(sentences):
        start_row, end_row = ranges[index]
        start_row = min(max(0, start_row), total - 1)
        end_row = min(max(start_row, end_row), total - 1)
        start = float(rows[start_row].start)
        need = max(1.6, spoken_len(sentence) / 4.0)
        next_start = source_end
        if index + 1 < count and ranges[index + 1][0] > start_row:
            next_start = float(rows[ranges[index + 1][0]].start)
        end = max(float(rows[end_row].end), start + 0.4)
        forward = next_start > start + 0.4
        room = next_start if forward else source_end
        end = min(max(end, start + need), room if room > start else source_end)
        if end < start + 0.4:
            end = min(source_end, start + max(need, 0.4))
        if ceilings:
            ceiling = float(ceilings[min(start_row, len(ceilings) - 1)])
            # The next selected beat can sit earlier on the timeline, or much later.
            # Stay inside this beat instead of filling the gap or running backwards.
            if not forward:
                end = min(max(float(rows[end_row].end), start + 0.4), ceiling)
            else:
                end = min(end, ceiling)
            if end < start + 0.1:
                end = min(ceiling, start + 0.4)
        quote = str(getattr(rows[start_row], 'text', '') or '')[:120]
        sentence = _finalize_spoken(sentence)
        if spoken_len(sentence) < 2:
            continue
        segments.append(NarrationSegment(
            id=f'n{len(segments) + 1}',
            beat_id=f'r{start_row}',
            audio_mode='narration',
            text=sentence[:800],
            quote=quote,
            start=round(start, 3),
            end=round(max(end, start + 0.4), 3),
            start_row=start_row,
            end_row=end_row,
            play_start=round(start, 3),
            play_end=round(max(end, start + 0.4), 3),
        ))
    return segments


# One write, up to two rewrites, then one alignment call. That stays inside the
# previous write + two rewrites + fact check + compress + alignment budget.
_MAX_REWRITES = 2
# A 500-character reply from qwen3:8b should finish well inside this. The old
# client timeout was 10 minutes, which is how an 80k-character runaway happened.
NARRATION_LLM_TIMEOUT_SEC = 180
_SOFT_WARNING = (
    '本地模型写的解说没完全达标（原因：{reasons}），已先用最接近的一版，可以手动修改或换更强的模型重新生成。'
)


def narration_token_cap(high: int) -> int:
    """About three tokens per allowed character, so a reply cannot run away past the length window."""
    return max(256, int(high) * 3)


def _ask_llm(caller, prompt: str, *, high: int) -> str:
    if caller is not default_llm:
        return str(caller(prompt) or '')
    from backend.core.llm_providers_parts.http_and_guards import llm_call_timeout
    cap = narration_token_cap(high)
    try:
        with llm_call_timeout(NARRATION_LLM_TIMEOUT_SEC):
            try:
                return str(default_llm(prompt, max_tokens=cap, max_retries=0) or '')
            except TypeError:
                # Tests replace default_llm with a one-argument fake.
                return str(default_llm(prompt) or '')
    except Exception as exc:  # noqa: BLE001 - a timed-out or rejected call is an empty attempt
        logger.warning('narration llm call failed (%s)', type(exc).__name__)
        return ''


_DIRECTION_HINTS = (
    '轻轻', '慢慢', '眼神', '微笑', '叹气', '拍了拍', '拍拍手', '拍拍', '点头', '摇头', '沉默',
    '转身', '顿了', '语气', '慈爱', '威严', '动作', '表情', '镜头', '画外', '旁白',
    '低声', '轻声', '停顿', '皱眉', '冷笑', '哽咽', '深吸', '摆手', '低头', '抬头', '闭眼',
    '凑近', '扶着', '拉着', '笑着', '不好意思', '开心', '小声',
)
# A short token at the start of a line, then a colon. Most of these are narration, not speakers.
_SPEAKER_LABEL = re.compile(
    r'^(?:【([\u4e00-\u9fffA-Za-z]{1,6})】|「([\u4e00-\u9fffA-Za-z]{1,6})」|([\u4e00-\u9fffA-Za-z]{1,6}))\s*[:：﹕∶]\s*'
)
_NARRATION_OPENERS = frozenset({
    '注意', '结果', '问题来了', '没想到', '原来', '记住', '可是', '真相', '与此同时',
    '旁白', '她说', '他说', '我说', '你说', '其实',
})
_TASK_WORDS = ('版本', '上一稿', '上一版', '优化后', '润色', '改写', '调整')
_TASK_ADDRESS = ('以下是', '如下', '我', '您', '你的需求')
_COMMENTARY_ABOUT_INPUT = ('这些对话', '对话内容', '角色扮演', '字幕内容', '以上内容', '提供的')
_BARE_ACTIONS = frozenset({
    '微微一笑', '叹气', '点点头', '点头', '摇头', '笑了笑', '微笑', '一笑', '停顿',
    '转身', '转身离开', '沉默', '顿了顿', '低头', '抬头', '冷笑', '苦笑',
})
# List indexes are a small N. or N、. A year like 2025.12 is not one.
_LIST_MARKER = re.compile(r'^(?:[-•]|\*(?=\s)|(?<!\d)[1-9]\d{0,2}(?!\d)\s*[.、](?!\d)|（[1-9]\d?）)\s*')
_ROLE_MARKERS = ('我这当', '我这老', '老太婆', '老娘', '老身', '本宫', '哀家', '小丫头')


def _is_direction(inner: str) -> bool:
    text = (inner or '').strip().strip('*＊')
    if not text:
        return True
    if any(hint in text for hint in _DIRECTION_HINTS):
        return True
    return bool(re.match(r'^(轻轻|慢慢|突然|默默|微笑|叹气|点头|摇头|转身|低头|抬头|轻声|笑着|开心地)', text))


def _is_short_paren_direction(inner: str) -> bool:
    """A short leading stage note. Years and longer asides stay."""
    text = (inner or '').strip()
    if not text or spoken_len(text) > 8:
        return False
    if re.search(r'\d', text) or '年' in text:
        return False
    if text.endswith('地'):
        return True
    return _is_direction(text) or text in _BARE_ACTIONS


_EMOJI = re.compile(
    '['
    '\U0001F300-\U0001FAFF'
    '\U00002600-\U000027BF'
    '\U0001F1E6-\U0001F1FF'
    ']+'
)
def _outline_score(text: str) -> int:
    """Headings, bullet lists and analysis wording. Prose narration scores zero."""
    raw = text or ''
    score = 0
    if re.search(r'(?m)^\s*#{1,6}\s+\S', raw):
        score += 5
    bullets = len(re.findall(r'(?m)^\s*(?:[-•]|(?<!\d)[1-9]\d{0,2}(?!\d)\s*[.、](?!\d)|（[1-9]\d?）)\s+\S', raw))
    score += min(8, bullets) * 2
    structural = score
    for phrase in ('核心矛盾', '情感冲突', '陷入矛盾', '角色更加复杂'):
        if phrase in raw:
            score += 2
    if structural:
        if '导致' in raw:
            score += 2
        if '分析' in raw:
            score += 1
        if raw.count('可能') >= 2:
            score += 2
    if _is_analysis_draft(raw):
        score += 4
    return score


def _is_section_title_line(line: str) -> bool:
    """主要人物与关系 / 情节与主题. A story sentence is not a heading."""
    raw = (line or '').strip()
    if not raw or re.search(r'[。！？!?，,：:；;]', raw):
        return False
    if re.match(r'^(她|他|我|你)', raw):
        return False
    if spoken_len(raw) < 4 or spoken_len(raw) > 14:
        return False
    return '与' in raw or raw.endswith(('关系', '主题', '分析', '总结'))


def _looks_like_heading(line: str) -> bool:
    if any(mark in line for mark in ('。', '！', '？', '!', '?')):
        return False
    if re.match(r'^[一二三四五六七八九十百]+、', line):
        return True
    if _is_section_title_line(line):
        return True
    if spoken_len(line) <= 22 and any(phrase in line for phrase in ('核心矛盾', '情感冲突', '内容分析', '总结')):
        return True
    return False


def _strip_markdown(text: str) -> str:
    """Turn an outline into plain lines. Markers, emoji and empty numbers are dropped."""
    lines = []
    for line in (text or '').splitlines():
        stripped = _EMOJI.sub('', line).strip()
        had_hash = bool(re.match(r'^\s*#{1,6}', stripped))
        stripped = re.sub(r'^\s*#{1,6}\s*', '', stripped)
        # Only a number left behind by "#1" is an index. "3 个人" and "10 年后" stay.
        if had_hash:
            stripped = re.sub(r'^(?<!\d)[1-9]\d{0,2}(?!\d)\s+', '', stripped)
        stripped = _LIST_MARKER.sub('', stripped)
        stripped = re.sub(r'\*\*([^*\n]+)\*\*', lambda match: '' if _is_direction(match.group(1)) else match.group(1), stripped)
        stripped = re.sub(r'__([^_\n]+)__', r'\1', stripped)
        stripped = stripped.strip()
        if not re.search(r'[\u4e00-\u9fffA-Za-z0-9]', stripped):
            continue
        if re.fullmatch(r'[\d\s.、．]+', stripped) or re.fullmatch(r'[（(]?\d+[)）]?', stripped):
            continue
        if _looks_like_heading(stripped):
            continue
        lines.append(stripped)
    return '\n'.join(lines)


def _strip_speech_manner_colon(line: str) -> str:
    """温柔地说道：小院，你别怕。 keeps the words after the colon.

    他笑着说：好。 and 她轻声说：我没事。 are narration, not a manner cue.
    """
    if re.match(r'^(?:我|你|他|她)', (line or '').strip()):
        return line
    return re.sub(
        r'^(?:[\u4e00-\u9fff]{1,3}地|笑着|大声|轻声|高声|低声|小声)'
        r'(?:说道|问道|喊道|答道|说|问|喊|答|道)\s*[:：﹕∶]\s*',
        '',
        line,
        count=1,
    )


def _finalize_spoken(text: str) -> str:
    """Last pass on a segment. The stored line is this text, so it must already be clean."""
    cleaned = _EMOJI.sub('', text or '')
    cleaned = re.sub(r'[#`]+', '', cleaned)
    cleaned = re.sub(r'\*\*?', '', cleaned)
    cleaned = _strip_format_lines(cleaned)
    cleaned = _strip_stage_directions(cleaned)
    lines: list[str] = []
    for line in cleaned.splitlines():
        line = _strip_speech_manner_colon(line.strip())
        line = re.sub(r'^(?:我|你|他|她)\s*[:：﹕∶]\s*', '', line)
        if line:
            lines.append(line)
    return '\n'.join(lines).strip()


def _label_parts(line: str) -> tuple[str, bool] | None:
    """Return (name, bracketed) when a line opens with a short colon label."""
    match = _SPEAKER_LABEL.match(line.strip())
    if not match:
        return None
    bracketed = bool(match.group(1) or match.group(2))
    name = match.group(1) or match.group(2) or match.group(3) or ''
    return name, bracketed


_LABEL_VERBS = (
    '说', '告诉', '问', '写着', '留下', '喊', '道', '宣布', '叮嘱', '转向',
    '响了', '贴着', '来到', '响起',
)
# A repeated colon prefix with any of these is a narration clause, not a speaker name.
_CLAUSE_MARKERS = (
    '有', '是', '想', '要', '会', '能', '在', '把', '被', '让', '只有',
    '觉得', '知道', '看见', '心里', '一个', '念头',
)
_PRONOUNS = frozenset({'我', '你', '他', '她'})


def _blocked_opener(name: str) -> bool:
    if name in _NARRATION_OPENERS:
        return True
    if re.fullmatch(r'第[一二三四五六七八九十百零〇0-9]+天', name):
        return True
    if re.fullmatch(r'.{1,5}后', name):
        return True
    return False


def _bare_speaker_name(name: str) -> bool:
    """A script label is only a name or pronoun, not 医生告诉她 or 时间."""
    if not name or _blocked_opener(name) or name in {'时间', '地点'}:
        return False
    return not any(verb in name for verb in _LABEL_VERBS)


def _long_speaker_prefix(line: str) -> tuple[str, str] | None:
    """A colon label longer than six characters, with no sentence punctuation and no verb."""
    text = re.sub(r'^[「『“"]', '', (line or '').strip())
    match = re.match(
        r'^(?:【([^】]{7,40})】|([^:：﹕∶【】]{7,40}))\s*[:：﹕∶]\s*[」』”"]?\s*(.*)$',
        text,
    )
    if not match:
        return None
    label = (match.group(1) or match.group(2) or '').strip().strip('「」『』“”"')
    if len(label) < 7 or re.search(r'[。！？!?，,、；;]', label):
        return None
    # 她心里只有一个念头 is a clause. A speaker label is a name, role, or pronoun.
    if re.match(r'^(?:我|你|他|她).', label):
        return None
    if any(verb in label for verb in _LABEL_VERBS) or _blocked_opener(label):
        return None
    if any(marker in label for marker in _CLAUSE_MARKERS):
        return None
    return label, (match.group(3) or '').strip()


def _repeated_long_labels(text: str) -> set[str]:
    """The same long speaker label on two or more lines. A one-off stays."""
    counts: dict[str, int] = {}
    for line in (text or '').splitlines():
        parsed = _long_speaker_prefix(line)
        if not parsed:
            continue
        counts[parsed[0]] = counts.get(parsed[0], 0) + 1
    return {label for label, count in counts.items() if count >= 2}


def _repeated_bare_labels(text: str) -> set[str]:
    """A name used as a colon label on two or more lines is a character, not narration."""
    counts: dict[str, int] = {}
    for line in (text or '').splitlines():
        parts = _label_parts(_strip_speech_manner_colon(line.strip()))
        if not parts:
            continue
        name, _bracketed = parts
        if name in _PRONOUNS or not _bare_speaker_name(name):
            continue
        counts[name] = counts.get(name, 0) + 1
    return {name for name, count in counts.items() if count >= 2}


def _strip_speaker_labels(text: str, names: set[str] | None = None, source: str = '') -> tuple[str, int]:
    """Drop a colon label only for a pronoun or a known character name.

    主持人宣布： and 其实： stay. A name counts when it is in the story or the
    subtitles, or the draft uses it as a label more than once.
    """
    known = names or set()
    repeated = _repeated_bare_labels(text)
    long_labels = _repeated_long_labels(text)
    kept: list[str] = []
    removed = 0
    for raw_line in (text or '').splitlines():
        original = raw_line.strip()
        stripped = _strip_speech_manner_colon(original)
        if stripped != original:
            removed += 1
        long_prefix = _long_speaker_prefix(stripped)
        if long_prefix and long_prefix[0] in long_labels:
            removed += 1
            if long_prefix[1]:
                kept.append(long_prefix[1])
            continue
        parts = _label_parts(stripped)
        if not parts:
            if stripped:
                kept.append(stripped)
            continue
        name, bracketed = parts
        rest = _SPEAKER_LABEL.sub('', stripped, count=1)
        # 旁白： stays. 【旁白】： is a script cue and still goes.
        # 我： / 你： go. A one-off unknown name stays.
        drop = False
        if bracketed:
            drop = True
        elif name in _PRONOUNS or (
            _bare_speaker_name(name) and (
                name in known or name in repeated or (len(name) >= 2 and name in (source or ''))
            )
        ):
            drop = True
        if drop:
            removed += 1
            if rest:
                kept.append(rest)
        elif stripped:
            kept.append(stripped)
    joined = '\n'.join(kept)
    # A label can also start the next sentence on the same line.
    pieces = re.split(r'(?<=[。！？!?])', joined)
    cleaned: list[str] = []
    for piece in pieces:
        match = re.match(r'^(\s*)(.*)$', piece, re.S)
        lead, rest = match.group(1), match.group(2) if match else ('', piece)
        stripped = _strip_speech_manner_colon(rest)
        newer = re.sub(r'^(?:我|你|他|她)\s*[:：﹕∶]\s*', '', stripped)
        if newer != rest:
            removed += 1
        cleaned.append(lead + newer)
    return ''.join(cleaned), removed


def _replace_asterisk_span(inner: str, *, whole_line: bool) -> str:
    if whole_line or _is_direction(inner):
        return ''
    return inner


def _strip_asterisks(line: str) -> str:
    """Drop a *...* span only when it is a stage direction or the whole line."""
    whole = re.fullmatch(r'\s*[*＊]{1,2}([^*＊\n]{1,120})[*＊]{1,2}\s*', line)
    if whole:
        return _replace_asterisk_span(whole.group(1), whole_line=True)
    def repl(match: re.Match) -> str:
        return _replace_asterisk_span(match.group(1), whole_line=False)
    return re.sub(r'[*＊]{1,2}([^*＊\n]{1,120})[*＊]{1,2}', repl, line)


_SHORT_DIALOGUE = frozenset({
    '行', '好', '嗯', '对', '是', '不', '不了', '什么', '谁', '哪', '怎么', '为什么',
})


def _is_broken_fragment(line: str) -> bool:
    """我心打个…… stops before a noun. 她走了…… and 我…… are speech, ellipsis and all."""
    raw = (line or '').strip()
    if not re.search(r'(……|\.{3}|…)\s*$', raw):
        return False
    body = re.sub(r'[“”"「」『』]', '', re.sub(r'(……|\.{2,}|…)+\s*$', '', raw)).strip('，,、 ')
    if not body or re.search(r'[。！？!?]', body) or body in _SHORT_DIALOGUE:
        return False
    # An ellipsis only means the line is unfinished speech. Drop a cut-off measure, not a sentence.
    return bool(re.search(r'(?:打|说|看|来|做|给|吃|喝|买|写|听|问)个$', body))


def _drop_speech_lead_in(line: str) -> str:
    """你慌乱中说 / …硬着头皮说 only introduces the next line. Keep that speech."""
    raw = (line or '').strip()
    if not raw:
        return raw
    paired = re.match(
        r'^(?P<lead>.*(?:硬着头皮说|慌乱中说|慌乱地说))\s*[:：]\s*(?P<speech>\S.+)$',
        raw,
    )
    if paired:
        return paired.group('speech').strip()
    bare = raw.strip('。！？!?')
    if re.search(r'(硬着头皮说|慌乱中说|慌乱地说)$', bare):
        return ''
    return raw


def _strip_stage_directions(text: str, *, unwrap_quotes: bool = False) -> str:
    """Drop role-play stage directions so they are never shown or spoken."""
    def paren(match: re.Match) -> str:
        return '' if _is_short_paren_direction(match.group(1)) else match.group(0)

    def bracket(match: re.Match) -> str:
        inner = match.group(1)
        if re.search(r'\d', inner) or not _is_direction(inner):
            return match.group(0)
        return ''

    lines = []
    for line in (text or '').splitlines():
        stripped = _strip_asterisks(line.strip())
        stripped = _strip_leading_action(stripped)
        stripped = _rewrite_parentheses(stripped)
        if unwrap_quotes:
            stripped = _unwrap_line_quotes(stripped)
        stripped = re.sub(r'【([^】\n]{0,40})】\s*[:：﹕∶]?', bracket, stripped)
        stripped = re.sub(r'（([^）\n]{0,40})）', paren, stripped)
        stripped = re.sub(r'\(([^)\n]{0,40})\)', paren, stripped)
        stripped = _strip_leading_directions(stripped)
        stripped = _drop_speech_lead_in(stripped)
        if _is_broken_fragment(stripped):
            continue
        if spoken_len(stripped) == 1 or _is_tone_line(stripped):
            continue
        if _is_bare_action_line(stripped) or _is_speech_manner_line(stripped) or _is_action_beat_line(stripped):
            continue
        if not re.search(r'[\u4e00-\u9fffA-Za-z0-9]', stripped):
            continue
        lines.append(stripped)
    return '\n'.join(lines)


def _strip_leading_directions(line: str) -> str:
    """Drop a short （感激地） / （轻声） only when it opens the line."""
    while True:
        match = re.match(r'^[（(]([^）)\n]{1,16})[）)]\s*', line)
        if not match or not _is_short_paren_direction(match.group(1)):
            return line
        line = line[match.end():]


_PERFORMANCE_CUES = (
    '低头', '抬头', '低着头', '声音有些', '声音微弱', '声音颤抖', '颤抖',
    '神情', '眼泪', '眼眶', '咬着嘴唇', '转过身', '心中', '被推开', '走进来',
    '酸楚', '连忙回应', '皱眉', '哽咽',
)


def _is_apposition_parenthetical(inner: str) -> bool:
    """（她的女儿） and （她的母亲） name someone. They are not a stage note."""
    text = (inner or '').strip().strip('。！？!?')
    if not text or spoken_len(text) > 8 or re.search(r'[，,]', text):
        return False
    if re.search(r'(说|离开|回来|走|知道|看|叹|转|笑|头|声|泪|门|心)', text):
        return False
    return '的' in text


def _is_performance_note(text: str) -> bool:
    """An action, gesture, expression, tone or scene note, not a reported event."""
    raw = (text or '').strip()
    if not raw:
        return False
    if any(cue in raw for cue in _PERFORMANCE_CUES):
        return True
    if re.match(r'^(突然|这时)', raw) and re.search(r'(门|走|进|神情|站|坐)', raw):
        return True
    return False


def _is_stage_parenthetical(inner: str) -> bool:
    """An action, gesture, tone or camera note. A story fact inside parentheses stays."""
    text = (inner or '').strip().strip('。！？!?')
    if not text:
        return True
    if _is_apposition_parenthetical(text):
        return False
    if re.match(r'^(她|他|那年|一日|有一天)', text) and not any(word in text for word in ('镜头', '画外', '眼神', '语气')):
        return False
    if any(word in text for word in ('镜头', '画外', '眼神', '语气')):
        return True
    if re.match(r'^我', text) and re.search(r'(叹|看着|看向|转过|转头|说道|感慨|笑|点头|摇头|站起|坐回|拿起)', text):
        return True
    if _is_short_paren_direction(text):
        return True
    return _is_performance_note(text)


def _is_story_parenthetical(inner: str) -> bool:
    """（她说她不会回来了。） is narration. （她的女儿） and （2025年） stay marked."""
    text = (inner or '').strip().strip('。！？!?')
    if not text or _is_apposition_parenthetical(text) or _is_stage_parenthetical(text):
        return False
    if spoken_len(text) <= 8 and '的' in text and not re.search(r'(说|离开|回来|走了|知道)', text):
        return False
    if re.match(r'^(她|他|那年|一日|有一天)', text):
        return True
    return bool(re.search(r'(说|离开|回来|走了|知道)', text))


def _rewrite_parentheses(line: str) -> str:
    """Drop a stage-direction parenthesis. Keep a story fact and remove only the marks."""
    def replace(match: re.Match) -> str:
        inner = match.group(1).strip()
        if _is_stage_parenthetical(inner):
            return ''
        if _is_story_parenthetical(inner):
            return inner
        return match.group(0)

    return re.sub(r'[（(]([^（）()\n]{0,120})[）)]', replace, line or '')


def _unwrap_line_quotes(line: str) -> str:
    """Remove one pair of quotes only when that pair wraps the whole line."""
    raw = (line or '').strip()
    pairs = (('“', '”'), ('"', '"'), ('「', '」'), ('『', '』'))
    for opener, closer in pairs:
        if raw.count(opener) != 1 or raw.count(closer) != 1:
            continue
        if not raw.startswith(opener):
            continue
        tail = ''
        body = raw[1:]
        if body.endswith(closer):
            body = body[:-1]
        elif len(body) >= 2 and body[-2] == closer and body[-1] in '。！？!?':
            tail = body[-1]
            body = body[:-2]
        else:
            continue
        body = body.strip()
        if body:
            return body + tail
    return raw


def _is_bare_action_line(line: str) -> bool:
    """Only a subject-less action. 她沉默了 and 她低头不语 stay."""
    raw = (line or '').strip()
    text = raw.strip('。！？!?')
    if not text or spoken_len(text) > 6:
        return False
    if re.match(r'^(她|他|我|你)', text):
        return False
    if re.search(r'[，,、：:；;]', raw):
        return False
    # 小院轻声说 is a short sentence. A bare cue has no name in front of it.
    if re.search(r'[\u4e00-\u9fff]{2}(?:轻声|小声|低声|高声|大声)?[说问喊答道]$', text):
        return False
    return text in _BARE_ACTIONS or _is_direction(text)


def _is_tone_line(line: str) -> bool:
    """语气中带着一丝责备. A story sentence that merely mentions tone stays."""
    text = (line or '').strip().strip('。！？!?')
    return bool(re.fullmatch(r'语气(?:中|里)?带着[\u4e00-\u9fff，,]{0,20}', text))


def _is_gesture_clause(part: str) -> bool:
    text = (part or '').strip().strip('。！？!?')
    if not text:
        return True
    if re.fullmatch(r'语气(?:中|里)?带着[\u4e00-\u9fff]{0,16}', text):
        return True
    if re.fullmatch(r'(?:轻|微微|温柔地|轻轻|缓缓|淡淡|冷冷|默默)?[\u4e00-\u9fff]{0,6}(?:一声|一笑)', text):
        return True
    return False


def _strip_leading_action(line: str) -> str:
    """转头看向阿妍 阿妍，… keeps the speech. Narration with a space stays."""
    text = (line or '').strip()
    if re.match(r'^(她|他|我|你)', text):
        return text
    match = re.match(
        r'^(?:转头看向|转头|转向|看向|站起身来|站起身|坐回座位|坐回|拿起筷子|拿起|走到|踱步到|踱步|温柔地看着)'
        r'(?:[，,][^ \u3000。！？!?\n]{0,18})*'
        r'[^\s。！？!?\n]{0,14}'
        r'[ \u3000]+'
        r'(\S.+)$',
        text,
    )
    if not match:
        return text
    return match.group(1).strip()


def _is_action_beat_line(line: str) -> bool:
    """A whole line that is only a gesture. 淡淡一笑，不再说话。 stays."""
    raw = (line or '').strip()
    text = raw.strip('。！？!?')
    if not text or re.search(r'[「」""“”]', raw):
        return False
    if re.match(r'^(她|他|我|你)', text):
        return False
    parts = [part.strip() for part in re.split(r'[，,]', text) if part.strip()]
    if len(parts) > 1:
        return all(_is_gesture_clause(part) for part in parts)
    if re.fullmatch(r'[\u4e00-\u9fff]{1,4}一声', text):
        return True
    if not re.match(r'^(?:轻|微微|温柔地|轻轻|缓缓|淡淡|冷冷|默默)', text):
        return False
    if not re.search(r'(一声|一笑|摸摸|拍拍|点头|摇头|叹|笑|低头|抬头)', text):
        return False
    return spoken_len(text) <= 24


def _is_speech_manner_line(line: str) -> bool:
    """A whole line that is only how someone speaks: 温柔地说道, 笑着说."""
    raw = (line or '').strip()
    text = raw.strip('。！？!?')
    if not text or spoken_len(text) > 8 or re.match(r'^(她|他|我|你)', text):
        return False
    if re.search(r'[，,、：:；;]', raw):
        return False
    # 小院轻声说 is a sentence, not a manner cue. The cue needs 地/着 or 大声/轻声.
    return bool(re.fullmatch(
        r'(?:[\u4e00-\u9fff]{1,3}地|[\u4e00-\u9fff]{1,2}着|大声|轻声|高声|低声|小声)'
        r'(?:说道|问道|喊道|答道|说|问|喊|答|道)',
        text,
    ))


def _is_lead_meta(line: str) -> bool:
    """A note to the user about the writing task, not a story sentence."""
    text = line.strip().strip('`"“”「」')
    if text.startswith('```'):
        return True
    if not text:
        return False
    if re.search(r'(她|他)(问|说)', text):
        return False
    return any(word in text for word in _TASK_WORDS) and any(word in text for word in _TASK_ADDRESS)


def _is_tail_meta(line: str) -> bool:
    text = line.strip().strip('`"“”「」')
    if text.startswith('```'):
        return True
    if not text or re.search(r'(她|他)(问|说)', text):
        return False
    # Only an offer to rewrite the draft. 如果你不愿意，我也可以帮你。 stays.
    if '如果你' in text and '我也可以' in text and any(word in text for word in ('风格', '版本', '调整', '修改', '润色', '改写')):
        return True
    if '希望这个版本' in text or '如有需要' in text or '如需进一步扩展' in text:
        return True
    return False


def _commentary_score(text: str) -> int:
    """The model talking about the draft or the subtitles, not telling the story."""
    raw = text or ''
    return sum(1 for phrase in _COMMENTARY_ABOUT_INPUT if phrase in raw)


_USER_CHAT = ('你愿意听我讲', '我愿意和你聊聊', '有特别的兴趣', '我看到你对')


def _user_chat_score(text: str) -> int:
    raw = text or ''
    return sum(1 for phrase in _USER_CHAT if phrase in raw)


def _is_subtitle_dump(text: str) -> bool:
    """A pasted subtitle list, not a narration. This is unusable."""
    raw = text or ''
    pipe = len(re.findall(r'\d+\s*\|\s*\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?\s*\|', raw))
    if pipe >= 3:
        return True
    clocks = len(re.findall(r'\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}', raw))
    if clocks >= 3:
        return True
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(lines) >= 6:
        short = sum(1 for line in lines if spoken_len(line) <= 12 and '|' in line)
        if short >= 4:
            return True
    return False


def _strip_model_chat(text: str) -> str:
    """Drop the model's own comments from the top and bottom, and wrapping fences."""
    body = (text or '').strip()
    body = re.sub(r'^```[^\n]*\n', '', body)
    body = re.sub(r'\n```[^\n]*$', '', body)
    if len(body) >= 2 and body[0] in '“"「' and body[-1] in '”"」' and '\n' in body:
        body = body[1:-1].strip()
    lines = body.split('\n')
    while lines and (not lines[0].strip() or _is_lead_meta(lines[0])):
        lines.pop(0)
    while lines and (not lines[-1].strip() or _is_tail_meta(lines[-1])):
        lines.pop()
    return '\n'.join(lines).strip()


def _near_duplicate(left: str, right: str) -> bool:
    """True when two lines share one long clause. Similar but different sentences stay."""
    if not left or not right or len(left) < 8 or len(right) < 8:
        return False
    if left == right or left in right or right in left:
        return True
    from difflib import SequenceMatcher
    match = SequenceMatcher(None, left, right).find_longest_match(0, len(left), 0, len(right))
    if match.size < 8:
        return False
    return match.size / min(len(left), len(right)) >= 0.7


def _different_after_shared(newer: str, older: str) -> bool:
    """回家 and 离开 are different endings, so both sentences stay."""
    from difflib import SequenceMatcher
    match = SequenceMatcher(None, older, newer).find_longest_match(0, len(older), 0, len(newer))
    if match.size < 8:
        return False
    old_tail = older[match.a + match.size:]
    new_tail = newer[match.b + match.size:]
    return len(new_tail) >= 2 and new_tail != old_tail


def _adds_content(newer: str, older: str) -> bool:
    """The later sentence says more than the earlier one, not just the same clause."""
    if spoken_len(newer) <= spoken_len(older):
        return False
    if older in newer or newer in older:
        return spoken_len(newer) >= spoken_len(older) + 4
    from difflib import SequenceMatcher
    match = SequenceMatcher(None, older, newer).find_longest_match(0, len(older), 0, len(newer))
    if match.size < 8:
        return False
    tail = newer[match.b + match.size:]
    head = newer[:match.b]
    return spoken_len(tail) >= 4 or spoken_len(head) >= 4


def _drop_repeated_sentences(text: str) -> tuple[str, int]:
    kept: list[str] = []
    keys: list[str] = []
    removed = 0
    for piece in _sentences(text):
        key = _norm_sentence(piece)
        if len(key) < 8:
            # 好了，我们继续吧 repeats even with other lines between them.
            # 我记住了。\n好了。\n我记住了。 keeps both, because they are not adjacent.
            filler = key == '好了我们继续吧'
            adjacent = bool(keys) and keys[-1] == key
            if (filler and key in keys) or (adjacent and len(key) >= 2):
                removed += 1
                continue
            kept.append(piece)
            keys.append(key)
            continue
        duplicate_at = next(
            (index for index, previous in enumerate(keys) if len(previous) >= 8 and _near_duplicate(key, previous)),
            None,
        )
        if duplicate_at is None:
            kept.append(piece)
            keys.append(key)
            continue
        if _adds_content(key, keys[duplicate_at]):
            kept[duplicate_at] = piece
            keys[duplicate_at] = key
            removed += 1
        elif _different_after_shared(key, keys[duplicate_at]):
            kept.append(piece)
            keys.append(key)
        else:
            removed += 1
    if not removed:
        return text, 0
    return ''.join(kept), removed


def _roleplay_score(text: str) -> int:
    """How strongly a draft is the character talking, instead of a narrator."""
    score = 0
    for marker in _ROLE_MARKERS:
        score += text.count(marker) * 2
    score += text.count('哎呀')
    selves = len(re.findall(r'我(?:这|就|给|当|是|要|说|看|来)', text or ''))
    if selves >= 4:
        score += selves
    if text.count('你') >= 6 and selves >= 2:
        score += 2
    return score


def _cut_spoken(text: str, limit: int) -> str:
    out: list[str] = []
    count = 0
    for char in text:
        if not char.isspace():
            if count >= limit:
                break
            count += 1
        out.append(char)
    body = ''.join(out).rstrip('，,、 ')
    if body and body[-1] not in '。！？!?':
        body += '。'
    return body


def _trim_to_high(text: str, high: int) -> str:
    """Drop later sentences until the draft fits. The first sentence stays whole."""
    if spoken_len(text) <= high:
        return text
    sentences = _sentences(text)
    if not sentences:
        return text
    kept = [sentences[0]]
    total = spoken_len(sentences[0])
    for piece in sentences[1:]:
        count = spoken_len(piece)
        if total + count > high:
            break
        kept.append(piece)
        total += count
    return ''.join(kept)


def _compact(text: str) -> str:
    return re.sub(r'\s+', '', text or '')


_TIME_LINE = re.compile(
    r'^(?:(?:\d{1,2}[:：])?\d{1,2}[:：]\d{2}(?:[.,]\d+)?)'
    r'(?:\s*(?:-->|[-–—~～至])\s*(?:\d{1,2}[:：])?\d{1,2}[:：]\d{2}(?:[.,]\d+)?)?$'
)
_SECTION_HEADING = re.compile(r'^【[^】\n]{1,80}】[。！？!?]?$')
_REVISION_TITLE = re.compile(r'[（(](?:润色版|修改版)[）)]\s*$')
_TITLE_WORDS = ('讲话', '解说', '文案', '剧本', '版本')
_META_LABEL_WORDS = ('稿', '润色', '优化', '修改', '版本', '说明', '整理')


def _content_lines(text: str) -> list[str]:
    return [line.strip() for line in (text or '').splitlines() if line.strip()]


def _is_script_title(line: str) -> bool:
    """A first-line title for the script, not a story sentence that happens to say 修改版."""
    raw = (line or '').strip()
    if not raw or re.search(r'[。！？!?]', raw) or not _REVISION_TITLE.search(raw):
        return False
    return any(word in raw for word in _TITLE_WORDS)


def _is_meta_heading_line(line: str) -> bool:
    """A short line that is only a draft or notes label, such as 上一稿整理与润色：."""
    raw = (line or '').strip().strip('「」『』“”"')
    if not raw or re.search(r'[。！？!?]', raw) or not re.search(r'[:：﹕∶]\s*$', raw):
        return False
    label = re.split(r'[:：﹕∶]', raw, maxsplit=1)[0].strip('「」『』“”"')
    if not label or spoken_len(label) > 20:
        return False
    return any(word in label for word in _META_LABEL_WORDS)


def _is_analysis_opener(line: str) -> bool:
    """The model addressing the user about the supplied material, not 您提供的帮助."""
    raw = (line or '').strip()
    if any(phrase in raw for phrase in (
        '您提供的这段', '你提供的这段', '你提供的这段内容',
        '你提供了一段', '你提供了这段', '看起来你提供了',
        '以下是对这段内容', '以下是对这段文字',
    )):
        return True
    return '以下是' in raw and '分析' in raw


def _is_outline_heading_line(line: str) -> bool:
    """主要内容概述 / 以下是一些关键点的梳理： on its own line."""
    raw = (line or '').strip().strip('「」『』“”"')
    if not raw or re.search(r'[。！？!?]', raw):
        return False
    if spoken_len(raw) <= 8 and raw.endswith(('角色', '概述')):
        return True
    if re.search(r'(梳理|概述)\s*[:：]?\s*$', raw) and spoken_len(raw) <= 24:
        return True
    if re.search(r'分析\s*[:：]\s*$', raw) and spoken_len(raw) <= 24:
        return True
    return _is_section_title_line(raw)


def _analyses_supplied_text(line: str) -> bool:
    """这段文字看起来像是一个剧本. 这段文字是她母亲留下的 is a story fact."""
    raw = (line or '').strip()
    if not any(phrase in raw for phrase in ('这段文字', '这段内容', '这个片段')):
        return False
    if any(phrase in raw for phrase in ('留下', '写的', '指着', '写下', '读了')):
        return False
    return any(phrase in raw for phrase in ('看起来', '像是', '包含了', '梳理', '分析', '时间戳', '互动'))


def _is_speculative_commentary(line: str) -> bool:
    raw = (line or '').strip()
    if any(phrase in raw for phrase in ('可能是', '暗示', '似乎涉及')):
        return True
    # 似乎是 / 似乎包含 only count when the line is about the supplied material.
    if not any(phrase in raw for phrase in ('这段内容', '这段文字', '这段对话', '对话内容')):
        return False
    return any(phrase in raw for phrase in ('似乎是', '似乎包含', '看起来像是', '看起来'))


def _is_analysis_draft(text: str) -> bool:
    """An outline or commentary on the source, judged by shape rather than one opening phrase."""
    lines = _content_lines(text)
    if not lines:
        return False
    if any(_is_analysis_opener(line) for line in lines[:3]):
        return True
    headings = sum(1 for line in lines if _is_outline_heading_line(line))
    about = sum(1 for line in lines if _analyses_supplied_text(line))
    speculative = sum(1 for line in lines if _is_speculative_commentary(line))
    if headings >= 1 and (about >= 1 or speculative >= 1):
        return True
    return about >= 1 and speculative >= 1


_MODEL_CHAT_MARKERS = (
    '从你现在的角度来看', '从您现在的角度来看',
    '你提到的', '您提到的', '根据你提供的', '根据您提供的',
)


def _is_character_aside(line: str) -> bool:
    """如果你有特定的风格，告诉我。 is a character. A rewrite offer is the model."""
    raw = (line or '').strip()
    if '如果你有特定的风格' in raw and '告诉我' in raw and '语气' not in raw and '要求' not in raw and '调整' not in raw:
        return True
    return False


def _is_character_dialogue_line(line: str) -> bool:
    """她看着他，说：你提到的那个人是谁？ is the character, not the model."""
    raw = (line or '').strip()
    if re.match(r'^(她|他)', raw):
        return True
    if re.search(r'(她|他).{0,16}[说问道]', raw) and any(marker in raw for marker in ('你提到的', '您提到的', '聊聊')):
        return True
    if '那个人是谁' in raw:
        return True
    return False


def _story_after_address(line: str) -> str:
    """The story after a leading 从你现在的角度来看， or 你提到的. Empty when there is none."""
    raw = (line or '').strip()
    if not raw or _is_character_aside(raw) or _is_character_dialogue_line(raw):
        return ''
    for marker in _MODEL_CHAT_MARKERS:
        if not raw.startswith(marker):
            continue
        rest = raw[len(marker):].lstrip('，,：:、 \t')
        if not rest or rest.endswith(('？', '?')):
            return ''
        return rest
    return ''


def _line_tells_story_after_address(line: str) -> bool:
    """从你现在的角度来看，她是个好人。 The address only opens the story, however short."""
    return bool(_story_after_address(line))


_SERVICE_CHAT = (
    '看起来你提供了', '你提供了一段', '你提供了这段', '你提供的这段内容',
    '请告诉我你的具体需求', '请告诉我你的需求', '请告诉我你的意图', '请告诉我你的具体意图',
    '请说明你的意图', '我会更好地协助', '我将根据你的指示',
    '如果你希望我帮你', '如果你只是想让我',
)


def _is_service_chat_line(line: str) -> bool:
    """The model offering to process the user's material. A character's line stays."""
    raw = (line or '').strip()
    if not raw or _is_character_aside(raw) or _is_character_dialogue_line(raw):
        return False
    if any(phrase in raw for phrase in _SERVICE_CHAT):
        return True
    return bool(re.search(r'需要我帮你.+吗', raw))


def _is_pure_model_chat_line(line: str) -> bool:
    """A line that only addresses the user. Story after the phrase stays."""
    raw = (line or '').strip()
    if not raw or _is_character_aside(raw) or _is_character_dialogue_line(raw) or _line_tells_story_after_address(raw):
        return False
    if _is_service_chat_line(raw):
        return True
    if '我们可以一起聊聊' in raw or '我很期待听到你的想法' in raw or '我很期待听到您的想法' in raw:
        return True
    if '如果需要继续扩展' in raw or '需要我继续写下去' in raw:
        return True
    if '如果你愿意' in raw and '聊聊' in raw:
        return True
    return any(marker in raw for marker in _MODEL_CHAT_MARKERS)


def _is_model_reply_line(line: str) -> bool:
    """The model talking to the user, when the rest of the line is not the story."""
    return _is_pure_model_chat_line(line)


def _drop_pure_model_chat(text: str) -> str:
    """Drop a line that only addresses the user. Keep the story after a leading phrase."""
    kept: list[str] = []
    for line in _content_lines(text):
        if _is_character_aside(line) or _is_character_dialogue_line(line):
            kept.append(line)
            continue
        story = _story_after_address(line)
        if story:
            if _is_pure_model_chat_line(story):
                continue
            kept.append(story)
            continue
        if _is_pure_model_chat_line(line):
            continue
        kept.append(line)
    return '\n'.join(kept)


def _is_model_chat_draft(text: str) -> bool:
    """The draft is the model replying, not a narration that merely uses one of the phrases."""
    lines = _content_lines(text)
    if not lines:
        return False
    pure = [line for line in lines if _is_pure_model_chat_line(line)]
    story_address = [line for line in lines if _line_tells_story_after_address(line)]
    other = [line for line in lines if line not in pure and line not in story_address]
    if pure and len(other) + len(story_address) <= 1 and len(pure) >= len(other):
        return True
    # A short reply that describes the character to the user. A long narration is not one.
    if story_address and len(lines) <= 4 and len(other) <= 2:
        narrated = sum(1 for line in other if re.match(r'^(她|他)', line.strip()))
        if narrated < 2:
            return True
    return False


def _reply_rejected(text: str) -> bool:
    """The model offering to help, or opening by discussing the supplied text.

    A story that only shares 似乎 or 可能是 is not rejected. The leading address
    on a story sentence is stripped later, not by failing the draft.
    """
    lines = _content_lines(text or '')
    if not lines:
        return False
    service = [line for line in lines if _is_service_chat_line(line)]
    if service and (len(service) * 2 >= len(lines) or (len(lines) <= 8 and len(service) >= 2)):
        return True
    return any(_is_analysis_opener(line) for line in lines[:3])


def _starts_with_analysis(text: str) -> bool:
    lines = _content_lines(text)
    return bool(lines) and _is_analysis_opener(lines[0])


def _is_notes_heading(line: str) -> bool:
    """情感表达： / 情节连贯性： / 风格解析：. Not 语言更直接了。"""
    raw = (line or '').strip().strip('「」『』“”"')
    labels = (
        '情感表达', '情节连贯性', '逻辑清晰', '风格解析',
        '语言更流畅', '情感更细腻', '逻辑更清晰',
    )
    for label in labels:
        if raw == label or raw.startswith(label + '：') or raw.startswith(label + ':'):
            return True
    return _is_meta_heading_line(raw)


def _is_commentary_line(line: str) -> bool:
    """A sentence about the draft. Story lines that only share a word stay."""
    raw = (line or '').strip().strip('「」『』“”"')
    if not raw:
        return False
    if re.match(r'^(她|他)', raw) or '让她' in raw or '让他' in raw:
        return False
    if '这样的润色' in raw and any(phrase in raw for phrase in ('原意', '流畅', '细腻', '自然', '优美')):
        return True
    if '这段文字保留' in raw:
        return True
    if '如需进一步扩展' in raw:
        return True
    if '适合用于小说' in raw or '适合用于剧本' in raw or '适合用于影视' in raw:
        return True
    if '整体风格偏向' in raw:
        return True
    if raw[:1] in '：:' and any(word in raw for word in ('表达', '口语', '词汇', '润色', '原文')):
        return True
    if ('如果你有特定的' in raw or '如果你有特定' in raw) and any(
        word in raw for word in ('语气要求', '风格或语气', '风格要求', '我也可以', '我可以进一步', '调整', '润色', '扩展')
    ):
        return True
    if '如果您希望' in raw and '我也可以' in raw:
        return True
    if '是否需要我继续' in raw or '是否需要我深化' in raw or '需要我继续写下去' in raw or re.search(r'需要我帮您.+吗', raw):
        return True
    if '如果需要继续扩展' in raw or ('如果你愿意' in raw and '聊聊' in raw):
        return True
    if '我很期待听到你的想法' in raw or '我很期待听到您的想法' in raw:
        return True
    if '润色' in raw and any(word in raw for word in ('原意', '流畅', '细腻', '调整')):
        return True
    return False


def _is_note_elaboration(line: str) -> bool:
    """A sentence under a notes heading. 她指着纸上的这段文字说 stays."""
    raw = (line or '').strip()
    if not raw or re.match(r'^(她|他|我|你)', raw):
        return False
    return any(phrase in raw for phrase in (
        '原文', '原意', '衔接', '归类', '条理', '语序', '画面感',
        '人物性格', '情节发展', '零散的句子', '突兀', '语气词',
    ))


def _is_short_colon_heading(line: str) -> bool:
    """风格解析： immediately before a notes block. A story sentence stays."""
    raw = (line or '').strip().strip('「」『』“”"')
    if not raw or re.search(r'[。！？!?]', raw) or not re.search(r'[:：﹕∶]\s*$', raw):
        return False
    label = re.split(r'[:：﹕∶]', raw, maxsplit=1)[0].strip()
    return 1 <= spoken_len(label) <= 12


def _trailing_commentary_at(lines: list[str]) -> int | None:
    """A notes suffix only. A commentary phrase in the middle of the story stays."""
    start = None
    seen_marker = False
    for index in range(len(lines) - 1, -1, -1):
        line = lines[index]
        marker = _is_notes_heading(line) or _is_commentary_line(line)
        if marker or (seen_marker and _is_note_elaboration(line)):
            seen_marker = seen_marker or marker
            start = index
            continue
        break
    if not seen_marker:
        return None
    return start


def _is_note_item(line: str) -> bool:
    """A line that belongs in a notes block, not a narration sentence."""
    raw = (line or '').strip()
    if not raw or _is_meta_heading_line(raw) or raw[:1] in '：:':
        return True
    if re.match(r'^(?:[-*•]|（\d+）|\d+[.、])', raw):
        return True
    if '如果你' in raw and '我也可以' in raw and any(word in raw for word in ('风格', '版本', '调整', '修改', '润色', '改写')):
        return True
    match = re.match(r'^([\u4e00-\u9fff]{2,12})[:：]', raw)
    if not match:
        return False
    label = match.group(1)
    return not any(marker in label for marker in (*_LABEL_VERBS, *_CLAUSE_MARKERS))


def _trailing_notes_at(lines: list[str]) -> int | None:
    """Index where a notes block starts, when every line after it is also a note."""
    commentary = _trailing_commentary_at(lines)
    for index, line in enumerate(lines):
        if _is_meta_heading_line(line) and all(_is_note_item(item) for item in lines[index + 1:]):
            if commentary is None or index < commentary:
                return index
            return commentary
    return commentary


def _has_structural_junk(text: str) -> bool:
    """Titles, timestamps, section headings, draft labels, notes, or a repeated long speaker."""
    lines = _content_lines(text)
    if not lines:
        return False
    if _is_script_title(lines[0]) or _is_analysis_opener(lines[0]):
        return True
    for line in lines:
        if _TIME_LINE.match(line) or _SECTION_HEADING.match(line) or _is_meta_heading_line(line):
            return True
        if _is_action_beat_line(line):
            return True
    if _trailing_notes_at(lines) is not None:
        return True
    return bool(_repeated_long_labels(text))


def _strip_structural_lines(text: str) -> str:
    """Timestamps, section titles and draft labels. Not a commentary phrase in a story line."""
    raw_lines = _content_lines(text)
    kept: list[str] = []
    title_checked = False
    for raw in raw_lines:
        if not title_checked:
            title_checked = True
            if _is_script_title(raw):
                continue
        if _TIME_LINE.match(raw) or _SECTION_HEADING.match(raw) or _is_meta_heading_line(raw) or _is_section_title_line(raw):
            continue
        kept.append(raw)
    return '\n'.join(kept)


def _strip_format_lines(text: str) -> str:
    """Drop a trailing notes block, then the unambiguous non-narration lines."""
    raw_lines = _content_lines(text)
    if not raw_lines:
        return ''
    end = _trailing_notes_at(raw_lines)
    body = raw_lines if end is None else raw_lines[:end]
    return _strip_structural_lines('\n'.join(body))


def _strip_analysis_draft(text: str) -> str:
    """Drop the opening analysis and its headings. Story sentences stay."""
    kept: list[str] = []
    for raw in _content_lines(text):
        if _is_analysis_opener(raw) or _is_section_title_line(raw) or _looks_like_heading(raw):
            continue
        if re.fullmatch(r'[\u4e00-\u9fff]{1,8}（[^）]{1,8}）', raw):
            continue
        if re.fullmatch(r'[\u4e00-\u9fffA-Za-z（）()]{1,12}\s*[:：]\s*', raw):
            continue
        if not re.search(r'[。！？!?]', raw) and not re.match(r'^(她|他|我|你)', raw) and spoken_len(raw) <= 8:
            continue
        kept.append(raw)
    return '\n'.join(kept)


def _clean_units(text: str) -> str:
    """Split sentences, then drop a heading or action that only became its own line after the split."""
    sentences = _sentences(text)
    kept: list[str] = []
    changed = False
    for sentence in sentences:
        cleaned = _strip_stage_directions(_strip_structural_lines(sentence), unwrap_quotes=False).strip()
        if cleaned != sentence.strip():
            changed = True
        if cleaned:
            kept.append(cleaned)
    if not changed:
        return text
    return ''.join(kept)


def _prepare_draft(
    text: str,
    high: int,
    names: set[str] | None = None,
    source: str = '',
) -> tuple[str, list[str], int, int, bool]:
    """Strip chat wrapping, markdown, real speaker labels and stage directions."""
    notes: list[str] = []
    if _is_subtitle_dump(text or ''):
        return '', [], 0, 0, False
    clipped = _strip_model_chat(text or '')
    junk = _has_structural_junk(clipped)
    clipped = _strip_format_lines(clipped)
    ceiling = max(high * 4, 800)
    if len(clipped) > ceiling:
        clipped = clipped[:ceiling]
    outlined = _outline_score(clipped)
    marked = _strip_markdown(clipped)
    if _compact(marked) != _compact(clipped):
        notes.append('已去掉提纲符号')
        clipped = marked
    spoken, script_labels = _strip_speaker_labels(clipped, names, source)
    if script_labels:
        clipped = spoken
    stripped = _drop_pure_model_chat(_strip_stage_directions(clipped, unwrap_quotes=True))
    if _compact(stripped) != _compact(clipped):
        notes.append('已去掉动作提示')
        clipped = stripped
    deduped, removed = _drop_repeated_sentences(clipped)
    if removed:
        notes.append('有重复的句子，已去掉')
        clipped = deduped
    before = spoken_len(clipped)
    trimmed = _trim_to_high(clipped, high)
    if spoken_len(trimmed) < before:
        notes.append(f'有 {before} 个字，超过 {high}，已按句子截短')
    trimmed = _clean_units(trimmed)
    return trimmed, notes, outlined, script_labels, junk


def _soft_problem(item: str) -> bool:
    return item.startswith('只有') or item == '漏了开头'


def _draft_usable(text: str, source: str, low: int) -> bool:
    if not (text or '').strip() or _is_meta(text):
        return False
    if spoken_len(text) < max(12, int(low * 0.3)):
        return False
    if subtitle_overlap(text, source) > 0.90 or _is_subtitle_dump(text):
        return False
    return True


def _should_expand(text: str, problems: list[str], low: int) -> bool:
    severe = [item for item in problems if not _soft_problem(item)]
    return not severe and 12 <= spoken_len(text) < int(low * 0.85)


def _should_retry(text: str, problems: list[str], source: str, low: int, outline: int = 0) -> bool:
    if not _draft_usable(text, source, low):
        return True
    # Short length and a missing opening still ask for another draft. The first
    # draft stays in the pool, so a worse rewrite does not replace it.
    if outline >= 4:
        return True
    if any(item == '漏了开头' or item.startswith('只有') for item in problems):
        return True
    if _should_expand(text, problems, low):
        return True
    return any(not _soft_problem(item) for item in problems)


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
    if beat_ids is not None and not chosen:
        raise UserFacingError('请至少选择一段情节')
    sample = ' '.join(str(entry.get('text') or '') for entry in (entries or [])[:80])
    simplified = wants_simplified_chinese(language, f'{sample} {story.logline}')
    from backend.pipeline.editorial_v2.discourse_rules import to_simplified_zh
    if simplified and entries:
        entries = [{**entry, 'text': to_simplified_zh(str(entry.get('text') or ''))} for entry in entries]
    doc = build_discourse_document(entries or [])
    if not doc.rows:
        raise UserFacingError('没有可用字幕，无法生成解说')
    # No selection and chronological order keeps the whole subtitle track.
    # A selection, or a cold open, uses those beats in that order as one recap.
    if beat_ids is None and order == 'chronological':
        footage = list(doc.rows)
        ceilings = None
        windows: list[tuple[float, float]] = []
    else:
        paired = _rows_for_chosen_beats(doc.rows, chosen)
        if not paired:
            raise UserFacingError('请至少选择一段情节')
        footage = [row for row, _ceiling in paired]
        ceilings = [ceiling for _row, ceiling in paired]
        windows = _beat_windows(doc.rows, chosen)
    low, high = spoken_bounds(target_duration, speed)
    block = _subtitle_block_for_prompt(footage, narration_token_cap(high))
    source_text = '\n'.join(row.text for row in footage)
    caller = llm or default_llm
    plan_source: Literal['llm', 'fallback'] = 'llm'
    notice = ''

    def clean(raw: str) -> str:
        text = _extract_prose(raw)
        return to_simplified_zh(text) if simplified else text

    def problems_of(text: str) -> list[str]:
        return _commentary_problems(text, source_text, low, high, footage)

    character_names = {
        person.name.strip()
        for person in story.characters
        if person.name and person.name.strip()
    }

    def take(raw: str) -> tuple[str, list[str], list[str], int, int, bool]:
        # Reject the raw reply before cleaning. A chat or analysis draft is never the best.
        if _reply_rejected(raw):
            return '', ['没有写成解说'], [], 8, 0, True
        text, notes, outline, script_labels, junk = _prepare_draft(clean(raw), high, character_names, source_text)
        if _reply_rejected(text):
            return '', ['没有写成解说'], [], 8, 0, True
        return text, problems_of(text), notes, outline, script_labels, junk

    def rank(item: tuple[str, list[str], list[str], int, int, bool]) -> tuple:
        text, problems, notes, outline, script_labels, junk = item
        length = spoken_len(text)
        if length < low:
            distance = low - length
        elif length > high:
            distance = length - high
        else:
            distance = 0
        severe = [problem for problem in problems if not _soft_problem(problem)]
        stitched = subtitle_overlap(text, source_text) >= 0.62
        far_short = length < int(low * 0.5) and (_roleplay_score(text) > 0 or text.count('我') >= 2)
        repeats = 1 if any(note.startswith('有重复') for note in notes) else 0
        # Format junk, then model chat or analysis, loses to any spoken narration.
        return (
            1 if junk else 0,
            1 if _is_model_chat_draft(text) or _is_analysis_draft(text) else 0,
            1 if outline >= 4 else 0,
            len(severe),
            _commentary_score(text) + _user_chat_score(text),
            repeats,
            1 if script_labels >= 2 else 0,
            outline,
            1 if far_short else 0,
            _roleplay_score(text),
            int(stitched),
            distance,
            len(problems) + len(notes),
        )

    script = ''
    quality_warning = False
    try:
        attempts: list[tuple[str, list[str], list[str], int, int, bool]] = []
        current = take(_ask_llm(
            caller, _write_prompt(block, style, style_prompt, low, high, simplified=simplified), high=high,
        ))
        attempts.append(current)
        rewrites = 0
        while rewrites < _MAX_REWRITES and _should_retry(current[0], current[1], source_text, low, current[3]):
            rewrites += 1
            logger.info('narration plan path=llm-rewrite n=%s problems=%s', rewrites, '；'.join(current[1] + current[2]))
            prompt = (
                _expand_prompt(current[0], block, low, high, simplified=simplified)
                if _should_expand(current[0], current[1], low)
                else _rewrite_prompt(current[0], current[1] or current[2] or ['不像解说'], block, low, high, simplified=simplified)
            )
            nxt = take(_ask_llm(caller, prompt, high=high))
            if not nxt[0] or _is_meta(nxt[0]):
                break
            current = nxt
            attempts.append(current)
        def _attempt_is_meta(item: tuple) -> bool:
            return bool(item[5] or item[3] >= 4 or _is_analysis_draft(item[0]) or _is_model_chat_draft(item[0]))

        if attempts and all(_attempt_is_meta(item) for item in attempts):
            outline_only = all(item[3] >= 4 or _is_analysis_draft(item[0]) or _is_model_chat_draft(item[0]) for item in attempts)
            logger.info('narration plan path=%s', 'spoken-lines' if outline_only else 'plain-lines')
            prompt = (
                _spoken_lines_prompt(block, low, high, simplified=simplified)
                if outline_only
                else _plain_lines_prompt(block, low, high, simplified=simplified)
            )
            plain = take(_ask_llm(caller, prompt, high=high))
            if plain[0] and not _is_meta(plain[0]):
                attempts.append(plain)
        usable = [item for item in attempts if _draft_usable(item[0], source_text, low)]
        if not usable:
            raise ValueError('unusable narration')
        _index, (script, problems, notes, outline, script_labels, _junk) = min(
            enumerate(usable),
            key=lambda pair: (*rank(pair[1]), pair[0]),
        )
        reasons = problems + [note for note in notes if note not in problems]
        if outline >= 4 and '还是提纲分析，不是口播' not in reasons:
            reasons.append('还是提纲分析，不是口播')
        if script_labels >= 2 and '还是剧本对白' not in reasons:
            reasons.append('还是剧本对白')
        if _commentary_score(script) and '还是在评论稿子' not in reasons:
            reasons.append('还是在评论稿子')
        if _user_chat_score(script) and '还是在跟用户聊天' not in reasons:
            reasons.append('还是在跟用户聊天')
        if outline >= 4 or _is_analysis_draft(script) or _is_model_chat_draft(script):
            spoken = [
                item for item in usable
                if item[3] < 4 and not _is_analysis_draft(item[0]) and not _is_model_chat_draft(item[0])
            ]
            if spoken:
                _index, (script, problems, notes, outline, script_labels, _junk) = min(
                    enumerate(spoken),
                    key=lambda pair: (*rank(pair[1]), pair[0]),
                )
                reasons = problems + [note for note in notes if note not in problems]
            else:
                raise ValueError('unusable narration')
        if _is_subtitle_dump(script) or subtitle_overlap(script, source_text) > 0.90:
            raise ValueError('unusable narration')
        if _roleplay_score(script) >= 2 and '还是第一人称在演角色' not in reasons:
            reasons.append('还是第一人称在演角色')
        if reasons:
            quality_warning = True
            notice = _SOFT_WARNING.format(reasons='；'.join(reasons)[:160])
        logger.info(
            'narration plan path=%s chars=%s warning=%s',
            'llm-rewrite' if rewrites else 'llm', spoken_len(script), quality_warning,
        )
        sentences = _sentences(script)
        try:
            ranges = _parse_ranges(
                _ask_llm(caller, _map_prompt(sentences, block), high=high),
                len(sentences),
                len(footage),
            )
        except Exception as exc:  # noqa: BLE001 - alignment can fall back to even slices
            logger.info('narration line map skipped (%s)', type(exc).__name__)
            ranges = None
        segments = _align_segments(script, footage, ranges, ceilings)
        if not segments:
            raise ValueError('narration could not be aligned')
    except Exception as exc:  # noqa: BLE001 - a failed model must not look like a finished recap
        logger.warning('narration plan path=fallback reason=%s', type(exc).__name__)
        plan_source = 'fallback'
        quality_warning = False
        notice = '解说模型没有写成可用的口播。这不是成品解说，请再生成一次。'
        script = ''
        anchor = footage[0]
        segments = [NarrationSegment(
            id='n1', beat_id='r0', audio_mode='narration', text='', quote='',
            start=float(anchor.start), end=max(float(anchor.start) + 1.0, float(anchor.end)),
            start_row=0, end_row=0,
            play_start=float(anchor.start), play_end=max(float(anchor.start) + 1.0, float(anchor.end)),
        )]
    title = (story.logline or '解说粗剪').strip()[:200] or '解说粗剪'
    if simplified:
        title = to_simplified_zh(title)
        script = to_simplified_zh(script)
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
        quality_warning=quality_warning,
        segments=segments,
    )
    source_end = max(float(row.end) for row in doc.rows)
    fitted = _with_preview_timeline(plan, source_end)
    return _clamp_segments_to_windows(fitted, windows)


def _with_preview_timeline(plan: NarrationPlan, source_duration: float | None) -> NarrationPlan:
    pieces = []
    for segment in plan.segments:
        needed = segment.audio_duration
        if needed <= 0 and segment.text.strip():
            needed = max(1.2, len(re.sub(r'\s+', '', segment.text)) / 4.2 / max(plan.speed, 0.5))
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
        if segment.get('audio_mode') == 'mixed':
            segment['audio_mode'] = 'narration'
        segment['has_audio'] = bool(segment.pop('audio_rel', ''))
    return payload


def _apply_voice(plan: NarrationPlan, voice: str | None, speed: float | None) -> NarrationPlan:
    updates: dict[str, Any] = {}
    if voice:
        updates['voice'] = normalize_voice(voice)
    if speed is not None:
        updates['speed'] = float(speed)
    voice_changed = 'voice' in updates and updates['voice'] != plan.voice
    speed_changed = 'speed' in updates and abs(float(updates['speed']) - float(plan.speed)) > 1e-6
    if voice_changed or speed_changed:
        updates['segments'] = [
            segment.model_copy(update={'audio_rel': '', 'audio_duration': 0}) for segment in plan.segments
        ]
        updates['video_rel'] = ''
        updates['srt_rel'] = ''
    return plan.model_copy(update=updates) if updates else plan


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


def _line_is_pure_analysis(line: str) -> bool:
    """A heading, a character-list label, or commentary on the source. Not 他可能是家族成员。"""
    raw = (line or '').strip()
    if not raw:
        return False
    if _is_outline_heading_line(raw) or _is_analysis_opener(raw) or _is_notes_heading(raw):
        return True
    if _analyses_supplied_text(raw):
        return True
    if re.fullmatch(r'[\u4e00-\u9fffA-Za-z]{1,12}\s*[:：]\s*', raw):
        return True
    if re.fullmatch(r'[\u4e00-\u9fff]{1,8}（[^）]{1,8}）', raw):
        return True
    if re.match(r'^[\u4e00-\u9fff]{1,8}[:：]', raw) and any(
        phrase in raw for phrase in ('似乎涉及', '这段文字', '这段内容', '从内容来看')
    ):
        return True
    if '真人秀' in raw or ('可能是' in raw and '成员' in raw and '（' in raw):
        return True
    return False


def _segment_is_wholly_analysis(text: str) -> bool:
    lines = _content_lines(text)
    return bool(lines) and all(_line_is_pure_analysis(line) for line in lines)


def _segment_mixes_analysis(text: str) -> bool:
    lines = _content_lines(text)
    if len(lines) < 2:
        return False
    flags = [_line_is_pure_analysis(line) for line in lines]
    return any(flags) and not all(flags)


def _plan_is_analysis(text: str) -> bool:
    """Outline headings plus commentary, or a list of character labels. One 可能是 is not enough."""
    if _is_analysis_draft(text):
        return True
    lines = _content_lines(text)
    labels = [line for line in lines if re.match(r'^[\u4e00-\u9fff]{2,8}[:：]', line)]
    if len(labels) >= 2:
        return True
    if any(_is_outline_heading_line(line) and re.search(r'(梳理|概述|分析)', line) for line in lines):
        return True
    has_heading = any(_is_outline_heading_line(line) or line.strip() == '其他角色' for line in lines)
    has_comment = any(phrase in line for line in lines for phrase in ('暗示', '似乎涉及', '这段文字', '这段内容'))
    return has_heading and has_comment


def _scrub_segment_text(text: str, *, simplified: bool) -> str:
    """Unambiguous junk only. Used when an already saved plan is opened or rendered."""
    from backend.pipeline.editorial_v2.discourse_rules import to_simplified_zh
    cleaned = to_simplified_zh(text) if simplified else (text or '')
    cleaned = _strip_structural_lines(cleaned)
    cleaned = _drop_pure_model_chat(_strip_stage_directions(cleaned, unwrap_quotes=True))
    lines: list[str] = []
    for line in cleaned.splitlines():
        line = _strip_speech_manner_colon(line.strip())
        line = re.sub(r'^(?:我|你|他|她)\s*[:：﹕∶]\s*', '', line)
        if spoken_len(line) <= 1:
            continue
        if line:
            lines.append(line)
    return '\n'.join(lines).strip()


def _scrub_plan(plan: NarrationPlan, *, simplified: bool) -> tuple[NarrationPlan, bool]:
    """Clean old junk out of a saved plan. A manual edit is left as the user saved it."""
    if (plan.message or '') == '解说已更新':
        return plan, False
    original = plan.script or '\n'.join(segment.text for segment in plan.segments if segment.text.strip())
    if _reply_rejected(original):
        notice = '解说模型没有写成可用的口播。这不是成品解说，请再生成一次。'
        failed = plan.model_copy(update={
            'status': 'failed',
            'script': '',
            'segments': [],
            'quality_warning': False,
            'message': notice,
            'error': notice,
        })
        return failed, True
    changed = False
    cleaned_segments: list[tuple[NarrationSegment, str]] = []
    for segment in plan.segments:
        text = _scrub_segment_text(segment.text, simplified=simplified)
        if text != segment.text:
            changed = True
        cleaned_segments.append((segment, text))
    flat: list[tuple[int, str]] = []
    for index, (_segment, text) in enumerate(cleaned_segments):
        for line in _content_lines(text):
            flat.append((index, line))
    cut = _trailing_notes_at([line for _index, line in flat])
    if cut is not None:
        flat = flat[:cut]
        changed = True
        rebuilt: dict[int, list[str]] = {}
        for index, line in flat:
            rebuilt.setdefault(index, []).append(line)
        cleaned_segments = [
            (segment, '\n'.join(rebuilt.get(index, [])))
            for index, (segment, _text) in enumerate(cleaned_segments)
        ]
    end = len(cleaned_segments)
    while end > 0 and not cleaned_segments[end - 1][1].strip() and cleaned_segments[end - 1][0].audio_mode != 'original':
        end -= 1
        changed = True
    if end < len(cleaned_segments) and end > 0:
        heading = _content_lines(cleaned_segments[end - 1][1])
        if len(heading) == 1 and (_is_short_colon_heading(heading[0]) or _is_meta_heading_line(heading[0])):
            end -= 1
            changed = True
    blob = '\n'.join(text for _segment, text in cleaned_segments if text.strip())
    analysis = _plan_is_analysis(blob)
    mixed = analysis and any(_segment_mixes_analysis(text) for _segment, text in cleaned_segments)
    spoken_left = any(
        text.strip() and not _segment_is_wholly_analysis(text)
        for _segment, text in cleaned_segments
    )
    # Fail only when the saved plan is analysis or model chat overall.
    # Two story lines that merely open with 从你现在的角度来看 stay.
    if _is_model_chat_draft(blob) or (analysis and (mixed or not spoken_left)):
        notice = '解说模型没有写成可用的口播。这不是成品解说，请再生成一次。'
        failed = plan.model_copy(update={
            'status': 'failed',
            'script': '',
            'segments': [],
            'quality_warning': False,
            'message': notice,
            'error': notice,
        })
        return failed, True
    kept: list[NarrationSegment] = []
    for segment, text in cleaned_segments[:end]:
        if analysis and _segment_is_wholly_analysis(text):
            changed = True
            continue
        if not text.strip() and segment.audio_mode != 'original':
            changed = True
            continue
        update: dict[str, Any] = {'text': text}
        if text != segment.text:
            update['audio_rel'] = ''
            update['audio_duration'] = 0
        kept.append(segment.model_copy(update=update))
    if not any(segment.text.strip() for segment in kept):
        notice = '解说模型没有写成可用的口播。这不是成品解说，请再生成一次。'
        failed = plan.model_copy(update={
            'status': 'failed',
            'script': '',
            'segments': [],
            'quality_warning': False,
            'message': notice,
            'error': notice,
        })
        return failed, True
    if not changed:
        return plan, False
    renumbered: list[NarrationSegment] = []
    for index, segment in enumerate(kept, start=1):
        new_id = f'n{index}'
        extra: dict[str, Any] = {}
        if segment.id != new_id:
            extra = {'id': new_id, 'audio_rel': '', 'audio_duration': 0}
        renumbered.append(segment.model_copy(update=extra) if extra else segment)
    if any(segment.text != original.text for segment, original in zip(renumbered, plan.segments)) or len(renumbered) != len(plan.segments):
        renumbered = [segment.model_copy(update={'audio_rel': '', 'audio_duration': 0}) for segment in renumbered]
    plan = plan.model_copy(update={'segments': renumbered})
    return _with_preview_timeline(plan, None), True


def _scrub_loaded(project_id: str, plan: NarrationPlan) -> NarrationPlan:
    simplified = wants_simplified_chinese(project_output_language(project_id), plan.script)
    scrubbed, changed = _scrub_plan(plan, simplified=simplified)
    if changed:
        _save(project_id, scrubbed)
    return scrubbed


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
    if not isinstance(raw, dict) or raw.get('status') in (None, 'idle', 'running'):
        return public_narration(raw)
    try:
        known = {name: raw.get(name) for name in NarrationPlan.model_fields if name in raw}
        plan = NarrationPlan.model_validate(known)
    except ValidationError:
        return public_narration(raw)
    return public_narration(_scrub_loaded(project_id, plan).model_dump())


_KEPT_WARNING = '这一次没有生成成功，已保留上一次的解说。'


def _kept_plan(request: dict, script: str, segments: list, *, message: str, previous: dict | None = None) -> NarrationPlan | None:
    restored = _restore_previous_narration(request, script, segments, previous or {})
    if restored is None:
        return None
    restored.quality_warning = True
    restored.message = message[:300]
    return restored


def _restore_previous_narration(request: dict, script: str, segments: list, previous: dict | None = None) -> NarrationPlan | None:
    """The last usable narration, when this generation produced only analysis."""
    if not (script or '').strip() or not segments or _is_analysis_draft(script):
        return None
    previous = previous or {}
    video_rel = str(previous.get('_kept_video_rel') or '')
    status = 'rendered' if video_rel else 'completed'
    try:
        plan = NarrationPlan.model_validate({
            'status': status,
            'script': script,
            'segments': segments,
            'quality_warning': True,
            'plan_source': 'llm',
            'style': request.get('style') or 'compact_recap',
            'style_prompt': request.get('style_prompt') or '',
            'target_duration': int(request.get('target_duration') or 90),
            'order': request.get('order') or 'chronological',
            'voice': previous.get('_kept_voice') or request.get('voice') or DEFAULT_VOICE,
            'speed': float(previous.get('_kept_speed') or request.get('speed') or 1),
            'video_rel': video_rel,
            'srt_rel': str(previous.get('_kept_srt_rel') or ''),
            'draft_id': str(previous.get('_kept_draft_id') or ''),
            'message': '这一次写成了提纲分析，不是口播，已保留上一次的解说。',
        })
    except ValidationError:
        return None
    return plan


def run_narration_job(project_id: str, run_id: str, request: dict) -> None:
    from backend.services.studio import store
    stored_state = store.read(project_id)
    raw_narration = stored_state.get('narration') if isinstance(stored_state.get('narration'), dict) else {}
    kept_script = raw_narration.get('_kept_script') or ''
    kept_segments = raw_narration.get('_kept_segments') if isinstance(raw_narration.get('_kept_segments'), list) else []
    kept_previous = raw_narration if isinstance(raw_narration, dict) else {}
    try:
        story = _story(project_id)
        entries = load_entries(project_id)
        kwargs = dict(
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
        plan = build_narration_plan(story, entries, **kwargs)
        if plan.plan_source == 'fallback' or not (plan.script or '').strip():
            logger.info('narration plan retry after empty fallback')
            plan = build_narration_plan(story, entries, **kwargs)
        if plan.plan_source == 'fallback' or not (plan.script or '').strip():
            restored = _kept_plan(
                request, kept_script, kept_segments,
                message='这一次写成了提纲分析，不是口播，已保留上一次的解说。',
                previous=kept_previous,
            )
            if restored is not None:
                restored.run_id = run_id
                restored.updated_at = store.now()
                _save(project_id, restored, run_id=run_id)
                return
            notice = plan.message or '解说模型没有写成可用的口播。请再生成一次。'
            failed = NarrationPlan(status='failed', run_id=run_id, error=notice[:300], message=notice[:300])
            failed.updated_at = store.now()
            _save(project_id, failed, run_id=run_id)
            return
        plan = _with_preview_timeline(plan, _source_duration(project_id) or None)
        stored = _safe_plan(project_id)
        kept_blur = {key: getattr(stored, key) for key in _BLUR_KEYS}
        if stored.blur_source == 'detected' and stored.blur_applied_height > 0.02:
            kept_blur.update(
                blur_source='detected',
                blur_applied_top=stored.blur_applied_top,
                blur_applied_height=stored.blur_applied_height,
            )
        plan = plan.model_copy(update=kept_blur)
        plan.run_id = run_id
        plan.status = 'completed'
        plan.progress = 100
        if not plan.message:
            plan.message = '解说方案已生成，可以改词，再合成成片'
        plan.updated_at = store.now()
        _save(project_id, plan, run_id=run_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning('narration plan failed (%s)', type(exc).__name__)
        message = str(exc).strip() if isinstance(exc, UserFacingError) else '解说方案没有生成，请稍后重试'
        restored = _kept_plan(request, kept_script, kept_segments, message=_KEPT_WARNING, previous=kept_previous)
        if restored is not None:
            restored.run_id = run_id
            restored.updated_at = store.now()
            restored.error = message[:300]
            _save(project_id, restored, run_id=run_id)
            return
        failed = NarrationPlan(status='failed', run_id=run_id, error=message[:300], message=message[:300])
        failed.updated_at = store.now()
        _save(project_id, failed, run_id=run_id)


def start_narration(project_id: str, request: NarrationRequest) -> dict[str, Any]:
    from backend.services.studio import jobs, store
    _story(project_id)
    run_id = uuid.uuid4().hex

    def mutate(data):
        current = data.get('narration') if isinstance(data.get('narration'), dict) else {}
        if current.get('status') in ('running', 'synthesizing', 'rendering') and current.get('instance') == store.INSTANCE:
            return current
        fresh = NarrationPlan(
            status='running', run_id=run_id, style=request.style, style_prompt=request.style_prompt,
            target_duration=request.target_duration, order=request.order, voice=request.voice,
            speed=request.speed, message='正在写一条完整解说',
            blur_subtitles=request.blur_subtitles, blur_custom=request.blur_custom,
            blur_top=request.blur_top, blur_height=request.blur_height,
        ).model_dump()
        if current.get('blur_source') == 'detected' and float(current.get('blur_applied_height') or 0) > 0.02:
            fresh['blur_source'] = 'detected'
            fresh['blur_applied_top'] = current.get('blur_applied_top') or 0
            fresh['blur_applied_height'] = current.get('blur_applied_height') or 0
        previous_script = current.get('script') or ''
        previous_segments = current.get('segments') if isinstance(current.get('segments'), list) else []
        if previous_script.strip() and previous_segments and not _is_analysis_draft(previous_script):
            fresh['_kept_script'] = previous_script
            fresh['_kept_segments'] = previous_segments
            fresh['_kept_video_rel'] = current.get('video_rel') or ''
            fresh['_kept_srt_rel'] = current.get('srt_rel') or ''
            fresh['_kept_draft_id'] = current.get('draft_id') or ''
            fresh['_kept_voice'] = current.get('voice') or ''
            fresh['_kept_speed'] = current.get('speed') or 1
        data['narration'] = {**fresh, 'instance': store.INSTANCE, 'updated_at': store.now()}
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


def _blur_changes(plan: NarrationPlan, body: NarrationUpdate) -> dict[str, Any]:
    if body.blur_subtitles is None and body.blur_custom is None:
        return {}
    changes: dict[str, Any] = {'blur_message': ''}
    if body.blur_subtitles is not None:
        changes['blur_subtitles'] = body.blur_subtitles
    if body.blur_custom is True:
        top = body.blur_top if body.blur_top is not None else (plan.blur_top if plan.blur_top is not None else 0.70)
        height = body.blur_height if body.blur_height is not None else (plan.blur_height if plan.blur_height is not None else 0.26)
        top, height = clamp_band(top, height)
        changes.update(blur_custom=True, blur_top=top, blur_height=height)
    elif body.blur_custom is False:
        changes.update(blur_custom=False, blur_top=None, blur_height=None)
    return changes


def update_narration(project_id: str, body: NarrationUpdate) -> dict[str, Any]:
    plan = _load_plan(project_id)
    if plan.status in ('running', 'synthesizing', 'rendering'):
        raise UserFacingError('解说正在生成，请稍后再改')
    by_id = {segment.id: segment for segment in plan.segments}
    incoming = [item.id for item in body.segments]
    if len(incoming) != len(set(incoming)) or any(item_id not in by_id for item_id in incoming):
        raise UserFacingError('解说片段不完整')
    same_words = (
        [item.id for item in body.segments] == [segment.id for segment in plan.segments]
        and all(
            item.text.strip()[:800] == segment.text and item.audio_mode == segment.audio_mode
            for item, segment in zip(body.segments, plan.segments)
        )
    )
    blur = _blur_changes(plan, body)
    voice_choice = body.voice is not None or body.speed is not None
    if same_words:
        if voice_choice:
            plan = _apply_voice(plan, body.voice, body.speed)
        if blur:
            plan = plan.model_copy(update=blur)
        if voice_choice or blur:
            _save(project_id, plan)
        return public_narration(plan.model_dump())
    ordered: list[NarrationSegment] = []
    for index, item in enumerate(body.segments, start=1):
        current = by_id[item.id].model_copy(update={
            'text': item.text.strip()[:800],
            'audio_mode': 'narration' if item.audio_mode == 'mixed' else item.audio_mode,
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
        'quality_warning': False,
        **blur,
    })
    if voice_choice:
        plan = _apply_voice(plan, body.voice, body.speed)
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
        plan = _scrub_loaded(project_id, _load_plan(project_id))
        if plan.status == 'failed':
            return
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
        intact = any(segment.text.strip() for segment in current.segments)
        if intact and current.status != 'failed':
            if current.status in ('synthesizing', 'rendering'):
                if current.video_rel:
                    current.status = 'rendered'
                elif any(segment.audio_rel for segment in current.segments):
                    current.status = 'ready'
                else:
                    current.status = 'completed'
            current.error = message[:300]
            current.message = message[:300]
            current.run_id = run_id
            _save(project_id, current, run_id=run_id)
            return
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


def start_synthesize(project_id: str, choice: NarrationVoiceChoice | None = None) -> dict[str, Any]:
    from backend.services.studio import jobs, store
    plan = _load_plan(project_id)
    if plan.status in ('running', 'synthesizing', 'rendering'):
        raise UserFacingError('解说正在生成，请稍后再试')
    if choice is not None:
        plan = _apply_voice(plan, choice.voice, choice.speed)
    if not any(segment.audio_mode != 'original' and segment.text.strip() for segment in plan.segments):
        raise UserFacingError('没有需要朗读的解说词')
    run_id = uuid.uuid4().hex
    plan.status = 'synthesizing'
    plan.run_id = run_id
    plan.progress = 1
    plan.message = '正在合成配音'
    plan.error = ''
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
        plan = _scrub_loaded(project_id, _load_plan(project_id))
        if plan.status == 'failed':
            return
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
        manual = (plan.blur_top, plan.blur_height) if plan.blur_custom and plan.blur_top is not None and plan.blur_height is not None else None
        previous = (plan.blur_applied_top, plan.blur_applied_height) if plan.blur_source == 'detected' and plan.blur_applied_height > 0.02 else None
        rendered = render_narrated_video(
            video, pieces, voice_paths, output,
            subtitle_blur=plan.blur_subtitles,
            subtitle_band=manual,
            previous_band=previous,
        )
        plan.blur_source = rendered.get('blur_source') or ''
        plan.blur_applied_top = float(rendered.get('blur_top') or 0)
        plan.blur_applied_height = float(rendered.get('blur_height') or 0)
        plan.blur_message = str(rendered.get('blur_message') or '')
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
        plan.message = '解说成片已生成' if not plan.blur_message else f'解说成片已生成。{plan.blur_message}'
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


def _picture_segments(plan: NarrationPlan):
    """Scenes for the picture draft. Neighbouring narration segments merge past 30."""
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
    while len(segments) > 30:
        best_index = 0
        best_rank: tuple[int, float] | None = None
        for index in range(len(segments) - 1):
            left, right = segments[index], segments[index + 1]
            narration_pair = left.scene_role != 'climax' and right.scene_role != 'climax'
            gap = max(0.0, right.start - left.end)
            rank = (0 if narration_pair else 1, gap)
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_index = index
        left, right = segments[best_index], segments[best_index + 1]
        segments[best_index] = RoughSegment(
            beat_id=left.beat_id,
            label=f'{left.label} {right.label}'.strip()[:120] or '片段',
            summary=f'{left.summary}{right.summary}'[:1000],
            beat_role=left.beat_role,
            scene_role=left.scene_role,
            start=min(left.start, right.start),
            end=max(left.end, right.end),
        )
        segments.pop(best_index + 1)
    return segments


def _save_picture_draft(project_id: str, plan: NarrationPlan, video) -> str:
    from backend.services.studio import intelligence, store
    segments = _picture_segments(plan)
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
    stored = store.read(project_id)
    narration_drafts = [
        item for item in (stored.get('drafts') or [])
        if isinstance(item, dict) and item.get('origin') == 'narration'
    ]
    target = next((item for item in narration_drafts if item.get('id') == plan.draft_id), None)
    if target is None and narration_drafts:
        target = narration_drafts[-1]
    if target is not None:
        draft = draft.model_copy(update={'id': target['id'], 'revision': int(target.get('revision') or 1)})
        saved = store.save_draft(project_id, draft, create=False)
        keep = str(target['id'])

        def prune(state):
            state['drafts'] = [
                item for item in state.get('drafts', [])
                if item.get('origin') != 'narration' or item.get('id') == keep
            ]
            return state

        store.change(project_id, prune)
    else:
        saved = store.save_draft(project_id, draft, create=True)
    return str(saved.get('id') or draft.id)


def start_render(project_id: str, choice: NarrationVoiceChoice | None = None) -> dict[str, Any]:
    from backend.services.studio import jobs
    plan = _load_plan(project_id)
    if plan.status in ('running', 'synthesizing', 'rendering'):
        raise UserFacingError('解说正在生成，请稍后再试')
    if not plan.segments:
        raise UserFacingError('请先生成解说方案')
    if choice is not None:
        plan = _apply_voice(plan, choice.voice, choice.speed)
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
