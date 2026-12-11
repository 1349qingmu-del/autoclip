"""Style-driven narration rough cut.

One script explains the whole story. Some lines are voiceover over ducked
picture, some leave the original dialogue, and the picture ranges stay on
subtitle rows from the story map.
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from backend.core.failure_codes import UserFacingError
from backend.pipeline.editorial_v2.discourse_index import build_discourse_document
from backend.pipeline.editorial_v2.quote_aligner import align_quote_to_row
from backend.services.studio.narration_render import TimedPiece, align_timeline, render_narrated_video, render_srt
from backend.services.studio.rough_cut import RoughCutPlan, RoughSegment, draft_from_plan, plan_rough_cut
from backend.services.studio.story_map import StoryBeat, StoryMap, _parse_json, default_llm, load_entries, public_story_map
from backend.services.studio.tts import DEFAULT_VOICE, normalize_voice, synthesize as tts_synthesize

logger = logging.getLogger(__name__)

Style = Literal['suspense', 'compact_recap', 'casual', 'deep_analysis', 'custom']
AudioMode = Literal['narration', 'original', 'mixed']
Order = Literal['chronological', 'cold_open', 'custom']

STYLE_GUIDES = {
    'suspense': '悬疑反转。先把结果或疑点说出来，再补原因。句子短，前后句必须接得上，听起来是同一个人在讲一整段。',
    'compact_recap': '紧凑剧情解说。按因果把故事讲成一条能看懂的电影解说，不评价，不闲聊，每句都接上一句。',
    'casual': '轻松吐槽。口语，像跟朋友讲刚才这段。可以轻轻评价，但不能编造素材里没有的情节。整段是同一个人在讲。',
    'deep_analysis': '深度拉片。点出动机、铺垫和转折，仍然只讲素材里发生的事。前后句要有推理关系。',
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
    text: str = Field(default='', max_length=500)
    audio_mode: AudioMode


class NarrationUpdate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    segments: list[NarrationSegmentUpdate] = Field(min_length=1, max_length=30)


class NarrationSegment(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    id: str = Field(pattern=r'^n\d+$')
    beat_id: str
    audio_mode: AudioMode
    text: str = Field(default='', max_length=500)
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
    segments: list[NarrationSegment] = Field(default_factory=list, max_length=30)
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
    return '\n'.join(lines)[:4000]


def _fallback_line(index: int, beat: StoryBeat, style: str) -> str:
    summary = beat.summary.strip()
    if style == 'suspense' and index == 0:
        return f'先记住这个结果：{summary}'
    if style == 'suspense':
        return f'回到前面，{summary}'
    if style == 'casual':
        return f'然后你就看到，{summary}' if index else f'简单说，{summary}'
    if style == 'deep_analysis':
        return f'这里真正改变局势的是，{summary}'
    if index == 0:
        return summary
    return f'所以，{summary}'


def _fallback_segments(beats: list[StoryBeat], style: str) -> list[dict[str, Any]]:
    rows = []
    for index, beat in enumerate(beats):
        punch = beat.role in ('climax', 'resolution') and index not in (0, len(beats) - 1) and (beat.end - beat.start) >= 2
        mode: AudioMode = 'original' if punch else 'narration'
        if index == len(beats) - 1 and beat.role == 'resolution':
            mode = 'narration'
        rows.append({
            'beat_id': beat.id,
            'audio_mode': mode,
            'text': '' if mode == 'original' else _fallback_line(index, beat, style)[:500],
            'quote': beat.key_quote or beat.summary[:80],
        })
    if rows and all(row['audio_mode'] == 'original' for row in rows):
        rows[0]['audio_mode'] = 'narration'
        rows[0]['text'] = _fallback_line(0, beats[0], style)
    return rows


def _prompt(beats: list[StoryBeat], style: str, style_prompt: str, order: str) -> str:
    lines = []
    for beat in beats:
        lines.append(
            f"{beat.id} | {beat.role} | {beat.summary} | 原句：{beat.key_quote}"
        )
    return (
        '你在写一条完整的视频解说，不是给每个片段单独起标题。听完要能看懂因果。\n'
        f'风格：{_guide(style, style_prompt)}\n'
        f'叙事顺序已经排好（{order}），必须按这个顺序，每个 id 只能出现一次。\n'
        'audio_mode 只能是 narration（旁白讲，原声压低）、original（这一拍只留原对白，text 留空）、'
        'mixed（旁白叠在压低的原声上）。关键对白或情绪顶点用 original，其余用 narration 把故事接上。\n'
        'quote 必须从该拍的原句里逐字抄一小段。不要输出时间戳。不要编造素材里没有的情节。\n'
        '只返回 JSON：{"title":"...","segments":[{"beat_id":"b1","audio_mode":"narration","text":"...","quote":"..."}]}\n\n'
        '情节拍点：\n' + '\n'.join(lines)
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
) -> NarrationPlan:
    if story.status != 'completed' or not story.beats:
        raise UserFacingError('请先整理剧情地图，再生成解说粗剪')
    rough = plan_rough_cut(
        story,
        target_duration=target_duration,
        order=order,  # type: ignore[arg-type]
        beat_ids=beat_ids,
        instruction=style_prompt if style == 'custom' else '',
    )
    by_id = {beat.id: beat for beat in story.beats}
    chosen = [by_id[segment.beat_id] for segment in rough.segments if segment.beat_id in by_id]
    if not chosen:
        raise UserFacingError('没有足够的情节拍点来生成解说')
    doc = build_discourse_document(entries or [])
    if not doc.rows:
        doc = None
    caller = llm or default_llm
    parsed: dict[str, Any] = {}
    try:
        parsed = _parse_json(caller(_prompt(chosen, style, style_prompt, order)))
    except Exception as exc:  # noqa: BLE001 - a bad model reply still leaves a connective script
        logger.warning('narration plan model skipped (%s)', type(exc).__name__)
        parsed = {}
    raw_rows = parsed.get('segments') if isinstance(parsed, dict) else None
    by_beat: dict[str, dict] = {}
    if isinstance(raw_rows, list):
        for row in raw_rows:
            if isinstance(row, dict) and str(row.get('beat_id') or '') in by_id:
                by_beat[str(row['beat_id'])] = row
    fallback = {row['beat_id']: row for row in _fallback_segments(chosen, style)}
    segments: list[NarrationSegment] = []
    for index, beat in enumerate(chosen):
        raw = by_beat.get(beat.id) or fallback[beat.id]
        mode = str(raw.get('audio_mode') or 'narration')
        if mode not in ('narration', 'original', 'mixed'):
            mode = 'narration'
        quote = str(raw.get('quote') or beat.key_quote or '')
        start, end, start_row, end_row, quote = _ground_span(doc, beat, quote)
        text = str(raw.get('text') or '').strip()[:500]
        if mode != 'original' and not text:
            text = _fallback_line(index, beat, style)[:500]
        if mode == 'original':
            text = ''
        segments.append(NarrationSegment(
            id=f'n{index + 1}',
            beat_id=beat.id,
            audio_mode=mode,  # type: ignore[arg-type]
            text=text,
            quote=quote,
            start=start,
            end=max(end, start + 0.4),
            start_row=start_row,
            end_row=end_row,
            play_start=start,
            play_end=max(end, start + 0.4),
        ))
    title = str((parsed or {}).get('title') or story.logline or '解说粗剪').strip()[:200] or '解说粗剪'
    plan = NarrationPlan(
        status='completed',
        style=style,  # type: ignore[arg-type]
        style_prompt=style_prompt.strip()[:2000],
        target_duration=int(target_duration),
        order=order,  # type: ignore[arg-type]
        voice=normalize_voice(voice),
        speed=float(speed),
        title=title,
        script=_spoken_script(segments),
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
            'text': '' if item.audio_mode == 'original' else item.text.strip()[:500],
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
            duck={'narration': 0.15, 'mixed': 0.18, 'original': 1.0}.get(segment.audio_mode, 0.15),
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
