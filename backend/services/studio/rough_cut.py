"""Full-story rough cut (完整剧情粗剪).

Selects story-map beats for a target duration, orders them, snaps the cuts to
sentence boundaries, and turns the plan into a multi-scene Studio draft.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.core.failure_codes import UserFacingError
from backend.services.studio.boundaries import sentence_bounds
from backend.services.studio.models import Draft, Scene
from backend.services.studio.story_map import Llm, StoryMap, default_llm, load_entries, public_story_map

logger = logging.getLogger(__name__)

OrderMode = Literal['chronological', 'cold_open', 'custom']
_SCENE_ROLES = {
    'hook': 'hook',
    'setup': 'intro',
    'rising': 'body',
    'turn': 'body',
    'climax': 'climax',
    'falling': 'body',
    'resolution': 'outro',
    'aside': 'body',
}


class RoughCutRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    target_duration: int = Field(default=90, ge=15, le=1800)
    order: OrderMode = 'chronological'
    instruction: str = Field(default='', max_length=2000)
    beat_ids: list[str] | None = Field(default=None, max_length=30)
    title: str = Field(default='', max_length=200)


@dataclass
class RoughSegment:
    beat_id: str
    label: str
    summary: str
    beat_role: str
    scene_role: str
    start: float
    end: float


@dataclass
class RoughCutPlan:
    order: str
    target_duration: float
    title: str
    hook: str
    segments: list[RoughSegment]
    instruction: str = ''


def _boost(beats: list[dict], instruction: str) -> list[dict]:
    text = instruction.lower()
    if not text.strip():
        return [dict(beat) for beat in beats]
    favored: set[str] = set()
    if any(word in text for word in ('高潮', 'climax', 'hook', '开头', '悬念', 'cold')):
        favored.update({'climax', 'hook', 'turn'})
    if any(word in text for word in ('结尾', '结局', 'ending', 'resolution')):
        favored.update({'resolution', 'falling'})
    if any(word in text for word in ('开端', '铺垫', 'setup', 'intro')):
        favored.add('setup')
    boosted = []
    for beat in beats:
        copy = dict(beat)
        if copy.get('role') in favored:
            copy['importance'] = min(1.0, float(copy.get('importance') or 0) + 0.18)
        boosted.append(copy)
    return boosted


def _parse_id_list(raw: str, known: set[str]) -> list[str]:
    from backend.services.studio.story_map import _parse_json
    parsed = _parse_json(raw)
    values = parsed.get('beat_ids') if isinstance(parsed, dict) else None
    if not isinstance(values, list):
        return []
    picked: list[str] = []
    for value in values:
        beat_id = str(value or '').strip()
        if beat_id in known and beat_id not in picked:
            picked.append(beat_id)
    return picked


def _instruction_ids(beats: list[dict], instruction: str, llm: Llm) -> list[str]:
    known = [str(beat['id']) for beat in beats]
    lines = [
        f"{beat['id']} | {beat.get('role')} | {float(beat['start']):.1f}-{float(beat['end']):.1f} | "
        f"{float(beat.get('importance') or 0):.2f} | {beat.get('summary')}"
        for beat in beats
    ]
    prompt = (
        '从下面的情节拍点里为一条完整剧情粗剪挑选并排序。只能使用给定 id，不要发明时间戳。\n'
        f'用户说明：{instruction.strip()}\n'
        '只返回 JSON：{"beat_ids":["b1"]}\n\n'
        + '\n'.join(lines)
    )
    try:
        raw = llm(prompt)
    except Exception as exc:  # noqa: BLE001 - notes are optional
        logger.warning('rough cut instruction skipped (%s)', type(exc).__name__)
        return []
    return _parse_id_list(raw, set(known))


def _cold_open_id(beats: list[dict]) -> str:
    ranked = sorted(beats, key=lambda beat: (-float(beat.get('importance') or 0), float(beat['start'])))
    for role in ('climax', 'hook', 'turn'):
        for beat in ranked:
            if beat.get('role') == role:
                return str(beat['id'])
    return str(ranked[0]['id'])


def _select(beats: list[dict], target: float, must_ids: list[str], *, keep_all: bool) -> list[dict]:
    by_id = {str(beat['id']): beat for beat in beats}
    chosen: list[dict] = []
    seen: set[str] = set()
    total = 0.0
    for beat_id in must_ids:
        beat = by_id.get(beat_id)
        if beat is None or beat_id in seen:
            continue
        chosen.append(beat)
        seen.add(beat_id)
        total += max(0.0, float(beat['end']) - float(beat['start']))
    if keep_all:
        return chosen or list(beats[:1])
    for beat in sorted(beats, key=lambda item: (-float(item.get('importance') or 0), float(item['start']))):
        beat_id = str(beat['id'])
        if beat_id in seen:
            continue
        duration = max(0.0, float(beat['end']) - float(beat['start']))
        if total >= target * 0.9 and total + duration > target * 1.15:
            continue
        if total >= target and float(beat.get('importance') or 0) < 0.85:
            break
        chosen.append(beat)
        seen.add(beat_id)
        total += duration
        if total >= target:
            break
    while total > target * 1.15 and len(chosen) > 1:
        droppable = [beat for beat in chosen if str(beat['id']) not in must_ids]
        if not droppable:
            break
        victim = min(droppable, key=lambda beat: float(beat.get('importance') or 0))
        chosen.remove(victim)
        total -= max(0.0, float(victim['end']) - float(victim['start']))
    return chosen or [max(beats, key=lambda beat: float(beat.get('importance') or 0))]


def _order_beats(beats: list[dict], mode: str, cold_id: str | None) -> list[dict]:
    timed = sorted(beats, key=lambda beat: (float(beat['start']), float(beat['end'])))
    if mode != 'cold_open' or not cold_id:
        return timed
    opener = next((beat for beat in timed if str(beat['id']) == cold_id), None)
    if opener is None or timed[0] is opener:
        return timed
    return [opener, *[beat for beat in timed if beat is not opener]]


def _snap(rows: list[tuple[float, float, str]] | None, start: float, end: float, source_duration: float | None) -> tuple[float, float]:
    snapped_start, snapped_end = start, end
    if rows:
        try:
            snapped_start, snapped_end = sentence_bounds(rows, start, end)
        except Exception as exc:  # noqa: BLE001 - a bad snap keeps the aligned quote span
            logger.debug('sentence snap skipped (%s)', type(exc).__name__)
            snapped_start, snapped_end = start, end
        if snapped_end - snapped_start < 0.8:
            snapped_start, snapped_end = start, end
    if source_duration and source_duration > 0:
        snapped_end = min(snapped_end, source_duration)
    snapped_start = max(0.0, snapped_start)
    if snapped_end - snapped_start < 0.1:
        snapped_end = snapped_start + 0.1
        if source_duration and source_duration > 0:
            snapped_end = min(snapped_end, source_duration)
            snapped_start = max(0.0, min(snapped_start, snapped_end - 0.1))
    return round(snapped_start, 3), round(max(snapped_end, snapped_start + 0.1), 3)


def _leftover(start: float, end: float, used: list[tuple[float, float]]) -> tuple[float, float] | None:
    pieces = [(start, end)]
    for used_start, used_end in used:
        nxt: list[tuple[float, float]] = []
        for left, right in pieces:
            if right <= used_start + 0.02 or left >= used_end - 0.02:
                nxt.append((left, right))
                continue
            if left < used_start:
                nxt.append((left, used_start))
            if right > used_end:
                nxt.append((used_end, right))
        pieces = [(left, right) for left, right in nxt if right - left >= 0.8]
    if not pieces:
        return None
    return max(pieces, key=lambda piece: piece[1] - piece[0])


def _scene_role(beat_role: str, index: int, count: int, order: str) -> str:
    if order == 'cold_open' and index == 0 and beat_role in ('climax', 'hook', 'turn', 'rising'):
        return 'hook'
    if index == count - 1 and beat_role in ('resolution', 'falling', 'outro'):
        return 'outro'
    if index == 0 and beat_role == 'setup':
        return 'intro'
    return _SCENE_ROLES.get(beat_role, 'body')


def _rows_for(entries: list[dict]) -> list[tuple[float, float, str]]:
    from backend.pipeline.editorial_v2.discourse_index import build_discourse_document
    doc = build_discourse_document(entries)
    return [(float(row.start), float(row.end), row.text) for row in doc.rows]


def plan_rough_cut(
    story: StoryMap,
    *,
    target_duration: float,
    order: OrderMode = 'chronological',
    instruction: str = '',
    beat_ids: list[str] | None = None,
    rows: list[tuple[float, float, str]] | None = None,
    llm: Llm | None = None,
    source_duration: float | None = None,
) -> RoughCutPlan:
    if story.status != 'completed' or not story.beats:
        raise UserFacingError('请先整理剧情地图，再生成完整粗剪')
    target = max(15.0, min(1800.0, float(target_duration)))
    beats = _boost([beat.model_dump() for beat in story.beats], instruction)
    known = {str(beat['id']) for beat in beats}
    explicit = [beat_id for beat_id in (beat_ids or []) if beat_id in known]
    # Preserve the caller's order while dropping duplicates and unknown ids.
    deduped: list[str] = []
    for beat_id in explicit:
        if beat_id not in deduped:
            deduped.append(beat_id)
    explicit = deduped
    if instruction.strip() and llm is not None and not explicit:
        hinted = _instruction_ids(beats, instruction, llm)
        if hinted:
            explicit = hinted
    if order == 'custom' and beat_ids is not None and not explicit:
        raise UserFacingError('所选情节不在剧情地图里')
    keep_all = bool(explicit) and (order == 'custom' or (instruction.strip() and llm is not None and beat_ids is None))
    # A custom list is the cut. An instruction-picked list is also kept, then reordered by mode.
    if order == 'custom' and explicit:
        keep_all = True
    must = [_cold_open_id(beats)] if order == 'cold_open' and not explicit else []
    if explicit and order != 'custom':
        must = []
    chosen = _select(beats, target, explicit or must, keep_all=keep_all or bool(explicit and order == 'custom'))
    if explicit and order == 'custom':
        by_id = {str(beat['id']): beat for beat in chosen}
        chosen = [by_id[beat_id] for beat_id in explicit if beat_id in by_id]
    elif explicit and order != 'cold_open':
        by_id = {str(beat['id']): beat for beat in beats}
        chosen = [by_id[beat_id] for beat_id in explicit if beat_id in by_id]
        chosen = _order_beats(chosen, 'chronological', None)
    cold_id = _cold_open_id(chosen) if order == 'cold_open' else None
    if not (explicit and order == 'custom'):
        chosen = _order_beats(chosen, 'cold_open' if order == 'cold_open' else 'chronological', cold_id)
    chosen = chosen[:30]
    if not chosen:
        raise UserFacingError('没有足够的情节拍点来生成粗剪')

    segments: list[RoughSegment] = []
    used: list[tuple[float, float]] = []
    count = len(chosen)
    for index, beat in enumerate(chosen):
        start, end = _snap(rows, float(beat['start']), float(beat['end']), source_duration)
        kept = _leftover(start, end, used)
        if kept is None:
            continue
        start, end = round(kept[0], 3), round(kept[1], 3)
        if end - start < 0.8:
            continue
        role = str(beat.get('role') or 'body')
        label = str(beat.get('summary') or '片段').strip()[:120] or '片段'
        segments.append(RoughSegment(
            beat_id=str(beat['id']),
            label=label,
            summary=str(beat.get('summary') or '')[:1000],
            beat_role=role,
            scene_role=_scene_role(role, len(segments), count, order),
            start=start,
            end=end,
        ))
        used.append((start, end))
    if not segments:
        beat = chosen[0]
        start, end = _snap(None, float(beat['start']), float(beat['end']), source_duration)
        segments.append(RoughSegment(
            beat_id=str(beat['id']),
            label=str(beat.get('summary') or '片段')[:120] or '片段',
            summary=str(beat.get('summary') or '')[:1000],
            beat_role=str(beat.get('role') or 'body'),
            scene_role=_scene_role(str(beat.get('role') or 'body'), 0, 1, order),
            start=start,
            end=end,
        ))
    # Scene role for the last kept segment follows its place in the cut, not the pre-trim index.
    last = segments[-1]
    if last.beat_role in ('resolution', 'falling') and last.scene_role not in ('hook',):
        last.scene_role = 'outro'
    if order == 'cold_open' and segments[0].beat_role in ('climax', 'hook', 'turn', 'rising'):
        segments[0].scene_role = 'hook'
    title = (story.logline or segments[0].label or '完整剧情粗剪').strip()[:200] or '完整剧情粗剪'
    hook = segments[0].label[:120] if segments[0].scene_role == 'hook' else ''
    return RoughCutPlan(
        order=order,
        target_duration=target,
        title=title,
        hook=hook,
        segments=segments,
        instruction=instruction.strip()[:2000],
    )


def draft_from_plan(plan: RoughCutPlan, *, title: str = '', language: str = 'source') -> Draft:
    scenes = []
    for index, segment in enumerate(plan.segments, start=1):
        evidence = segment.summary.strip()
        if segment.beat_id:
            evidence = f'{evidence} [{segment.beat_id}]'.strip()
        scenes.append(Scene(
            id=f'rc{index:02d}',
            label=segment.label[:120] or '片段',
            role=segment.scene_role,  # type: ignore[arg-type]
            start=segment.start,
            end=segment.end,
            evidence=evidence[:1000],
        ))
    if not scenes:
        raise UserFacingError('没有足够的情节拍点来生成粗剪')
    draft_title = (title or plan.title or '完整剧情粗剪').strip()[:200] or '完整剧情粗剪'
    return Draft(
        id=uuid.uuid4().hex[:16],
        title=draft_title,
        hook=plan.hook[:120],
        scenes=scenes,
        language=language if language else 'source',  # type: ignore[arg-type]
        origin='rough_cut',
        subtitles=True,
    )


def _completed_story(project_id: str) -> StoryMap:
    from backend.services.studio import store
    raw = store.read(project_id).get('story_map')
    if isinstance(raw, dict) and raw.get('status') == 'running':
        raise UserFacingError('剧情地图还在整理，完成后再生成粗剪')
    view = public_story_map(raw)
    if view.get('status') != 'completed':
        raise UserFacingError('请先整理剧情地图，再生成完整粗剪')
    return StoryMap.model_validate(view)


def create_draft(project_id: str, request: RoughCutRequest) -> dict:
    from backend.services.studio import intelligence, jobs, store

    story = _completed_story(project_id)
    video = jobs.source(project_id)
    probed = float(intelligence._probe(video).get('duration') or 0)
    rows = _rows_for(load_entries(project_id))
    caller = default_llm if request.instruction.strip() else None
    plan = plan_rough_cut(
        story,
        target_duration=request.target_duration,
        order=request.order,
        instruction=request.instruction,
        beat_ids=request.beat_ids,
        rows=rows or None,
        llm=caller,
        source_duration=probed or None,
    )
    draft = draft_from_plan(plan, title=request.title)
    duration = probed if probed > 0 else max(scene.end for scene in draft.scenes)
    intelligence.validate_scenes(draft.scenes, duration)
    return store.save_draft(project_id, draft, create=True)
