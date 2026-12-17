"""Narration script, quote grounding, timing fit, and the mixed render graph."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from backend.core.failure_codes import UserFacingError
from backend.services.studio.narration import NarrationRequest, build_narration_plan
from backend.services.studio.narration_render import align_timeline, compile_mix, render_narrated_video, render_srt
from backend.services.studio.subtitle_blur import BLUR_SIGMA
from backend.services.studio.narration_render import TimedPiece
from backend.services.studio.story_map import StoryBeat, StoryMap
from backend.services.studio import tts


def _story() -> StoryMap:
    beats = [
        StoryBeat(id='b1', act='act1', role='setup', summary='他说出藏起的真相', key_quote='说出真相', start=0, end=5, start_row=0, end_row=1, importance=0.6),
        StoryBeat(id='b2', act='act2', role='climax', summary='她决定离开', key_quote='决定离开', start=5.4, end=8.2, start_row=2, end_row=2, importance=0.9),
        StoryBeat(id='b3', act='act3', role='resolution', summary='车站重逢后雨停了', key_quote='雨停了', start=12, end=22, start_row=3, end_row=5, importance=0.7),
    ]
    return StoryMap(logline='他说出真相，她离开，雨停时重逢。', beats=beats, highlights=['b2', 'b3', 'b1'], duration_sec=22)


def _entries():
    lines = [
        (0.0, 2.2, '那天晚上他第一次说出真相。'),
        (2.4, 5.0, '原来钥匙一直在抽屉里。'),
        (5.4, 8.2, '她听完以后决定离开。'),
        (12.0, 15.1, '三年后他们在车站重逢。'),
        (15.3, 18.4, '他道歉，她没有说话。'),
        (18.6, 22.0, '火车开走的时候雨停了。'),
    ]
    return [{'start': start, 'end': end, 'text': text} for start, end, text in lines]


_PROSE = (
    '他把藏了很久的事终于说破，那把钥匙原来一直躺在抽屉里，谁也没再提过。'
    '她听完没有吵闹，只是转身离开了这个地方。'
    '很多年以后，两个人在车站遇见，火车开走的时候，雨停了。'
)


def _llm(prompt: str) -> str:
    assert '9999' not in prompt
    assert '顺序提纲' not in prompt
    if '直接输出正文' in prompt:
        assert '1 |' in prompt and '说出真相' in prompt
        return _PROSE
    return _PROSE


def test_narration_plan_is_one_script_and_ignores_fake_timestamps():
    plan = build_narration_plan(_story(), _entries(), style='compact_recap', llm=_llm, target_duration=20)
    assert plan.plan_source == 'llm'
    assert plan.message == ''
    assert [segment.audio_mode for segment in plan.segments] == ['narration'] * len(plan.segments)
    assert '钥匙原来一直躺在抽屉里' in plan.script
    assert '转身离开了' in plan.script
    assert '雨停了' in plan.script
    assert plan.segments[0].start < 3
    assert plan.segments[-1].start > plan.segments[0].start
    assert all(segment.start < 30 for segment in plan.segments)
    assert plan.segments[0].end - plan.segments[0].start >= 1.5


def test_selected_beats_limit_footage_and_cold_open_reorders_it():
    beats = [
        StoryBeat(id='b1', role='setup', summary='开头他把秘密说出来', key_quote='秘密', start=0, end=10, start_row=0, end_row=2, importance=0.4),
        StoryBeat(id='b2', role='rising', summary='中间她离开了家', key_quote='离开', start=20, end=30, start_row=3, end_row=5, importance=0.5),
        StoryBeat(id='b3', role='climax', summary='最后雨停了他们重逢', key_quote='重逢', start=40, end=55, start_row=6, end_row=8, importance=0.95),
    ]
    story = StoryMap(logline='他从秘密讲到重逢。', beats=beats, duration_sec=55)
    entries = [
        {'start': 0, 'end': 3, 'text': '开头他说出了藏着的秘密。'},
        {'start': 3, 'end': 6, 'text': '那把钥匙一直在抽屉里。'},
        {'start': 6, 'end': 10, 'text': '谁也没有再提起这件事。'},
        {'start': 20, 'end': 23, 'text': '中间她决定离开这个家。'},
        {'start': 23, 'end': 26, 'text': '她没有吵架只是走了。'},
        {'start': 26, 'end': 30, 'text': '门在她身后关上了。'},
        {'start': 40, 'end': 45, 'text': '最后他们在车站重逢。'},
        {'start': 45, 'end': 50, 'text': '他道歉她没有说话。'},
        {'start': 50, 'end': 55, 'text': '火车开走的时候雨停了。'},
    ]
    prompts: list[str] = []

    def llm(prompt: str) -> str:
        prompts.append(prompt)
        return _PROSE

    def inside(segment, lo, hi) -> bool:
        return lo - 0.05 <= segment.start <= hi + 0.05 and lo - 0.05 <= segment.play_start <= hi + 0.05 and segment.end <= hi + 0.05 and segment.play_end <= hi + 0.05

    narrowed = build_narration_plan(
        story, entries, llm=llm, target_duration=20, order='chronological', beat_ids=['b1', 'b3'],
    )
    assert narrowed.segments
    assert all(inside(segment, 0, 10) or inside(segment, 40, 55) for segment in narrowed.segments)
    assert any(segment.start < 10 for segment in narrowed.segments)
    assert any(segment.start >= 40 for segment in narrowed.segments)
    assert prompts and all('离开这个家' not in prompt for prompt in prompts)
    assert any('藏着的秘密' in prompt or '抽屉' in prompt for prompt in prompts)
    assert any('雨停了' in prompt for prompt in prompts)

    prompts.clear()
    chronological = build_narration_plan(story, entries, llm=llm, target_duration=20, order='chronological')
    cold = build_narration_plan(story, entries, llm=llm, target_duration=20, order='cold_open')
    assert chronological.segments[0].start < 10
    assert cold.segments[0].start >= 40
    assert cold.segments[0].start > chronological.segments[0].start
    assert any(segment.start < cold.segments[0].start for segment in cold.segments[1:])


def test_narration_falls_back_when_the_model_does_not_write():
    plan = build_narration_plan(_story(), _entries(), style='casual', llm=lambda _prompt: '首先，用户要求我解释这段任务', target_duration=60)
    assert plan.plan_source == 'fallback'
    assert '不是成品解说' in plan.message
    assert plan.script == ''
    assert '这事，得从头讲' not in plan.script


def test_short_and_overlong_drafts_are_rewritten_to_the_target_length():
    from backend.services.studio.narration import spoken_bounds, spoken_len
    beats = [
        StoryBeat(id='b1', act='act1', role='setup', summary='开场', key_quote='误会', start=0, end=20, start_row=0, end_row=0, importance=0.5),
        StoryBeat(id='b2', act='act3', role='resolution', summary='和解', key_quote='和解', start=200, end=230, start_row=1, end_row=1, importance=0.8),
    ]
    story = StoryMap(logline='一个人从误会走到和解。', beats=beats, duration_sec=230, highlights=['b2'])
    entries = [
        {'start': 0, 'end': 8, 'text': '他们因为一句话起了误会。'},
        {'start': 200, 'end': 230, 'text': '很多年以后两个人终于和解。'},
    ]
    low, high = spoken_bounds(90)
    commentary = (
        '他们因为一句话起了误会，谁也没先把那句话收回去。这句话把两个人越推越远，中间隔了很久。'
        '谁也不肯先低头，误会就一直放在那里。很多年以后，他们才重新坐到一起。'
        '和解不是突然发生的，是那句话终于被说开了。从那一句误会开始，到很多年以后的和解，中间全是没人肯退的日子。'
        '两个人把当初的那句话再讲了一遍，误会才松下来。最后他们和解，不是忘掉那句话，是把它讲完了。'
        '后来他们又把误会的开头对齐，很多年以后的和解才算数。两个人都记得那句话是怎么出口的，也记得和解是谁先开口。'
        '误会停在那句话上，和解停在很多年以后的那一次见面。没有人改口，所以那句话一直是误会的起点。'
        '等他们把这句话讲完，很多年以后的和解才站得住。一句话造成的误会，要用把这句话说清楚来收场。'
        '他们没有跳过开头，先讲那句话怎么变成误会。再讲很多年以后，两个人为什么还能和解。'
    )
    calls = {'expand': 0, 'compress': 0, 'expand_prompt': ''}

    def llm(prompt: str) -> str:
        if '扩写成' in prompt or '改写成解说' in prompt:
            calls['expand'] += 1
            calls['expand_prompt'] = prompt
            return commentary
        if '压到' in prompt or '超过' in prompt:
            calls['compress'] += 1
            return commentary
        if '对照字幕' in prompt:
            return commentary
        return '太短了。'

    plan = build_narration_plan(story, entries, style='compact_recap', llm=llm, target_duration=90)
    assert plan.plan_source == 'llm'
    assert calls['expand'] >= 1
    assert '字幕：' in calls['expand_prompt'] and '误会' in calls['expand_prompt']
    assert spoken_len(plan.script) >= low
    assert spoken_len(plan.script) <= high
    assert plan.segments[0].start < 20
    assert plan.segments[0].end - plan.segments[0].start >= 8


def test_alignment_trims_extends_and_holds_without_overlap():
    trimmed = align_timeline([
        {'start': 0, 'end': 10, 'needed': 3, 'audio_mode': 'narration'},
        {'start': 20, 'end': 28, 'needed': 0, 'audio_mode': 'original'},
    ], 40)
    assert trimmed[0].play_end - trimmed[0].play_start == pytest.approx(3, abs=0.05)
    assert trimmed[0].pad == 0
    assert trimmed[0].duck == pytest.approx(0)
    assert trimmed[1].duck == pytest.approx(1)
    assert trimmed[1].output_duration == pytest.approx(8, abs=0.05)
    assert trimmed[1].timeline_start == pytest.approx(trimmed[0].output_duration)
    assert trimmed[0].play_end <= trimmed[1].play_start + 0.05
    wide = align_timeline([
        {'start': 0, 'end': 8, 'needed': 6, 'audio_mode': 'narration'},
        {'start': 10, 'end': 160, 'needed': 5, 'audio_mode': 'original'},
        {'start': 170, 'end': 178, 'needed': 6, 'audio_mode': 'narration'},
    ], 200)
    assert wide[1].duck == pytest.approx(1)
    assert wide[1].output_duration == pytest.approx(5, abs=0.15)
    assert sum(piece.output_duration for piece in wide) < 30

    extended = align_timeline([
        {'start': 0, 'end': 2, 'needed': 4, 'audio_mode': 'narration'},
    ], 10)
    assert extended[0].play_end == pytest.approx(4, abs=0.08)
    assert extended[0].speed == pytest.approx(1)
    assert extended[0].pad == 0

    held = align_timeline([
        {'start': 0, 'end': 2, 'needed': 5, 'audio_mode': 'mixed'},
    ], 2.2)
    assert held[0].speed <= 0.86
    assert held[0].pad > 0.5
    assert held[0].output_duration >= 4.8
    assert held[0].duck == pytest.approx(0)


def test_mix_graph_ducks_voice_and_places_it_on_the_timeline():
    pieces = [
        TimedPiece(0, 3, 1, 0.4, 3.4, 0, 0.0),
        TimedPiece(8, 12, 1, 0, 4, 3.4, 1),
    ]
    graph = compile_mix(pieces, has_source_audio=True, voice_inputs=[1, None])
    assert 'volume=0.00' in graph
    assert 'volume=0.15' not in graph
    assert 'volume=1.00' in graph or 'volume=1.0' in graph
    assert 'tpad=stop_mode=clone' in graph
    assert 'adelay=' in graph
    assert 'amix=inputs=2' in graph
    assert 'loudnorm=I=-14.0' in graph
    assert 'afade=t=in' in graph and 'afade=t=out' in graph
    assert 'gblur' not in graph
    blurred = compile_mix(pieces, has_source_audio=True, voice_inputs=[1, None], subtitle_band=(0.70, 0.20))
    assert f'gblur=sigma={BLUR_SIGMA}' in blurred
    assert 'split[vbase0]' in blurred and 'split[vbase1]' in blurred
    assert 'volume=0.00' in blurred
    assert blurred.count('gblur') == 2
    srt = render_srt([(0, 3.4, '他终于说出真相。'), (3.4, 7.4, '')])
    assert '他终于说出真相。' in srt
    assert srt.startswith('1\n')


def test_rate_and_missing_voice_and_missing_engine(tmp_path, monkeypatch):
    assert tts.rate_percent(1) == '+0%'
    assert tts.rate_percent(1.2) == '+20%'
    assert tts.rate_percent(0.8) == '-20%'
    with pytest.raises(UserFacingError, match='不支持这个配音声音'):
        tts.normalize_voice('made-up')
    real_import = __import__

    def guarded(name, *args, **kwargs):
        if name == 'edge_tts':
            raise ImportError('missing')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr('builtins.__import__', guarded)
    with pytest.raises(UserFacingError, match='没有安装配音组件'):
        tts.synthesize('你好', 'zh-CN-YunxiNeural', 1, tmp_path / 'line.mp3')


def test_ffmpeg_smoke_mixes_voice_over_ducked_picture(tmp_path):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('ffmpeg unavailable')
    video = tmp_path / 'source.mp4'
    voice = tmp_path / 'line.wav'
    subprocess.run([
        'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=320x180:r=30:d=8',
        '-f', 'lavfi', '-i', 'sine=f=220:d=8', '-shortest', '-y', str(video),
    ], check=True)
    subprocess.run([
        'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'sine=f=880:d=3', '-y', str(voice),
    ], check=True)
    pieces = [TimedPiece(1, 4, 1, 0.5, 3.5, 0, 0.15), TimedPiece(5, 8, 1, 0, 3, 3.5, 1)]
    output = tmp_path / 'cut.mp4'
    rendered = render_narrated_video(video, pieces, [voice, None], output, has_source_audio=True)
    assert f'gblur=sigma={BLUR_SIGMA}' in rendered['filtergraph']
    assert rendered['blur_message']
    assert rendered['blur_source'] in ('detected', 'fallback')
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-show_streams', '-of', 'json', str(output),
    ]))
    duration = float(probe['format']['duration'])
    assert duration == pytest.approx(6.5, abs=0.4)
    assert any(stream['codec_type'] == 'audio' for stream in probe['streams'])
    assert any(stream['codec_type'] == 'video' for stream in probe['streams'])


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv('AUTOCLIP_DATA_DIR', str(tmp_path))
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.api.v1.studio import router
    from backend.core import database
    from backend.models import Base
    from backend.models.project import Project, ProjectStatus
    from backend.services.studio import store
    from backend.services.studio.story_map import build_story_map

    root = store.directory('p1')
    root.mkdir(parents=True, exist_ok=True)
    raw = root / 'raw'
    raw.mkdir(exist_ok=True)
    (raw / 'input.mp4').write_bytes(b'video')
    (raw / 'input.srt').write_text(
        '1\n00:00:00,000 --> 00:00:02,200\n那天晚上他第一次说出真相。\n\n'
        '2\n00:00:02,400 --> 00:00:05,000\n原来钥匙一直在抽屉里。\n\n'
        '3\n00:00:05,400 --> 00:00:08,200\n她听完以后决定离开。\n\n'
        '4\n00:00:12,000 --> 00:00:22,000\n火车开走的时候雨停了。\n',
        encoding='utf-8',
    )
    story = build_story_map(_entries(), llm=_llm_story, window=__import__('backend.pipeline.clip_finder', fromlist=['WindowSize']).WindowSize(600, 20, 8000, 'test'))
    payload = story.model_dump()
    payload['status'] = 'completed'

    def seed(data):
        data['story_map'] = payload

    store.change('p1', seed)
    engine = create_engine('sqlite:///' + str(tmp_path / 'api.sqlite'), connect_args={'check_same_thread': False})
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    monkeypatch.setattr(database, 'SessionLocal', sessions)
    with sessions() as db:
        db.add(Project(id='p1', name='Narration', status=ProjectStatus.COMPLETED, video_path=str(raw / 'input.mp4')))
        db.commit()

    def get_db():
        with sessions() as db:
            yield db

    app = FastAPI()
    app.include_router(router, prefix='/studio')
    app.dependency_overrides[database.get_db] = get_db
    monkeypatch.setattr('backend.services.studio.intelligence._probe', lambda _path: {'duration': 30, 'width': 320, 'height': 180})
    monkeypatch.setattr('backend.services.studio.narration.default_llm', _llm)

    def fake_tts(text, voice, speed, dest: Path):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b'audio')
        return 1.5

    monkeypatch.setattr('backend.services.studio.narration.tts_synthesize', fake_tts)

    def fake_render(video, pieces, voice_paths, output, **kwargs):
        queued['kwargs'].append(kwargs)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b'fake-mp4')
        return {'path': str(output), 'filtergraph': 'loudnorm=I=-14.0'}

    monkeypatch.setattr('backend.services.studio.narration.render_narrated_video', fake_render)
    queued = {'plan': [], 'render': [], 'kwargs': []}

    def submit_plan(fn, *args, **kwargs):
        queued['plan'].append((fn, args))

    def submit_render(fn, *args, **kwargs):
        queued['render'].append((fn, args))

    monkeypatch.setattr('backend.services.studio.jobs.executor.submit', submit_plan)
    monkeypatch.setattr('backend.services.studio.jobs.render_executor.submit', submit_render)
    with TestClient(app) as client:
        yield client, queued
    engine.dispose()


def _llm_story(prompt: str) -> str:
    if '因果关系' in prompt:
        return json.dumps({'logline': '他说出真相，她离开，雨停时重逢。', 'characters': [{'name': '他', 'description': ''}], 'links': []}, ensure_ascii=False)
    beats = []
    if '说出真相' in prompt:
        beats.append({'summary': '他说出藏起的真相', 'key_quote': '说出真相', 'start_quote': '说出真相', 'end_quote': '抽屉里', 'role': 'setup', 'importance': 0.6})
    if '决定离开' in prompt:
        beats.append({'summary': '她决定离开', 'key_quote': '决定离开', 'start_quote': '决定离开', 'end_quote': '决定离开', 'role': 'climax', 'importance': 0.9})
    if '雨停' in prompt:
        beats.append({'summary': '车站重逢后雨停了', 'key_quote': '雨停了', 'start_quote': '雨停了', 'end_quote': '雨停了', 'role': 'resolution', 'importance': 0.7})
    return json.dumps({'beats': beats}, ensure_ascii=False)


def test_narration_api_edits_script_then_renders(api):
    client, queued = api
    assert client.get('/studio/p1/narration').json()['status'] == 'idle'
    started = client.post('/studio/p1/narration', json={
        'style': 'compact_recap', 'target_duration': 60, 'order': 'chronological',
        'voice': 'zh-CN-YunxiNeural', 'speed': 1,
    })
    assert started.status_code == 200, started.text
    assert started.json()['status'] == 'running'
    queued['plan'][0][0](*queued['plan'][0][1])
    plan = client.get('/studio/p1/narration').json()
    assert plan['status'] == 'completed'
    assert '钥匙原来一直躺在抽屉里' in plan['script']
    assert plan['segments'][1]['audio_mode'] == 'narration'
    kept = plan['segments'][1]['text']
    edited = client.put('/studio/p1/narration', json={'segments': [
        {'id': plan['segments'][1]['id'], 'text': kept, 'audio_mode': 'original'},
        {'id': plan['segments'][0]['id'], 'text': '先听这个结果，真相其实早就在抽屉里。', 'audio_mode': 'narration'},
        {'id': plan['segments'][2]['id'], 'text': '所以多年以后，雨停了他们才见面。', 'audio_mode': 'narration'},
    ]})
    assert edited.status_code == 200, edited.text
    body = edited.json()
    assert body['segments'][0]['audio_mode'] == 'original'
    assert body['segments'][0]['text'] == kept
    restored = client.put('/studio/p1/narration', json={'segments': [
        {'id': body['segments'][0]['id'], 'text': body['segments'][0]['text'], 'audio_mode': 'narration'},
        {'id': body['segments'][1]['id'], 'text': body['segments'][1]['text'], 'audio_mode': 'narration'},
        {'id': body['segments'][2]['id'], 'text': body['segments'][2]['text'], 'audio_mode': 'narration'},
    ]})
    assert restored.status_code == 200, restored.text
    back = restored.json()
    assert back['segments'][0]['audio_mode'] == 'narration'
    assert back['segments'][0]['text'] == kept
    assert kept in back['script']
    assert body['segments'][1]['text'].startswith('先听这个结果')
    assert body['script'].startswith('先听这个结果')
    rendered = client.post('/studio/p1/narration/render')
    assert rendered.status_code == 200, rendered.text
    queued['render'][0][0](*queued['render'][0][1])
    done = client.get('/studio/p1/narration').json()
    assert done['status'] == 'rendered'
    assert done['has_video'] is True
    assert done['blur_subtitles'] is True
    assert queued['kwargs'][0]['subtitle_blur'] is True
    spoken = next(segment for segment in done['segments'] if segment['audio_mode'] == 'narration' and segment['text'])
    assert spoken['has_audio'] is True
    video = client.get('/studio/p1/narration/video')
    assert video.status_code == 200
    assert video.content == b'fake-mp4'
    audio = client.get(f"/studio/p1/narration/audio/{spoken['id']}")
    assert audio.status_code == 200
    assert client.get('/studio/p1/narration/subtitles.srt').status_code == 200
    same = [{'id': segment['id'], 'text': segment['text'], 'audio_mode': segment['audio_mode']} for segment in done['segments']]
    blurred_off = client.put('/studio/p1/narration', json={
        'segments': same, 'blur_subtitles': False, 'blur_custom': True, 'blur_top': 0.42, 'blur_height': 0.12,
    })
    assert blurred_off.status_code == 200, blurred_off.text
    saved = blurred_off.json()
    assert saved['blur_subtitles'] is False
    assert saved['blur_top'] == pytest.approx(0.42, abs=0.02)
    assert next(segment for segment in saved['segments'] if segment['id'] == spoken['id'])['has_audio'] is True
    again = client.post('/studio/p1/narration/render')
    assert again.status_code == 200, again.text
    queued['render'][-1][0](*queued['render'][-1][1])
    assert queued['kwargs'][-1]['subtitle_blur'] is False
    edited_words = [{**segment, 'text': '这句话改过了。' if segment['id'] == spoken['id'] else segment['text']} for segment in same]
    cleared = client.put('/studio/p1/narration', json={'segments': edited_words})
    assert cleared.status_code == 200, cleared.text
    assert next(segment for segment in cleared.json()['segments'] if segment['text'] == '这句话改过了。')['has_audio'] is False
    rejected = client.post('/studio/p1/narration', json={'style': 'custom', 'target_duration': 60, 'order': 'chronological', 'voice': 'zh-CN-YunxiNeural', 'speed': 1})
    assert rejected.status_code == 422


def test_story_cut_prepares_subtitles_without_clip_generation(tmp_path, monkeypatch):
    monkeypatch.setenv('AUTOCLIP_DATA_DIR', str(tmp_path))
    from backend.services.studio import jobs as studio_jobs  # loads the job facade before pipeline
    from backend.services.studio import store
    from backend.services.studio.jobs_parts import pipeline
    from backend.services.studio.models import ImportOptions

    assert studio_jobs.mark_project
    root = store.directory('story1')
    raw = root / 'raw'
    raw.mkdir(parents=True)
    (raw / 'input.mp4').write_bytes(b'video')
    store.write('story1', {
        'analysis': {'status': 'running', 'phase': 'screening', 'run_id': 'run'},
        'generation': {'auto_start': False, 'status': 'screening'},
    })
    calls = {'transcribe': 0, 'recommend': 0}

    def transcribe(video, output_path=None, **kwargs):
        calls['transcribe'] += 1
        mid = store.read('story1')
        calls['while_preparing'] = (
            mid['analysis'].get('message'),
            mid['analysis'].get('story_cut'),
            (mid.get('generation') or {}).get('story_cut'),
        )
        Path(output_path).write_text('1\n00:00:00,000 --> 00:00:02,000\n他说出真相。\n', encoding='utf-8')
        return Path(output_path)

    monkeypatch.setattr('backend.utils.speech_parts.routing.generate_subtitle_for_video', transcribe)
    monkeypatch.setattr('backend.services.studio.readiness.require_transcription', lambda **kwargs: None)
    marked = []
    monkeypatch.setattr('backend.services.studio.jobs.mark_project', lambda *args, **kwargs: marked.append((args, kwargs)))
    monkeypatch.setattr('backend.services.studio.planning.recommend', lambda *args, **kwargs: calls.__setitem__('recommend', calls['recommend'] + 1))
    submitted = []
    monkeypatch.setattr(
        'backend.services.studio.jobs.executor.submit',
        lambda fn, *args, **kwargs: submitted.append(getattr(fn, '__name__', '')) or None,
    )
    pipeline._inspect('story1', ImportOptions(story_cut=True, auto_start=False), None, None)
    saved = store.read('story1')
    assert calls['transcribe'] == 1
    assert calls['recommend'] == 0
    assert calls['while_preparing'] == ('正在生成字幕', True, True)
    assert saved['analysis']['status'] == 'completed'
    assert saved['analysis']['story_cut'] is True
    assert saved['generation']['auto_start'] is False
    assert saved['generation']['story_cut'] is True
    assert (raw / 'input.srt').is_file()
    assert any(kwargs.get('import_staging') is False for _args, kwargs in marked)
    assert submitted == ['run_story_map_job']
    assert saved['story_map']['status'] == 'running'

    calls['transcribe'] = 0
    pipeline._prepare_story_subtitles('story1')
    assert calls['transcribe'] == 0

    from backend.services.studio.models import import_project_data
    created = import_project_data('故事', ImportOptions(story_cut=True, auto_start=False))
    assert created.settings['smart_import']['story_cut'] is True
    assert created.settings['import_staging'] is False


def test_failed_story_cut_records_the_error_and_does_not_invent_a_plan(tmp_path, monkeypatch):
    monkeypatch.setenv('AUTOCLIP_DATA_DIR', str(tmp_path))
    from backend.services.studio import jobs as studio_jobs  # loads the job facade before pipeline
    from backend.services.studio import store
    from backend.services.studio.jobs_parts import pipeline
    from backend.services.studio.models import ImportOptions

    assert studio_jobs.mark_project
    root = store.directory('story-fail')
    raw = root / 'raw'
    raw.mkdir(parents=True)
    (raw / 'input.mp4').write_bytes(b'video')
    store.write('story-fail', {
        'analysis': {'status': 'running', 'phase': 'screening', 'run_id': 'run'},
        'generation': {'auto_start': False, 'status': 'screening', 'story_cut': True},
    })

    def transcribe(*_args, **_kwargs):
        raise RuntimeError('转写没有完成')

    monkeypatch.setattr('backend.utils.speech_parts.routing.generate_subtitle_for_video', transcribe)
    monkeypatch.setattr('backend.services.studio.readiness.require_transcription', lambda **kwargs: None)
    marked = []
    monkeypatch.setattr('backend.services.studio.jobs.mark_project', lambda *args, **kwargs: marked.append(kwargs))
    monkeypatch.setattr('backend.services.studio.jobs.capture_studio_exception', lambda *args, **kwargs: None)
    pipeline._inspect('story-fail', ImportOptions(story_cut=True, auto_start=False), None, None)
    saved = store.read('story-fail')
    assert saved['analysis']['status'] == 'failed'
    assert saved['analysis']['status'] != 'awaiting_confirmation'
    assert saved['analysis']['error']
    assert not saved.get('plan')
    assert any(item.get('import_staging') is False for item in marked)
    # 99dfcd4c wrote this config and never cleared import_staging. Retry must still be a story cut.
    old_save = {'auto_start': False, 'story_cut': True, 'platforms': ['douyin']}
    restored = ImportOptions.model_validate(old_save)
    assert restored.story_cut is True and restored.auto_start is False


def test_dialogue_stitch_is_rewritten_and_the_opening_stays_on_its_footage():
    from backend.pipeline.editorial_v2.discourse_rules import to_simplified_zh
    from backend.services.studio.narration import spoken_bounds, spoken_len, subtitle_overlap
    assert to_simplified_zh('介紹老爺子战鬥滾洩漏聯繫') == '介绍老爷子战斗滚泄漏联系'
    lines = [
        (0.0, 4.0, '她被人砸晕在地上'),
        (4.0, 8.0, '我刚不是死了吗'),
        (8.0, 14.0, '魂穿到乡下过了十八年'),
        (14.0, 18.0, '母亲已经去世了'),
        (40.0, 46.0, '摇摇非要去那所学校'),
        (46.0, 54.0, '密码居然是她自己设计的'),
    ]
    entries = [{'start': start, 'end': end, 'text': text} for start, end, text in lines]
    beats = [
        StoryBeat(id='b9', act='act2', role='climax', summary='揭示密码', key_quote='密码居然是她自己设计的', start=46, end=54, start_row=5, end_row=5, importance=0.9),
    ]
    story = StoryMap(logline='揭示主角身份', beats=beats, duration_sec=54, highlights=['b9'])
    source = ''.join(text for _s, _e, text in lines)
    stitch = '。'.join(text for _s, _e, text in lines) + '。'
    assert subtitle_overlap(stitch, source) >= 0.62
    commentary = (
        '她是被人砸晕后醒过来的，才发现自己已经死过一回，魂落在一个乡下女孩身上，母亲也不在了。'
        '这个女孩叫摇摇，她后来执意要去那所学校。等密码被打开，大家才知道那是她自己做的。'
    )
    assert subtitle_overlap(commentary, source) < 0.62
    low, high = spoken_bounds(20)
    assert low <= spoken_len(commentary) <= high or spoken_len(commentary) > 0

    def llm(prompt: str) -> str:
        if '直接输出正文' in prompt:
            assert '她被人砸晕在地上' in prompt
            assert '1 | 0.0-4.0' in prompt
            assert '顺序提纲' not in prompt
            return stitch + '介紹老爺子战鬥滾洩漏聯繫'
        if '对照字幕' in prompt or '改写成解说' in prompt or '压到' in prompt or '扩写成' in prompt:
            return commentary
        return commentary

    plan = build_narration_plan(story, entries, style='compact_recap', llm=llm, target_duration=20, language='zh')
    assert plan.plan_source == 'llm'
    assert '砸晕' in plan.script and '摇摇' in plan.script and '自己做的' in plan.script
    assert '介紹' not in plan.script and '老爺' not in plan.script and '战鬥' not in plan.script
    assert '滾' not in plan.script and '洩' not in plan.script and '聯繫' not in plan.script
    assert plan.segments[0].start < 1
    password = next(segment for segment in plan.segments if '密码' in segment.text or '自己做的' in segment.text)
    assert password.start >= 40
    assert password.end - password.start >= min(8.0, spoken_len(password.text) / 4.0)


def test_vague_synopsis_is_rewritten_and_picture_moves_forward():
    from backend.pipeline.editorial_v2.discourse_rules import to_simplified_zh
    from backend.services.studio.narration import _align_segments
    assert to_simplified_zh('荣譽') == '荣誉'
    lines = [
        (0.0, 4.0, '她被人砸晕在地上'),
        (4.0, 8.0, '我刚不是死了吗'),
        (8.0, 14.0, '魂穿到乡下过了十八年'),
        (14.0, 18.0, '母亲已经去世了'),
        (40.0, 48.0, '摇摇非要去那所学校'),
        (48.0, 56.0, '姐姐死活不答应'),
        (80.0, 90.0, '她把答案写成了2B'),
        (110.0, 120.0, '这组密码本就是我设计出来的'),
        (120.0, 130.0, '荣家和季家根本没有关系'),
    ]
    entries = [{'start': start, 'end': end, 'text': text} for start, end, text in lines]
    beats = [StoryBeat(id='b1', act='act2', role='climax', summary='后期', key_quote='密码', start=110, end=120, start_row=7, end_row=7, importance=0.9)]
    story = StoryMap(logline='后期', beats=beats, duration_sec=130, highlights=['b1'])
    vague = (
        '荣誉是一名从乡下回来的大小姐，因母亲病逝而被迫来到城市生活。'
        '她的表现引起了季家的注意。随着选校的临近，荣誉的未来似乎开始出现转机，'
        '她也逐渐意识到，自己或许真的能够改变命运。'
    )
    concrete = (
        '她被人砸晕，醒来的第一句是自己刚死过。魂穿进一个在乡下过了十八年的女孩，母亲已经不在了。'
        '女孩叫摇摇，她非要去那所学校，姐姐却死活不答应。考试时她把答案写成2B。'
        '后来那组密码被打开，原话就是她自己设计的，荣家和季家也并没有关系。'
    )
    seen = {'rewrite': ''}

    def llm(prompt: str) -> str:
        if '扩写成' in prompt:
            seen['rewrite'] = prompt
            return concrete
        if '改写成解说' in prompt:
            seen['rewrite'] = prompt
            return concrete
        if '对照字幕' in prompt:
            return concrete
        if '标出它讲的是哪几行' in prompt:
            return '1 1-4\n2 5-6\n3 7-9'
        return vague

    plan = build_narration_plan(story, entries, style='compact_recap', llm=llm, target_duration=20, language='zh')
    assert '字幕：' in seen['rewrite'] and '砸晕' in seen['rewrite']
    assert plan.plan_source == 'llm'
    assert '砸晕' in plan.script and '魂穿' in plan.script and '设计' in plan.script
    assert '似乎' not in plan.script and '逐渐意识到' not in plan.script and '改变命运' not in plan.script
    assert '譽' not in plan.script
    assert plan.segments[0].start < 1
    assert plan.segments[-1].start > plan.segments[0].start
    assert len({segment.beat_id for segment in plan.segments}) > 1
    for segment in plan.segments:
        assert segment.end - segment.start >= 1.5

    class Row:
        def __init__(self, start, end, text):
            self.start, self.end, self.text = start, end, text

    vague_rows = [Row(index * 30, index * 30 + 8, f'无关字幕{index}') for index in range(12)]
    spread = _align_segments('开头发生了一件事。中间又起了冲突。最后才说出结果。', vague_rows)
    assert spread[0].start < spread[-1].start
    assert len({segment.beat_id for segment in spread}) == 3


def test_repeated_and_invented_lines_are_rejected():
    from backend.services.studio.narration import _commentary_problems, _parse_ranges, _sentences
    source = '她被人砸晕。我刚不是死了吗。魂穿到乡下。摇摇要去学校。密码是她设计的。荣家和季家没有关系。'
    wedding = (
        '婚礼进行到一半，新娘把戒指当众扔了回去。她不是来结婚的，她是来还债的。'
        '她不是为了爱情而来，而是为了还债。她不是来结婚的，她是来还债的。'
    )
    problems = _commentary_problems(wedding, source, 80, 200, rows=None)
    assert any('别的故事' in item or '反复' in item or '对不上字幕' in item for item in problems)
    quoted = '她冷静地解释：“我刚不是死了吗？”她转身离开。'
    pieces = _sentences(quoted)
    assert len(pieces) == 1
    assert '我刚不是死了吗？' in pieces[0]
    assert not pieces[0].startswith('”')
    early = _parse_ranges('1 1-2\n2 3-4\n3 5-6\n4 7-8', 4, 40)
    assert early is None


def test_empty_fallback_is_retried_inside_the_job(tmp_path, monkeypatch):
    monkeypatch.setenv('AUTOCLIP_DATA_DIR', str(tmp_path))
    from backend.services.studio import store
    from backend.services.studio.narration import NarrationPlan, NarrationSegment, run_narration_job
    story = StoryMap(
        logline='她醒来。',
        beats=[StoryBeat(id='b1', act='act1', role='setup', summary='醒来', key_quote='醒来', start=0, end=4, start_row=0, end_row=0, importance=0.5)],
        duration_sec=4,
    ).model_dump()
    story['status'] = 'completed'
    request = {'style': 'compact_recap', 'target_duration': 90, 'order': 'chronological', 'voice': 'zh-CN-YunxiNeural', 'speed': 1}
    calls = {'n': 0}

    def recover(*_args, **_kwargs):
        calls['n'] += 1
        if calls['n'] == 1:
            return NarrationPlan(plan_source='fallback', script='', message='解说模型没有写成可用的口播。这不是成品解说，请再生成一次。')
        return NarrationPlan(
            plan_source='llm', script='她被人砸晕后醒来。',
            segments=[NarrationSegment(id='n1', beat_id='r0', audio_mode='narration', text='她被人砸晕后醒来。', start=0, end=4, start_row=0, end_row=0)],
        )

    monkeypatch.setattr('backend.services.studio.narration.load_entries', lambda _project_id: [{'start': 0, 'end': 2, 'text': '她醒来'}])
    monkeypatch.setattr('backend.services.studio.narration.build_narration_plan', recover)
    monkeypatch.setattr('backend.services.studio.narration._source_duration', lambda _project_id: 30)
    store.directory('retry-ok').mkdir(parents=True)
    store.write('retry-ok', {'story_map': story})
    run_narration_job('retry-ok', 'run', request)
    saved = store.read('retry-ok')['narration']
    assert calls['n'] == 2
    assert saved['status'] == 'completed'
    assert '砸晕' in saved['script']

    calls['n'] = 0

    def always_empty(*_args, **_kwargs):
        calls['n'] += 1
        return NarrationPlan(plan_source='fallback', script='', message='解说模型没有写成可用的口播。这不是成品解说，请再生成一次。')

    monkeypatch.setattr('backend.services.studio.narration.build_narration_plan', always_empty)
    store.directory('retry-fail').mkdir(parents=True)
    store.write('retry-fail', {'story_map': story})
    run_narration_job('retry-fail', 'run2', request)
    failed = store.read('retry-fail')['narration']
    assert calls['n'] == 2
    assert failed['status'] == 'failed'
    assert not failed.get('script')
    assert not failed.get('segments')

    kept_segment = NarrationSegment(
        id='n1', beat_id='r0', audio_mode='narration', text='她上次把故事讲完了。', start=0, end=4, start_row=0, end_row=0,
    )
    store.directory('retry-keep').mkdir(parents=True)
    store.write('retry-keep', {
        'story_map': story,
        'narration': {
            'status': 'running',
            'run_id': 'run3',
            '_kept_script': '她上次把故事讲完了。',
            '_kept_segments': [kept_segment.model_dump()],
        },
    })
    run_narration_job('retry-keep', 'run3', request)
    kept = store.read('retry-keep')['narration']
    assert kept['status'] == 'completed'
    assert '她上次把故事讲完了' in kept['script']
    assert kept['quality_warning'] is True
    assert '提纲分析' in kept['message']

    def explode(*_args, **_kwargs):
        raise RuntimeError('model down')

    monkeypatch.setattr('backend.services.studio.narration.build_narration_plan', explode)
    store.directory('retry-error').mkdir(parents=True)
    store.write('retry-error', {
        'story_map': story,
        'narration': {
            'status': 'running',
            'run_id': 'run4',
            '_kept_script': '她上次把故事讲完了。',
            '_kept_segments': [kept_segment.model_dump()],
            '_kept_video_rel': 'narration/rough.mp4',
            '_kept_srt_rel': 'narration/narration.srt',
            '_kept_draft_id': 'draft-keep',
        },
    })
    run_narration_job('retry-error', 'run4', request)
    survived = store.read('retry-error')['narration']
    assert survived['status'] == 'rendered'
    assert '她上次把故事讲完了' in survived['script']
    assert '已保留上一次的解说' in survived['message']
    assert survived['segments']
    assert survived['video_rel'] == 'narration/rough.mp4'
    assert survived['draft_id'] == 'draft-keep'
    assert survived['srt_rel'] == 'narration/narration.srt'


def test_narration_accepts_a_long_selection_and_a_deleted_segment(tmp_path, monkeypatch):
    monkeypatch.setenv('AUTOCLIP_DATA_DIR', str(tmp_path))
    from backend.services.studio import store
    from backend.services.studio.narration import (
        NarrationRequest, NarrationSegment, NarrationUpdate, NarrationSegmentUpdate,
        beats_for_narration, update_narration,
    )
    beats = [
        StoryBeat(id=f'b{index}', role='rising', summary=f'第{index}段', key_quote=f'第{index}句', start=index, end=index + 1, start_row=index, end_row=index, importance=0.4)
        for index in range(31)
    ]
    story = StoryMap(logline='一段长故事。', beats=beats, duration_sec=31)
    chosen = beats_for_narration(story, 'custom', [beat.id for beat in beats])
    assert [beat.id for beat in chosen] == [beat.id for beat in beats]
    NarrationRequest(
        style='compact_recap', target_duration=90, order='custom',
        beat_ids=[beat.id for beat in beats], voice='zh-CN-YunxiNeural', speed=1,
    )
    segments = [
        NarrationSegment(id='n1', beat_id='b0', audio_mode='narration', text='第一句。', start=0, end=2, start_row=0, end_row=0),
        NarrationSegment(id='n2', beat_id='b1', audio_mode='mixed', text='第二句。', start=2, end=4, start_row=1, end_row=1),
    ]
    assert beats_for_narration(story, 'chronological', []) == []
    store.directory('edit-cut').mkdir(parents=True)
    store.write('edit-cut', {
        'narration': {
            'status': 'completed',
            'script': '第一句。\n第二句。',
            'segments': [segment.model_dump() for segment in segments],
            'voice': 'zh-CN-YunxiNeural',
            'speed': 1,
        },
    })
    from backend.services.studio.narration import public_narration
    shown = public_narration(store.read('edit-cut')['narration'])
    assert shown['segments'][1]['audio_mode'] == 'narration'
    updated = update_narration('edit-cut', NarrationUpdate(segments=[
        NarrationSegmentUpdate(id='n1', text='第一句。', audio_mode='narration'),
    ]))
    assert [segment['id'] for segment in updated['segments']] == ['n1']
    assert updated['segments'][0]['text'] == '第一句。'
    with pytest.raises(UserFacingError):
        update_narration('edit-cut', NarrationUpdate(segments=[
            NarrationSegmentUpdate(id='n1', text='第一句。', audio_mode='narration'),
            NarrationSegmentUpdate(id='n9', text='不存在。', audio_mode='narration'),
        ]))


def test_voice_change_keeps_the_script_and_rerender_reuses_one_draft(tmp_path, monkeypatch):
    monkeypatch.setenv('AUTOCLIP_DATA_DIR', str(tmp_path))
    from backend.services.studio import store
    from backend.services.studio.narration import NarrationPlan, NarrationSegment, _apply_voice, _save_picture_draft

    spoken = NarrationSegment(
        id='n1', beat_id='b0', audio_mode='narration', text='她把故事讲完了。',
        start=0, end=4, start_row=0, end_row=0,
        audio_rel='narration/audio/n1.mp3', audio_duration=2,
    )
    plan = NarrationPlan(
        status='ready', script='她把故事讲完了。', segments=[spoken],
        voice='zh-CN-YunxiNeural', speed=1, video_rel='narration/rough.mp4', title='解说粗剪',
    )
    changed = _apply_voice(plan, 'zh-CN-XiaoxiaoNeural', 1.1)
    assert changed.script == '她把故事讲完了。'
    assert changed.segments[0].text == '她把故事讲完了。'
    assert changed.voice == 'zh-CN-XiaoxiaoNeural'
    assert changed.speed == pytest.approx(1.1)
    assert changed.segments[0].audio_rel == ''
    assert changed.video_rel == ''
    untouched = _apply_voice(plan, 'zh-CN-YunxiNeural', 1)
    assert untouched.segments[0].audio_rel == 'narration/audio/n1.mp3'

    monkeypatch.setattr('backend.services.studio.intelligence._probe', lambda _video: {'duration': 20})
    project = 'draft-cut'
    store.directory(project).mkdir(parents=True)
    (store.directory(project) / 'raw').mkdir()
    video = store.directory(project) / 'raw' / 'input.mp4'
    video.write_bytes(b'video')
    first = _save_picture_draft(project, plan, video)
    state = store.read(project)
    extra = {**state['drafts'][0], 'id': 'extra-narration', 'revision': 1}
    manual = {**state['drafts'][0], 'id': 'manual-cut', 'origin': 'manual', 'revision': 1}
    state['drafts'].extend([extra, manual])
    store.write(project, state)
    plan.draft_id = first
    second = _save_picture_draft(project, plan, video)
    drafts = store.read(project)['drafts']
    narration = [item for item in drafts if item.get('origin') == 'narration']
    assert second == first
    assert [item['id'] for item in narration] == [first]
    assert narration[0]['revision'] == 2
    assert any(item['id'] == 'manual-cut' and item['origin'] == 'manual' for item in drafts)


def test_tts_retries_a_dropped_connection_before_failing():
    from backend.services.studio.tts import _call_with_retries
    calls = {'n': 0}

    def flaky():
        calls['n'] += 1
        if calls['n'] < 3:
            raise ConnectionError('closed')

    _call_with_retries(flaky)
    assert calls['n'] == 3

    def always():
        raise ConnectionError('closed')

    with pytest.raises(UserFacingError, match='配音服务暂时连不上'):
        _call_with_retries(always)


def test_preview_failure_keeps_an_intact_plan(monkeypatch):
    from backend.services.studio import narration as narration_mod
    from backend.services.studio.narration import NarrationPlan, NarrationSegment
    plan = NarrationPlan(
        status='synthesizing',
        script='她把故事讲完了。',
        voice='zh-CN-XiaoxiaoNeural',
        speed=1.2,
        video_rel='narration/rough.mp4',
        draft_id='draft-1',
        segments=[NarrationSegment(
            id='n1', beat_id='b0', audio_mode='narration', text='她把故事讲完了。', start=0, end=4,
        )],
    )
    saved: dict = {}
    monkeypatch.setattr(narration_mod, '_scrub_loaded', lambda _pid, item: item)
    monkeypatch.setattr(narration_mod, '_load_plan', lambda _pid: plan)
    monkeypatch.setattr(narration_mod, '_safe_plan', lambda _pid: plan)
    def explode(*_args, **_kwargs):
        raise UserFacingError('配音服务暂时连不上，请检查网络后重试')

    monkeypatch.setattr(narration_mod, '_synthesize_plan', explode)
    monkeypatch.setattr(narration_mod, '_save', lambda _pid, item, **_kwargs: saved.setdefault('plan', item))
    narration_mod.run_synthesize_job('p', 'run')
    kept = saved['plan']
    assert kept.status == 'rendered'
    assert kept.video_rel == 'narration/rough.mp4'
    assert kept.draft_id == 'draft-1'
    assert kept.voice == 'zh-CN-XiaoxiaoNeural'
    assert kept.segments[0].text == '她把故事讲完了。'
    assert '配音服务暂时连不上' in kept.error


def _until(sentence: str, count: int) -> str:
    from backend.services.studio.narration import spoken_len
    parts: list[str] = []
    number = 0
    while spoken_len(''.join(parts)) < count:
        number += 1
        parts.append(sentence.format(n=number))
        if number > 80:
            break
    return ''.join(parts)


def test_soft_checks_keep_a_usable_plan_and_empty_output_still_fails():
    from backend.services.studio.narration import (
        NARRATION_LLM_TIMEOUT_SEC,
        _ask_llm,
        narration_token_cap,
        spoken_bounds,
        spoken_len,
        subtitle_overlap,
    )
    from backend.core.llm_providers_parts.http_and_guards import current_llm_call_timeout

    low, high = spoken_bounds(90, 1.2)
    assert (low, high) == (421, 508)
    entries = [
        {'start': i * 4, 'end': i * 4 + 3, 'text': '甲乙丙丁戊己庚辛壬癸'}
        for i in range(4)
    ] + [
        {'start': 40, 'end': 48, 'text': '密码是她自己设计的'},
        {'start': 48, 'end': 56, 'text': '两家并没有关系'},
    ]
    beats = [StoryBeat(
        id='b1', act='act2', role='climax', summary='密码', key_quote='密码',
        start=40, end=56, start_row=4, end_row=5, importance=0.8,
    )]
    story = StoryMap(logline='后来才对上密码。', beats=beats, duration_sec=56)
    leads = ('清晨', '午后', '夜里', '雨停后', '离开后', '重逢时', '开门后', '回头时', '坐下来', '站起来', '写完后', '听完后')
    tails = ('密码是她自己设计的', '两家并没有关系', '她把数字重新核对了一遍', '旧说法因此散掉了', '这件事终于对上了')
    varied = []
    for index, lead in enumerate(leads):
        for tail in tails:
            varied.append(f'{lead}她又查了一遍，结论是{tail}，第{index + 1}处笔记这样写。')
    short_parts: list[str] = []
    for sentence in varied:
        if spoken_len(''.join(short_parts)) >= low - 15:
            break
        short_parts.append(sentence)
    while short_parts and spoken_len(''.join(short_parts)) >= low:
        short_parts.pop()
    short = ''.join(short_parts)
    assert low - 80 <= spoken_len(short) < low
    long = ''.join(varied)
    while spoken_len(long) < 868:
        long += f'另外一次核对仍然说明密码是她自己设计的，两家并没有关系，补充第{spoken_len(long)}字。'
    assert spoken_len(long) >= 868
    line = '密码被打开以后，大家才知道那是她自己做的，两家也并没有关系。'
    repeated = line + line + ''.join(varied[:6])

    def plan_for(text: str):
        calls = {'n': 0}

        def llm(_prompt: str) -> str:
            calls['n'] += 1
            return text

        plan = build_narration_plan(story, entries, llm=llm, target_duration=90, speed=1.2, language='zh')
        return plan, calls['n']

    saved, calls = plan_for(short)
    assert calls <= 6
    assert saved.plan_source == 'llm'
    assert saved.quality_warning is True
    assert saved.status == 'completed'
    assert '没完全达标' in saved.message
    assert '只有' in saved.message or '漏了开头' in saved.message
    assert saved.script.strip()
    assert saved.segments and saved.segments[0].text.strip()
    assert spoken_len(saved.script) >= int(low * 0.3)

    saved, calls = plan_for(long)
    assert calls <= 6
    assert saved.plan_source == 'llm'
    assert saved.quality_warning is True
    assert '没完全达标' in saved.message
    assert spoken_len(saved.script) <= high
    assert spoken_len(saved.script) >= int(low * 0.3)
    assert saved.segments and all(segment.text.strip() for segment in saved.segments)

    saved, calls = plan_for(repeated)
    assert calls <= 6
    assert saved.plan_source == 'llm'
    assert saved.quality_warning is True
    assert '没完全达标' in saved.message
    assert saved.script.count('大家才知道那是她自己做的') == 1
    assert saved.script.strip()
    assert saved.segments

    empty = build_narration_plan(story, entries, llm=lambda _prompt: '', target_duration=90, speed=1.2)
    assert empty.plan_source == 'fallback'
    assert empty.quality_warning is False
    assert empty.script == ''
    assert '解说模型没有写成可用的口播。这不是成品解说，请再生成一次。' in empty.message

    copied = '。'.join(item['text'] for item in entries) + '。'
    assert subtitle_overlap(copied, '\n'.join(item['text'] for item in entries)) > 0.90
    copied_plan = build_narration_plan(story, entries, llm=lambda _prompt: copied, target_duration=90, speed=1.2)
    assert copied_plan.plan_source == 'fallback'
    assert '不是成品解说' in copied_plan.message

    seen: dict = {}

    def fake_default(prompt: str, **kwargs):
        seen['kwargs'] = kwargs
        seen['timeout'] = current_llm_call_timeout()
        return 'ok'

    from backend.services.studio import narration as narration_mod
    original_llm = narration_mod.default_llm
    narration_mod.default_llm = fake_default
    try:
        assert _ask_llm(narration_mod.default_llm, 'hi', high=508) == 'ok'
    finally:
        narration_mod.default_llm = original_llm
    assert seen['kwargs']['max_tokens'] == narration_token_cap(508) == 508 * 3
    assert seen['kwargs']['max_retries'] == 0
    assert seen['timeout'] == NARRATION_LLM_TIMEOUT_SEC
    assert NARRATION_LLM_TIMEOUT_SEC <= 180


def test_stage_directions_near_duplicates_and_roleplay_stay_out_of_the_script():
    from backend.services.studio.narration import _prepare_draft, _trim_to_high, spoken_len
    raw = (
        '她被人砸晕后醒了过来。'
        '*轻轻拍了拍手，眼神中带着一丝慈爱和威严*'
        '哎呀，小丫头，我这当太奶奶的早就知道了。'
        '（轻轻叹了口气）'
        '【镜头推近】'
        '密码是她自己设计的。'
    )
    cleaned, notes, _outline, _labels, _junk = _prepare_draft(raw, 800)
    assert '*' not in cleaned and '＊' not in cleaned
    assert '轻轻拍' not in cleaned and '镜头推近' not in cleaned and '轻轻叹' not in cleaned
    assert '砸晕' in cleaned and '密码是她自己设计的' in cleaned
    assert any('动作' in note for note in notes)
    near = '你要是想吃鱼，我这就给你挑挑刺，不许哭鼻子啊。你要是想吃鱼，我这就给你挑挑刺，不许哭鼻子。'
    deduped, _notes, _outline, _labels, _junk = _prepare_draft(near, 800)
    assert deduped.count('挑挑刺') == 1
    long = '开头这一句必须留下。中间这句也可以留着。最后这一句就从结尾丢掉。'
    trimmed = _trim_to_high(long, spoken_len('开头这一句必须留下。') + 4)
    assert trimmed.startswith('开头这一句必须留下。')
    assert '丢掉' not in trimmed
    assert not trimmed.endswith('留')

    entries = [
        {'start': 0, 'end': 3, 'text': '甲乙丙丁戊己庚辛'},
        {'start': 40, 'end': 48, 'text': '密码是她自己设计的'},
        {'start': 48, 'end': 56, 'text': '两家并没有关系'},
    ]
    beats = [StoryBeat(
        id='b1', act='act2', role='climax', summary='密码', key_quote='密码',
        start=40, end=56, start_row=1, end_row=2, importance=0.8,
    )]
    story = StoryMap(logline='后来才对上密码。', beats=beats, duration_sec=56)
    third = (
        '她被人砸晕后醒了过来，醒来才去核对那组密码。'
        '核对到一半，她发现密码是她自己设计的。'
        '再往下查，两家并没有关系，之前的说法就散了。'
        '她把这件事按顺序讲完，没有跳过密码是怎么来的。'
    )
    role = (
        '哎呀，小丫头，我这当太奶奶的告诉你，老娘早就知道了。'
        '*轻轻拍了拍手，眼神中带着一丝慈爱和威严*'
        '我这老太婆看着你，你要是想吃鱼，我这就给你挑挑刺，不许哭鼻子啊。'
        '我这当太奶奶的再说一遍，密码是她自己设计的，两家并没有关系。'
        '哎呀，小丫头，老娘不会把开头漏掉，我这就从头讲到密码。'
    )
    calls = {'n': 0}

    def llm(prompt: str) -> str:
        calls['n'] += 1
        if '直接输出正文' in prompt:
            return third
        return role

    plan = build_narration_plan(story, entries, llm=llm, target_duration=20, language='zh')
    assert plan.plan_source == 'llm'
    assert '砸晕' in plan.script and '自己设计' in plan.script
    assert '我这当太奶奶的' not in plan.script and '老娘' not in plan.script
    assert '*' not in plan.script and '轻轻拍' not in plan.script
    assert calls['n'] <= 6


def test_markdown_outline_loses_to_prose_and_is_not_spoken():
    from backend.services.studio.narration import _prepare_draft
    outline = (
        '### 📌 三、核心矛盾与情感冲突\n'
        '1.\n'
        '- 季老爷对“小院”寄予厚望，希望他能成为家族的栋梁。\n'
        '- 阿妍作为母亲，因此陷入矛盾，角色更加复杂。\n'
        '（1） 这可能导致两个人的关系更紧张。\n'
    )
    cleaned, notes, score, _labels, _junk = _prepare_draft(outline, 800)
    assert score >= 4
    assert '#' not in cleaned and '📌' not in cleaned
    assert '核心矛盾' not in cleaned
    assert not cleaned.lstrip().startswith('-')
    assert '1.' not in cleaned.split()
    assert '季老爷' in cleaned and '阿妍' in cleaned
    assert any('提纲' in note for note in notes)

    entries = [
        {'start': 0, 'end': 3, 'text': '甲乙丙丁戊己庚辛'},
        {'start': 20, 'end': 28, 'text': '密码是她自己设计的'},
    ]
    beats = [StoryBeat(
        id='b1', act='act2', role='climax', summary='密码', key_quote='密码',
        start=20, end=28, start_row=1, end_row=1, importance=0.8,
    )]
    story = StoryMap(logline='后来才对上密码。', beats=beats, duration_sec=28)
    prose = (
        '她被人砸晕后醒了过来，醒来才去核对那组密码。'
        '核对到一半，她发现密码是她自己设计的。'
        '她把这件事按顺序讲完，没有跳过密码是怎么来的。'
    )

    def llm(prompt: str) -> str:
        if '直接输出正文' in prompt:
            return prose
        return outline

    plan = build_narration_plan(story, entries, llm=llm, target_duration=20, language='zh')
    assert plan.plan_source == 'llm'
    assert '砸晕' in plan.script
    assert '#' not in plan.script and '核心矛盾' not in plan.script
    assert all('#' not in segment.text and '📌' not in segment.text and not segment.text.startswith('-') for segment in plan.segments)

    only = build_narration_plan(story, entries, llm=lambda _prompt: outline, target_duration=20, language='zh')
    assert only.plan_source == 'fallback'
    assert '不是成品解说' in only.message
    assert not (only.script or '').strip()

    empty = build_narration_plan(story, entries, llm=lambda _prompt: '### 📌\n1.\n- \n', target_duration=20, language='zh')
    assert empty.plan_source == 'fallback'
    assert '不是成品解说' in empty.message


def test_script_labels_dates_and_emphasis_are_cleaned():
    from backend.services.studio.narration import _prepare_draft, spoken_len
    script = (
        '我一边吃着雪鱼，一边看着蓝秘书和小院小姐。\n'
        '我：（轻声）哎呀，这小院真是个聪明的孩子。\n'
        '小院：我就是想多学点东西，以后能帮上忙。\n'
        '我：（拍拍她的头）好孩子，你这样懂事。\n'
        '小院：（有些不好意思）我们还没确定具体时间。\n'
        '【旁白】：她没有再说话。\n'
    )
    cleaned, _notes, _outline, labels, _junk = _prepare_draft(script, 800)
    assert labels >= 2
    assert '轻声' not in cleaned and '拍拍她的头' not in cleaned and '有些不好意思' not in cleaned
    assert not any(line.startswith(('我：', '小院：', '【旁白】')) for line in cleaned.splitlines())
    assert '聪明的孩子' in cleaned and '帮上忙' in cleaned and '没有再说话' in cleaned
    assert '（2025年）' in _prepare_draft('她在（2025年）回来了。', 800)[0]
    assert '2025.12' in _prepare_draft('2025.12 那天她回来了。', 800)[0]
    assert _prepare_draft('他说*你好*。', 800)[0] == '他说你好。'
    assert '轻轻拍' not in _prepare_draft('*轻轻拍了拍手，眼神中带着一丝慈爱和威严*', 800)[0]
    assert _prepare_draft('#1 她回来了。', 800)[0] == '她回来了。'

    entries = [
        {'start': 0, 'end': 4, 'text': '甲乙丙丁戊己庚辛'},
        {'start': 20, 'end': 30, 'text': '密码是她自己设计的'},
        {'start': 30, 'end': 40, 'text': '两家并没有关系'},
    ]
    beats = [StoryBeat(
        id='b1', act='act2', role='climax', summary='密码', key_quote='密码',
        start=20, end=40, start_row=1, end_row=2, importance=0.8,
    )]
    story = StoryMap(logline='后来才对上密码。', beats=beats, duration_sec=40)
    prose = (
        '她被人砸晕后醒了过来，醒来才去核对那组密码。'
        '核对到一半，她发现密码是她自己设计的，两家并没有关系。'
        '她把这件事按顺序讲完，没有跳过密码是怎么来的。'
    )
    short_me = (
        '我看着她，我觉得她很聪明。我点了点头，我心里很高兴。'
        '我又看了她一眼，我觉得这个孩子以后能帮上忙，我决定照顾她。'
        '我记得她刚才还在问密码，我没有把答案直接告诉她，我只是笑了笑。'
        '我坐回椅子上，我把雪鱼又夹了一筷子，我觉得今天的话已经够她记住了。我没有再多说一句。'
    )
    assert 126 <= spoken_len(short_me) < 210

    def prefer_prose(prompt: str) -> str:
        if '直接输出正文' in prompt:
            return script
        return prose

    chosen = build_narration_plan(story, entries, llm=prefer_prose, target_duration=20, language='zh')
    assert chosen.plan_source == 'llm'
    assert '砸晕' in chosen.script
    assert '我：' not in chosen.script and '轻声' not in chosen.script

    only_script = build_narration_plan(story, entries, llm=lambda _prompt: script, target_duration=20, language='zh')
    assert only_script.plan_source == 'llm'
    assert '还是剧本对白' in only_script.message
    assert '我：' not in only_script.script and '轻声' not in only_script.script

    longer = (
        '她被人砸晕后醒了过来，醒来第一件事就是去核对那组密码。'
        '核对到一半，她发现密码是她自己设计的，两家并没有关系。'
        '她没有把这件事藏起来，而是按时间把前因后果讲完。'
        '从她醒来的那一刻，到密码被打开，中间没有跳过任何一段。'
        '别人还以为两家早有牵连，查下来却并没有关系。'
        '她把设计密码的经过又说了一遍，听的人这才安静下来。'
        '故事到这里才算对齐，开头的那一摔和后来的密码是同一件事。'
    )
    def prefer_longer(prompt: str) -> str:
        if '直接输出正文' in prompt:
            return short_me
        return longer

    ranked = build_narration_plan(story, entries, llm=prefer_longer, target_duration=90, speed=1.2, language='zh')
    assert '砸晕' in ranked.script
    assert spoken_len(ranked.script) > spoken_len(short_me)


def test_chat_wrapping_openers_and_numbers_stay_in_the_narration():
    from backend.services.studio.narration import _prepare_draft
    wrapped = (
        '上一稿的语气已经很好地传达了温情与感慨，但我们可以进一步润色，使语言更自然流畅。\n'
        '以下是优化后的版本：\n'
        '哎呀，我这老太婆，看着小院长大。\n'
        '她后来自己找到了密码。\n'
        '如果你希望语气更幽默、更严肃，或者更温馨，我也可以根据你的需求进行进一步调整。\n'
        '希望这个版本更符合你的预期！\n'
    )
    cleaned = _prepare_draft(wrapped, 800)[0]
    assert cleaned.startswith('哎呀，我这老太婆')
    assert '上一稿' not in cleaned and '以下是优化' not in cleaned
    assert '如果你希望' not in cleaned and '希望这个版本' not in cleaned
    assert '她后来自己找到了密码' in cleaned
    fenced = _prepare_draft('```text\n她回来了。\n```', 800)[0]
    assert fenced == '她回来了。'
    assert _prepare_draft('她笑了。\n微微一笑', 800)[0] == '她笑了。'
    assert '微微一笑' not in _prepare_draft('好孩子。\n叹气\n点点头\n笑了笑', 800)[0]
    kept = '\n'.join([
        '注意：她其实早就知道了。',
        '结果：她一分钱也没拿到。',
        '问题来了：她为什么要回来？',
        '没想到：她竟然是亲生女儿。',
        '她说：「我回来了。」',
        '原来：钥匙一直在抽屉里。',
        '记住：不要再提这件事。',
        '可是：她还是走了。',
        '真相：两家并没有关系。',
        '与此同时：雨停了。',
        '旁白：她没有再说话。',
        '第二天：她离开了家。',
        '三年后：她成了当家。',
        '3 个人走进了房间。',
        '10 年后她回来了。',
    ])
    kept_text = _prepare_draft(kept, 800)[0]
    for line in kept.splitlines():
        assert line in kept_text
    assert _prepare_draft('#1 她回来了。', 800)[0] == '她回来了。'
    assert _prepare_draft('小院：我回来了。', 800, {'小院'})[0] == '我回来了。'
    assert _prepare_draft('小院：我知道了。', 800)[0] == '小院：我知道了。'
    assert _prepare_draft('小院：我知道了。', 800, source='小院把信收好')[0] == '我知道了。'
    assert _prepare_draft('小院：我回来了。\n小院：我知道了。', 800)[0] == '我回来了。\n我知道了。'
    assert _prepare_draft('我：你好。', 800)[0] == '你好。'
    assert _prepare_draft('以下是她最后的选择。\n她离开了家。', 800)[0].startswith('以下是她最后的选择。')
    assert '以上就是全部的真相。' in _prepare_draft('故事要从这里说起。\n以上就是全部的真相。', 800)[0]
    assert '需要我帮忙吗？她问。' in _prepare_draft('没人知道真相。\n需要我帮忙吗？她问。', 800)[0]
    assert _prepare_draft('她沉默了', 800)[0] == '她沉默了'
    assert _prepare_draft('她低头不语', 800)[0] == '她低头不语'
    assert _prepare_draft('（感激地）谢谢您，太奶奶。', 800)[0] == '谢谢您，太奶奶。'
    plain, plain_notes, *_rest = _prepare_draft('她离开了家。他留在原地。', 800)
    assert '她离开了家' in plain and '他留在原地' in plain
    assert not any('有重复' in note for note in plain_notes)
    repeated, repeat_notes, *_rest = _prepare_draft(
        '这个孩子将来定是有大出息的。她夸他将来定是有大出息的。将来定是有大出息的。',
        800,
    )
    assert repeated.count('将来定是有大出息的') == 1
    assert any('有重复' in note for note in repeat_notes)
    entries = [
        {'start': 0, 'end': 4, 'text': '甲乙丙丁戊己庚辛'},
        {'start': 20, 'end': 30, 'text': '密码是她自己设计的'},
    ]
    beats = [StoryBeat(
        id='b1', act='act2', role='climax', summary='密码', key_quote='密码',
        start=20, end=30, start_row=1, end_row=1, importance=0.8,
    )]
    story = StoryMap(logline='后来才对上密码。', beats=beats, duration_sec=30)
    commentary = (
        '嗯？\n怎么突然来了这么多对话？\n'
        '看来是有人在演戏或者是在进行某种角色扮演呢。\n'
        '这些对话中还提到了密码是她自己设计的。\n'
        '总的来说，这些对话似乎是在讲述后面的事。\n'
    )
    prose = '她被人砸晕后醒了过来，后来发现密码是她自己设计的。她把这件事讲完了。'

    def prefer_story(prompt: str) -> str:
        if '直接输出正文' in prompt:
            return commentary
        return prose

    picked = build_narration_plan(story, entries, llm=prefer_story, target_duration=20, language='zh')
    assert '砸晕' in picked.script
    assert '角色扮演' not in picked.script
    only = build_narration_plan(story, entries, llm=lambda _prompt: commentary, target_duration=20, language='zh')
    assert '这些对话' in only.script and '怎么突然来了这么多对话' in only.script
    assert '还是在评论稿子' in only.message


def test_subtitle_dumps_chat_and_longer_duplicates():
    from backend.services.studio.narration import _prepare_draft, spoken_len
    dump = '\n'.join(
        f'{800 + index} | {2614.6 + index:.1f}-{2615.2 + index:.1f} | 老爷把小姐带来了'
        for index in range(6)
    )
    assert _prepare_draft('上打个\n' + dump, 800)[0] == ''
    entries = [
        {'start': 0, 'end': 4, 'text': '甲乙丙丁戊己庚辛'},
        {'start': 20, 'end': 30, 'text': '密码是她自己设计的'},
    ]
    beats = [StoryBeat(
        id='b1', act='act2', role='climax', summary='密码', key_quote='密码',
        start=20, end=30, start_row=1, end_row=1, importance=0.8,
    )]
    story = StoryMap(logline='后来才对上密码。', beats=beats, duration_sec=30)
    failed = build_narration_plan(story, entries, llm=lambda _prompt: dump, target_duration=90, language='zh')
    assert failed.plan_source == 'fallback'
    assert failed.script == ''
    assert '不是成品解说' in failed.message

    kept_lines = [
        '医生告诉她：你没事了。',
        '老师问她：你为什么迟到？',
        '屏幕上写着：欢迎回家。',
        '字幕上写着：未完待续。',
        '她留下一句话：等我回来。',
        '时间：晚上八点。',
        '地点：季家老宅。',
    ]
    kept_text = _prepare_draft('\n'.join(kept_lines), 800)[0]
    for line in kept_lines:
        assert line in kept_text
    assert _prepare_draft('她不愿意离开这个家。\n她不愿意离开这个家，因为这里有她的妈妈。', 800)[0].count('因为这里有她的妈妈') == 1
    longer_repeat = _prepare_draft(
        '小院这孩子，将来定是有大出息的。\n好了，大家也都看到了，小院这孩子，将来定是有大出息的。',
        800,
    )[0]
    assert '大家也都看到了' in longer_repeat
    assert longer_repeat.count('将来定是有大出息的') == 1
    manners = _prepare_draft('她开口了。\n温柔地说道\n冷冷地说\n大声喊道\n笑着说', 800)[0]
    assert manners == '她开口了。'
    assert '她沉默了' in _prepare_draft('她沉默了\n她低头不语', 800)[0]
    assert '她低头不语' in _prepare_draft('她沉默了\n她低头不语', 800)[0]
    narration_colons = [
        '主持人宣布：比赛开始。',
        '妈妈叮嘱她：路上小心。',
        '镜头转向窗外：雪下了一整夜。',
        '手机响了：是妈妈打来的。',
        '门上贴着：禁止入内。',
        '其实：她早就知道了。',
        '时间来到：五年后。',
        '旁白声响起：五年后。',
        '小院轻声说',
    ]
    colon_text = _prepare_draft('\n'.join(narration_colons), 800)[0]
    for line in narration_colons:
        assert line in colon_text
    manner = _prepare_draft('温柔地说道：小院，你别怕。', 800)[0]
    assert manner == '小院，你别怕。'
    assert '温柔地说道' not in manner
    labeled = _prepare_draft(
        '我： 阿妍啊，你妈妈当年也是个坚强的女子。我： 这个家啊，真是一言难尽。',
        800,
    )[0]
    assert '我：' not in labeled and '我:' not in labeled
    assert '阿妍啊，你妈妈当年也是个坚强的女子。' in labeled
    assert '这个家啊，真是一言难尽。' in labeled
    from backend.services.studio.narration import _finalize_spoken
    assert _finalize_spoken('我： 阿妍啊，你妈妈当年也是个坚强的女子。') == '阿妍啊，你妈妈当年也是个坚强的女子。'
    assert _finalize_spoken('温柔地说道：小院，你别怕。') == '小院，你别怕。'

    chat = (
        '我就是季家太奶奶。我看到你对季稅央威大和抖抖小姐的互动很感兴趣。'
        '你愿意听我讲讲这个故事吗？或者你对季家的某些事情有特别的兴趣？我愿意和你聊聊。'
    )
    prose = '她被人砸晕后醒了过来，后来发现密码是她自己设计的。她把这件事讲完了。'

    def prefer_story(prompt: str) -> str:
        if '直接输出正文' in prompt:
            return chat
        return prose

    picked = build_narration_plan(story, entries, llm=prefer_story, target_duration=20, language='zh')
    assert '砸晕' in picked.script
    assert '你愿意听我讲' not in picked.script
    only = build_narration_plan(story, entries, llm=lambda _prompt: chat, target_duration=20, language='zh')
    assert '你愿意听我讲' in only.script
    assert '还是在跟用户聊天' in only.message
    assert spoken_len(only.script) > 20


def test_format_junk_is_dropped_and_ranks_below_plain_narration():
    from backend.services.studio.narration import _prepare_draft, spoken_len
    body = '她被人砸晕后醒了过来，后来发现密码是她自己设计的。她把这件事讲完了。'
    junk = '\n'.join([
        '季家太奶奶的讲话（润色版）',
        '「上一稿：」',
        '【开场】',
        '00:00.0-00:02.0',
        body,
        '【介绍抖抖】',
        '【关于蓝秘书的女儿】',
        '00:02.0-00:04.0',
        '季稅央威大的母亲：孩子，你要好好吃饭。',
        '季稅央威大的母亲：这个家不能再这么下去。',
        '补充与润色说明：',
        '：将“季稅央威大的母亲”统一为“季家太奶奶”，更符合上下文语境，也显得更亲切。',
        '情感表达：在每一句话中都融入了长辈对晚辈的关怀与责备，体现出她作为家族长辈的威严与慈爱。',
    ])
    cleaned = _prepare_draft(junk, 800)[0]
    assert '砸晕' in cleaned and '密码是她自己设计的' in cleaned
    assert '润色版' not in cleaned and '上一稿' not in cleaned
    assert '【' not in cleaned and '00:00' not in cleaned and '00:02' not in cleaned
    assert '季稅央威大的母亲' not in cleaned
    assert '好好吃饭' in cleaned and '不能再这么下去' in cleaned
    assert '润色说明' not in cleaned and '情感表达' not in cleaned and not cleaned.startswith('：')
    later = _prepare_draft('她把信收好。\n正文在这里（修改版）', 800)[0]
    assert '正文在这里（修改版）' in later
    quoted = '「季稅央威大的母亲：」孩子，你要好好吃饭。\n「季稅央威大的母亲：」这个家不能再这么下去。'
    quoted_text = _prepare_draft(quoted, 800)[0]
    assert '季稅央威大的母亲' not in quoted_text
    assert '好好吃饭' in quoted_text and '不能再这么下去' in quoted_text
    assert _prepare_draft('季稅央威大的母亲：孩子，你要好好吃饭。', 800)[0] == '季稅央威大的母亲：孩子，你要好好吃饭。'
    assert _prepare_draft('他笑着说：好。', 800)[0] == '他笑着说：好。'
    assert _prepare_draft('她轻声说：我没事。', 800)[0] == '她轻声说：我没事。'
    assert spoken_len(_prepare_draft('00:00.0\n她离开了家。', 800)[0]) >= spoken_len('她离开了家。')

    entries = [
        {'start': 0, 'end': 4, 'text': '甲乙丙丁戊己庚辛'},
        {'start': 20, 'end': 30, 'text': '密码是她自己设计的'},
    ]
    beats = [StoryBeat(
        id='b1', act='act2', role='climax', summary='密码', key_quote='密码',
        start=20, end=30, start_row=1, end_row=1, importance=0.8,
    )]
    story = StoryMap(logline='后来才对上密码。', beats=beats, duration_sec=30)
    prose = '她被人砸晕后醒了过来，后来发现密码是她自己设计的。她把这件事讲完了，没有再回头。'
    prompts: list[str] = []

    def prefer_plain(prompt: str) -> str:
        prompts.append(prompt)
        if '不要时间码' in prompt:
            raise AssertionError('plain retry is only for drafts that are all junk')
        if '直接输出正文' in prompt:
            return '上一稿：\n' + body
        return prose

    # A short junk draft is rewritten. The rewrite has no format junk, so it wins.
    ranked = build_narration_plan(story, entries, llm=prefer_plain, target_duration=20, language='zh')
    assert '砸晕' in ranked.script and '没有再回头' in ranked.script
    assert '上一稿' not in ranked.script
    assert not any('不要时间码' in prompt for prompt in prompts)

    prompts.clear()

    def all_junk(prompt: str) -> str:
        prompts.append(prompt)
        if '不要时间码' in prompt:
            return prose
        return junk

    retried = build_narration_plan(story, entries, llm=all_junk, target_duration=20, language='zh')
    assert '没有再回头' in retried.script
    assert '00:00' not in retried.script and '润色说明' not in retried.script and '【' not in retried.script
    assert sum(1 for prompt in prompts if '不要时间码' in prompt) == 1

    prompts.clear()

    def still_junk(prompt: str) -> str:
        prompts.append(prompt)
        return junk

    kept = build_narration_plan(story, entries, llm=still_junk, target_duration=20, language='zh')
    assert kept.plan_source == 'llm'
    assert '砸晕' in kept.script
    assert '上一稿' not in kept.script and '00:00' not in kept.script
    assert '润色版' not in kept.script and '润色说明' not in kept.script and '【' not in kept.script
    assert '季稅央威大的母亲' not in kept.script
    assert '好好吃饭' in kept.script
    assert sum(1 for prompt in prompts if '不要时间码' in prompt) == 1


def test_saved_script_and_segments_are_cleaned_and_long_drafts_render():
    from backend.services.studio.narration import NarrationPlan, NarrationSegment, _picture_segments, _prepare_draft
    from backend.services.studio.rough_cut import RoughCutPlan, draft_from_plan
    body = '她被人砸晕后醒了过来，后来发现密码是她自己设计的。她把这件事讲完了。'
    raw = '\n'.join([
        '她说完了。【场景：季家客厅，众人围坐，气氛温馨】',
        '上一稿整理与润色：',
        '润色后的版本：',
        '轻笑一声，语气中带着责备又不失慈爱。',
        '温柔地摸摸小院的头。',
        '轻叹一声。',
        body,
        '优化说明：',
        '语言更流畅：句子更顺。',
        '情感更细腻：责备里有慈爱。',
        '如果你有特定的风格偏好（如更正式、更文艺、更口语化），我也可以进一步调整。',
    ])
    cleaned = _prepare_draft(raw, 800)[0]
    assert '场景' not in cleaned and '上一稿' not in cleaned and '润色后的版本' not in cleaned
    assert '轻笑' not in cleaned and '摸摸' not in cleaned and '轻叹' not in cleaned
    assert '优化说明' not in cleaned and '语言更流畅' not in cleaned and '我也可以' not in cleaned
    assert '砸晕' in cleaned and '她说完了' in cleaned
    kept = '\n'.join([
        '她心里只有一个念头：回家。',
        '她心里只有一个念头：离开。',
        '她留下一张纸条。',
        '修改说明：请勿外传。',
        '她转身走了。',
        '她的秘密（修改版）',
        '她沉默了',
        '她低头不语',
    ])
    kept_text = _prepare_draft(kept, 800)[0]
    for line in kept.splitlines():
        assert line in kept_text
    secret = _prepare_draft('她的秘密（修改版）\n她转身走了。', 800)[0]
    assert secret.startswith('她的秘密（修改版）')
    assert '她转身走了' in secret
    assert _prepare_draft('季家太奶奶的讲话（润色版）\n她说完了。', 800)[0] == '她说完了。'

    entries = [
        {'start': 0, 'end': 4, 'text': '甲乙丙丁戊己庚辛'},
        {'start': 20, 'end': 30, 'text': '密码是她自己设计的'},
    ]
    beats = [StoryBeat(
        id='b1', act='act2', role='climax', summary='密码', key_quote='密码',
        start=20, end=30, start_row=1, end_row=1, importance=0.8,
    )]
    story = StoryMap(logline='后来才对上密码。', beats=beats, duration_sec=30)
    plan = build_narration_plan(story, entries, llm=lambda _prompt: raw, target_duration=20, language='zh')
    assert '场景' not in plan.script and '上一稿' not in plan.script and '轻叹' not in plan.script
    assert '优化说明' not in plan.script and '我也可以' not in plan.script
    assert '砸晕' in plan.script
    assert plan.segments
    assert all('场景' not in segment.text and '上一稿' not in segment.text for segment in plan.segments)
    assert all('轻笑' not in segment.text and '轻叹' not in segment.text and '摸摸' not in segment.text for segment in plan.segments)
    assert any('砸晕' in segment.text for segment in plan.segments)

    segments = [
        NarrationSegment(
            id=f'n{index + 1}', beat_id=f'r{index}', audio_mode='narration',
            text=f'第{index + 1}句她把事情讲完了。',
            start=index * 2, end=index * 2 + 1.5,
            play_start=index * 2, play_end=index * 2 + 1.5,
        )
        for index in range(31)
    ]
    wide = NarrationPlan(title='解说', script='她把事情讲完了。', segments=segments, status='completed')
    scenes = _picture_segments(wide)
    assert len(scenes) == 30
    assert scenes[0].start == 0
    assert scenes[-1].end == 30 * 2 + 1.5
    draft = draft_from_plan(RoughCutPlan(
        order='chronological', target_duration=90, title='解说', hook='', segments=scenes,
    ))
    assert len(draft.scenes) == 30
    assert draft.scenes[0].start == 0
    assert draft.scenes[-1].end == scenes[-1].end


def test_actions_outlines_repeats_and_saved_plans():
    from backend.pipeline.editorial_v2.discourse_rules import to_simplified_zh
    from backend.services.studio.narration import (
        NarrationPlan, NarrationSegment, _finalize_spoken, _prepare_draft, _scrub_plan,
    )
    assert to_simplified_zh('季稅央威大') == '季税央威大'
    assert to_simplified_zh('恆偉悅傑') == '恒伟悦杰'
    assert _prepare_draft('转头看向阿妍 阿妍，你可要好好照顾小院。', 800)[0] == '阿妍，你可要好好照顾小院。'
    assert _prepare_draft('转向蓝秘书 蓝秘书，你也要多关照小院。', 800)[0] == '蓝秘书，你也要多关照小院。'
    assert _prepare_draft('站起身来，踱步到餐桌前 哎呀，这鱼可真不错。', 800)[0] == '哎呀，这鱼可真不错。'
    assert _prepare_draft('拿起筷子夹了一块鱼肉 多多，你来。', 800)[0] == '多多，你来。'
    assert _prepare_draft('温柔地看着多多 你长大了。', 800)[0] == '你长大了。'
    assert _prepare_draft('第二天 她离开了家。', 800)[0] == '第二天 她离开了家。'
    assert _prepare_draft('淡淡一笑，不再说话。', 800)[0] == '淡淡一笑，不再说话。'
    assert _prepare_draft('如果你不愿意，我也可以帮你。', 800)[0] == '如果你不愿意，我也可以帮你。'
    kept_offer = _prepare_draft('她终于说出了心里话。\n如果你有时间，我也可以陪你。', 800)[0]
    assert '她终于说出了心里话' in kept_offer and '如果你有时间，我也可以陪你' in kept_offer
    assert _finalize_spoken('【旁白】：故事开始了。') == '故事开始了。'
    assert '微' not in _prepare_draft('微\n好了，我们继续吧。', 800)[0]
    assert _prepare_draft('语气中带着一丝责备', 800)[0] == ''
    repeated = _prepare_draft(
        '好了，我们继续吧。\n她把信收好。\n好了，我们继续吧。\n好了，我们继续吧。',
        800,
    )[0]
    assert repeated.count('好了，我们继续吧') == 1
    assert '她把信收好' in repeated

    outline = '\n'.join([
        '主要人物与关系',
        '情节与主题',
        '教育与独立',
        '她似乎早就知道了，这可能是一种暗示。',
        '家庭责任与情感',
        '家族权力与关系',
        '这似乎又暗示了另一层意思。',
    ])
    cleaned = _prepare_draft(outline, 800)[0]
    assert '主要人物与关系' not in cleaned and '情节与主题' not in cleaned
    assert '似乎' in cleaned
    entries = [
        {'start': 0, 'end': 4, 'text': '甲乙丙丁戊己庚辛'},
        {'start': 20, 'end': 30, 'text': '密码是她自己设计的'},
    ]
    beats = [StoryBeat(
        id='b1', act='act2', role='climax', summary='密码', key_quote='密码',
        start=20, end=30, start_row=1, end_row=1, importance=0.8,
    )]
    story = StoryMap(logline='后来才对上密码。', beats=beats, duration_sec=30)
    prose = '她被人砸晕后醒了过来，后来发现密码是她自己设计的。她把这件事讲完了，没有再回头。'
    prompts: list[str] = []

    def prefer_speech(prompt: str) -> str:
        prompts.append(prompt)
        if '不要提纲' in prompt:
            raise AssertionError('spoken retry is only when every draft is an outline')
        if '直接输出正文' in prompt:
            return outline
        return prose

    ranked = build_narration_plan(story, entries, llm=prefer_speech, target_duration=20, language='zh')
    assert '砸晕' in ranked.script
    assert '主要人物' not in ranked.script
    prompts.clear()

    def only_outline(prompt: str) -> str:
        prompts.append(prompt)
        return outline

    saved = build_narration_plan(story, entries, llm=only_outline, target_duration=20, language='zh')
    assert saved.plan_source == 'llm'
    assert '主要人物' not in saved.script and '情节与主题' not in saved.script
    assert '似乎' in saved.script

    junk_segments = [
        NarrationSegment(id='n1', beat_id='r0', audio_mode='narration', text='微', start=0, end=1, play_start=0, play_end=1),
        NarrationSegment(id='n2', beat_id='r1', audio_mode='narration', text='语气中带着一丝责备', start=1, end=2, play_start=1, play_end=2),
        NarrationSegment(id='n3', beat_id='r2', audio_mode='narration', text='转头看向阿妍 阿妍，你可要好好照顾小院。', start=2, end=4, play_start=2, play_end=4),
        NarrationSegment(id='n4', beat_id='r3', audio_mode='narration', text='季稅央威大回来了。', start=4, end=6, play_start=4, play_end=6, audio_rel='narration/audio/n4.mp3'),
        NarrationSegment(id='n5', beat_id='r4', audio_mode='narration', text='【旁白】：故事开始了。', start=6, end=8, play_start=6, play_end=8),
    ]
    old = NarrationPlan(status='completed', script='季稅央威大回来了。', segments=junk_segments, message='解说方案已生成')
    scrubbed, changed = _scrub_plan(old, simplified=True)
    assert changed
    joined = '\n'.join(segment.text for segment in scrubbed.segments)
    assert '微' not in joined and '语气中带着' not in joined
    assert '阿妍，你可要好好照顾小院' in joined
    assert '季税央威大回来了' in joined and '稅' not in joined
    assert '故事开始了' in joined and '：' not in joined.split('故事')[0]
    assert all(not segment.audio_rel for segment in scrubbed.segments)
    edited = old.model_copy(update={'message': '解说已更新'})
    untouched, edited_changed = _scrub_plan(edited, simplified=True)
    assert edited_changed is False
    assert untouched.segments[3].text == '季稅央威大回来了。'


def test_trailing_commentary_interjections_and_full_simplified_map():
    from backend.pipeline.editorial_v2.discourse_rules import to_simplified_zh
    from backend.services.studio.narration import NarrationPlan, NarrationSegment, _prepare_draft, _scrub_plan
    assert to_simplified_zh('雪脈') == '雪脉'
    assert to_simplified_zh('分亂') == '分乱'
    notes = '\n'.join([
        '她把这件事讲完了。',
        '风格解析：',
        '这段文字保留了原有的戏剧性和人物语气，但通过调整语序、增强语气词和逻辑连贯性，使表达更自然、更有画面感。',
        '整体风格偏向于豪门争斗、家族权力结构的叙述，适合用于小说、剧本或影视对白的改编。',
        '如需进一步扩展或细化人物关系，也可以继续补充情节发展。',
        '需要我帮您继续润色或扩展吗？',
    ])
    cleaned = _prepare_draft(notes, 800)[0]
    assert cleaned == '她把这件事讲完了。'
    leftover = '\n'.join([
        '她把信收好。',
        '情感更细腻：在描述小院的处境时，加入“让人怜惜”等词汇，增强情感表达。',
        '逻辑更清晰：将“你大哥跟柔学姐结婚”重复的部分进行合并，避免重复，使表达更简洁。',
        '：使用“我看”“多好啊”等口语化表达，增强对话的亲和力。',
        '如果你有特定的风格偏好（如更正式、更文艺、更口语化），我也可以进一步调整。',
    ])
    assert _prepare_draft(leftover, 800)[0] == '她把信收好。'
    for line in (
        '看 她回来了。',
        '走 我们回家。',
        '停 别动。',
        '好 我知道了。',
        '来 坐下说。',
        '是 我明白。',
        '不 我不要。',
        '喂 你是谁。',
    ):
        assert _prepare_draft(line, 800)[0] == line
    remembered = _prepare_draft('我记住了。\n好了。\n我记住了。', 800)[0]
    assert remembered.count('我记住了') == 2
    assert '好了' in remembered
    segments = [
        NarrationSegment(id='n1', beat_id='r0', audio_mode='narration', text='她把这件事讲完了。', start=0, end=2, play_start=0, play_end=2),
        NarrationSegment(id='n2', beat_id='r1', audio_mode='narration', text='雪脈边的人分亂了。', start=2, end=4, play_start=2, play_end=4),
        NarrationSegment(id='n3', beat_id='r2', audio_mode='narration', text='风格解析：', start=4, end=5, play_start=4, play_end=5),
        NarrationSegment(id='n4', beat_id='r3', audio_mode='narration', text='这段文字保留了原有的戏剧性，使表达更自然。', start=5, end=6, play_start=5, play_end=6),
        NarrationSegment(id='n5', beat_id='r4', audio_mode='narration', text='情感更细腻：在描述小院的处境时，增强情感表达。', start=6, end=7, play_start=6, play_end=7),
        NarrationSegment(id='n6', beat_id='r5', audio_mode='narration', text='：使用“我看”等口语化表达，增强对话的亲和力。', start=7, end=8, play_start=7, play_end=8),
        NarrationSegment(id='n7', beat_id='r6', audio_mode='narration', text='如果你有特定的风格偏好，我也可以进一步调整。', start=8, end=9, play_start=8, play_end=9),
    ]
    plan = NarrationPlan(status='completed', script='她把这件事讲完了。', segments=segments, message='解说方案已生成')
    scrubbed, changed = _scrub_plan(plan, simplified=True)
    assert changed
    joined = '\n'.join(segment.text for segment in scrubbed.segments)
    assert joined == '她把这件事讲完了。\n雪脉边的人分乱了。'
    assert '风格解析' not in joined and '这段文字' not in joined and '情感更细腻' not in joined


def test_parentheticals_quotes_and_trailing_notes_only():
    from backend.pipeline.editorial_v2.discourse_rules import to_simplified_zh
    from backend.services.studio.narration import _align_segments, _prepare_draft, _sentences
    assert to_simplified_zh('乾隆') == '乾隆'
    assert to_simplified_zh('乾坤') == '乾坤'
    assert to_simplified_zh('乾脆') == '干脆'
    assert to_simplified_zh('乾净') == '干净'
    script = '\n'.join([
        '（我轻轻叹了口气，眼神中带着几分慈爱和责备）',
        '“季税央，你这孩子，怎么又不听话了？她把碗放下了。”',
        '（我转过头，看向你）',
        '（我继续说道）',
        '（我有些感慨）',
    ])
    cleaned, notes, *_rest = _prepare_draft(script, 800)
    assert '轻轻叹' not in cleaned and '转过头' not in cleaned and '继续说道' not in cleaned
    assert '“' not in cleaned and '”' not in cleaned
    assert '季税央，你这孩子' in cleaned and '她把碗放下了' in cleaned
    assert any('动作' in note for note in notes)
    assert len(_sentences(cleaned)) >= 2
    rows = []
    for index, (start, end) in enumerate(((0, 4), (4, 8))):
        rows.append(type('Row', (), {'start': start, 'end': end, 'text': '她把碗放下'})())
    segments = _align_segments(cleaned, rows)
    assert len(segments) >= 2
    assert all('（' not in segment.text and '“' not in segment.text for segment in segments)
    kept_lines = [
        '她指着纸上的这段文字说：这不是我写的。',
        '这段文字是她母亲留下的。',
        '整体风格很像她母亲。',
        '这家店的整体风格很复古。',
        '她看着信。',
        '：我走了。',
        '她说：',
        '：你到底想怎样？',
        '她走了。',
        '语言更直接了。',
        '逻辑更清楚了，她终于明白了。',
        '如需帮助，就告诉我。',
        '如需进一步帮助，请联系我。',
    ]
    kept_text = _prepare_draft('\n'.join(kept_lines), 800)[0]
    for line in kept_lines:
        assert line in kept_text
    run2 = _prepare_draft('\n'.join([
        '她把这件事讲完了。',
        '这样的润色在保持原意的基础上，让语言更加优美流畅，情感表达也更加细腻自然。',
        '如果你有特定的风格或语气要求，也可以告诉我，我可以进一步调整。',
    ]), 800)[0]
    assert run2 == '她把这件事讲完了。'
    run3 = _prepare_draft('\n'.join([
        '她把信收好。',
        '情感表达：',
        '保留了原文中长辈对小院的关心、对季家规矩的强调，以及对阿妍和小院的温柔态度。',
        '情节连贯性：',
        '对部分略显突兀的句子进行了衔接，使整体更符合人物性格与情节发展。',
        '逻辑清晰：',
        '将一些零散的句子归类整理，使内容更有条理。',
        '如果您希望将这段内容用于剧本、小说、配音或其他用途，我也可以根据具体场景进一步优化风格与节奏。',
        '是否需要我继续深化某个部分？',
    ]), 800)[0]
    assert run3 == '她把信收好。'
    entries = [
        {'start': 0, 'end': 4, 'text': '甲乙丙丁戊己庚辛'},
        {'start': 20, 'end': 30, 'text': '密码是她自己设计的'},
    ]
    beats = [StoryBeat(
        id='b1', act='act2', role='climax', summary='密码', key_quote='密码',
        start=20, end=30, start_row=1, end_row=1, importance=0.8,
    )]
    story = StoryMap(logline='后来才对上密码。', beats=beats, duration_sec=30)
    prose = '她被人砸晕后醒了过来，后来发现密码是她自己设计的。她把这件事讲完了，没有再回头。'
    analysis = '\n'.join([
        '您提供的这段内容看起来是一段影视剧或小说中的对话片段。',
        '以下是对这段内容的简要分析和梳理：',
        '季家（家族）',
        '其他角色',
        '季阿妍：',
        prose,
    ])
    prompts: list[str] = []

    def prefer_story(prompt: str) -> str:
        prompts.append(prompt)
        if '直接输出正文' in prompt:
            return analysis
        return prose

    ranked = build_narration_plan(story, entries, llm=prefer_story, target_duration=20, language='zh')
    assert '砸晕' in ranked.script
    assert '您提供的' not in ranked.script and '季家（家族）' not in ranked.script

    def only_analysis(prompt: str) -> str:
        return analysis

    saved = build_narration_plan(story, entries, llm=only_analysis, target_duration=20, language='zh')
    assert saved.plan_source == 'fallback'
    assert '不是成品解说' in saved.message
    assert '您提供的' not in (saved.script or '')
    assert '砸晕' not in (saved.script or '')


def test_analysis_shape_parentheses_quotes_and_qian():
    from backend.pipeline.editorial_v2.discourse_rules import to_simplified_zh
    from backend.services.studio.narration import NarrationPlan, NarrationSegment, _has_structural_junk, _prepare_draft, _scrub_plan
    assert to_simplified_zh('乾坤') == '乾坤'
    assert to_simplified_zh('乾隆年间') == '乾隆年间'
    for line in (
        '（她说她不会回来了。）',
        '（那年冬天，她离开了家。）',
        '（她再也没有回来）',
    ):
        cleaned = _prepare_draft(line, 800)[0]
        assert '（' not in cleaned and '）' not in cleaned
        assert cleaned.strip('。') == line.strip('（）。')
    assert _prepare_draft('（她说她不会回来了。）她转身走了。', 800)[0] == '她说她不会回来了。她转身走了。'
    assert _prepare_draft('她走了。（她说她不会回来了。）', 800)[0] == '她走了。她说她不会回来了。'
    assert _prepare_draft('“你走吧。” “我不走。”', 800)[0] == '“你走吧。” “我不走。”'
    for line in (
        '她保持原意，没有改口。',
        '他一直保持原意。',
        '她说的话保持原意。',
        '您提供的帮助让她很感动。',
    ):
        text, _notes, _outline, _labels, junk = _prepare_draft(line, 800)
        assert line in text
        assert junk is False
    assert _prepare_draft('她走了。\n这样的润色让她很满意。', 800)[0].count('她') == 2
    offer = _prepare_draft('她终于说出了心里话。\n如果你有特定的风格，告诉我。', 800)[0]
    assert '心里话' in offer and '告诉我' in offer
    analysis = '\n'.join([
        '这段文字看起来像是一个剧本或对话片段，包含了许多时间戳和角色之间的互动。',
        '主要内容概述',
        '以下是一些关键点的梳理：',
        '季税央（可能是家族中的男性成员），暗示这可能是一档真人秀。',
    ])
    entries = [
        {'start': 0, 'end': 4, 'text': '甲乙丙丁戊己庚辛'},
        {'start': 20, 'end': 30, 'text': '密码是她自己设计的'},
    ]
    beats = [StoryBeat(
        id='b1', act='act2', role='climax', summary='密码', key_quote='密码',
        start=20, end=30, start_row=1, end_row=1, importance=0.8,
    )]
    story = StoryMap(logline='后来才对上密码。', beats=beats, duration_sec=30)
    prose = '她被人砸晕后醒了过来，后来发现密码是她自己设计的。她把这件事讲完了，没有再回头。'

    def prefer_story(prompt: str) -> str:
        if '直接输出正文' in prompt:
            return analysis
        return prose

    ranked = build_narration_plan(story, entries, llm=prefer_story, target_duration=20, language='zh')
    assert '砸晕' in ranked.script
    assert '主要内容概述' not in ranked.script and '真人秀' not in ranked.script
    only = build_narration_plan(story, entries, llm=lambda _prompt: analysis, target_duration=20, language='zh')
    assert only.plan_source == 'fallback'
    assert '不是成品解说' in only.message
    assert '真人秀' not in (only.script or '')
    old = NarrationPlan(
        status='completed',
        script=analysis,
        message='还是提纲分析，不是口播',
        segments=[
            NarrationSegment(id='n1', beat_id='r0', audio_mode='narration', text='您提供的这段内容看来是对话。', start=0, end=2, play_start=0, play_end=2),
            NarrationSegment(id='n2', beat_id='r1', audio_mode='narration', text='以下是对这段内容的简要分析和梳理：', start=2, end=3, play_start=2, play_end=3),
            NarrationSegment(id='n3', beat_id='r2', audio_mode='narration', text='季家（家族）', start=3, end=4, play_start=3, play_end=4),
            NarrationSegment(id='n4', beat_id='r3', audio_mode='narration', text='其他角色', start=4, end=5, play_start=4, play_end=5),
            NarrationSegment(id='n5', beat_id='r4', audio_mode='narration', text='季阿妍：从内容来看，似乎涉及一场选亲。', start=5, end=8, play_start=5, play_end=8),
        ],
    )
    scrubbed, changed = _scrub_plan(old, simplified=True)
    assert changed
    assert not any(segment.text.strip() for segment in scrubbed.segments)
    assert '季阿妍' not in scrubbed.script
    assert _has_structural_junk('您提供的帮助让她很感动。') is False
    assert _prepare_draft('（我看着她）', 800)[0] == ''
    assert _prepare_draft('“你走吧。”她说。“我不走。”', 800)[0] == '“你走吧。”她说。“我不走。”'
    assert _prepare_draft('她走了。\n如果你有特定的风格或语气要求，告诉我。', 800)[0] == '她走了。'
    assert '告诉我' in _prepare_draft('她终于说出了心里话。\n如果你有特定的风格，告诉我。', 800)[0]
    spoken_twice = '她可能是对的。后来她又暗示自己可能是记错了。'
    from backend.services.studio.narration import _is_analysis_draft, _is_model_chat_draft, _outline_score
    assert _is_analysis_draft(spoken_twice) is False
    assert _outline_score(spoken_twice) < 4
    partial = NarrationPlan(
        status='completed',
        script='她把信收好了。\n她转身走了。\n主要内容概述',
        message='解说方案已生成',
        segments=[
            NarrationSegment(id='n1', beat_id='r0', audio_mode='narration', text='她把信收好了。', start=0, end=2, play_start=0, play_end=2),
            NarrationSegment(id='n2', beat_id='r1', audio_mode='narration', text='她转身走了。', start=2, end=4, play_start=2, play_end=4),
            NarrationSegment(id='n3', beat_id='r2', audio_mode='narration', text='主要内容概述', start=4, end=5, play_start=4, play_end=5),
            NarrationSegment(id='n4', beat_id='r3', audio_mode='narration', text='以下是一些关键点的梳理：', start=5, end=6, play_start=5, play_end=6),
            NarrationSegment(id='n5', beat_id='r4', audio_mode='narration', text='季税央（可能是家族中的男性成员），暗示这可能是一档真人秀。', start=6, end=8, play_start=6, play_end=8),
        ],
    )
    kept_partial, partial_changed = _scrub_plan(partial, simplified=True)
    assert partial_changed
    assert kept_partial.status == 'completed'
    partial_text = '\n'.join(segment.text for segment in kept_partial.segments)
    assert '她把信收好了' in partial_text and '她转身走了' in partial_text
    assert '主要内容概述' not in partial_text and '真人秀' not in partial_text
    chat = '从你现在的角度来看，我是一个经历过风雨的长辈。\n你提到的抖抖是我孙女的女儿。'
    prose = '她被人砸晕后醒了过来，后来发现密码是她自己设计的。她把这件事讲完了，没有再回头。'
    entries = [
        {'start': 0, 'end': 4, 'text': '甲乙丙丁戊己庚辛'},
        {'start': 20, 'end': 30, 'text': '密码是她自己设计的'},
    ]
    beats = [StoryBeat(
        id='b1', act='act2', role='climax', summary='密码', key_quote='密码',
        start=20, end=30, start_row=1, end_row=1, importance=0.8,
    )]
    story = StoryMap(logline='后来才对上密码。', beats=beats, duration_sec=30)

    def prefer_story(prompt: str) -> str:
        if '直接输出正文' in prompt:
            return chat
        return prose

    ranked = build_narration_plan(story, entries, llm=prefer_story, target_duration=20, language='zh')
    assert '砸晕' in ranked.script
    assert '从你现在的角度' not in ranked.script
    only_chat = build_narration_plan(story, entries, llm=lambda _prompt: chat, target_duration=20, language='zh')
    assert only_chat.plan_source == 'fallback'
    assert '不是成品解说' in only_chat.message
    assert scrubbed.status == 'failed'
    assert scrubbed.script == ''
    assert _prepare_draft('小院（她的女儿）回来了。', 800)[0] == '小院（她的女儿）回来了。'
    assert _prepare_draft('他可能是家族里最聪明的成员。', 800)[0] == '他可能是家族里最聪明的成员。'
    assert _prepare_draft('她说他可能是家族成员，这暗示了很多。', 800)[0] == '她说他可能是家族成员，这暗示了很多。'
    assert _prepare_draft('从内容来看，她早就知道了。', 800)[0] == '从内容来看，她早就知道了。'
    assert '其他角色' in _prepare_draft('她把信收好。\n其他角色\n她转身走了。', 800)[0]
    chat_body = '\n'.join([
        '我是季税央威大的母亲，季家的太奶奶。',
        '从你现在的角度来看，我是一个经历过风雨的长辈。',
        '你提到的“抖抖”是我孙女阿妍的女儿。',
    ])
    assert _is_model_chat_draft(chat_body) is True
    endings = _prepare_draft('\n'.join([
        '她把这件事讲完了。',
        '如果你愿意，我们可以一起聊聊季家的故事，或者你对季税央威大的看法。',
        '我很期待听到你的想法。',
        '如果需要继续扩展，可以加入更多关于家庭成员之间的互动。',
        '需要我继续写下去吗？',
    ]), 800)[0]
    assert endings == '她把这件事讲完了。'
    quoted = NarrationPlan(
        status='completed',
        script='“她把信收好了。”',
        message='解说方案已生成',
        segments=[NarrationSegment(
            id='n1', beat_id='r0', audio_mode='narration', text='“她把信收好了。”',
            start=0, end=2, play_start=0, play_end=2,
        )],
    )
    unwrapped, quote_changed = _scrub_plan(quoted, simplified=False)
    assert quote_changed
    assert unwrapped.segments[0].text == '她把信收好了。'
    mixed = NarrationPlan(
        status='completed',
        script='她把信收好了。\n以下是一些关键点的梳理：她后来离开了。',
        message='解说方案已生成',
        segments=[NarrationSegment(
            id='n1', beat_id='r0', audio_mode='narration',
            text='以下是一些关键点的梳理：\n她后来离开了。',
            start=0, end=4, play_start=0, play_end=4,
        )],
    )
    failed_mix, mix_changed = _scrub_plan(mixed, simplified=False)
    assert mix_changed and failed_mix.status == 'failed' and failed_mix.script == ''
    stage = '\n'.join([
        '（低头，声音有些颤抖）',
        '我心打个……',
        '什么？',
        '（你看着小院，心中一阵酸楚）她低下了头。',
        '（突然，房间的门被推开，季老爷子走进来，神情严肃）',
        '老爷子来了。',
        '（小院低着头，声音微弱）',
        '行。',
        '（小院咬着嘴唇，眼泪在眼眶里打转）',
        '（你心中一紧，连忙回应）',
        '我在。',
        '（老爷子转过身，看着你）',
        '你过来。',
        '你心中一阵发虚，但还是硬着头皮说',
        '我是来道歉的。',
        '你慌乱中说',
        '不是这样的。',
        '小院轻声说',
        '我心打个……',
    ])
    spoken = _prepare_draft(stage, 800)[0]
    assert '什么？' in spoken and '行。' in spoken and '我在。' in spoken
    assert '她低下了头' in spoken and '老爷子来了' in spoken and '你过来' in spoken
    assert '我是来道歉的' in spoken and '不是这样的' in spoken and '小院轻声说' in spoken
    assert '我心打个' not in spoken and '硬着头皮' not in spoken and '慌乱' not in spoken
    assert '低头' not in spoken and '酸楚' not in spoken and '推开' not in spoken
    assert '低着头' not in spoken and '眼泪' not in spoken and '连忙回应' not in spoken and '转过身' not in spoken
    assert _prepare_draft('阿妍（她的母亲）没有说话。', 800)[0] == '阿妍（她的母亲）没有说话。'
    saved_stage = NarrationPlan(
        status='completed',
        script='（低头，声音有些颤抖）\n什么？',
        message='解说方案已生成',
        segments=[NarrationSegment(
            id='n1', beat_id='r0', audio_mode='narration',
            text='（低头，声音有些颤抖）\n我心打个……\n什么？\n你慌乱中说\n我是来道歉的。',
            start=0, end=4, play_start=0, play_end=4,
        )],
    )
    cleaned_stage, stage_changed = _scrub_plan(saved_stage, simplified=False)
    assert stage_changed and cleaned_stage.status == 'completed'
    stage_text = cleaned_stage.segments[0].text
    assert stage_text == '什么？\n我是来道歉的。'
    profile_lines = [
        '我是季税央威大的母亲，季家的太奶奶。',
        '这些年家里的事，我都看在眼里。',
        '阿妍把孩子带在身边。',
        '从你现在的角度来看，我是一个经历过风雨、见过世面的长辈，但也是一位慈爱的奶奶。',
        '季家的规矩是她教的。',
        '小院在院子里长大。',
        '她没有再问第二遍。',
        '你提到的“抖抖”是我孙女阿妍的女儿，她小小年纪就失去了母亲，由阿妍一手带大。',
        '冬天的时候，雪盖住了门槛。',
        '她把信收好了。',
        '如果你愿意，我们可以一起聊聊。',
        '她转身走了。',
    ]
    profile = NarrationPlan(
        status='completed',
        script='\n'.join(profile_lines),
        message='解说方案已生成',
        segments=[
            NarrationSegment(
                id=f'n{index}', beat_id=f'r{index}', audio_mode='narration', text=line,
                start=index, end=index + 1, play_start=index, play_end=index + 1,
            )
            for index, line in enumerate(profile_lines, start=1)
        ],
    )
    kept_profile, profile_changed = _scrub_plan(profile, simplified=False)
    assert profile_changed
    assert kept_profile.status == 'completed'
    profile_text = '\n'.join(segment.text for segment in kept_profile.segments)
    assert '从你现在的角度来看' not in profile_text and '你提到的' not in profile_text
    assert '我是一个经历过风雨、见过世面的长辈，但也是一位慈爱的奶奶。' in profile_text
    assert '“抖抖”是我孙女阿妍的女儿，她小小年纪就失去了母亲，由阿妍一手带大。' in profile_text
    assert '她把信收好了' in profile_text and '她转身走了' in profile_text
    assert '我们可以一起聊聊' not in profile_text
    assert len(kept_profile.segments) == 11
    assert _prepare_draft(
        '从你现在的角度来看，我是一个经历过风雨、见过世面的长辈，但也是一位慈爱的奶奶。', 800,
    )[0] == '我是一个经历过风雨、见过世面的长辈，但也是一位慈爱的奶奶。'
    assert _prepare_draft(
        '你提到的“抖抖”是我孙女阿妍的女儿，她小小年纪就失去了母亲，由阿妍一手带大。', 800,
    )[0] == '“抖抖”是我孙女阿妍的女儿，她小小年纪就失去了母亲，由阿妍一手带大。'
    assert _prepare_draft('从你现在的角度来看，她是个好人。', 800)[0] == '她是个好人。'
    assert _prepare_draft('她看着他，说：你提到的那个人是谁？', 800)[0] == '她看着他，说：你提到的那个人是谁？'
    short_story = NarrationPlan(
        status='completed',
        script='从你现在的角度来看，她是个好人。',
        message='解说方案已生成',
        segments=[NarrationSegment(
            id='n1', beat_id='r0', audio_mode='narration', text='从你现在的角度来看，她是个好人。',
            start=0, end=2, play_start=0, play_end=2,
        )],
    )
    kept_short, short_changed = _scrub_plan(short_story, simplified=False)
    assert short_changed and kept_short.status == 'completed'
    assert kept_short.segments[0].text == '她是个好人。'
    for spoken_line in ('她走了……', '我不知道……', '我……', '你……', '我心疼她….'):
        assert spoken_line in _prepare_draft(spoken_line, 800)[0]
    probe_lines = [
        '她看着他，说：你提到的那个人是谁？',
        '她把信收好了。',
        '她转身走了。',
    ]
    probe = NarrationPlan(
        status='completed',
        script='\n'.join(probe_lines),
        message='解说方案已生成',
        segments=[
            NarrationSegment(
                id=f'n{index}', beat_id=f'r{index}', audio_mode='narration', text=line,
                start=index, end=index + 1, play_start=index, play_end=index + 1,
            )
            for index, line in enumerate(probe_lines, start=1)
        ],
    )
    kept_probe, _probe_changed = _scrub_plan(probe, simplified=False)
    assert kept_probe.status == 'completed'
    assert len(kept_probe.segments) == 3
    assert '你提到的那个人是谁' in '\n'.join(segment.text for segment in kept_probe.segments)
    assert '聊聊' in _prepare_draft('她看着他，说：如果你愿意，我们可以一起聊聊。', 800)[0]


_MODEL_CHAT = '\n'.join([
    '看起来你提供了一段非常长的对话内容，似乎是来自某个剧本、小说、影视对白或者类似的文本。',
    '这段内容似乎包含了许多角色之间的互动，涉及家庭关系、情感纠葛、教育、职业发展等主题。',
    '如果你希望我帮你整理这段内容、分析角色关系、提炼剧情，或者将其转化为某种形式如剧本、小说章节等，请告诉我你的具体需求。',
    '我将根据你的指示进行处理。',
    '如果你只是想让我“读”这段内容，那我也可以简单地帮你通读一遍，或者指出其中的某些关键点。',
    '请说明你的意图，我会更好地协助你！',
])


def _chat_plan():
    from backend.services.studio.narration import NarrationPlan, NarrationSegment
    lines = _MODEL_CHAT.splitlines()
    return NarrationPlan(
        status='completed',
        script=_MODEL_CHAT,
        message='解说方案已生成',
        segments=[
            NarrationSegment(
                id=f'n{index}', beat_id=f'r{index}', audio_mode='narration', text=line,
                start=index, end=index + 1, play_start=index, play_end=index + 1,
            )
            for index, line in enumerate(lines, start=1)
        ],
    )


def test_model_chat_reply_is_rejected_at_generation_open_and_render(monkeypatch):
    from backend.services.studio import narration as narration_mod
    from backend.services.studio.narration import (
        _prepare_draft, _reply_rejected, _rewrite_prompt, _scrub_plan, _write_prompt,
    )
    assert _reply_rejected(_MODEL_CHAT) is True
    plan = build_narration_plan(_story(), _entries(), llm=lambda _prompt: _MODEL_CHAT, target_duration=20)
    assert plan.plan_source == 'fallback'
    assert '请再生成一次' in plan.message
    assert '你提供了' not in (plan.script or '')
    assert '请说明你的意图' not in (plan.script or '')
    opened, changed = _scrub_plan(_chat_plan(), simplified=False)
    assert changed and opened.status == 'failed' and opened.segments == []
    assert '请再生成一次' in opened.message
    saved: dict = {}
    monkeypatch.setattr(narration_mod, '_save', lambda _pid, item, **_k: saved.setdefault('plans', []).append(item))
    monkeypatch.setattr(narration_mod, '_load_plan', lambda _pid: _chat_plan())

    def explode(*_args, **_kwargs):
        raise AssertionError('chat was spoken')

    monkeypatch.setattr(narration_mod, '_synthesize_plan', explode)
    narration_mod.run_synthesize_job('p', 'run')
    narration_mod.run_render_job('p', 'run')
    assert saved['plans']
    assert all(item.status == 'failed' for item in saved['plans'])
    assert _prepare_draft('她看着他，说：你提到的那个人是谁？', 800)[0] == '她看着他，说：你提到的那个人是谁？'
    assert _prepare_draft('他说，从你现在的角度来看，她变了。', 800)[0] == '他说，从你现在的角度来看，她变了。'
    assert '她走了……' in _prepare_draft('她走了……', 800)[0]
    assert _prepare_draft('从你现在的角度来看，她是个好人。', 800)[0] == '她是个好人。'
    rewritten = _rewrite_prompt('她走了。', ['不像解说'], '1 | 0.0-1.0 | 她走了。', 40, 80, simplified=False)
    assert rewritten.index('字幕：') < rewritten.index('上一稿：') < rewritten.rindex('只输出第三人称解说正文')
    written = _write_prompt('1 | 0.0-1.0 | 她走了。', 'compact_recap', '', 40, 80, simplified=False)
    assert written.index('字幕：') < written.rindex('只输出第三人称解说正文')
    assert '直接输出正文' in written


def test_ollama_narration_sets_num_ctx_and_other_providers_stay(monkeypatch):
    import httpx
    from backend.services.studio import ollama_chat
    from backend.services.studio.story_map import default_llm
    prompt = '字幕：\n' + ('她把信收好了。' * 40)
    tokens = ollama_chat.estimate_prompt_tokens(prompt)
    seen: dict = {}

    def post(url, json=None, **_kwargs):
        seen['url'] = url
        seen['json'] = json
        request = httpx.Request('POST', url)
        return httpx.Response(
            200,
            json={'message': {'content': '她把信收好了。'}, 'prompt_eval_count': tokens},
            request=request,
        )

    monkeypatch.setattr(ollama_chat, 'active_ollama', lambda: ('http://127.0.0.1:11434', 'qwen3:8b'))
    monkeypatch.setattr(httpx, 'post', post)
    assert default_llm(prompt, max_tokens=1524) == '她把信收好了。'
    assert seen['url'] == 'http://127.0.0.1:11434/api/chat'
    assert seen['json']['options']['num_ctx'] >= tokens + 1524
    assert seen['json']['options']['num_predict'] == 1524
    cloud: dict = {}

    class _Manager:
        def call_with_retry(self, text, **kwargs):
            cloud['text'] = text
            cloud['kwargs'] = kwargs
            return 'cloud-ok'

    monkeypatch.setattr(ollama_chat, 'active_ollama', lambda: None)
    monkeypatch.setattr('backend.core.llm_manager.get_llm_manager', lambda: _Manager())
    assert default_llm('hello', max_tokens=16) == 'cloud-ok'
    assert cloud['kwargs']['max_tokens'] == 16
    assert cloud['text'] == 'hello'


def test_request_rejects_unknown_fields():
    with pytest.raises(Exception):
        NarrationRequest(style='compact_recap', target_duration=60, order='chronological', voice='zh-CN-YunxiNeural', speed=1, extra=True)
