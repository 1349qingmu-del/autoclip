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


def _llm(prompt: str) -> str:
    assert '完整的视频解说' in prompt
    assert '9999' not in prompt
    return json.dumps({
        'title': '雨停之前',
        'segments': [
            {'beat_id': 'b1', 'audio_mode': 'narration', 'text': '他终于把藏了很久的真相说了出来。', 'quote': '说出真相', 'start': 9999, 'end': 10000},
            {'beat_id': 'b2', 'audio_mode': 'original', 'text': '不要念这段', 'quote': '决定离开', 'start': 1, 'end': 2},
            {'beat_id': 'b3', 'audio_mode': 'narration', 'text': '多年以后，他们在雨停的车站重逢。', 'quote': '雨停了', 'start': 4, 'end': 9},
        ],
    }, ensure_ascii=False)


def test_narration_plan_is_one_script_and_ignores_fake_timestamps():
    plan = build_narration_plan(_story(), _entries(), style='compact_recap', llm=_llm, target_duration=60)
    assert plan.title == '雨停之前'
    assert [segment.beat_id for segment in plan.segments] == ['b1', 'b2', 'b3']
    assert plan.segments[1].audio_mode == 'original'
    assert plan.segments[1].text == ''
    assert '他终于把藏了很久的真相说了出来。' in plan.script
    assert '多年以后，他们在雨停的车站重逢。' in plan.script
    assert '不要念这段' not in plan.script
    assert plan.segments[0].start < 30
    assert plan.segments[0].end <= 8
    assert all(segment.start < 100 for segment in plan.segments)
    assert plan.script.count('\n') == 1


def test_narration_falls_back_to_a_connected_script():
    plan = build_narration_plan(_story(), _entries(), style='casual', llm=lambda _prompt: '{}', target_duration=60)
    assert plan.segments
    assert plan.script
    assert plan.segments[0].audio_mode == 'narration'
    assert plan.segments[0].text.startswith('简单说')


def test_alignment_trims_extends_and_holds_without_overlap():
    trimmed = align_timeline([
        {'start': 0, 'end': 10, 'needed': 3, 'audio_mode': 'narration'},
        {'start': 20, 'end': 28, 'needed': 0, 'audio_mode': 'original'},
    ], 40)
    assert trimmed[0].play_end - trimmed[0].play_start == pytest.approx(3, abs=0.05)
    assert trimmed[0].pad == 0
    assert trimmed[0].duck == pytest.approx(0.15)
    assert trimmed[1].duck == pytest.approx(1)
    assert trimmed[1].timeline_start == pytest.approx(trimmed[0].output_duration)
    assert trimmed[0].play_end <= trimmed[1].play_start + 0.05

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
    assert held[0].duck == pytest.approx(0.18)


def test_mix_graph_ducks_voice_and_places_it_on_the_timeline():
    pieces = [
        TimedPiece(0, 3, 1, 0.4, 3.4, 0, 0.15),
        TimedPiece(8, 12, 1, 0, 4, 3.4, 1),
    ]
    graph = compile_mix(pieces, has_source_audio=True, voice_inputs=[1, None])
    assert 'volume=0.15' in graph
    assert 'volume=1.00' in graph or 'volume=1.0' in graph
    assert 'tpad=stop_mode=clone' in graph
    assert 'adelay=' in graph
    assert 'amix=inputs=2' in graph
    assert 'loudnorm=I=-14.0' in graph
    assert 'afade=t=in' in graph and 'afade=t=out' in graph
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
    render_narrated_video(video, pieces, [voice, None], output, has_source_audio=True)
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
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b'fake-mp4')
        return {'path': str(output), 'filtergraph': 'loudnorm=I=-14.0'}

    monkeypatch.setattr('backend.services.studio.narration.render_narrated_video', fake_render)
    queued = {'plan': [], 'render': []}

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
    assert '他终于把藏了很久的真相说了出来。' in plan['script']
    assert plan['segments'][1]['audio_mode'] == 'original'
    edited = client.put('/studio/p1/narration', json={'segments': [
        {'id': plan['segments'][1]['id'], 'text': '', 'audio_mode': 'original'},
        {'id': plan['segments'][0]['id'], 'text': '先听这个结果，真相其实早就在抽屉里。', 'audio_mode': 'narration'},
        {'id': plan['segments'][2]['id'], 'text': '所以多年以后，雨停了他们才见面。', 'audio_mode': 'narration'},
    ]})
    assert edited.status_code == 200, edited.text
    body = edited.json()
    assert body['segments'][0]['audio_mode'] == 'original'
    assert body['segments'][1]['text'].startswith('先听这个结果')
    assert body['script'].startswith('先听这个结果')
    rendered = client.post('/studio/p1/narration/render')
    assert rendered.status_code == 200, rendered.text
    queued['render'][0][0](*queued['render'][0][1])
    done = client.get('/studio/p1/narration').json()
    assert done['status'] == 'rendered'
    assert done['has_video'] is True
    spoken = next(segment for segment in done['segments'] if segment['audio_mode'] == 'narration' and segment['text'])
    assert spoken['has_audio'] is True
    video = client.get('/studio/p1/narration/video')
    assert video.status_code == 200
    assert video.content == b'fake-mp4'
    audio = client.get(f"/studio/p1/narration/audio/{spoken['id']}")
    assert audio.status_code == 200
    assert client.get('/studio/p1/narration/subtitles.srt').status_code == 200
    rejected = client.post('/studio/p1/narration', json={'style': 'custom', 'target_duration': 60, 'order': 'chronological', 'voice': 'zh-CN-YunxiNeural', 'speed': 1})
    assert rejected.status_code == 422


def test_request_rejects_unknown_fields():
    with pytest.raises(Exception):
        NarrationRequest(style='compact_recap', target_duration=60, order='chronological', voice='zh-CN-YunxiNeural', speed=1, extra=True)
