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
    if '口播总字数' not in prompt and '扩写成' not in prompt:
        return json.dumps({'outline': ['他说出真相', '她因此离开', '雨停时重逢']}, ensure_ascii=False)
    assert '9999' not in prompt
    return json.dumps({
        'title': '雨停之前',
        'segments': [
            {'beat_id': 'b1', 'audio_mode': 'original', 'text': '他终于把藏了很久的真相说了出来。', 'quote': '说出真相', 'start': 9999, 'end': 10000},
            {'beat_id': 'b2', 'text': '所以她听完就决定离开。', 'quote': '决定离开', 'start': 1, 'end': 2},
            {'beat_id': 'b3', 'text': '多年以后，他们在雨停的车站重逢。', 'quote': '雨停了', 'start': 4, 'end': 9},
        ],
    }, ensure_ascii=False)


def test_narration_plan_is_one_script_and_ignores_fake_timestamps():
    plan = build_narration_plan(_story(), _entries(), style='compact_recap', llm=_llm, target_duration=60)
    assert plan.title == '雨停之前'
    assert plan.plan_source == 'llm'
    assert [segment.beat_id for segment in plan.segments] == ['b1', 'b2', 'b3']
    assert [segment.audio_mode for segment in plan.segments] == ['narration', 'narration', 'narration']
    assert '他终于把藏了很久的真相说了出来。' in plan.script
    assert '所以她听完就决定离开。' in plan.script
    assert '多年以后，他们在雨停的车站重逢。' in plan.script
    assert plan.segments[0].start < 30
    assert plan.segments[0].end <= 8
    assert all(segment.start < 100 for segment in plan.segments)
    assert plan.script.count('\n') == 2


def test_narration_falls_back_to_a_connected_script():
    plan = build_narration_plan(_story(), _entries(), style='casual', llm=lambda _prompt: '{}', target_duration=60)
    assert plan.plan_source == 'fallback'
    assert '模型没有返回' in plan.message
    assert [segment.beat_id for segment in plan.segments] == ['b1', 'b2', 'b3']
    assert plan.segments[0].audio_mode == 'narration'
    assert '说出真相' in plan.segments[0].text
    assert '这事，得从头讲' not in plan.script
    assert '不是成品解说' in plan.message
    assert '雨停了' in plan.segments[-1].text
    assert '揭示' not in plan.script


def test_long_story_keeps_connective_beats_and_aims_at_spoken_length():
    from backend.services.studio.narration import spoken_bounds, spoken_len
    roles = ['setup', 'rising', 'rising', 'turn', 'rising', 'climax', 'falling', 'resolution']
    beats = []
    for index, role in enumerate(roles):
        start = index * 140
        beats.append(StoryBeat(
            id=f'b{index + 1}', act='act2', role=role, summary=f'第{index + 1}段把故事往前推了一步',
            key_quote=f'原句{index + 1}', start=start, end=start + 30, start_row=index, end_row=index,
            importance=0.4,
        ))
    story = StoryMap(logline='一个人从误会走到和解。', beats=beats, duration_sec=1200, highlights=['b6'])
    low, high = spoken_bounds(90)
    sentence = '接着他把这一步的原因和后面的结果说清楚，让人听得懂情节是怎么连上的，前后才成为一件事，因此能跟上。'

    calls = {'expand': 0}

    def llm(prompt: str) -> str:
        if '口播总字数' not in prompt and '扩写成' not in prompt:
            return json.dumps({'outline': ['开端', '发展', '转折', '高潮', '结局']}, ensure_ascii=False)
        text = '太短了。'
        if '扩写成' in prompt:
            calls['expand'] += 1
            text = sentence
        segments = []
        for index in range(8):
            segments.append({'beat_id': f'b{index + 1}', 'text': text, 'quote': f'原句{index + 1}'})
        return json.dumps({'title': '从误会到和解', 'segments': segments}, ensure_ascii=False)

    plan = build_narration_plan(story, [], style='compact_recap', llm=llm, target_duration=90)
    assert [segment.beat_id for segment in plan.segments] == [f'b{index}' for index in range(1, 9)]
    assert any(segment.beat_id == 'b3' and '接着' in segment.text for segment in plan.segments)
    assert any(segment.beat_id == 'b4' for segment in plan.segments)
    assert plan.segments[5].beat_id == 'b6'
    assert calls['expand'] == 1
    assert spoken_len(plan.script) >= low
    assert spoken_len(plan.script) <= high
    assert sum(segment.end - segment.start for segment in plan.segments) > 90


def test_alignment_trims_extends_and_holds_without_overlap():
    trimmed = align_timeline([
        {'start': 0, 'end': 10, 'needed': 3, 'audio_mode': 'narration'},
        {'start': 20, 'end': 28, 'needed': 0, 'audio_mode': 'original'},
    ], 40)
    assert trimmed[0].play_end - trimmed[0].play_start == pytest.approx(3, abs=0.05)
    assert trimmed[0].pad == 0
    assert trimmed[0].duck == pytest.approx(0)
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
    assert plan['segments'][1]['audio_mode'] == 'narration'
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


def test_copied_summaries_become_spoken_simplified_commentary():
    """The failure Jason saw: each line restates a critic's beat note, in Traditional Chinese."""
    lines = [
        (0.0, 2.2, '我剛不是死了嗎'),
        (2.4, 5.0, '魂穿到了一個在鄉下生活了十八年的少女身上'),
        (5.2, 8.0, '姐姐說文科班有什麼好'),
        (8.2, 11.0, '搖搖非要去那所學校'),
        (11.2, 14.0, '姐姐死活不答應'),
        (14.2, 17.0, '班上有人笑她是鄉下來的'),
        (17.2, 20.0, '她把答案寫成了2B'),
        (20.2, 23.0, '密碼居然是她自己設計的'),
        (23.2, 26.5, '榮家和季家根本沒有關係'),
    ]
    entries = [{'start': start, 'end': end, 'text': text} for start, end, text in lines]
    notes = [
        ('b1', 'setup', '揭示主角身份與背景，引發衝突。', '我剛不是死了嗎', 0, 1, 0.0, 5.0),
        ('b2', 'rising', '搖搖對選校的熱情與姐姐的反對形成對比', '姐姐說文科班有什麼好', 2, 4, 5.2, 14.0),
        ('b3', 'turn', '主角在教室裡展現出對文科班的優越感。', '她把答案寫成了2B', 5, 6, 14.2, 20.0),
        ('b4', 'climax', '揭示核心密碼的設定，並暗示角色的特殊身份。', '密碼居然是她自己設計的', 7, 7, 20.2, 23.0),
        ('b5', 'resolution', '主角通過回憶揭示榮家與季家無關聯，暗示其真實目的。', '榮家和季家根本沒有關係', 8, 8, 23.2, 26.5),
    ]
    beats = [
        StoryBeat(
            id=beat_id, act='act2', role=role, summary=summary, key_quote=quote,
            start=start, end=end, start_row=start_row, end_row=end_row, importance=0.7,
        )
        for beat_id, role, summary, quote, start_row, end_row, start, end in notes
    ]
    story = StoryMap(
        logline='揭示主角身份，並引發衝突。',
        characters=[],
        beats=beats,
        duration_sec=26.5,
        highlights=['b4'],
    )
    commentary = (
        '我刚不是死了吗。再睁开眼，人已经变成了摇摇，一个在乡下活了十八年的少女，日子平淡得像从没死过。'
        '你要是只听见这一句，还不知道她为什么非走不可。'
        '姐姐觉得文科班没什么前途，摇摇却认准了那所学校。家里谁也劝不住，第一场仗就在选校这件事上打起来了，一个想出去，一个想把她留在原地。'
        '进了教室，有人笑她是乡下来的。摇摇没解释自己是谁，只把答案写成2B，满屋子的笑声一下子停住。这不是自嘲，是她把话原样扔回去。'
        '密码那关更扎眼。旁人拿它当了不得的秘密，围着猜了又猜，其实那串密码是摇摇自己设计的，她比谁都清楚门后有什么。'
        '直到末了才对得上：荣家和季家根本没有关系。她走这一趟，图的不是外人所以为的身世，是把这件事亲手了结，也让笑话她的人把话咽回去。'
        '听完你会记得的不是哪一段镜头，是摇摇怎么把别人的笑话和家里的反对，一件一件接了回去。'
    )

    def llm(prompt: str) -> str:
        if '请改写成解说' in prompt:
            return json.dumps({'title': '摇摇', 'script': commentary}, ensure_ascii=False)
        if '口播总字数' not in prompt and '扩写成' not in prompt:
            return json.dumps({'outline': ['揭示身份', '形成对比', '展现优越', '揭示密码', '暗示目的']}, ensure_ascii=False)
        return json.dumps({
            'title': '太奶',
            'segments': [
                {'beat_id': beat.id, 'text': f'{beat.summary}展現出後續的衝突。', 'quote': beat.key_quote}
                for beat in beats
            ],
        }, ensure_ascii=False)

    from backend.services.studio.narration import spoken_bounds, spoken_len
    plan = build_narration_plan(story, entries, style='compact_recap', llm=llm, target_duration=90, language='zh')
    script = plan.script
    low, high = spoken_bounds(90)
    assert plan.plan_source == 'llm'
    assert plan.message == ''
    assert [segment.beat_id for segment in plan.segments] == ['b1', 'b2', 'b3', 'b4', 'b5']
    assert all(segment.audio_mode == 'narration' for segment in plan.segments)
    assert spoken_len(script) >= low
    assert spoken_len(script) <= high
    assert spoken_len(script) == spoken_len(commentary)
    assert '揭示' not in script and '展现' not in script and '展現' not in script
    assert '主角' not in script and '这事，得从头讲' not in script and '没想到' not in script
    assert '為' not in script and '沒' not in script and '設計' not in script and '搖' not in script and '榮' not in script
    assert script.startswith('我刚不是死了吗')
    assert '摇摇' in script and '姐姐' in script and '2B' in script and '自己设计' in script
    assert '没有关系' in script
    assert plan.segments[0].text.startswith('我刚不是死了吗')
    assert '没有关系' in plan.segments[-1].text


def test_request_rejects_unknown_fields():
    with pytest.raises(Exception):
        NarrationRequest(style='compact_recap', target_duration=60, order='chronological', voice='zh-CN-YunxiNeural', speed=1, extra=True)
