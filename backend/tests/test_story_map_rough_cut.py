"""Story map quote grounding, rough-cut planning, draft conversion, and NLE compatibility."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.pipeline.clip_finder import WindowSize
from backend.services.studio.models import Draft, Scene
from backend.services.studio.rough_cut import RoughCutRequest, draft_from_plan, plan_rough_cut
from backend.services.studio.story_map import StoryBeat, StoryMap, build_story_map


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
    if '因果关系' in prompt:
        return json.dumps({
            'logline': '他说出真相，她离开，多年后两人在雨里重逢。',
            'characters': [
                {'name': '他', 'description': '隐瞒了钥匙的人'},
                {'name': '她', 'description': '听到真相后离开'},
            ],
            'links': [
                {'id': 'b1', 'caused_by': [], 'cause_of': ['b2', 'ghost']},
                {'id': 'b2', 'caused_by': ['b1'], 'cause_of': ['b3']},
                {'id': 'missing', 'caused_by': ['b1'], 'cause_of': []},
            ],
        }, ensure_ascii=False)
    beats = []
    if '说出真相' in prompt:
        beats.append({
            'summary': '他说出藏起的真相',
            'key_quote': '说出真相',
            'start_quote': '那天晚上他第一次说出真相',
            'end_quote': '原来钥匙，一直在抽屉里',
            'role': 'setup',
            'importance': 0.62,
            'highlights': ['真相'],
            'start': 9999,
            'end': 10000,
        })
    if '决定离开' in prompt:
        beats.append({
            'summary': '幻觉拍点',
            'key_quote': '这句话根本不在字幕里',
            'start_quote': '这句话根本不在字幕里',
            'end_quote': '另一句也不存在',
            'role': 'climax',
            'importance': 0.99,
            'start': 1,
            'end': 2,
        })
        beats.append({
            'summary': '她决定离开',
            'key_quote': '决定离开',
            'start_quote': '她听完以后决定离开',
            'end_quote': '她听完以后决定离开',
            'role': 'climax',
            'importance': 0.91,
            'highlights': ['离开'],
            'start': 0,
            'end': 1,
        })
    if '车站重逢' in prompt:
        beats.append({
            'summary': '车站重逢后雨停了',
            'key_quote': '雨停了',
            'start_quote': '三年后他们在车站重逢',
            'end_quote': '火车开走的时候雨停了',
            'role': 'resolution',
            'importance': 0.74,
            'start': 4,
            'end': 9,
        })
    return json.dumps({'beats': beats}, ensure_ascii=False)


def test_story_map_aligns_quotes_and_drops_hallucinated_timestamps():
    story = build_story_map(_entries(), llm=_llm, window=WindowSize(600, 20, 8000, 'test'))
    assert story.source == 'llm'
    assert '真相' in story.logline and '离开' in story.logline
    assert story.logline.endswith('。')
    assert all(len(person.name) >= 2 for person in story.characters)
    assert story.beats[0].start_row == 0
    assert story.beats[-1].end_row == 5
    assert story.beats[0].start == pytest.approx(0.0)
    assert story.beats[-1].end == pytest.approx(22.0)
    covered = []
    for earlier, later in zip(story.beats, story.beats[1:]):
        assert earlier.end_row + 1 == later.start_row
        assert earlier.end <= later.start + 0.05
        covered.append(earlier)
    assert '幻觉' not in ' '.join(beat.summary for beat in story.beats)
    assert '真相' in story.beats[0].summary and '离开' in story.beats[0].summary
    assert story.highlights == ['b1']
    assert all(beat.start < 100 for beat in story.beats)


def test_contiguous_windows_cover_every_row_and_highlights_are_not_the_first_n():
    from backend.services.studio.story_map import scene_windows, _FAILED_SUMMARY
    rows = []
    clock = 0.0
    for index in range(90):
        if index and index % 30 == 0:
            clock += 12
        rows.append({'start': clock, 'end': clock + 2.0, 'text': f'第{index}句，有人把一件具体的事做完了。'})
        clock += 2.4

    class _Row:
        def __init__(self, start, end, text):
            self.start, self.end, self.text = start, end, text

    windows = scene_windows([_Row(item['start'], item['end'], item['text']) for item in rows])
    assert windows[0][0] == 0 and windows[-1][1] == len(rows) - 1
    for earlier, later in zip(windows, windows[1:]):
        assert earlier[1] + 1 == later[0]
    assert len(windows) <= 80

    def llm(prompt: str) -> str:
        if '核心冲突' in prompt or '因果关系' in prompt:
            return json.dumps({
                'logline': '事情从开头一直做到最后，中间出现了一次真正的转折。',
                'core_conflict': '有人想拦住这件事。',
                'characters': [{'name': '对方', 'description': '不该出现'}, {'name': '阿妍', 'description': '把事情做完的人'}],
            }, ensure_ascii=False)
        body = prompt.split('字幕：', 1)[-1]
        import re
        match = re.search(r'第(\d+)句', body)
        number = match.group(1) if match else '0'
        hot = '第60句' in body
        summary = '第60句里，阿妍把一件具体的事做完了，阿妍因此遇到了反转。' if hot else f'第{number}句里，有人把一件具体的事做完了。'
        return json.dumps({
            'summary': summary,
            'key_quote': '有人把一件具体的事做完了[p22.0s]',
            'role': 'climax' if hot else 'rising',
            'importance': 0.95 if hot else 0.4,
        }, ensure_ascii=False)

    story = build_story_map(rows, llm=llm)
    assert story.beats[0].start_row == 0
    assert story.beats[-1].end_row == len(rows) - 1
    for earlier, later in zip(story.beats, story.beats[1:]):
        assert earlier.end_row + 1 == later.start_row
        assert earlier.end <= later.start + 0.05
    assert len(story.beats) == len(windows)
    assert all(beat.summary != _FAILED_SUMMARY for beat in story.beats)
    assert len({beat.summary for beat in story.beats}) == len(story.beats)
    assert story.highlights[0] == story.beats[0].id
    assert story.highlights[-1] == story.beats[-1].id
    if len(story.beats) > 6:
        assert len(story.highlights) < len(story.beats)
    by_id = {beat.id: beat for beat in story.beats}
    assert [by_id[item].start for item in story.highlights] == sorted(by_id[item].start for item in story.highlights)
    assert any(item == beat.id for beat in story.beats if '第60句' in beat.summary for item in story.highlights)
    assert '对方' not in [person.name for person in story.characters]
    assert '阿妍' not in [person.name for person in story.characters]
    assert all('[p22.0s]' not in beat.key_quote for beat in story.beats)


def test_story_map_windows_cover_a_long_transcript_without_raw_timestamps():
    rows = []
    clock = 0.0
    for index in range(90):
        # A pause every 30 cues splits the hour into several minute-scale windows.
        if index and index % 30 == 0:
            clock += 12
        rows.append({'start': clock, 'end': clock + 2.0, 'text': f'第{index}句，有人把一件具体的事做完了。'})
        clock += 2.4
    story = build_story_map(rows, llm=_llm, window=WindowSize(6, 1, 400, 'test'))
    assert len(story.beats) >= 2
    assert story.beats[0].start_row == 0
    assert story.beats[-1].end_row == len(rows) - 1
    for earlier, later in zip(story.beats, story.beats[1:]):
        assert earlier.end_row + 1 == later.start_row
        assert earlier.end <= later.start + 0.05
    assert {beat.id for beat in story.beats} == {f'b{i}' for i in range(1, len(story.beats) + 1)}
    assert len(story.beats) <= 80


def test_story_map_falls_back_to_transcript_when_the_model_returns_nothing():
    story = build_story_map(_entries(), llm=lambda _prompt: '{}', window=WindowSize(600, 20, 8000, 'test'))
    assert story.source == 'transcript'
    assert story.beats
    assert story.beats[0].start == pytest.approx(0.0)
    assert story.beats[-1].end == pytest.approx(22.0)
    assert story.logline


def test_story_map_keeps_the_opening_and_writes_simplified_events():
    lines = [
        (0.0, 2.0, '我剛不是死了嗎'),
        (2.2, 4.4, '魂穿到了一個在鄉下生活了十八年的少女身上'),
        (4.6, 7.0, '姐姐說文科班有什麼好'),
        (7.2, 9.4, '搖搖非要去那所學校'),
        (9.6, 12.0, '姐姐死活不答應'),
        (12.2, 14.4, '班上有人笑她是鄉下來的'),
        (14.6, 17.0, '她把答案寫成了2B'),
        (17.2, 19.4, '同學們都愣住了'),
        (19.6, 22.0, '密碼居然是她自己設計的'),
        (22.2, 25.0, '榮家和季家根本沒有關係'),
    ]
    entries = [{'start': start, 'end': end, 'text': text} for start, end, text in lines]

    def llm(prompt: str) -> str:
        if '因果关系' in prompt:
            return json.dumps({
                'logline': '揭示主角身份，並引發衝突。',
                'characters': [{'name': '搖搖', 'description': '魂穿而來的少女'}, {'name': '姐姐', 'description': '反對選校'}],
            }, ensure_ascii=False)
        if '请重写这一段' in prompt and ('死了' in prompt or '刚不是' in prompt or '剛不是' in prompt):
            return json.dumps({'beats': [{
                'summary': '摇摇刚醒过来，发现自己刚才死了一次，后来又发现密码是自己设计的。',
                'key_quote': '我刚不是死了吗',
                'start_quote': '我刚不是死了吗',
                'end_quote': '魂穿到了一个在乡下生活了十八年的少女身上',
                'role': 'setup',
                'importance': 0.66,
            }]}, ensure_ascii=False)
        if '请重写这一段' in prompt:
            return json.dumps({'beats': [{
                'summary': '她发现密码是自己设计的，两家并没有关系。',
                'key_quote': '密码居然是她自己设计的',
                'start_quote': '密码居然是她自己设计的',
                'end_quote': '荣家和季家根本没有关系',
                'role': 'climax',
                'importance': 0.9,
            }]}, ensure_ascii=False)
        if '密码居然' in prompt or '密碼居然' in prompt:
            return json.dumps({'beats': [{
                'summary': '揭示核心密碼的設定，並暗示角色的特殊身份。',
                'key_quote': '密碼居然是她自己設計的',
                'start_quote': '密碼居然是她自己設計的',
                'end_quote': '榮家和季家根本沒有關係',
                'role': 'climax',
                'importance': 0.9,
            }]}, ensure_ascii=False)
        return json.dumps({'beats': []}, ensure_ascii=False)

    story = build_story_map(entries, llm=llm, window=WindowSize(600, 20, 8000, 'test'), language='zh')
    assert story.beats[0].start == pytest.approx(0.0)
    assert '死了' in story.beats[0].summary
    assert '揭示' not in ' '.join(beat.summary for beat in story.beats)
    assert any('密码' in beat.summary or '设计' in beat.summary for beat in story.beats)
    spoken = ' '.join(beat.summary for beat in story.beats) + story.logline
    assert '為' not in spoken and '設計' not in spoken and '並' not in spoken
    assert all(person.name not in {'不知', '刚刚', '就知', '好好', '谢谢', '多多', '家大小姐'} for person in story.characters)


def test_story_map_prompt_asks_for_events_and_simplified_chinese():
    from backend.services.studio.story_map import _window_prompt
    from backend.pipeline.editorial_v2.discourse_index import build_discourse_document
    doc = build_discourse_document(_entries())
    prompt = _window_prompt(doc, 0, len(doc.rows) - 1, simplified=True)
    assert '谁对谁做了什么' in prompt
    assert '简体中文' in prompt
    assert '宁缺毋滥' not in prompt
    assert '上一段摘要' not in prompt
    assert '核对' not in prompt


def test_long_story_map_chunks_retries_json_and_drops_subtitle_fragments():
    import re
    rows = []
    clock = 0.0
    for index in range(320):
        text = f'第{index}句对白，人物做了一件具体的事。' if index % 50 == 0 else f'终于笑笑{index}'
        rows.append({'start': clock, 'end': clock + 1.1, 'text': text})
        clock += 1.3
    calls = {'n': 0, 'bad': True}

    def llm(prompt: str) -> str:
        calls['n'] += 1
        if '核心冲突' in prompt or '因果关系' in prompt:
            return json.dumps({
                'logline': '人物把一件件具体的事做完，旁人一直在笑。',
                'core_conflict': '人物把这段里的事做完了。',
                'characters': [{'name': '人物', 'description': '一路把事情做完的人'}],
            }, ensure_ascii=False)
        if '请重写这一段' in prompt:
            match = re.search(r'(第\d+句对白，人物做了一件具体的事。?)', prompt)
            quote = match.group(1) if match else '人物把这件事做完了'
            return json.dumps({'beats': [{
                'summary': '人物把这段里的事做完了，旁边的人开始起哄。',
                'key_quote': '祭聖英是我兒子',
                'start_quote': quote,
                'end_quote': quote,
                'role': 'rising',
                'importance': 0.8,
                'highlights': ['衝突'],
            }]}, ensure_ascii=False)
        if calls['bad']:
            calls['bad'] = False
            return '这不是 JSON'
        match = re.search(r'(第\d+句对白，人物做了一件具体的事。?)', prompt)
        if not match:
            return '{"beats":[]}'
        quote = match.group(1)
        short = re.search(r'(终于笑笑\d+)', prompt)
        return json.dumps({'beats': [{
            'summary': short.group(1) if short else '终于笑笑',
            'key_quote': '祭聖英是我兒子',
            'start_quote': quote,
            'end_quote': quote,
            'role': 'rising',
            'importance': 0.8,
            'highlights': ['衝突'],
        }]}, ensure_ascii=False)

    story = build_story_map(rows, llm=llm, language='zh')
    assert calls['n'] >= 4
    assert story.source == 'llm'
    assert story.core_conflict
    assert all('著' not in beat.key_quote and '兒' not in beat.key_quote for beat in story.beats)
    assert any('冲突' in ' '.join(beat.highlights) for beat in story.beats)
    assert all(not re.fullmatch(r'终于笑笑\d*', beat.summary) for beat in story.beats)
    assert all(len(re.sub(r'\s+', '', beat.summary)) > 6 for beat in story.beats)
    assert story.beats == sorted(story.beats, key=lambda beat: beat.start)


def test_gap_placeholder_fragment_logline_overlap_and_zhu():
    from backend.services.studio.story_map import (
        _FAILED_SUMMARY, _is_fragment_summary, _resolve_overlaps, _simplify_text,
    )
    assert _simplify_text('还活著吗') == '还活着吗'
    assert _simplify_text('看著') == '看着'
    assert _simplify_text('跟著') == '跟着'
    cues = ['终于笑笑', '五年间为我们', '辜贺了八个世纪', '各位', '之后大家对节目组有什么意见', '尽管跟我提']
    joined = '终于笑笑。五年间为我们。辜贺了八个世纪 各位。之后大家对节目组有什么意见。尽管跟我提'
    assert _is_fragment_summary(joined, cues)
    assert _is_fragment_summary('他是我的女儿。从此在农村长大。不懂规矩', [
        '他是我的女儿', '从此在农村长大', '不懂规矩',
    ])
    assert _is_fragment_summary('她决定离开', ['她听完以后决定离开']) is False
    cue_lines = ['终于笑笑', '五年间为我们', '辜贺了八个世纪', '各位', '之后大家对节目组有什么意见', '尽管跟我提']
    lines = [(index * 3.0, index * 3.0 + 2.2, text) for index, text in enumerate(cue_lines)]
    lines.append((18.0, 22.0, '最后她把信烧了，两个人再也不提这件事。'))
    entries = [{'start': start, 'end': end, 'text': text} for start, end, text in lines]

    def llm(prompt: str) -> str:
        if '核心冲突' in prompt or '因果关系' in prompt:
            return json.dumps({
                'logline': joined,
                'core_conflict': '终于笑笑。五年间为我们。',
                'characters': [],
            }, ensure_ascii=False)
        return json.dumps({
            'summary': '终于笑笑。五年间为我们。',
            'key_quote': '终于笑笑[p22.0s]',
            'role': 'rising',
            'importance': 0.2,
        }, ensure_ascii=False)

    story = build_story_map(entries, llm=llm, window=WindowSize(600, 20, 8000, 'test'), language='zh')
    assert story.beats[0].summary == _FAILED_SUMMARY
    assert story.beats[0].start_row == 0 and story.beats[-1].end_row == len(entries) - 1
    assert story.beats[0].id not in story.highlights
    assert '终于笑笑' not in story.logline
    assert '终于笑笑' not in (story.core_conflict or '')
    assert all(beat.summary != _FAILED_SUMMARY for beat in story.beats if beat.id in story.highlights)
    assert '[p22.0s]' not in ' '.join(beat.key_quote for beat in story.beats)
    overlapped = _resolve_overlaps([
        {'start': 0, 'end': 10, 'summary': '甲把信交给了乙，事情因此变了。', 'importance': 0.4},
        {'start': 8, 'end': 16, 'summary': '乙当众拆开了信，两人吵了起来。', 'importance': 0.8},
    ])
    assert overlapped[0]['end'] <= overlapped[1]['start'] + 0.05
    assert overlapped[0]['start'] < overlapped[1]['start']


def test_prompt_eval_below_context_is_not_discarded(monkeypatch):
    import httpx
    from backend.services.studio import ollama_chat
    prompt = '字' * 4000
    seen = {}

    def post(url, json=None, **_kwargs):
        seen['num_ctx'] = json['options']['num_ctx']
        request = httpx.Request('POST', url)
        return httpx.Response(
            200,
            json={'message': {'content': '她把整件事讲完了。'}, 'prompt_eval_count': 2379},
            request=request,
        )

    monkeypatch.setattr(ollama_chat, 'active_ollama', lambda: ('http://127.0.0.1:11434', 'qwen3:8b'))
    monkeypatch.setattr(httpx, 'post', post)
    assert ollama_chat.prompt_was_truncated(2379, 8192) is False
    assert ollama_chat.prompt_was_truncated(8000, 8192) is True
    assert ollama_chat.ollama_chat_if_local(prompt, max_tokens=512) == '她把整件事讲完了。'
    assert seen['num_ctx'] > 2379


def test_truncated_overview_keeps_logline_and_names_stay_people():
    from backend.services.studio.story_map import (
        _is_fragment_summary, _parse_json, _recurring_names,
    )
    cut_off = (
        '{"logline":"荣愿解开了佩老师的题，后来两人起了冲突。","core_conflict":"佩老师忌惮荣愿。",'
        '"characters":[{"name":"荣愿","description":"学生"},{"name":"佩老'
    )
    parsed = _parse_json(cut_off)
    assert parsed['logline'].startswith('荣愿解开')
    assert parsed['core_conflict'].startswith('佩老师')
    assert parsed['characters'][0]['name'] == '荣愿'
    assert _parse_json('{"name":"发生争","description":"词碎片"}') == {}
    sentence = '佩老师给荣愿布置了一道难题，荣愿竟然解出来了，引发佩老师的嫉妒和计划。'
    assert _is_fragment_summary(sentence, ['佩老师出了一道题']) is False
    assert _is_fragment_summary('揭示特殊身份', []) is True

    class _Row:
        def __init__(self, text):
            self.text = text

    rows = [
        _Row('当初我与先生说过这句话'),
        _Row('当初我与先生又说了一遍'),
        _Row('的荣家大小姐回来了'),
        _Row('我说姐姐你怎么了'),
        _Row('小云向荣小姐问了一句'),
        _Row('荣小姐说她知道了'),
        _Row('荣小姐问他还记不记得'),
        _Row('你应该说清楚'),
        _Row('你应该说第二遍'),
        _Row('理所当然说了一句'),
        _Row('理所当然又说了一句'),
        _Row('应怕说了出来'),
        _Row('应怕说了第二遍'),
    ]
    names = _recurring_names(rows)
    assert '荣小姐' in names
    assert '当初我与先生' not in names
    assert '的荣家大小姐' not in names
    assert '我说姐姐' not in names
    assert '你怎么' not in names
    assert '小云向荣小姐' not in names
    assert '应该' not in names
    assert '应怕' not in names
    assert '李所当然' not in names
    assert '所当然' not in names
    from backend.services.studio.story_map import _pick_highlights
    flat = _pick_highlights([
        {'id': 'b1', 'summary': '有人按顺序把这段里的事做完了。', 'importance': 0.5, 'start': 0, 'end': 30, 'role': 'setup'},
        {'id': 'b2', 'summary': '她决定把信烧掉，事情因此反转。', 'importance': 0.5, 'start': 40, 'end': 70, 'role': 'rising'},
        {'id': 'b3', 'summary': '大家各自回家。', 'importance': 0.5, 'start': 80, 'end': 100, 'role': 'resolution'},
    ])
    assert [beat['id'] for beat in flat] == ['b1', 'b2', 'b3']
    long = []
    for index in range(12):
        long.append({
            'id': f'b{index + 1}',
            'summary': '她决定离开。' if index == 9 else '有人把这段里的事做完了。',
            'importance': 0.8 if index == 0 else 0.4,
            'start': index * 180,
            'end': index * 180 + 60,
            'role': 'setup',
        })
    spread = _pick_highlights(long)
    spread_ids = [beat['id'] for beat in spread]
    assert 6 <= len(spread_ids) <= 8
    assert 'b1' in spread_ids and 'b10' in spread_ids and 'b12' in spread_ids
    assert len(spread_ids) < len(long)
    assert [beat['start'] for beat in spread] == sorted(beat['start'] for beat in spread)
    assert all(abs(int(left[1:]) - int(right[1:])) > 1 for left, right in zip(spread_ids, spread_ids[1:]))


def test_copied_summary_is_replaced_or_dropped_and_names_stay_people():
    copied = '有人质疑2B答对数学题的合理性，认为他作弊，但最终承认他答对了，引发对他的能力和未来的讨论。'
    rows = [
        (0.0, 30.0, '老师把数学题写在黑板上。'),
        (32.0, 62.0, '有人质疑2B这个选项。'),
        (80.0, 110.0, '理发师拿起剪刀。'),
        (112.0, 150.0, '两个人为头发吵了起来。'),
        (170.0, 200.0, '他们走进季家的院子。'),
        (202.0, 240.0, '保险箱的密码写在纸条上。'),
        (260.0, 300.0, '她被调去了文学班。'),
        (302.0, 340.0, '教室里有人在抽烟。'),
        (360.0, 400.0, '叶哥递过一支烟。'),
        (402.0, 440.0, '两个人站在走廊里。'),
    ]
    entries = [{'start': start, 'end': end, 'text': text} for start, end, text in rows]
    prompts: list[str] = []

    def llm(prompt: str) -> str:
        prompts.append(prompt)
        if '因果关系' in prompt or '全片' in prompt:
            return json.dumps({
                'logline': '开头有人讨论一道数学题，中段理发后又去了季家，后段她被调去文学班，教室里有人抽烟。',
                'core_conflict': '祭圣英是摇摇的弟弟，荣总是摇摇的姐姐。',
                'characters': [
                    {'name': '应该', 'description': '普通词'},
                    {'name': '李所当然', 'description': '从理所当然里拆出来的'},
                    {'name': '荣小姐', 'description': '摇摇的姐姐'},
                    {'name': '容小姐', 'description': '同一人'},
                    {'name': '荣誉小姐', 'description': '同一人'},
                    {'name': '祭圣英', 'description': '摇摇的弟弟'},
                ],
            }, ensure_ascii=False)
        body = prompt.split('字幕：', 1)[-1]
        if '只根据这一段' in prompt or '上一次的摘要不能用' in prompt:
            if '剪刀' in body or '头发' in body:
                return json.dumps({
                    'summary': '理发师拿起剪刀，两个人为头发吵了起来。',
                    'key_quote': '两个人为头发吵了起来',
                    'role': 'turn',
                    'importance': 0.84,
                }, ensure_ascii=False)
            if '季家' in body or '密码' in body:
                return json.dumps({
                    'summary': '他们走进季家，保险箱的密码写在纸条上。',
                    'key_quote': '保险箱的密码写在纸条上',
                    'role': 'rising',
                    'importance': 0.7,
                }, ensure_ascii=False)
            if '文学' in body or '抽烟' in body:
                return json.dumps({
                    'summary': '她被调去文学班，教室里有人在抽烟。',
                    'key_quote': '教室里有人在抽烟',
                    'role': 'rising',
                    'importance': 0.66,
                }, ensure_ascii=False)
        if '数学' in body or '2B' in body:
            return json.dumps({
                'summary': '老师把数学题写在黑板上，有人质疑2B这个选项。',
                'key_quote': '有人质疑2B这个选项',
                'role': 'setup',
                'importance': 0.5,
            }, ensure_ascii=False)
        return json.dumps({
            'summary': copied,
            'key_quote': '有人质疑2B这个选项',
            'role': 'rising',
            'importance': 0.5,
        }, ensure_ascii=False)

    story = build_story_map(entries, llm=llm, window=WindowSize(600, 20, 8000, 'test'))
    assert all('上一段摘要' not in prompt for prompt in prompts)
    summaries = [beat.summary for beat in story.beats]
    assert summaries.count(copied) == 0
    assert summaries.count('本段未能生成摘要') == 1
    assert any('头发' in text or '剪刀' in text for text in summaries)
    assert any('密码' in text or '季家' in text for text in summaries)
    assert any('文学' in text or '抽烟' in text for text in summaries)
    assert len(set(summaries)) == len(summaries)
    assert len(story.highlights) < len(story.beats)
    names = [person.name for person in story.characters]
    assert '应该' not in names
    assert '李所当然' not in names
    assert '姐姐' not in names and '季家' not in names
    assert '荣小姐' not in names and '容小姐' not in names and '荣誉小姐' not in names
    assert '祭圣英' not in names
    assert all('弟弟' not in (person.description or '') and '姐姐' not in (person.description or '') for person in story.characters)
    assert '弟弟' not in (story.core_conflict or '')
    assert '姐姐' not in (story.core_conflict or '')
    assert '继承人' not in (story.core_conflict or '')
    assert '数学' in story.logline
    assert '理发' in story.logline or '头发' in story.logline or '剪刀' in story.logline
    assert '抽烟' in story.logline or '文学' in story.logline
    assert '，' in story.logline


def test_verification_rewrites_a_threat_and_keeps_a_usable_summary():
    rows = [
        (0.0, 30.0, '父亲说再闹就把你送回乡下。'),
        (32.0, 70.0, '女儿低头没有接话。'),
        (90.0, 120.0, '摇摇把信交给了姐姐。'),
        (122.0, 160.0, '姐姐把信收了起来。'),
    ]
    entries = [{'start': start, 'end': end, 'text': text} for start, end, text in rows]

    def llm(prompt: str) -> str:
        if '改写是否比原摘要' in prompt:
            return '[{"id":"w0","better":"rewrite"}]'
        if '核对' in prompt:
            return '[{"id":"w0","ok":false,"rewrite":"父亲威胁要把女儿送回乡下，这件事还没有发生。"},{"id":"w1","ok":true,"rewrite":""}]'
        if '因果关系' in prompt:
            return json.dumps({
                'logline': '父亲把女儿送回了乡下，后来又发生了血缘秘密。',
                'core_conflict': '季家的继承人在争夺密码。',
                'characters': [
                    {'name': '姐姐', 'description': '摇摇的亲属'},
                    {'name': '季家', 'description': '大家族'},
                    {'name': '父亲', 'description': '最终把女儿送回乡下的人'},
                    {'name': '啊啊', 'description': '噪音'},
                ],
            }, ensure_ascii=False)
        if '送回乡下' in prompt:
            return json.dumps({
                'summary': '父亲最终把女儿送回了乡下。',
                'key_quote': '送回乡下',
                'role': 'rising',
                'importance': 0.55,
            }, ensure_ascii=False)
        return json.dumps({
            'summary': '摇摇把信交给了姐姐，姐姐把信收了起来。',
            'key_quote': '摇摇把信交给了姐姐',
            'role': 'rising',
            'importance': 0.4,
        }, ensure_ascii=False)

    story = build_story_map(entries, llm=llm, window=WindowSize(600, 20, 8000, 'test'))
    assert any('送回' in beat.summary for beat in story.beats)
    assert all(beat.summary != '本段未能生成摘要' for beat in story.beats)
    names = [person.name for person in story.characters]
    assert '姐姐' not in names
    assert '季家' not in names
    assert '啊啊' not in names
    assert '继承人' not in (story.core_conflict or '')
    assert story.core_conflict
    assert not story.core_conflict.startswith('主要的冲突是：')
    assert '血缘' not in story.logline
    assert '送回' in story.logline or '信' in story.logline


def test_bare_array_checks_match_by_position_and_keep_sentences():
    from backend.services.studio.story_map import (
        _apply_spelling, _cut_from_longer_name, _ground_overview, _match_checks, _parse_json, _relation_style_name,
        _same_person,
    )
    parsed = _parse_json(
        '[{"id":"w0","ok":false,"rewrite":"父亲只是在威胁"},{"id":"w1","ok":true,"rewrite":""}]'
    )
    assert [item['id'] for item in parsed['items']] == ['w0', 'w1']
    chunk = [{'key': 'w8'}, {'key': 'w9'}]
    matched = _match_checks(chunk, parsed)
    assert matched[0]['rewrite'] == '父亲只是在威胁'
    assert matched[1]['ok'] is True
    renumbered = _parse_json('[{"id":"w0","ok":false,"rewrite":"第一段"},{"id":"w0","ok":false,"rewrite":"第二段"}]')
    by_place = _match_checks([{'key': 'w4'}, {'key': 'w5'}], renumbered)
    assert [item['rewrite'] for item in by_place] == ['第一段', '第二段']
    sentence = '容日向向姐姐讲述自己魂穿的事，经历了母亲去世后的漂泊，现在试图让姐姐品尝红酒。'
    grounded = _ground_overview(sentence, [sentence], 300)
    assert '，' in grounded
    assert grounded.count('。') == 0
    assert _same_person('荣愿', '荣小姐') is False
    assert _same_person('荣小姐', '荣誉小姐') is True
    assert _apply_spelling('荣愿称她为荣愿姐姐', {'荣愿': '荣小姐'}) == '荣小姐称她为荣愿姐姐'
    assert _cut_from_longer_name('季顺', '季顺英是我儿子')
    assert _cut_from_longer_name('容日向', '容日向姐姐说了这句话')
    assert not _cut_from_longer_name('荣小姐', '荣小姐说她知道了')
    assert _relation_style_name('荣家姐姐')
    from backend.services.studio.story_map import _once_only_fragment, _people_mentioned
    assert _once_only_fragment('阳意', '阳意问了一句')
    assert not _once_only_fragment('摇摇', '摇摇非要去')
    assert _people_mentioned('容日向姐姐说容日向姐姐还在。', '容日向姐姐说容日向姐姐还在。') == []
    from backend.services.studio.story_map import (
        _clean_person_name, _compose_conflict, _description_from_summaries, _names_addressed,
    )
    noisy = (
        '不知道他说了一句。不知道她又说。刚刚说了两遍。刚刚又说。'
        '好好说了一遍。好好又说。而荣小姐说了话。而荣小姐又问。'
        '荣誉小姐说她知道。荣誉小姐问了一句。家大小姐说了。家大小姐又说。'
        '个个说了。个个又说。谢谢说了。谢谢又说。'
    )
    found = _names_addressed(noisy)
    assert '不知' not in found and '刚刚' not in found and '好好' not in found
    assert '个个' not in found and '谢谢' not in found and '家大小姐' not in found
    assert '而荣小姐' not in found
    assert '荣小姐' in found and '荣誉小姐' in found
    assert _clean_person_name('但荣小姐') == '荣小姐'
    assert _clean_person_name('儿哥') == ''
    assert _clean_person_name('同学们') == ''
    assert _clean_person_name('叶哥') == '叶哥'
    cast = _people_mentioned(
        '有人反对，但荣小姐不认。龙总只是被质问。',
        '荣小姐说她不认。荣小姐又说了一遍。荣誉小姐问了一句。荣誉小姐又问。季总说了。季总又说。容小姐说了。容小姐又问。阿妍说了。阿妍又问。',
    )
    assert '但荣小姐' not in cast
    assert cast[0] in {'荣小姐', '荣誉小姐', '季总', '容小姐', '阿妍'}
    assert '龙总' not in cast
    assert set(cast) <= {'荣小姐', '荣誉小姐', '季总', '容小姐', '阿妍'}
    traditional = '榮小姐說她不認。榮小姐又問了一句。'
    from_traditional = _people_mentioned('荣小姐不肯认下这个孩子，事情因此变了。', traditional)
    assert '荣小姐' in from_traditional
    assert '榮小姐' not in from_traditional
    assert _description_from_summaries('荣小姐', ['有人反对，但荣小姐不认']) == ''
    assert _description_from_summaries('龙总', ['质问龙总']) == ''
    assert _description_from_summaries('荣小姐', ['荣小姐不肯认下这个孩子']) == '荣小姐不肯认下这个孩子'
    bridged = _people_mentioned(
        '容小姐说不认。容小姐又说。荣誉小姐问了一句。荣誉小姐又问。',
        '荣小姐说了话。荣小姐又说。荣小姐再问。龙总来过。',
    )
    assert bridged == ['荣小姐']
    assert '容小姐' not in bridged and '荣誉小姐' not in bridged and '龙总' not in bridged
    plain = _people_mentioned(
        '祭圣英还活着。',
        '叶哥来了。叶哥又来了。摇摇笑了。摇摇走了。祭圣英还在。祭圣英又来了。就知道了。刚刚好。好好的。不知说了。不知又说。',
    )
    assert '叶哥' in plain and '摇摇' in plain and '祭圣英' in plain
    assert '就知' not in plain and '刚刚' not in plain and '好好' not in plain and '不知' not in plain
    quoted = _people_mentioned(
        '祭圣英还活着。祭圣英又出现了。',
        '荣小姐说了。荣小姐又说。祭圣英来过。',
    )
    assert '祭圣英' in quoted
    assert '祭圣英' not in _people_mentioned('', '荣小姐说了。荣小姐又说。祭圣英来过。')
    one_name = _compose_conflict(
        [
            {'summary': '有人让叶哥展示自己的实力，并要求剪辑一段内容。', 'start': 0, 'end': 10, 'importance': 0.4},
            {'summary': '荣总批评女儿行为大胆，祭宗提到早儿还活着。', 'start': 20, 'end': 40, 'importance': 0.8, 'role': 'turn'},
            {'summary': '事情到这里收住了。', 'start': 50, 'end': 60, 'importance': 0.4},
        ],
        [
            '有人让叶哥展示自己的实力，并要求剪辑一段内容，众人看着。',
            '荣总批评女儿行为大胆，祭宗提到早儿还活着，屋里很安静。',
            '事情到这里收住了，没有人再说话。',
        ],
        ['荣总'],
    )
    assert one_name == '围绕荣总的分歧贯穿全片。'
    assert '剪辑' not in one_name and '祭宗' not in one_name
    conflict = _compose_conflict(
        [
            {'summary': '回应说她才知道这件事，个人也问了一句。', 'start': 0, 'end': 10, 'importance': 0.4},
            {'summary': '她决定离开，两个人因此争吵。', 'start': 20, 'end': 30, 'importance': 0.5},
            {'summary': '她再次决定把话说完，争吵还没停。', 'start': 40, 'end': 50, 'importance': 0.5},
        ],
        ['回应说她才知道这件事', '她决定离开', '争吵还没停'],
        ['不知', '好好', '而荣小姐'],
    )
    assert '不知' not in conflict and '好好' not in conflict and '而荣' not in conflict
    assert '回应' not in conflict and '才知' not in conflict
    assert '拒绝、离开' not in conflict
    assert conflict.endswith('。')
    beats = []
    for index in range(11):
        beats.append({
            'id': f'b{index + 1}',
            'summary': '甲说了一句，乙回了一句，丙又说了一句。',
            'importance': 0.4,
            'start': index * 80,
            'end': index * 80 + 70,
            'role': 'rising',
        })
    from backend.services.studio.story_map import _pick_highlights
    spread = [beat['id'] for beat in _pick_highlights(beats)]
    assert spread[0] == 'b1' and spread[-1] == 'b11'
    assert len(spread) == 6
    assert all(abs(int(left[1:]) - int(right[1:])) > 1 for left, right in zip(spread, spread[1:]))


def test_highlights_follow_turns_not_time_slices():
    from backend.services.studio.story_map import _pick_highlights
    beats = [
        {'id': 'b1', 'summary': '她魂穿到了一个乡下少女身上。', 'importance': 0.5, 'start': 0, 'end': 40, 'role': 'hook'},
        {'id': 'b2', 'summary': '父亲说了一句，女儿回了一句，季总又说了一句。', 'importance': 0.9, 'start': 50, 'end': 90, 'role': 'rising'},
        {'id': 'b3', 'summary': '太奶奶还活着，真实身份揭开了。', 'importance': 0.6, 'start': 100, 'end': 140, 'role': 'turn'},
        {'id': 'b4', 'summary': '大家沉默了一会儿。', 'importance': 0.8, 'start': 150, 'end': 180, 'role': 'rising'},
        {'id': 'b5', 'summary': '她决定把真相说出来。', 'importance': 0.55, 'start': 400, 'end': 440, 'role': 'resolution'},
    ]
    picked = [beat['id'] for beat in _pick_highlights(beats)]
    assert picked[0] == 'b1'
    assert picked[-1] == 'b5'
    assert 'b3' in picked
    assert 'b2' not in picked


def test_frequent_spelling_wins_and_noise_is_not_a_name():
    from backend.services.studio.story_map import _canonical_map, _recurring_names

    class _Row:
        def __init__(self, text):
            self.text = text

    rows = [
        _Row('荣誉小姐说她知道了'),
        _Row('荣誉小姐问他还记不记得'),
        _Row('荣誉小姐把信放下'),
        _Row('荣小姐说了一句'),
        _Row('啊啊说了两遍'),
        _Row('啊啊又说了一遍'),
        _Row('嗯呃叫了一声'),
        _Row('嗯呃又叫了一声'),
    ]
    names = _recurring_names(rows)
    assert '荣誉小姐' in names or '荣小姐' in names
    assert '啊啊' not in names
    assert '嗯呃' not in names
    mapping = _canonical_map(''.join(row.text for row in rows), ['荣小姐', '容小姐', '荣誉小姐'])
    assert mapping.get('荣小姐') == '荣誉小姐'
    assert mapping.get('容小姐') == '荣誉小姐'
    transcript = '荣小姐说。荣小姐问。荣小姐走了。荣誉小姐点头。'
    other = _canonical_map(transcript, ['荣小姐', '荣誉小姐'])
    assert other.get('荣誉小姐') == '荣小姐'


def test_empty_transcript_is_refused():
    from backend.core.failure_codes import UserFacingError
    with pytest.raises(UserFacingError):
        build_story_map([], llm=_llm)


def _story_for_plan() -> StoryMap:
    beats = [
        StoryBeat(id='b1', act='act1', role='setup', summary='铺垫', key_quote='开始', start=0, end=10, start_row=0, end_row=1, importance=0.4),
        StoryBeat(id='b2', act='act2', role='rising', summary='发展', key_quote='推进', start=20, end=40, start_row=2, end_row=3, importance=0.55),
        StoryBeat(id='b3', act='act2', role='climax', summary='高潮对峙', key_quote='对峙', start=50, end=70, start_row=4, end_row=5, importance=0.95),
        StoryBeat(id='b4', act='act3', role='resolution', summary='收束', key_quote='结束', start=80, end=95, start_row=6, end_row=7, importance=0.6),
    ]
    return StoryMap(logline='一个人走向对峙，然后收束。', beats=beats, highlights=['b3', 'b4', 'b2', 'b1'], duration_sec=95)


def test_rough_cut_orders_and_keeps_one_copy_of_each_beat():
    story = _story_for_plan()
    chrono = plan_rough_cut(story, target_duration=90, order='chronological')
    assert [segment.beat_id for segment in chrono.segments] == ['b1', 'b2', 'b3', 'b4']
    cold = plan_rough_cut(story, target_duration=90, order='cold_open')
    assert cold.segments[0].beat_id == 'b3'
    assert cold.segments[0].scene_role == 'hook'
    assert [segment.beat_id for segment in cold.segments] == ['b3', 'b1', 'b2', 'b4']
    assert len({segment.beat_id for segment in cold.segments}) == len(cold.segments)
    custom = plan_rough_cut(story, target_duration=90, order='custom', beat_ids=['b4', 'b1', 'b4', 'nope'])
    assert [segment.beat_id for segment in custom.segments] == ['b4', 'b1']
    with pytest.raises(Exception, match='所选情节'):
        plan_rough_cut(story, target_duration=90, order='custom', beat_ids=['nope'])


def test_rough_cut_snaps_to_sentence_bounds_and_drops_overlap():
    rows = [
        (0.0, 3.0, '他开始解释这件事'),
        (3.2, 6.4, '钥匙其实一直在抽屉里。'),
        (8.0, 12.0, '第一段完整地说完了。'),
        (10.0, 16.0, '第二段也完整地说完了。'),
    ]
    story = StoryMap(
        logline='两段重叠的话',
        beats=[
            StoryBeat(id='b1', role='setup', summary='没说完的解释', key_quote='解释', start=0.2, end=3.0, start_row=0, end_row=0, importance=0.7),
            StoryBeat(id='b2', role='rising', summary='第一段', key_quote='第一段', start=8, end=12, start_row=2, end_row=2, importance=0.8),
            StoryBeat(id='b3', role='climax', summary='第二段', key_quote='第二段', start=10, end=16, start_row=3, end_row=3, importance=0.9),
        ],
        duration_sec=16,
    )
    plan = plan_rough_cut(story, target_duration=40, order='chronological', rows=rows)
    opening = next(segment for segment in plan.segments if segment.beat_id == 'b1')
    assert opening.end >= 6.0
    intervals = sorted((segment.start, segment.end) for segment in plan.segments)
    for earlier, later in zip(intervals, intervals[1:]):
        assert earlier[1] <= later[0] + 0.05
    assert sum(segment.end - segment.start for segment in plan.segments) <= 40 * 1.2


def test_instruction_selects_known_ids_and_keeps_chronological_order():
    story = _story_for_plan()

    def llm(prompt: str) -> str:
        assert '保留结尾' in prompt
        assert '9999' not in prompt
        return '{"beat_ids":["b4","b2","made-up"]}'

    plan = plan_rough_cut(
        story, target_duration=90, order='chronological', instruction='保留结尾', llm=llm,
    )
    assert [segment.beat_id for segment in plan.segments] == ['b2', 'b4']


def test_rough_cut_respects_target_duration():
    beats = [
        StoryBeat(id=f'b{i}', role='rising', summary=f'段{i}', key_quote=f'段{i}', start=i * 20, end=i * 20 + 15, start_row=i, end_row=i, importance=score)
        for i, score in enumerate((0.9, 0.5, 0.4, 0.3), start=1)
    ]
    story = StoryMap(logline='取舍', beats=beats, duration_sec=80)
    plan = plan_rough_cut(story, target_duration=20, order='chronological')
    total = sum(segment.end - segment.start for segment in plan.segments)
    assert plan.segments
    assert total <= 20 * 1.15 + 0.2
    assert len(plan.segments) < 4


def test_draft_conversion_adds_narrative_roles_without_breaking_old_roles():
    story = _story_for_plan()
    plan = plan_rough_cut(story, target_duration=90, order='cold_open')
    draft = draft_from_plan(plan, title='完整剧情粗剪')
    assert draft.origin == 'rough_cut'
    assert [scene.role for scene in draft.scenes] == ['hook', 'intro', 'body', 'outro']
    assert len(draft.scenes) > 1
    reloaded = Draft.model_validate(draft.model_dump())
    assert [scene.role for scene in reloaded.scenes] == ['hook', 'intro', 'body', 'outro']
    legacy = Draft(
        id='legacy',
        title='单镜头',
        scenes=[Scene(id='s1', role='main', start=0, end=2), Scene(id='s2', role='hook', start=3, end=5)],
    )
    assert [scene.role for scene in legacy.scenes] == ['main', 'hook']
    with pytest.raises(ValidationError):
        Scene(id='bad', role='teaser', start=0, end=1)
    with pytest.raises(ValidationError):
        RoughCutRequest(target_duration=90, order='chronological', extra=True)


def test_rough_cut_draft_exports_to_jianying_as_contiguous_scenes(tmp_path):
    from backend.services.studio import nle_export

    draft = Draft(
        id='rough1',
        title='完整剧情粗剪',
        origin='rough_cut',
        subtitles=True,
        scenes=[
            Scene(id='rc01', role='hook', label='冷开场', start=40, end=48, evidence='高潮'),
            Scene(id='rc02', role='intro', label='开端', start=0, end=8, evidence='开端'),
            Scene(id='rc03', role='body', label='发展', start=12, end=22, evidence='发展'),
            Scene(id='rc04', role='climax', label='高潮', start=50, end=58, evidence='再起'),
            Scene(id='rc05', role='outro', label='收束', start=70, end=78, evidence='结束'),
        ],
    )
    source = tmp_path / 'story.mp4'
    source.write_bytes(b'fake')
    ir = nle_export.build_nle_ir(
        'proj-story',
        draft,
        source,
        {'width': 1920, 'height': 1080, 'fps': 30.0, 'duration': 90},
        fallback_cues=[(14.0, 18.0, '发展这一句留在成片里'), (1.0, 3.0, '开端字幕')],
    )
    assert [scene.role for scene in ir.scenes] == ['hook', 'main', 'main', 'main', 'main']
    assert ir.scenes[0].label.startswith('[HOOK]')
    cursor = 0.0
    for scene, source_span in zip(ir.scenes, [(40, 48), (0, 8), (12, 22), (50, 58), (70, 78)], strict=True):
        assert scene.source_start == pytest.approx(source_span[0])
        assert scene.source_end == pytest.approx(source_span[1])
        assert scene.clip_start == pytest.approx(cursor)
        cursor = scene.clip_end
    assert ir.total_duration == pytest.approx(cursor)
    body_cue = next(cue for cue in ir.cues if '发展' in cue.text)
    assert body_cue.clip_start == pytest.approx(8 + 8 + (14 - 12))
    files = nle_export.render_jianying_draft(ir, target_app='jianying')
    content = json.loads(files['draft_content.json'])
    segments = content['tracks'][0]['segments']
    assert len(segments) == 5
    assert segments[0]['source_timerange']['start'] == 40_000_000
    assert segments[0]['target_timerange']['start'] == 0
    assert segments[1]['target_timerange']['start'] == segments[0]['target_timerange']['duration']
    assert content['duration'] == int(round(ir.total_duration * 1_000_000))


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

    root = store.directory('p1')
    root.mkdir(parents=True, exist_ok=True)
    raw = root / 'raw'
    raw.mkdir(exist_ok=True)
    (raw / 'input.mp4').write_bytes(b'not-a-real-video')
    (raw / 'input.srt').write_text(
        '1\n00:00:00,000 --> 00:00:02,200\n那天晚上他第一次说出真相。\n\n'
        '2\n00:00:02,400 --> 00:00:05,000\n原来钥匙一直在抽屉里。\n\n'
        '3\n00:00:05,400 --> 00:00:08,200\n她听完以后决定离开。\n\n'
        '4\n00:00:12,000 --> 00:00:15,100\n三年后他们在车站重逢。\n\n'
        '5\n00:00:15,300 --> 00:00:18,400\n他道歉，她没有说话。\n\n'
        '6\n00:00:18,600 --> 00:00:22,000\n火车开走的时候雨停了。\n',
        encoding='utf-8',
    )
    engine = create_engine('sqlite:///' + str(tmp_path / 'api.sqlite'), connect_args={'check_same_thread': False})
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    monkeypatch.setattr(database, 'SessionLocal', sessions)
    with sessions() as db:
        db.add(Project(id='p1', name='Story', status=ProjectStatus.COMPLETED, video_path=str(raw / 'input.mp4')))
        db.commit()

    def get_db():
        with sessions() as db:
            yield db

    app = FastAPI()
    app.include_router(router, prefix='/studio')
    app.dependency_overrides[database.get_db] = get_db
    monkeypatch.setattr('backend.services.studio.intelligence._probe', lambda _path: {'duration': 30, 'width': 320, 'height': 180})
    monkeypatch.setattr('backend.services.studio.story_map.default_llm', _llm)
    monkeypatch.setattr('backend.services.studio.rough_cut.default_llm', _llm)
    queued = []

    def submit(fn, *args, **kwargs):
        queued.append((fn, args, kwargs))

        class _Done:
            def result(self):
                return None

        return _Done()

    monkeypatch.setattr('backend.services.studio.jobs.executor.submit', submit)
    with TestClient(app) as client:
        yield client, queued
    engine.dispose()


def test_story_map_and_rough_cut_api(api):
    client, queued = api
    assert client.get('/studio/p1/story-map').json()['status'] == 'idle'
    assert client.post('/studio/missing/story-map').status_code == 404
    started = client.post('/studio/p1/story-map')
    assert started.status_code == 200, started.text
    body = started.json()
    assert body['status'] == 'running'
    assert body['run_id']
    again = client.post('/studio/p1/story-map')
    assert again.status_code == 200
    assert again.json()['run_id'] == body['run_id']
    assert len(queued) == 1
    waiting = client.post('/studio/p1/rough-cut', json={'target_duration': 60, 'order': 'cold_open'})
    assert waiting.status_code == 422
    queued[0][0](*queued[0][1])
    story = client.get('/studio/p1/story-map').json()
    assert story['status'] == 'completed'
    assert story['beats'][0]['start'] == pytest.approx(0.0)
    assert story['beats'][0]['end'] < 30
    assert 'instance' not in story
    created = client.post('/studio/p1/rough-cut', json={
        'target_duration': 80,
        'order': 'cold_open',
        'instruction': '',
        'title': '雨夜里的重逢',
    })
    assert created.status_code == 200, created.text
    draft = created.json()
    assert draft['origin'] == 'rough_cut'
    assert draft['title'] == '雨夜里的重逢'
    assert len(draft['scenes']) >= 1
    assert draft['scenes'][0]['role'] == 'hook'
    assert [scene['role'] for scene in draft['scenes']].count('hook') == 1
    workspace = client.get('/studio/p1').json()
    assert any(item['id'] == draft['id'] for item in workspace['drafts'])
    assert workspace['story_map']['status'] == 'completed'
    rejected = client.post('/studio/p1/rough-cut', json={'target_duration': 80, 'order': 'sideways'})
    assert rejected.status_code == 422


def test_story_map_job_records_failure(api, monkeypatch):
    client, queued = api

    def boom(_prompt: str) -> str:
        raise RuntimeError('provider down')

    monkeypatch.setattr('backend.services.studio.story_map.default_llm', boom)
    # A raising model still has a transcript fallback, so the job completes from the subtitles.
    started = client.post('/studio/p1/story-map')
    assert started.status_code == 200
    queued[-1][0](*queued[-1][1])
    story = client.get('/studio/p1/story-map').json()
    assert story['status'] == 'completed'
    assert story['source'] == 'transcript'
    assert story['beats']


def test_persisted_story_map_survives_reread(tmp_path, monkeypatch):
    monkeypatch.setenv('AUTOCLIP_DATA_DIR', str(tmp_path))
    from backend.services.studio import store
    from backend.services.studio.story_map import get_story_map

    store.directory('p1').mkdir(parents=True)
    story = build_story_map(_entries(), llm=_llm, window=WindowSize(600, 20, 8000, 'test'))
    payload = story.model_dump()
    payload['run_id'] = 'run-1'

    def mutate(data):
        data['story_map'] = payload

    store.change('p1', mutate)
    loaded = get_story_map('p1')
    assert loaded['logline'] == story.logline
    assert len(loaded['beats']) == len(story.beats)
    assert Path(store.directory('p1') / 'metadata' / 'studio.json').is_file()
