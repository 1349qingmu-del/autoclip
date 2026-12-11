"""Burned-in subtitle detection and the blur applied to a narrated cut."""
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from backend.services.studio.narration_render import TimedPiece, render_narrated_video
from backend.services.studio.subtitle_blur import (
    BLUR_SIGMA,
    FALLBACK_MESSAGE,
    detect_subtitle_band,
    fallback_band,
    row_scores,
)


def _text_band(seed: int, *, band: bool) -> Image.Image:
    image = Image.new('L', (160, 280), 24)
    pixels = image.load()
    for y in range(280):
        for x in range(160):
            pixels[x, y] = 18 + ((x * 3 + y + seed) % 11)
    blob = 16 + (seed * 37) % 150
    for y in range(blob, blob + 28):
        for x in range(16, 70):
            pixels[x, y] = 240 if (x + y) % 2 == 0 else 12
    if band:
        for y in range(214, 236):
            for x in range(18, 142):
                pixels[x, y] = 246 if (x // 3) % 2 == 0 else 6
    return image


def _edges(image: Image.Image, box: tuple[int, int, int, int]) -> float:
    crop = image.crop(box).convert('L')
    width, height = crop.size
    raw = crop.tobytes()
    total = 0
    count = 0
    for y in range(height):
        row = y * width
        for x in range(1, width):
            total += abs(raw[row + x] - raw[row + x - 1])
            count += 1
    return total / max(count, 1)


def test_detection_keeps_a_stable_subtitle_band_and_ignores_moving_detail():
    frames = [_text_band(seed, band=True) for seed in range(4)]
    found = detect_subtitle_band(frames)
    assert found is not None
    assert found.source == 'detected'
    assert found.top == pytest.approx(214 / 280, abs=0.04)
    assert found.top + found.height < 0.95
    assert '原字幕' in found.message
    assert '没有找准' not in found.message


def test_detection_falls_back_when_nothing_stable_is_a_subtitle():
    assert detect_subtitle_band([_text_band(seed, band=False) for seed in range(4)]) is None
    busy = []
    for seed in range(3):
        image = Image.new('L', (120, 200), 0)
        pixels = image.load()
        for y in range(200):
            for x in range(120):
                pixels[x, y] = 255 if (x + y + seed) % 2 == 0 else 0
        busy.append(image)
    assert detect_subtitle_band(busy) is None
    fallback = fallback_band()
    assert fallback.source == 'fallback'
    assert fallback.top >= 0.65
    assert fallback.top + fallback.height > 0.9
    assert FALLBACK_MESSAGE in fallback.message
    assert '画面底部' in fallback.message
    assert BLUR_SIGMA >= 20


def test_blur_hides_the_band_and_leaves_the_rest_sharp(tmp_path):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('ffmpeg unavailable')
    frame = Image.new('RGB', (320, 180), (24, 24, 24))
    draw = ImageDraw.Draw(frame)
    for x in range(0, 48, 4):
        draw.rectangle([x, 8, x + 1, 48], fill=(255, 255, 255))
    for x in range(20, 300, 4):
        draw.rectangle([x, 128, x + 1, 160], fill=(255, 255, 255))
    still = tmp_path / 'still.png'
    frame.save(still)
    video = tmp_path / 'source.mp4'
    subprocess.run([
        'ffmpeg', '-v', 'error', '-loop', '1', '-i', str(still),
        '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo',
        '-t', '1.2', '-shortest', '-pix_fmt', 'yuv420p', '-y', str(video),
    ], check=True)
    piece = TimedPiece(0, 1, 1, 0, 1, 0, 0.0)
    output = tmp_path / 'blurred.mp4'
    blurred = render_narrated_video(
        video, [piece], [None], output, has_source_audio=True, subtitle_band=(0.70, 0.18),
    )
    assert blurred['blur_source'] == 'manual'
    assert f'gblur=sigma={BLUR_SIGMA}' in blurred['filtergraph']
    assert '已按你调的位置' in blurred['blur_message']
    shot = tmp_path / 'blurred.png'
    subprocess.run([
        'ffmpeg', '-v', 'error', '-ss', '0.2', '-i', str(output), '-frames:v', '1', '-y', str(shot),
    ], check=True)
    original = _edges(frame, (0, 8, 48, 48))
    original_band = _edges(frame, (20, 128, 300, 160))
    result = Image.open(shot)
    assert _edges(result, (0, 8, 48, 48)) > original * 0.45
    assert _edges(result, (20, 128, 300, 160)) < original_band * 0.35

    flat = tmp_path / 'flat.mp4'
    subprocess.run([
        'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=0x202020:s=320x180:r=30:d=1.2',
        '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-shortest', '-y', str(flat),
    ], check=True)
    missed = render_narrated_video(flat, [piece], [None], tmp_path / 'fallback.mp4', has_source_audio=True)
    assert missed['blur_source'] == 'fallback'
    assert '没有找准原字幕的位置' in missed['blur_message']
    assert f'gblur=sigma={BLUR_SIGMA}' in missed['filtergraph']

    clean = render_narrated_video(
        video, [piece], [None], tmp_path / 'clean.mp4', has_source_audio=True, subtitle_blur=False,
    )
    assert clean['blur_source'] == 'off'
    assert clean['blur_message'] == ''
    assert 'gblur' not in clean['filtergraph']
    assert row_scores(frame.convert('L'))[140] > row_scores(frame.convert('L'))[90]
