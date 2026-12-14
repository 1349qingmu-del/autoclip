"""Find a burned-in subtitle band and describe how strongly to blur it.

Detection stays on the machine: ffmpeg grabs a few frames from the footage
the cut actually uses, and Pillow scores stable high-contrast text strokes.
No OCR model and no network. A band that shows up in the same rows across
frames is the burned-in line. When that signal is missing, the render blurs
a wide strip at the bottom and says so.
"""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)

# Gaussian sigma in pixels. At 1080-wide frames a line of Chinese is about
# 50–80px tall; sigma 24 turns those strokes into a soft blob.
BLUR_SIGMA = 24
FALLBACK_TOP = 0.70
FALLBACK_HEIGHT = 0.26
FALLBACK_MESSAGE = '没有找准原字幕的位置，已先模糊画面底部。如果字还看得见，可以调整位置和高度。'
MANUAL_MESSAGE = '已按你调的位置模糊原字幕。'


@dataclass(frozen=True)
class SubtitleBand:
    top: float
    height: float
    source: str
    message: str


def clamp_band(top: float, height: float) -> tuple[float, float]:
    """Keep a band on screen, at least tall enough to cover one subtitle line."""
    center = max(0.0, float(top)) + max(0.0, float(height)) / 2
    height = min(0.40, max(0.06, float(height)))
    top = center - height / 2
    if top < 0:
        top = 0.0
    if top + height > 0.98:
        top = max(0.0, 0.98 - height)
    return round(top, 4), round(height, 4)


def _place(top: float, height: float) -> str:
    center = top + height / 2
    if center < 0.38:
        return '靠上'
    if center < 0.62:
        return '中间'
    return '靠下'


def detected_message(top: float, height: float) -> str:
    return f'已模糊画面{_place(top, height)}的原字幕。'


def fallback_band() -> SubtitleBand:
    top, height = clamp_band(FALLBACK_TOP, FALLBACK_HEIGHT)
    return SubtitleBand(top, height, 'fallback', FALLBACK_MESSAGE)


def row_scores(image: Image.Image) -> list[float]:
    """How much each row looks like a line of stroked text, across the center."""
    gray = image.convert('L')
    width, height = gray.size
    raw = gray.tobytes()
    x0 = int(width * 0.12)
    x1 = max(x0 + 2, int(width * 0.88))
    span = x1 - x0
    scores = [0.0] * height
    for y in range(height):
        base = y * width
        edges = 0
        prev = raw[base + x0]
        for x in range(x0 + 1, x1):
            val = raw[base + x]
            if abs(val - prev) >= 42:
                edges += 1
            # White fill next to a dark stroke: the usual burned-in subtitle.
            if val >= 214 and prev <= 55:
                edges += 2
            prev = val
        if y:
            above = (y - 1) * width
            for x in range(x0, x1, 2):
                if abs(raw[base + x] - raw[above + x]) >= 42:
                    edges += 1
        scores[y] = edges / span
    return scores


def _row_runs(scores: list[float], cutoff: float, min_run: int, max_run: int) -> list[tuple[int, int, float]]:
    runs: list[tuple[int, int, float]] = []
    start: int | None = None
    for y, value in enumerate([*scores, -1.0]):
        on = value >= cutoff
        if on and start is None:
            start = y
        elif not on and start is not None:
            end = y
            length = end - start
            if min_run <= length <= max_run:
                strength = sum(scores[start:end]) / length
                if strength >= 0.16:
                    runs.append((start, end, strength))
            start = None
    return runs


def _gap(left: tuple[int, int, float], right: tuple[int, int, float]) -> int:
    if left[1] <= right[0]:
        return right[0] - left[1]
    if right[1] <= left[0]:
        return left[0] - right[1]
    return 0


def detect_subtitle_band(frames: list[Image.Image]) -> SubtitleBand | None:
    """Return the stable text band, or None when the frames do not agree.

    Each frame keeps its own subtitle extent. A second line that shows up in
    only some frames is still included. One line is then padded to about 2.3
    line-heights so the glyph edges blur too, without covering the picture.
    """
    if len(frames) < 2:
        return None
    scored = [row_scores(frame) for frame in frames]
    height = len(scored[0])
    if height < 8 or any(len(row) != height for row in scored):
        return None
    median: list[float] = []
    for y in range(height):
        column = sorted(row[y] for row in scored)
        median.append(column[len(column) // 2])
    ordered = sorted(median)
    background = ordered[len(ordered) // 2]
    peak = max(median)
    if peak < 0.18 or peak < background * 2.2 + 0.08:
        return None
    cutoff = max(0.12, background + (peak - background) * 0.45)
    min_run = max(2, int(height * 0.018))
    max_run = int(height * 0.22)
    anchor_runs = _row_runs(median, cutoff, min_run, max_run)
    if not anchor_runs:
        return None
    anchor = max(anchor_runs, key=lambda run: run[2])
    per_frame = [_row_runs(scores, cutoff, min_run, max_run) for scores in scored]
    anchor_height = max(min_run, anchor[1] - anchor[0])
    # A second subtitle line sits about a line below the first, not half a frame away.
    near = max(int(anchor_height * 1.6), int(height * 0.02))
    line_heights = [anchor_height]
    for runs in per_frame:
        for run in runs:
            if _gap(run, anchor) <= near:
                line_heights.append(max(min_run, run[1] - run[0]))
    line_height = sorted(line_heights)[len(line_heights) // 2]
    near = max(near, int(line_height * 1.6))
    extents: list[tuple[int, int]] = []
    for runs in per_frame:
        close = [run for run in runs if _gap(run, anchor) <= near]
        if not close:
            continue
        extents.append((min(run[0] for run in close), max(run[1] for run in close)))
    if not extents:
        return None
    # Union of the frames that actually show subtitle strokes, so a second line
    # is kept even when the median row never lights up.
    band_start = min(item[0] for item in extents)
    band_end = max(item[1] for item in extents)
    # 0.65 of a line above and below turns one line into about 2.3 line-heights.
    pad = max(2, int(round(line_height * 0.65)))
    band_start = max(0, band_start - pad)
    band_end = min(height, band_end + pad)
    minimum = max(pad * 2 + line_height, int(round(line_height * 2.3)))
    if band_end - band_start < minimum:
        mid = (band_start + band_end) / 2
        band_start = int(round(mid - minimum / 2))
        band_end = band_start + minimum
        if band_start < 0:
            band_end = min(height, band_end - band_start)
            band_start = 0
        if band_end > height:
            band_start = max(0, band_start - (band_end - height))
            band_end = height
    cap = int(height * 0.28)
    if band_end - band_start > cap:
        mid = (band_start + band_end) // 2
        band_start = int(mid - cap / 2)
        band_end = band_start + cap
        if anchor[0] < band_start:
            band_start = max(0, anchor[0] - pad)
            band_end = min(height, band_start + cap)
        if anchor[1] > band_end:
            band_end = min(height, anchor[1] + pad)
            band_start = max(0, band_end - cap)
    top, band_height = clamp_band(band_start / height, (band_end - band_start) / height)
    return SubtitleBand(top, band_height, 'detected', detected_message(top, band_height))


def sample_times(pieces) -> list[float]:
    """Eight or twelve instants spread across the footage this cut uses.

    One long segment used to yield only two frames, so a two-line subtitle
    was missed and the blur fell back to the bottom band.
    """
    spans: list[tuple[float, float]] = []
    for piece in pieces:
        start = float(getattr(piece, 'play_start', 0) or 0)
        end = float(getattr(piece, 'play_end', start) or start)
        if end > start + 0.05:
            spans.append((start, end))
    if not spans:
        return [0.0]
    total = sum(end - start for start, end in spans)
    count = 12 if total >= 20 else 8
    times: list[float] = []
    for index in range(count):
        target = total * (index + 0.5) / count
        covered = 0.0
        for start, end in spans:
            duration = end - start
            if covered + duration + 1e-6 >= target:
                times.append(round(min(end - 0.05, max(start, start + (target - covered))), 3))
                break
            covered += duration
    picked: list[float] = []
    for ts in times:
        if all(abs(ts - prev) > 0.15 for prev in picked):
            picked.append(ts)
    return picked or [round(spans[0][0], 3)]


def sample_frames(video: Path, times: list[float], *, width: int = 240) -> list[Image.Image]:
    from backend.utils.ffmpeg_utils import get_ffmpeg_path

    ffmpeg = get_ffmpeg_path()
    frames: list[Image.Image] = []
    for ts in times[:12]:
        try:
            proc = subprocess.run(
                [
                    ffmpeg, '-v', 'error', '-ss', f'{max(0.0, ts):.3f}', '-i', str(video),
                    '-frames:v', '1', '-vf', f'scale={width}:-2',
                    '-f', 'image2pipe', '-vcodec', 'png', 'pipe:1',
                ],
                capture_output=True, timeout=20, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode != 0 or not proc.stdout:
            continue
        try:
            with Image.open(BytesIO(proc.stdout)) as image:
                frames.append(image.convert('L'))
        except (OSError, ValueError):
            continue
    return frames


def resolve_subtitle_band(
    video: Path,
    pieces,
    *,
    enabled: bool,
    custom: bool = False,
    top: float | None = None,
    height: float | None = None,
) -> SubtitleBand | None:
    """The band to blur, or None when the user turned blurring off."""
    if not enabled:
        return None
    if custom and top is not None and height is not None:
        clamped_top, clamped_height = clamp_band(top, height)
        return SubtitleBand(clamped_top, clamped_height, 'manual', MANUAL_MESSAGE)
    found: SubtitleBand | None = None
    try:
        frames = sample_frames(video, sample_times(pieces))
        found = detect_subtitle_band(frames)
    except (OSError, subprocess.SubprocessError, ValueError):
        logger.info('subtitle band detection failed')
        found = None
    if found is None:
        logger.info('subtitle band fell back to the bottom strip')
    return found or fallback_band()
