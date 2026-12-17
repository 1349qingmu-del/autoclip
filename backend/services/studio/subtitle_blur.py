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
# Vertical short-drama burns sit around 64%–74% of the frame, often on two lines.
FALLBACK_TOP = 0.60
FALLBACK_HEIGHT = 0.18
FALLBACK_MESSAGE = '没有找准原字幕的位置，已先模糊画面偏下的一条。如果字还看得见，可以调整位置和高度。'
REUSED_MESSAGE = '这一版没有重新找准字幕，已沿用上次找到的位置。'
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


def _frame_subtitle_window(scores: list[float]) -> tuple[int, int, int] | None:
    """This frame's subtitle extent, or None. Other frames do not vote it down."""
    height = len(scores)
    if height < 8:
        return None
    ordered = sorted(scores)
    background = ordered[height // 2]
    y0, y1 = int(height * 0.48), min(height, int(height * 0.90))
    if y1 <= y0:
        return None
    peak = max(scores[y0:y1])
    # A burned-in line is a local peak. It does not have to win the median of every sample.
    if peak < 0.10 or peak < background * 1.45 + 0.03:
        return None
    cutoff = max(0.08, background + (peak - background) * 0.40)
    min_run = max(2, int(height * 0.01))
    max_run = max(min_run + 1, int(height * 0.10))
    runs = [
        run for run in _row_runs(scores, cutoff, min_run, max_run)
        if y0 <= (run[0] + run[1]) / 2 <= y1
    ]
    if not runs:
        return None
    # Burned-in lines on these dramas sit around 60%–80%. A brighter edge elsewhere
    # in the same frame should not hide that line.
    preferred = [
        run for run in runs
        if height * 0.56 <= (run[0] + run[1]) / 2 <= height * 0.84
    ]
    anchor = max(preferred or runs, key=lambda run: run[2])
    line_height = max(min_run, anchor[1] - anchor[0])
    near = max(int(line_height * 1.8), int(height * 0.02))
    close = [run for run in runs if _gap(run, anchor) <= near]
    return min(run[0] for run in close), max(run[1] for run in close), line_height


def detect_subtitle_band(frames: list[Image.Image]) -> SubtitleBand | None:
    """Return the stable text band, or None when the frames do not agree.

    Each frame is scored on its own. Frames without a subtitle do not erase
    the ones that have one, which is what a median across a multi-scene cut did.
    A second line is kept when it sits next to the first. One line is padded
    to about 2.3 line-heights.
    """
    if len(frames) < 2:
        return None
    scored = [row_scores(frame) for frame in frames]
    height = len(scored[0])
    if height < 8 or any(len(row) != height for row in scored):
        return None
    windows = [window for window in (_frame_subtitle_window(scores) for scores in scored) if window]
    if len(windows) < 2:
        return None
    # Group frames whose text sits on the same rows. Shots without a subtitle,
    # or with a moving edge, do not cancel the frames that agree.
    clusters: list[list[tuple[int, int, int]]] = []
    for window in windows:
        center = (window[0] + window[1]) / 2
        placed = False
        for group in clusters:
            anchor = sorted((item[0] + item[1]) / 2 for item in group)[len(group) // 2]
            if abs(center - anchor) <= height * 0.045:
                group.append(window)
                placed = True
                break
        if not placed:
            clusters.append([window])
    def _cluster_rank(group: list[tuple[int, int, int]]) -> tuple[int, float]:
        center = sorted((item[0] + item[1]) / 2 for item in group)[len(group) // 2]
        return (len(group), -abs(center - height * 0.70))
    cluster = max(clusters, key=_cluster_rank)
    if len(cluster) < 2:
        return None
    band_start = min(window[0] for window in cluster)
    band_end = max(window[1] for window in cluster)
    line_height = sorted(window[2] for window in cluster)[len(cluster) // 2]
    pad = max(2, int(round(line_height * 0.65)))
    band_start = max(0, band_start - pad)
    band_end = min(height, band_end + pad)
    minimum = max(pad * 2 + line_height, int(round(line_height * 2.3)))
    if band_end - band_start < minimum:
        center = (band_start + band_end) / 2
        band_start = int(round(center - minimum / 2))
        band_end = band_start + minimum
        if band_start < 0:
            band_end = min(height, band_end - band_start)
            band_start = 0
        if band_end > height:
            band_start = max(0, band_start - (band_end - height))
            band_end = height
    cap = int(height * 0.28)
    if band_end - band_start > cap:
        center = (band_start + band_end) // 2
        band_start = int(center - cap / 2)
        band_end = min(height, band_start + cap)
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
    previous: tuple[float, float] | None = None,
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
    if found is not None:
        return found
    if previous is not None and previous[1] > 0.02:
        reused_top, reused_height = clamp_band(previous[0], previous[1])
        logger.info('subtitle band reused previous detection')
        return SubtitleBand(reused_top, reused_height, 'detected', REUSED_MESSAGE)
    logger.info('subtitle band fell back to the lower strip')
    return fallback_band()
