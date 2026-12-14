"""Fit source footage to a narration timeline and mix one continuous cut.

Video that is longer than the voiceover is trimmed. Video that is shorter is
extended into unused neighbouring footage, then slowed slightly, then held on
the last frame. Original audio is ducked under the voice and restored for
dialogue punches. The mix ends at -14 LUFS.
"""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

from backend.core.failure_codes import UserFacingError
from backend.services.studio.audio import LOUDNORM_TARGET
from backend.services.studio.subtitle_blur import BLUR_SIGMA, resolve_subtitle_band

logger = logging.getLogger(__name__)

FPS = 30
MIN_SPEED = 0.85
FADE_SEC = 0.08
# Narration and mixed lines replace the source track. Original audio stays only
# when the user explicitly marks a segment 原声.
DUCK = {'narration': 0.0, 'mixed': 0.0, 'original': 1.0}


@dataclass
class TimedPiece:
    play_start: float
    play_end: float
    speed: float
    pad: float
    output_duration: float
    timeline_start: float
    duck: float


def frame_quant(seconds: float) -> float:
    return max(1, round(max(0.0, seconds) * FPS)) / FPS


def _limits(index: int, anchors: list[tuple[float, float]], source_duration: float) -> tuple[float, float]:
    start, end = anchors[index]
    right_edge = source_duration if source_duration > 0 else max(end, start + 0.1)
    left, right = 0.0, right_edge
    for other_index, (other_start, other_end) in enumerate(anchors):
        if other_index == index:
            continue
        if other_end <= start + 0.02:
            left = max(left, other_end)
        elif other_start >= end - 0.02:
            right = min(right, other_start)
    if right < left:
        right = left
    return left, right


def align_piece(
    *,
    start: float,
    end: float,
    needed: float,
    mode: str,
    left: float,
    right: float,
) -> tuple[float, float, float, float, float]:
    """Return play_start, play_end, speed, pad, output_duration."""
    play_start = max(left, min(start, right))
    play_end = max(play_start + 0.1, min(end, right if right > play_start + 0.1 else end))
    if play_end > right:
        play_end = max(play_start + 0.1, right)
    if mode == 'original':
        # A narration line's source window can be a whole beat. 原声 keeps that
        # line's own slice, about as long as the words, not the entire beat.
        span = max(0.4, play_end - play_start)
        cap = needed if needed > 0.5 else min(8.0, span)
        play_end = play_start + min(span, max(0.8, cap))
        duration = frame_quant(play_end - play_start)
        return round(play_start, 3), round(play_start + duration, 3), 1.0, 0.0, duration
    if needed <= 0.05:
        duration = frame_quant(play_end - play_start)
        return round(play_start, 3), round(play_start + duration, 3), 1.0, 0.0, duration

    span = play_end - play_start
    if span > needed + 0.04:
        play_end = play_start + needed
        duration = frame_quant(play_end - play_start)
        return round(play_start, 3), round(play_start + duration, 3), 1.0, 0.0, duration

    extra = max(0.0, needed - span)
    room_after = max(0.0, right - play_end)
    take = min(room_after, extra)
    play_end += take
    extra -= take
    room_before = max(0.0, play_start - left)
    take = min(room_before, extra)
    play_start -= take
    extra -= take
    video = max(0.1, play_end - play_start)
    speed = 1.0
    pad = 0.0
    if extra > 0.04:
        speed = max(MIN_SPEED, min(1.0, video / needed))
        covered = video / speed
        pad = max(0.0, needed - covered)
    duration = frame_quant(video / speed + pad)
    # The hold absorbs the frame rounding so the voice is not cut off.
    covered = video / speed
    pad = max(0.0, round(duration - covered, 3))
    return round(play_start, 3), round(play_end, 3), round(speed, 3), round(pad, 3), duration


def align_timeline(
    pieces: list[dict],
    source_duration: float,
) -> list[TimedPiece]:
    """`pieces` are in playback order. Each has start, end, needed, audio_mode."""
    anchors = []
    for piece in pieces:
        start = max(0.0, float(piece['start']))
        end = max(start + 0.1, float(piece['end']))
        if source_duration > 0:
            start = min(start, max(0.0, source_duration - 0.1))
            end = min(max(start + 0.1, end), source_duration)
        anchors.append((start, end))
    timed: list[TimedPiece] = []
    cursor = 0.0
    for index, piece in enumerate(pieces):
        anchor_start, anchor_end = anchors[index]
        left, right = _limits(index, anchors, source_duration)
        # Keep earlier playback pieces from claiming footage this one still needs.
        for previous in timed:
            if previous.play_end <= anchor_start + 0.02:
                left = max(left, previous.play_end)
            elif previous.play_start >= anchor_end - 0.02:
                right = min(right, previous.play_start)
        play_start, play_end, speed, pad, duration = align_piece(
            start=anchor_start,
            end=anchor_end,
            needed=float(piece.get('needed') or 0),
            mode=str(piece.get('audio_mode') or 'narration'),
            left=left,
            right=max(right, left),
        )
        timed.append(TimedPiece(
            play_start=play_start,
            play_end=play_end,
            speed=speed,
            pad=pad,
            output_duration=duration,
            timeline_start=round(cursor, 3),
            duck=DUCK.get(str(piece.get('audio_mode') or ''), 0.15),
        ))
        cursor += duration
    return timed


def _fade(duration: float) -> float:
    return min(FADE_SEC, max(0.01, duration / 4))


def _blur_chain(index: int, top: float, height: float) -> str:
    """Blur one horizontal band. The rest of the frame is the unfiltered split."""
    y = f'trunc(ih*{top:.4f}/2)*2'
    band = f'max(2\\,trunc(ih*{height:.4f}/2)*2)'
    overlay_y = f'trunc(H*{top:.4f}/2)*2'
    return (
        f',split[vbase{index}][vsub{index}]'
        f';[vsub{index}]crop=iw:{band}:0:{y},gblur=sigma={BLUR_SIGMA}[vblur{index}]'
        f';[vbase{index}][vblur{index}]overlay=0:{overlay_y},format=yuv420p'
    )


def compile_mix(
    pieces: list[TimedPiece],
    *,
    has_source_audio: bool,
    voice_inputs: list[int | None],
    subtitle_band: tuple[float, float] | None = None,
) -> str:
    """FFmpeg filtergraph. `voice_inputs[i]` is the input index of that line, or None.

    `subtitle_band` is (top, height) as fractions of the frame. None leaves the
    picture untouched.
    """
    if not pieces or len(pieces) != len(voice_inputs):
        raise UserFacingError('没有可合成的解说片段')
    video_labels: list[str] = []
    audio_labels: list[str] = []
    voice_labels: list[str] = []
    total = frame_quant(sum(piece.output_duration for piece in pieces))
    lines: list[str] = []
    for index, piece in enumerate(pieces):
        fade = _fade(piece.output_duration)
        fade_out_at = max(0.0, round(piece.output_duration - fade, 3))
        speed = piece.speed if piece.speed > 0 else 1.0
        video = (
            f'[0:v]trim=start={piece.play_start:.3f}:end={piece.play_end:.3f},'
            'setpts=PTS-STARTPTS'
        )
        if abs(speed - 1) > 0.01:
            video += f',setpts=PTS/{speed:.3f}'
        video += ',fps=30'
        if piece.pad > 0.02:
            video += f',tpad=stop_mode=clone:stop_duration={piece.pad:.3f}'
        video += f',trim=duration={piece.output_duration:.3f},setpts=PTS-STARTPTS'
        if subtitle_band is not None:
            video += _blur_chain(index, subtitle_band[0], subtitle_band[1])
        video += f'[v{index}]'
        lines.append(video)
        video_labels.append(f'[v{index}]')
        if has_source_audio:
            audio = (
                f'[0:a]atrim=start={piece.play_start:.3f}:end={piece.play_end:.3f},'
                'asetpts=PTS-STARTPTS,aresample=48000'
            )
            if abs(speed - 1) > 0.01:
                audio += f',atempo={speed:.3f}'
            audio += f',volume={piece.duck:.2f}'
            audio += f',afade=t=in:st=0:d={fade:.3f},afade=t=out:st={fade_out_at:.3f}:d={fade:.3f}'
            if piece.pad > 0.02:
                audio += f',apad=pad_dur={piece.pad:.3f}'
            audio += f',atrim=duration={piece.output_duration:.3f},asetpts=PTS-STARTPTS[a{index}]'
        else:
            audio = (
                f'anullsrc=r=48000:cl=stereo,atrim=duration={piece.output_duration:.3f},'
                f'asetpts=PTS-STARTPTS[a{index}]'
            )
        lines.append(audio)
        audio_labels.append(f'[a{index}]')
        voice_index = voice_inputs[index]
        if voice_index is not None:
            delay_ms = int(round(piece.timeline_start * 1000))
            lines.append(
                f'[{voice_index}:a]aresample=48000,adelay={delay_ms}|{delay_ms},'
                f'apad=whole_dur={total:.3f},atrim=duration={total:.3f},volume=1[vo{index}]'
            )
            voice_labels.append(f'[vo{index}]')
    count = len(pieces)
    lines.append(f'{"".join(video_labels)}concat=n={count}:v=1:a=0[vout]')
    lines.append(f'{"".join(audio_labels)}concat=n={count}:v=0:a=1[aorig]')
    mix_inputs = ['[aorig]', *voice_labels]
    target = LOUDNORM_TARGET
    lines.append(
        f'{"".join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=0:normalize=0,'
        f'loudnorm=I={target["I"]}:TP={target["TP"]}:LRA={target["LRA"]}[aout]'
    )
    return ';'.join(lines)


def render_srt(cues: list[tuple[float, float, str]]) -> str:
    def stamp(seconds: float) -> str:
        ms = int(round(max(0.0, seconds) * 1000))
        hours, rem = divmod(ms, 3_600_000)
        minutes, rem = divmod(rem, 60_000)
        secs, millis = divmod(rem, 1000)
        return f'{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}'

    blocks = []
    number = 1
    for start, end, text in cues:
        body = (text or '').strip()
        if not body or end <= start:
            continue
        blocks.append(f'{number}\n{stamp(start)} --> {stamp(end)}\n{body}\n')
        number += 1
    return '\n'.join(blocks)


def _frame_size(video: Path) -> tuple[int, int]:
    from backend.utils.ffmpeg_utils import get_ffprobe_path

    try:
        proc = subprocess.run(
            [
                get_ffprobe_path(), '-v', 'error', '-select_streams', 'v:0',
                '-show_entries', 'stream=width,height', '-of', 'csv=p=0:s=x', str(video),
            ],
            capture_output=True, text=True, timeout=15, check=False,
        )
        width, height = (proc.stdout or '').strip().split('x')
        return max(2, int(width)), max(2, int(height))
    except (OSError, subprocess.SubprocessError, ValueError):
        return 1080, 1920


def render_narrated_video(
    video: Path,
    pieces: list[TimedPiece],
    voice_paths: list[Path | None],
    output: Path,
    *,
    has_source_audio: bool | None = None,
    subtitle_blur: bool = True,
    subtitle_band: tuple[float, float] | None = None,
    previous_band: tuple[float, float] | None = None,
) -> dict:
    """Encode one continuous narrated cut. Raises UserFacingError on failure.

    Burned-in subtitles are blurred by default. `subtitle_band` is a manual
    (top, height) in fractions of the frame; without it the band is detected,
    and a lower strip is used when detection does not find one and no earlier band exists.
    """
    from backend.services.studio.audio import has_audio
    from backend.services.video_encoder import h264_args, run_with_fallback
    from backend.utils.ffmpeg_utils import get_ffmpeg_path

    if has_source_audio is None:
        try:
            has_source_audio = has_audio(video)
        except (OSError, subprocess.SubprocessError, ValueError):
            has_source_audio = False
    voice_inputs: list[int | None] = []
    command = [get_ffmpeg_path(), '-y', '-i', str(video)]
    next_input = 1
    for path in voice_paths:
        if path is not None and path.is_file():
            command.extend(['-i', str(path)])
            voice_inputs.append(next_input)
            next_input += 1
        else:
            voice_inputs.append(None)
    band = resolve_subtitle_band(
        video,
        pieces,
        enabled=subtitle_blur,
        custom=subtitle_band is not None,
        top=None if subtitle_band is None else subtitle_band[0],
        height=None if subtitle_band is None else subtitle_band[1],
        previous=None if subtitle_band is not None else previous_band,
    )
    graph = compile_mix(
        pieces,
        has_source_audio=bool(has_source_audio),
        voice_inputs=voice_inputs,
        subtitle_band=None if band is None else (band.top, band.height),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    target = LOUDNORM_TARGET
    loud = f',loudnorm=I={target["I"]}:TP={target["TP"]}:LRA={target["LRA"]}'
    width, height = _frame_size(video)

    def _run(graph_text: str) -> subprocess.CompletedProcess[str]:
        def build(encoder_name: str) -> list[str]:
            return [
                *command,
                '-filter_complex', graph_text,
                '-map', '[vout]', '-map', '[aout]',
                *h264_args(width, height, encoder_name),
                '-c:a', 'aac', '-b:a', '160k', '-ar', '48000', '-movflags', '+faststart',
                str(output),
            ]

        def execute(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)

        return run_with_fallback(build, execute)

    try:
        proc = _run(graph)
        if proc.returncode != 0 and loud in graph:
            proc = _run(graph.replace(loud, ''))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise UserFacingError('解说成片没有合成完成，请稍后重试') from exc
    if proc.returncode != 0 or not output.is_file():
        logger.warning('narration render failed (%s)', (proc.stderr or '')[-400:])
        raise UserFacingError('解说成片没有合成完成，请稍后重试')
    return {
        'path': str(output),
        'filtergraph': graph,
        'blur_source': 'off' if band is None else band.source,
        'blur_top': 0.0 if band is None else band.top,
        'blur_height': 0.0 if band is None else band.height,
        'blur_message': '' if band is None else band.message,
    }
