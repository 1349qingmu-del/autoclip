"""Text-to-speech for narration rough cuts.

`synthesize()` is the only call the rest of Studio makes. Edge TTS is the
built-in provider (no API key). A later local or OpenAI-compatible provider
can replace `synthesize` without changing the narration plan.
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
from pathlib import Path

from backend.core.failure_codes import UserFacingError

logger = logging.getLogger(__name__)

# (voice id, locale). Chinese is the default; English is the fallback set.
VOICES: tuple[tuple[str, str], ...] = (
    ('zh-CN-YunxiNeural', 'zh'),
    ('zh-CN-XiaoxiaoNeural', 'zh'),
    ('zh-CN-YunjianNeural', 'zh'),
    ('zh-CN-XiaoyiNeural', 'zh'),
    ('en-US-AndrewNeural', 'en'),
    ('en-US-AriaNeural', 'en'),
)
DEFAULT_VOICE = VOICES[0][0]
_VOICE_IDS = frozenset(voice for voice, _locale in VOICES)


def normalize_voice(voice: str | None) -> str:
    text = (voice or '').strip()
    if text in _VOICE_IDS:
        return text
    raise UserFacingError('不支持这个配音声音')


def rate_percent(speed: float) -> str:
    """Edge TTS rate string. 1.0 is +0%, 1.2 is +20%."""
    clamped = max(0.5, min(1.5, float(speed or 1)))
    percent = int(round((clamped - 1) * 100))
    return f'{percent:+d}%'


def probe_duration(path: Path) -> float:
    from backend.utils.ffmpeg_utils import get_ffprobe_path
    if not path.is_file():
        raise UserFacingError('没有生成旁白音频')
    try:
        proc = subprocess.run(
            [get_ffprobe_path(), '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(path)],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise UserFacingError('无法读取旁白时长') from exc
    try:
        duration = float((proc.stdout or '').strip())
    except ValueError as exc:
        raise UserFacingError('无法读取旁白时长') from exc
    if duration <= 0:
        raise UserFacingError('旁白音频是空的')
    return duration


def _call_with_retries(action, attempts: int = 3) -> None:
    """Retry a dropped TTS connection. A missing component still fails immediately."""
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            action()
            return
        except UserFacingError:
            raise
        except Exception as exc:  # noqa: BLE001 - connection drops are worth another try
            last = exc
            logger.warning('edge tts failed (%s) attempt=%s', type(exc).__name__, attempt + 1)
    raise UserFacingError('配音服务暂时连不上，请检查网络后重试') from last


def _edge_save(text: str, voice: str, rate: str, dest: Path) -> None:
    try:
        import edge_tts
    except ImportError as exc:
        raise UserFacingError('没有安装配音组件，暂时无法合成旁白') from exc
    dest.parent.mkdir(parents=True, exist_ok=True)

    async def _run() -> None:
        communicate = edge_tts.Communicate(text, voice, rate=rate)
        await communicate.save(str(dest))

    def once() -> None:
        if dest.exists():
            dest.unlink()
        asyncio.run(_run())

    _call_with_retries(once)
    if not dest.is_file() or dest.stat().st_size < 64:
        raise UserFacingError('配音服务暂时连不上，请检查网络后重试')


def synthesize(text: str, voice: str, speed: float, dest: Path) -> float:
    """Write spoken audio to `dest` and return its duration in seconds.

    Empty text writes nothing and returns 0. Tests replace this function.
    """
    spoken = (text or '').strip()
    if not spoken:
        return 0.0
    chosen = normalize_voice(voice)
    if shutil.which('ffmpeg') is None and shutil.which('ffprobe') is None:
        # Duration is still measured by ffprobe after a successful synthesis.
        pass
    _edge_save(spoken, chosen, rate_percent(speed), dest)
    return probe_duration(dest)
