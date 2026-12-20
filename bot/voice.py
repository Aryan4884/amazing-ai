"""Text-to-speech with edge-tts, returning the audio file plus per-word timings."""
import asyncio
import logging
import math
import time
from pathlib import Path

import edge_tts

from . import config, media

log = logging.getLogger(__name__)
TICKS_PER_SECOND = 10_000_000


async def _synth(text: str, voice: str, rate_percent: int, out_path: Path) -> list[dict]:
    rate = f"{rate_percent:+d}%"
    try:
        communicate = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
    except TypeError:  # older edge-tts without the boundary argument
        communicate = edge_tts.Communicate(text, voice, rate=rate)

    words: list[dict] = []
    with open(out_path, "wb") as fh:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                fh.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start = chunk["offset"] / TICKS_PER_SECOND
                words.append(
                    {
                        "text": chunk["text"],
                        "start": start,
                        "end": start + chunk["duration"] / TICKS_PER_SECOND,
                    }
                )
    return words


def _synth_with_retry(text: str, rate_percent: int, out_path: Path, tries: int = 3) -> list[dict]:
    last: Exception | None = None
    for attempt in range(1, tries + 1):
        try:
            words = asyncio.run(_synth(text, config.VOICE, rate_percent, out_path))
            if out_path.stat().st_size < 1000:
                raise RuntimeError("edge-tts returned (almost) no audio")
            return words
        except Exception as exc:  # network hiccups, NoAudioReceived, ...
            last = exc
            log.warning("TTS attempt %d/%d failed: %s", attempt, tries, exc)
            time.sleep(3 * attempt)
    raise RuntimeError(f"edge-tts failed after {tries} attempts") from last


def fake_word_timings(text: str, duration: float) -> list[dict]:
    """Fallback when the service sends no word boundaries: spread words by length."""
    toks = text.split()
    weights = [len(t) + 1 for t in toks]
    total = sum(weights)
    usable = max(duration - 0.2, 0.1)
    words, t = [], 0.0
    for tok, w in zip(toks, weights):
        span = usable * w / total
        words.append({"text": tok, "start": t, "end": t + span})
        t += span
    return words


def synthesize(text: str, out_path: Path) -> tuple[list[dict], float]:
    """Create narration audio. Returns (word timings, duration in seconds)."""
    rate = config.VOICE_RATE_PERCENT
    words = _synth_with_retry(text, rate, out_path)
    duration = media.probe_duration(out_path)

    if duration > config.MAX_AUDIO_SECONDS:
        factor = duration / config.MAX_AUDIO_SECONDS
        new_rate = rate + math.ceil((factor - 1) * 100) + 2
        if new_rate > config.MAX_RATE_PERCENT:
            raise RuntimeError(
                f"Narration is {duration:.1f}s; even at +{config.MAX_RATE_PERCENT}% it won't fit a Short."
            )
        log.info("Narration is %.1fs; re-synthesising at %+d%%", duration, new_rate)
        words = _synth_with_retry(text, new_rate, out_path)
        duration = media.probe_duration(out_path)

    if not words:
        log.warning("No word boundaries received; estimating caption timings")
        words = fake_word_timings(text, duration)
    return words, duration
