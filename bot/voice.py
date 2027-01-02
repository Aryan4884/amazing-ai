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


def _voices() -> list[str]:
    seen, out = set(), []
    for v in [config.VOICE, *config.VOICE_FALLBACKS]:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


BACKOFF_SECONDS = [4, 10, 20, 30, 45]


def _synth_with_retry(text: str, rate_percent: int, out_path: Path, tries: int = 6) -> list[dict]:
    """edge-tts, rotating voices and backing off; the service often rejects CI IP addresses."""
    voices = _voices()
    last: Exception | None = None
    for attempt in range(1, tries + 1):
        voice = voices[(attempt - 1) % len(voices)]
        try:
            words = asyncio.run(_synth(text, voice, rate_percent, out_path))
            if out_path.stat().st_size < 1000:
                raise RuntimeError("edge-tts returned (almost) no audio")
            return words
        except Exception as exc:  # network hiccups, NoAudioReceived, ...
            last = exc
            log.warning("TTS attempt %d/%d (%s) failed: %s", attempt, tries, voice, exc)
            if attempt < tries:
                time.sleep(BACKOFF_SECONDS[min(attempt - 1, len(BACKOFF_SECONDS) - 1)])
    raise RuntimeError(f"edge-tts failed after {tries} attempts") from last


def _synth_gtts(text: str, out_path: Path) -> list[dict]:
    """Last-resort voice (Google Translate TTS). No word timings, so captions are estimated."""
    from gtts import gTTS

    gTTS(text, lang="en", tld="com").save(str(out_path))
    if out_path.stat().st_size < 1000:
        raise RuntimeError("gTTS returned (almost) no audio")
    return []


def _speed_up(path: Path, factor: float) -> None:
    tmp = path.with_name(path.stem + "_fast" + path.suffix)
    filters = []
    while factor > 2.0:
        filters.append("atempo=2.0")
        factor /= 2.0
    filters.append(f"atempo={factor:.4f}")
    media.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-filter:a", ",".join(filters), str(tmp)])
    tmp.replace(path)


def _synth_any(text: str, rate_percent: int, out_path: Path) -> tuple[list[dict], str]:
    try:
        return _synth_with_retry(text, rate_percent, out_path), "edge"
    except RuntimeError as exc:
        if not config.TTS_FALLBACK_GTTS:
            raise
        log.error("%s; falling back to gTTS", exc)
        return _synth_gtts(text, out_path), "gtts"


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
    words, engine = _synth_any(text, rate, out_path)
    duration = media.probe_duration(out_path)

    if duration > config.MAX_AUDIO_SECONDS:
        factor = duration / config.MAX_AUDIO_SECONDS
        if engine == "gtts":
            if factor > 1.4:
                raise RuntimeError(f"Narration is {duration:.1f}s; too long for a Short even when sped up.")
            log.info("Narration is %.1fs; speeding up x%.2f", duration, factor * 1.02)
            _speed_up(out_path, factor * 1.02)
        else:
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
