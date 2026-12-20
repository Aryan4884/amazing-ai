"""Maps narration text onto TTS word timings (for captions and scene lengths)."""
from . import config


def tokens(text: str) -> list[str]:
    return text.split()


def display_words(script_text: str, tts_words: list[dict]) -> list[dict]:
    """Words to show as captions.

    If the TTS word count matches the script's whitespace tokens we show the script's
    own tokens (which keep punctuation and casing); otherwise we trust the TTS words.
    """
    toks = tokens(script_text)
    if len(toks) == len(tts_words):
        return [
            {"text": t, "start": w["start"], "end": w["end"]}
            for t, w in zip(toks, tts_words)
        ]
    return [dict(w) for w in tts_words]


def scene_durations(
    scene_texts: list[str],
    tts_words: list[dict],
    audio_duration: float,
    tail: float = config.TAIL_SECONDS,
) -> list[float]:
    """Seconds each scene's image stays on screen. Sums to audio_duration + tail."""
    total_len = audio_duration + tail
    counts = [max(1, len(tokens(t))) for t in scene_texts]
    total_tokens = sum(counts)
    m = len(tts_words)

    if m < 2 or len(counts) < 2:
        return [total_len * c / total_tokens for c in counts]

    bounds = [0.0]
    running = 0
    for c in counts[:-1]:
        running += c
        k = min(max(round(running / total_tokens * m), 1), m - 1)
        prev_end = tts_words[k - 1]["end"]
        next_start = max(prev_end, tts_words[k]["start"])
        bounds.append(max(bounds[-1], (prev_end + next_start) / 2))
    bounds.append(total_len)

    durations = [max(0.5, b - a) for a, b in zip(bounds, bounds[1:])]
    scale = total_len / sum(durations)
    return [d * scale for d in durations]
