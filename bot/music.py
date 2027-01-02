"""Background music: generated locally (royalty-free by construction, no downloads) and mixed under the voice.

`generate` synthesises a short ambient track whose mood follows the video's topic category and whose
key and chord progression vary per video. `mix` puts it under the narration with sidechain ducking
(the music dips whenever the voice speaks), then measures how far below the voice the music sits and
corrects the level if it is too loud or too quiet.
"""
import logging
import wave
import zlib
from pathlib import Path

import numpy as np

from . import config, media

log = logging.getLogger(__name__)

SR = 44100
SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
}
# bar_chords: how many bars each chord lasts. Degrees are scale steps (0 = tonic).
MOODS = {
    "calm": dict(bpm=66, scale="minor", progs=[[0, 5, 2, 6], [0, 3, 5, 4]], bar_chords=2, arp=False, drums=False, attack=1.0),
    "curious": dict(bpm=92, scale="dorian", progs=[[0, 3, 0, 4], [0, 6, 3, 4]], bar_chords=1, arp=True, drums=True, attack=0.35),
    "epic": dict(bpm=76, scale="minor", progs=[[0, 5, 2, 6], [0, 6, 5, 6]], bar_chords=2, arp=False, drums=True, attack=0.9),
    "bright": dict(bpm=106, scale="major", progs=[[0, 4, 5, 3], [0, 5, 3, 4]], bar_chords=1, arp=True, drums=True, attack=0.3),
}
CATEGORY_MOOD = {
    "space and astronomy": "epic",
    "the ocean and marine life": "calm",
    "the human body": "curious",
    "animals and insects": "bright",
    "ancient and modern history": "epic",
    "physics and everyday science": "curious",
    "food and cooking science": "bright",
    "geography and the planet Earth": "epic",
    "technology and inventions": "curious",
    "psychology and the brain": "calm",
    "plants and fungi": "calm",
    "language and words": "bright",
    "weather and natural phenomena": "epic",
    "mathematics and numbers": "curious",
}


def mood_for(category: str) -> str:
    return CATEGORY_MOOD.get(category, "curious")


def _hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def _degree_semitones(scale: list[int], degree: int) -> int:
    return scale[degree % 7] + 12 * (degree // 7)


def _chord(scale: list[int], root_degree: int) -> list[int]:
    return [_degree_semitones(scale, root_degree + step) for step in (0, 2, 4)]


def _pad_note(freq: float, length: float, attack: float, release: float, rng) -> np.ndarray:
    t = np.arange(int((length + release) * SR)) / SR
    wave_ = np.zeros_like(t)
    for ratio in (1.0, 1.0035, 0.9965):  # gentle detune = warm, slowly moving pad
        phase = rng.uniform(0, 2 * np.pi)
        for k in range(1, 7):
            wave_ += np.sin(2 * np.pi * freq * ratio * k * t + phase) / k ** 1.5
    env = np.minimum(1.0, t / attack) * np.clip((length + release - t) / release, 0, 1)
    return wave_ * env / 3.0


def _pluck(freq: float, length: float = 0.5) -> np.ndarray:
    t = np.arange(int(length * SR)) / SR
    tone = np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(4 * np.pi * freq * t) + 0.15 * np.sin(6 * np.pi * freq * t)
    return tone * np.minimum(1.0, t / 0.004) * np.exp(-t * 6.5)


def _kick(length: float = 0.25) -> np.ndarray:
    t = np.arange(int(length * SR)) / SR
    phase = 2 * np.pi * np.cumsum(50 + 90 * np.exp(-t * 28)) / SR
    return np.sin(phase) * np.exp(-t * 12)


def _hat(rng, length: float = 0.06) -> np.ndarray:
    t = np.arange(int(length * SR)) / SR
    return np.diff(rng.standard_normal(len(t) + 1)) * np.exp(-t * 60)


def _add(buffer: np.ndarray, sound: np.ndarray, start_seconds: float, gain: float) -> None:
    start = int(start_seconds * SR)
    if start >= len(buffer):
        return
    end = min(start + len(sound), len(buffer))
    buffer[start:end] += sound[: end - start] * gain


def _fft_convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    n = 1 << int(np.ceil(np.log2(len(x) + len(h) - 1)))
    return np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(h, n), n)[: len(x)]


def _reverb_ir(rng, seconds: float = 1.8) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    ir = rng.standard_normal(len(t)) * np.exp(-t / 0.55)
    return np.convolve(ir, np.ones(6) / 6, mode="same")  # roll off the top for a warm tail


def generate(duration: float, seed_text: str, category: str, out_path: Path) -> Path:
    """Synthesise `duration` seconds of stereo background music to a 16-bit WAV."""
    rng = np.random.default_rng(zlib.crc32(seed_text.encode("utf-8")))
    cfg = MOODS[mood_for(category)]
    scale = SCALES[cfg["scale"]]
    root_midi = int(rng.choice([45, 47, 48, 50, 52, 53, 55]))
    prog = cfg["progs"][int(rng.integers(len(cfg["progs"])))]

    beat = 60.0 / cfg["bpm"]
    bar = 4 * beat
    chord_len = bar * cfg["bar_chords"]
    total = int(duration * SR)
    dry = np.zeros(total + 3 * SR)

    t0, index = 0.0, 0
    while t0 < duration:
        degree = prog[index % len(prog)]
        semis = _chord(scale, degree)
        for s in semis:
            _add(dry, _pad_note(_hz(root_midi + 12 + s), chord_len, cfg["attack"], 0.9, rng), t0, 0.16)
        bass = _pad_note(_hz(root_midi - 12 + semis[0]), chord_len, 0.08, 0.3, rng)
        _add(dry, bass, t0, 0.5)

        if cfg["arp"]:
            tones = semis + [semis[0] + 12]
            pattern = [0, 1, 2, 3, 2, 1, 2, 1]
            step = beat / 2
            n_steps = int(chord_len / step)
            for i in range(n_steps):
                start = t0 + i * step
                if start < bar:  # let the pad establish itself for the first bar
                    continue
                gain = 0.085 * (1.3 if i % 4 == 0 else 1.0)
                _add(dry, _pluck(_hz(root_midi + 24 + tones[pattern[i % 8]])), start, gain)

        t0 += chord_len
        index += 1

    if cfg["drums"]:
        n_beats = int(duration / beat)
        for b in range(n_beats):
            start = b * beat
            if start < bar:
                continue
            if b % 2 == 0:
                _add(dry, _kick(), start, 0.32)
            _add(dry, _hat(rng), start + beat / 2, 0.05)

    dry = dry[:total]
    left = dry + 0.30 * _fft_convolve(dry, _reverb_ir(rng))
    right = np.concatenate([np.zeros(int(0.011 * SR)), dry])[:total] + 0.30 * _fft_convolve(dry, _reverb_ir(rng))
    stereo = np.stack([left, right], axis=1)

    fade_in = min(int(1.0 * SR), total // 4)
    fade_out = min(int(2.5 * SR), total // 2)
    stereo[:fade_in] *= (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade_in)))[:, None]
    stereo[-fade_out:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fade_out)))[:, None]
    stereo *= 0.9 / max(np.abs(stereo).max(), 1e-9)

    pcm = (stereo * 32767).astype("<i2")
    with wave.open(str(out_path), "wb") as fh:
        fh.setnchannels(2)
        fh.setsampwidth(2)
        fh.setframerate(SR)
        fh.writeframes(pcm.tobytes())
    log.info("Generated %.1fs of '%s' music", duration, mood_for(category))
    return out_path


# --- mixing -------------------------------------------------------------------

def build_filter(music_gain_db: float) -> str:
    """Voice is input 0, music is input 1. The music ducks whenever the voice speaks."""
    return (
        "[0:a]aformat=sample_rates=44100:channel_layouts=stereo,asplit=2[v1][v2];"
        f"[1:a]aformat=sample_rates=44100:channel_layouts=stereo,volume={music_gain_db:.2f}dB[m];"
        "[m][v1]sidechaincompress=threshold=0.03:ratio=4:attack=15:release=450:makeup=1[md];"
        "[md]asplit=2[md1][md2];"
        "[v2][md1]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[mix];"
        "[mix]loudnorm=I=-14:TP=-1.5:LRA=11,aresample=44100[out]"
    )


def measure_margin_db(voice: np.ndarray, music_stem: np.ndarray, sr: int = SR) -> float | None:
    """How many dB the (ducked) music sits below the voice, averaged over the speech frames."""
    n = min(len(voice), len(music_stem))
    frame = int(0.05 * sr)
    frames = n // frame
    if frames == 0:
        return None
    v = voice[: frames * frame].reshape(frames, frame)
    m = music_stem[: frames * frame].reshape(frames, frame)
    v_rms = np.sqrt((v ** 2).mean(axis=1))
    speech = v_rms > 0.01  # louder than about -40 dBFS
    if speech.sum() < 10:
        return None
    voice_level = np.sqrt((v[speech] ** 2).mean())
    music_level = np.sqrt((m[speech] ** 2).mean())
    return float(20 * np.log10(max(voice_level, 1e-9) / max(music_level, 1e-9)))


def _render(voice: Path, music: Path, out: Path, stem: Path, gain_db: float) -> None:
    media.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(voice), "-i", str(music),
            "-filter_complex", build_filter(gain_db),
            "-map", "[out]", "-c:a", "pcm_s16le", str(out),
            "-map", "[md2]", "-c:a", "pcm_s16le", str(stem),
        ]
    )


def mix(voice: Path, music: Path, out: Path, gain_db: float | None = None) -> Path:
    """Mix music under the voice and make sure it does not overpower it. Returns `out`."""
    gain = config.MUSIC_GAIN_DB if gain_db is None else gain_db
    stem = out.with_name(out.stem + "_stem.wav")
    voice_samples = media.decode_mono(voice)

    for attempt in (1, 2):
        _render(voice, music, out, stem, gain)
        margin = measure_margin_db(voice_samples, media.decode_mono(stem))
        if margin is None:
            log.info("Mixed music at %.1f dB (no speech measured)", gain)
            break
        log.info("Music sits %.1f dB below the voice (gain %.1f dB, target %.0f)",
                 margin, gain, config.MUSIC_TARGET_MARGIN_DB)
        error = margin - config.MUSIC_TARGET_MARGIN_DB
        if abs(error) <= config.MUSIC_MARGIN_TOLERANCE_DB or attempt == 2:
            break
        gain += error  # too loud (error<0) lowers the gain; too quiet raises it
        log.info("Re-mixing with music gain %.1f dB", gain)
    stem.unlink(missing_ok=True)
    return out
