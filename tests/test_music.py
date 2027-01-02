import shutil
import subprocess
import wave

import numpy as np
import pytest

from bot import config, music


def _read(path):
    with wave.open(str(path)) as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
        return data.reshape(-1, w.getnchannels()), w.getframerate()


def test_generate_is_deterministic_stereo_and_right_length(tmp_path):
    a = music.generate(12.0, "Same title", "space", tmp_path / "a.wav")
    b = music.generate(12.0, "Same title", "space", tmp_path / "b.wav")
    x, rate = _read(a)
    y, _ = _read(b)
    assert x.shape[1] == 2
    assert abs(len(x) / rate - 12.0) < 0.1
    assert np.array_equal(x, y)
    assert np.abs(x).max() > 0.05
    assert np.abs(x).max() <= 0.95


def test_different_titles_give_different_tracks(tmp_path):
    x, _ = _read(music.generate(8.0, "One", "space", tmp_path / "a.wav"))
    y, _ = _read(music.generate(8.0, "Two", "space", tmp_path / "b.wav"))
    assert not np.array_equal(x, y)


def test_mood_mapping_has_fallback():
    assert music.mood_for("no such category") in music.MOODS
    for mood in music.CATEGORY_MOOD.values():
        assert mood in music.MOODS


def test_filter_ducks_music_under_voice():
    f = music.build_filter(-15)
    assert "sidechaincompress" in f and "volume=-15.00dB" in f and "loudnorm" in f


def test_margin_is_none_without_speech():
    assert music.measure_margin_db(np.zeros(44100, np.float32), np.zeros(44100, np.float32)) is None


def test_margin_reflects_level_difference():
    t = np.arange(44100 * 2) / 44100
    voice = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    quiet = voice * 0.1  # 20 dB below
    assert music.measure_margin_db(voice, quiet) == pytest.approx(20, abs=1.5)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg missing")
def test_mix_keeps_music_well_below_voice(tmp_path):
    voice = tmp_path / "voice.wav"
    t = np.arange(int(44100 * 6)) / 44100
    gate = ((t % 1.2) < 0.8).astype(np.float32)
    samples = (0.12 * np.sin(2 * np.pi * 180 * t) * gate * 32767).astype("<i2")
    with wave.open(str(voice), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(44100); w.writeframes(samples.tobytes())
    track = music.generate(6.5, "t", "animals", tmp_path / "m.wav")
    out = music.mix(voice, track, tmp_path / "mixed.wav")
    assert out.exists()
    x, rate = _read(out)
    assert abs(len(x) / rate - 6.5) < 0.6
    assert np.abs(x).max() < 1.0
