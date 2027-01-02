from pathlib import Path

import pytest

from bot import voice


def test_rotates_voices_then_succeeds(monkeypatch, tmp_path):
    used = []

    async def fake(text, v, rate, out):
        used.append(v)
        if len(used) < 3:
            raise RuntimeError("1006")
        Path(out).write_bytes(b"x" * 2000)
        return [{"text": "hi", "start": 0, "end": 0.5}]

    monkeypatch.setattr(voice, "_synth", fake)
    monkeypatch.setattr(voice.time, "sleep", lambda s: None)
    words = voice._synth_with_retry("hi", 0, tmp_path / "v.mp3")
    assert words and len(used) == 3
    assert len(set(used)) > 1


def test_gives_up_after_all_tries(monkeypatch, tmp_path):
    async def fake(*a):
        raise RuntimeError("nope")

    monkeypatch.setattr(voice, "_synth", fake)
    monkeypatch.setattr(voice.time, "sleep", lambda s: None)
    with pytest.raises(Exception):
        voice._synth_with_retry("hi", 0, tmp_path / "v.mp3", tries=3)
