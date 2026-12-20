from bot import align


def _words(n, step=0.4):
    return [{"text": f"w{i}", "start": i * step, "end": i * step + 0.3} for i in range(n)]


def test_durations_sum_to_audio_plus_tail():
    scenes = ["one two three four five", "six seven eight", "nine ten eleven twelve"]
    words = _words(12)
    durations = align.scene_durations(scenes, words, audio_duration=4.8, tail=0.5)
    assert len(durations) == 3
    assert abs(sum(durations) - 5.3) < 1e-6
    assert all(d > 0 for d in durations)


def test_durations_without_word_timings_fall_back_to_proportional():
    durations = align.scene_durations(["a b", "c d e f"], [], audio_duration=6.0, tail=0.0)
    assert abs(durations[0] - 2.0) < 1e-6
    assert abs(durations[1] - 4.0) < 1e-6


def test_display_words_prefers_script_tokens_when_counts_match():
    tts = _words(3)
    shown = align.display_words("Hello, big world.", tts)
    assert [w["text"] for w in shown] == ["Hello,", "big", "world."]
    assert shown[1]["start"] == tts[1]["start"]


def test_display_words_uses_tts_words_on_mismatch():
    tts = _words(2)
    shown = align.display_words("one two three", tts)
    assert [w["text"] for w in shown] == ["w0", "w1"]
