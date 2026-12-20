from bot import captions


def _words(texts, step=0.4):
    return [{"text": t, "start": i * step, "end": i * step + 0.35} for i, t in enumerate(texts)]


def test_chunks_break_on_punctuation_and_size():
    chunks = captions.chunk_words(_words(["Did", "you", "know?", "Octopuses", "have", "three", "hearts."]))
    assert [[w["text"] for w in c] for c in chunks][0] == ["Did", "you", "know?"]
    assert all(len(c) <= 3 for c in chunks)


def test_empty_word_text_does_not_crash_or_force_a_break():
    chunks = captions.chunk_words(_words(["", "a", "b"]))
    assert sum(len(c) for c in chunks) == 3


def test_ass_has_one_event_per_word_and_valid_timestamps():
    ass = captions.build_ass(_words(["Hello", "brave", "new", "world."]))
    events = [line for line in ass.splitlines() if line.startswith("Dialogue:")]
    assert len(events) == 4
    assert "0:00:00.00" in events[0]
    assert "HELLO" in events[0]


def test_override_braces_are_stripped_from_text():
    ass = captions.build_ass(_words(["{evil}", "text"]))
    assert "EVIL" in ass and "{evil}" not in ass
