import json

import pytest

from bot import history


def test_roundtrip(tmp_path):
    path = tmp_path / "data" / "history.json"
    assert history.load(path) == []
    history.save([{"date": "2026-01-01", "topic": "octopus hearts", "fact": "Octopuses have three hearts."}], path)
    assert history.load(path)[0]["topic"] == "octopus hearts"


def test_corrupt_history_raises(tmp_path):
    path = tmp_path / "history.json"
    path.write_text("{not json")
    with pytest.raises(RuntimeError):
        history.load(path)


def test_duplicate_topic_and_similar_fact_detected():
    entries = [{"date": "2026-01-01", "topic": "Octopus hearts", "fact": "Octopuses have three hearts."}]
    assert history.find_duplicate(entries, "octopus hearts!", "something else entirely")
    assert history.find_duplicate(entries, "cephalopods", "Octopuses have three hearts")
    assert history.find_duplicate(entries, "honey", "Honey never spoils when sealed.") is None


def test_posted_today():
    entries = [{"date": "2026-05-05"}]
    assert history.posted_today(entries, "2026-05-05")
    assert not history.posted_today(entries, "2026-05-06")


def test_count_on_counts_only_that_day():
    entries = [{"date": "2026-05-05"}, {"date": "2026-05-05"}, {"date": "2026-05-06"}]
    assert history.count_on(entries, "2026-05-05") == 2
    assert history.count_on(entries, "2026-05-07") == 0
