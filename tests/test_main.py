import pytest

from bot import main

ALL = ["GROQ_API_KEY", "GEMINI_API_KEY", "YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ALL:
        monkeypatch.delenv(name, raising=False)


def test_missing_llm_key_fails_fast():
    assert main.main(["--dry-run"]) == 1


def test_real_run_requires_youtube_credentials_up_front(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    assert main.main([]) == 1


def test_dry_run_does_not_require_youtube_credentials(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")

    class Stop(Exception):
        pass

    def boom(entries):
        raise Stop

    monkeypatch.setattr(main.scriptgen, "create_script", boom)
    monkeypatch.setattr(main.history, "load", lambda: [])
    with pytest.raises(Stop):  # got past the credential check
        main.main(["--dry-run"])


def _full_env(monkeypatch):
    for name in ALL:
        monkeypatch.setenv(name, "x")


def test_scheduled_run_stops_at_daily_limit(monkeypatch):
    _full_env(monkeypatch)
    today = main.history.today()
    monkeypatch.setattr(main.config, "DAILY_POSTS", 3)
    monkeypatch.setattr(main.history, "load", lambda: [{"date": today}] * 3)

    def boom(entries):
        raise AssertionError("should not generate a script once the daily limit is reached")

    monkeypatch.setattr(main.scriptgen, "create_script", boom)
    assert main.main([]) == 0


def test_run_continues_below_daily_limit(monkeypatch):
    _full_env(monkeypatch)
    today = main.history.today()
    monkeypatch.setattr(main.config, "DAILY_POSTS", 3)
    monkeypatch.setattr(main.history, "load", lambda: [{"date": today}] * 2)

    class Stop(Exception):
        pass

    def reached(entries):
        raise Stop

    monkeypatch.setattr(main.scriptgen, "create_script", reached)
    with pytest.raises(Stop):
        main.main([])
