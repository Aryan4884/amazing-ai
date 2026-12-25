import pytest

from bot import main

ALL = ["ANTHROPIC_API_KEY", "YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ALL:
        monkeypatch.delenv(name, raising=False)


def test_missing_anthropic_key_fails_fast():
    assert main.main(["--dry-run"]) == 1


def test_real_run_requires_youtube_credentials_up_front(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert main.main([]) == 1


def test_dry_run_does_not_require_youtube_credentials(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")

    class Stop(Exception):
        pass

    def boom(entries):
        raise Stop

    monkeypatch.setattr(main.scriptgen, "create_script", boom)
    monkeypatch.setattr(main.history, "load", lambda: [])
    with pytest.raises(Stop):  # got past the credential check
        main.main(["--dry-run"])
