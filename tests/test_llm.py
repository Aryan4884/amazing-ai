import pytest

from bot import llm, scriptgen


class FakeResp:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload


def _ok(text):
    return FakeResp(200, {"candidates": [{"content": {"parts": [{"text": text}]}}]})


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def test_generate_json_parses_fenced_output(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: _ok('```json\n{"a": 1}\n```'))
    assert llm.generate_json("s", "u", {}, models=["m"]) == {"a": 1}


def test_retries_on_429_then_succeeds(monkeypatch):
    calls = []

    def fake_post(*a, **k):
        calls.append(1)
        return FakeResp(429, {}) if len(calls) < 3 else _ok('{"ok": true}')

    monkeypatch.setattr(llm.requests, "post", fake_post)
    assert llm.generate_json("s", "u", {}, models=["m"]) == {"ok": True}
    assert len(calls) == 3


def test_falls_through_to_next_model_on_404(monkeypatch):
    seen = []

    def fake_post(url, **k):
        seen.append(url)
        return FakeResp(404, {}) if "bad" in url else _ok("hello")

    monkeypatch.setattr(llm.requests, "post", fake_post)
    assert llm.generate_text("s", "u", models=["bad", "good"]) == "hello"
    assert len(seen) == 2


def test_non_retryable_error_raises(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(400, {}))
    with pytest.raises(llm.LLMError):
        llm.generate_text("s", "u", models=["m"])


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(llm.LLMError):
        llm.generate_text("s", "u", models=["m"])


def test_empty_candidates_raise(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(200, {"candidates": []}))
    with pytest.raises(llm.LLMError):
        llm.generate_text("s", "u", models=["m"])


def test_parse_verdict_pass_and_fail():
    assert scriptgen.parse_verdict("- none\nVERDICT: PASS") == {"verdict": "pass", "issues": []}
    out = scriptgen.parse_verdict("- The figure is wrong; use about 2 percent.\nVERDICT: FAIL")
    assert out["verdict"] == "fail" and "figure is wrong" in out["issues"][0]


def test_parse_verdict_unclear_is_fail():
    assert scriptgen.parse_verdict("looks fine to me")["verdict"] == "fail"


def test_grounded_factcheck_falls_back_when_unavailable(monkeypatch):
    draft = {"title": "t", "fact": "f", "scenes": [{"narration": "n", "image_prompt": "p"}]}
    calls = []

    def fake_text(system, user, grounded=False, **k):
        calls.append(grounded)
        if grounded:
            raise llm.LLMError("grounding not allowed", 403)
        return "- none\nVERDICT: PASS"

    monkeypatch.setattr(scriptgen.llm, "generate_text", fake_text)
    monkeypatch.setattr(scriptgen.config, "FACTCHECK_GROUNDING", True)
    assert scriptgen._factcheck(draft)["verdict"] == "pass"
    assert calls == [True, False]
