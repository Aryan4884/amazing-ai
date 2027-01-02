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
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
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
    monkeypatch.setattr(scriptgen.llm, "supports_grounding", lambda: True)
    assert scriptgen._factcheck(draft)["verdict"] == "pass"
    assert calls == [True, False]


def _groq_ok(text):
    return FakeResp(200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})


def test_provider_prefers_groq_when_key_present(monkeypatch):
    assert llm.provider() == "gemini"
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert llm.provider() == "groq"
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert llm.provider() == "gemini"


def test_groq_json_request_and_parse(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    sent = {}

    def fake_post(url, headers=None, json=None, **k):
        sent.update(url=url, headers=headers, body=json)
        return _groq_ok('{"topic": "x"}')

    monkeypatch.setattr(llm.requests, "post", fake_post)
    assert llm.generate_json("s", "u", models=["openai/gpt-oss-120b"]) == {"topic": "x"}
    assert "groq.com" in sent["url"]
    assert sent["headers"]["Authorization"] == "Bearer g"
    assert sent["body"]["response_format"] == {"type": "json_object"}
    assert sent["body"]["reasoning_effort"] == "low"


def test_groq_text_has_no_json_mode_and_skips_reasoning_flag_for_other_models(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    sent = {}
    monkeypatch.setattr(
        llm.requests, "post", lambda url, headers=None, json=None, **k: (sent.update(b=json), _groq_ok("hi"))[1]
    )
    assert llm.generate_text("s", "u", models=["some/other-model"]) == "hi"
    assert "response_format" not in sent["b"] and "reasoning_effort" not in sent["b"]


def test_groq_honours_retry_after_header(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    waits, calls = [], []
    monkeypatch.setattr(llm.time, "sleep", waits.append)

    def fake_post(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            r = FakeResp(429, {})
            r.headers = {"retry-after": "7"}
            return r
        return _groq_ok("ok")

    monkeypatch.setattr(llm.requests, "post", fake_post)
    assert llm.generate_text("s", "u", models=["m"]) == "ok"
    assert waits == [8.0]


def test_groq_empty_response_raises(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: _groq_ok(""))
    with pytest.raises(llm.LLMError):
        llm.generate_text("s", "u", models=["m"])


def test_groq_has_no_grounding():
    import os
    os.environ["GROQ_API_KEY"] = "g"
    try:
        assert llm.supports_grounding() is False
    finally:
        del os.environ["GROQ_API_KEY"]


def test_groq_invalid_json_400_is_an_output_error(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setattr(
        llm.requests, "post",
        lambda *a, **k: FakeResp(400, {"error": {"code": "json_validate_failed"}}),
    )
    monkeypatch.setattr(FakeResp, "text", '{"error":{"code":"json_validate_failed"}}', raising=False)
    with pytest.raises(llm.LLMOutputError):
        llm.generate_json("s", "u", models=["m"])


def _good_draft():
    return {
        "topic": "honey", "fact": "Honey never spoils.", "title": "Honey never spoils",
        "scenes": [{"narration": "Honey never spoils. " + " ".join(["word"] * 15), "image_prompt": "a jar of honey"} for _ in range(6)],
    }


def test_create_script_survives_bad_json_then_succeeds(monkeypatch):
    outputs = [llm.LLMOutputError("json_validate_failed", 400), ValueError("not an object"), _good_draft()]

    def fake_generate(category, entries, feedback):
        out = outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(scriptgen, "_generate", fake_generate)
    monkeypatch.setattr(scriptgen, "_factcheck", lambda d: {"verdict": "pass", "issues": []})
    result = scriptgen.create_script([])
    assert result["topic"] == "honey" and result["factcheck"]["verdict"] == "pass"


def test_create_script_gives_up_after_max_attempts(monkeypatch):
    monkeypatch.setattr(scriptgen.config, "MAX_SCRIPT_ATTEMPTS", 2)
    monkeypatch.setattr(scriptgen, "_generate", lambda *a: (_ for _ in ()).throw(llm.LLMOutputError("bad", 400)))
    with pytest.raises(RuntimeError):
        scriptgen.create_script([])
