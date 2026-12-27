import base64
import io

import pytest
from PIL import Image

from bot import config, images


def _png(size=(64, 64), color=(200, 30, 30)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


class Resp:
    text = ""

    def __init__(self, status=200, content=b"", headers=None, payload=None):
        self.status_code = status
        self.content = content
        self.headers = headers or {}
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(images.time, "sleep", lambda s: None)
    monkeypatch.setattr(images, "_last_pollinations", 0.0)
    for k in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(images.config, "POLLINATIONS_TOKEN", "")
    images._disabled.clear()


def test_square_image_gets_blur_fill_vertical_frame():
    out = images.compose_vertical(Image.new("RGB", (1024, 1024), (255, 0, 0)))
    assert out.size == (config.WIDTH, config.HEIGHT)
    assert out.getpixel((config.WIDTH // 2, config.HEIGHT // 2 - 140)) == (255, 0, 0)  # image kept whole
    assert out.getpixel((5, 5)) != (255, 0, 0)  # darkened background, not raw image


def test_tall_image_is_cropped_to_fill():
    out = images.compose_vertical(Image.new("RGB", (576, 1024), (0, 255, 0)))
    assert out.size == (config.WIDTH, config.HEIGHT)
    assert out.getpixel((5, 5)) == (0, 255, 0)


def test_cloudflare_json_response_is_decoded(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok")
    sent = {}

    def fake_post(url, headers=None, json=None, **k):
        sent.update(url=url, headers=headers, body=json)
        b64 = base64.b64encode(_png()).decode()
        return Resp(headers={"content-type": "application/json"}, payload={"success": True, "result": {"image": b64}})

    monkeypatch.setattr(images.requests, "post", fake_post)
    img = images._fetch_cloudflare("a cat", 1, model="@cf/black-forest-labs/flux-1-schnell")
    assert img.size == (64, 64)
    assert "acct" in sent["url"] and sent["headers"]["Authorization"] == "Bearer tok"
    assert sent["body"]["steps"] == 4 and "width" not in sent["body"]


def test_cloudflare_binary_response_for_vertical_models(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t")
    sent = {}
    monkeypatch.setattr(
        images.requests, "post",
        lambda url, headers=None, json=None, **k: (sent.update(b=json), Resp(content=_png(), headers={"content-type": "image/png"}))[1],
    )
    assert images._fetch_cloudflare("x", 1, model="@cf/bytedance/stable-diffusion-xl-lightning").size == (64, 64)
    assert sent["b"]["height"] == 1344 and sent["b"]["width"] == 768 and "steps" not in sent["b"]
    assert "negative_prompt" in sent["b"]


def test_default_model_order_is_vertical_first():
    assert "flux-2-klein" in images.config.CF_IMAGE_MODELS[0]
    assert "flux-1-schnell" in images.config.CF_IMAGE_MODELS[1]


def test_flux2_sends_multipart_with_vertical_size(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t")
    sent = {}

    def fake_post(url, headers=None, files=None, json=None, **k):
        sent.update(url=url, files=files, json=json)
        b64 = base64.b64encode(_png()).decode()
        return Resp(headers={"content-type": "application/json"}, payload={"success": True, "result": {"image": b64}})

    monkeypatch.setattr(images.requests, "post", fake_post)
    img = images._fetch_cloudflare("a cat", 1, model="@cf/black-forest-labs/flux-2-klein-4b")
    assert img.size == (64, 64)
    assert sent["json"] is None
    assert sent["files"]["width"] == (None, "768") and sent["files"]["height"] == (None, "1344")
    assert "prompt" in sent["files"] and "flux-2-klein-4b" in sent["url"]


def test_410_gone_is_fatal_for_that_model(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t")
    monkeypatch.setattr(images.requests, "post", lambda *a, **k: Resp(410))
    with pytest.raises(images.FatalProvider):
        images._fetch_cloudflare("x", 1, model="@cf/bytedance/stable-diffusion-xl-lightning")


def test_keyless_pollinations_waits_for_retry_after_then_succeeds(monkeypatch):
    waits, calls = [], []
    monkeypatch.setattr(images.time, "sleep", waits.append)

    def fake_get(url, **k):
        calls.append(url)
        if len(calls) == 1:
            return Resp(402, headers={"retry-after": "30"})
        return Resp(content=_png())

    monkeypatch.setattr(images.requests, "get", fake_get)
    img = images._generate_one("a cat", 1)
    assert img is not None and len(calls) == 2
    assert 31.0 in waits  # honoured Retry-After (+1s)
    assert "image.pollinations.ai" in calls[0]


def test_keyed_pollinations_uses_new_endpoint(monkeypatch):
    monkeypatch.setattr(images.config, "POLLINATIONS_TOKEN", "sk_x")
    seen = {}
    monkeypatch.setattr(
        images.requests, "get",
        lambda url, headers=None, **k: (seen.update(url=url, h=headers), Resp(content=_png()))[1],
    )
    images._fetch_pollinations("a cat", 1)
    assert "gen.pollinations.ai" in seen["url"] and seen["h"]["Authorization"] == "Bearer sk_x"


def test_falls_back_to_pollinations_when_cloudflare_fails(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t")
    monkeypatch.setattr(images.requests, "post", lambda *a, **k: Resp(500))
    monkeypatch.setattr(images.requests, "get", lambda *a, **k: Resp(content=_png()))
    assert images._generate_one("a cat", 1, tries=2) is not None


def test_fetch_all_aborts_when_too_many_fallbacks(monkeypatch, tmp_path):
    monkeypatch.setattr(images, "_generate_one", lambda *a, **k: None)
    with pytest.raises(RuntimeError):
        images.fetch_all(["a", "b", "c", "d"], tmp_path)


def test_fetch_all_writes_files(monkeypatch, tmp_path):
    monkeypatch.setattr(images, "_generate_one", lambda *a, **k: Image.new("RGB", (64, 64), (1, 2, 3)))
    paths = images.fetch_all(["a", "b"], tmp_path)
    assert [p.name for p in paths] == ["scene_00.jpg", "scene_01.jpg"]
    assert Image.open(paths[0]).size == (config.WIDTH, config.HEIGHT)


def test_cloudflare_400_disables_provider_after_one_call(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t")
    cf_calls = []

    def fake_post(*a, **k):
        cf_calls.append(1)
        r = Resp(400)
        r.text = "bad param"
        return r

    monkeypatch.setattr(images.requests, "post", fake_post)
    monkeypatch.setattr(images.requests, "get", lambda *a, **k: Resp(content=_png()))
    assert images._generate_one("a", 1) is not None
    assert images._generate_one("b", 2) is not None
    assert len(cf_calls) == 2  # each Cloudflare model tried once, never retried or retried on image 2
    assert len(images._disabled) == 2


def test_cloudflare_request_has_no_seed(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t")
    sent = {}
    monkeypatch.setattr(
        images.requests, "post",
        lambda url, headers=None, json=None, **k: (sent.update(b=json), Resp(content=_png(), headers={"content-type": "image/png"}))[1],
    )
    images._fetch_cloudflare("x", 123, model="@cf/black-forest-labs/flux-1-schnell")
    assert set(sent["b"]) == {"prompt", "steps"}
