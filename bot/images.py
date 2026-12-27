"""Scene images from free providers, with a gradient fallback so one bad image never kills a run.

Provider order (first that works wins, per image):
  1. Cloudflare Workers AI  - if CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN are set (free daily allowance);
                              models from CF_IMAGE_MODEL are tried in order (vertical FLUX.2 first, square FLUX.1 next)
  2. Pollinations           - with POLLINATIONS_TOKEN if set, otherwise the keyless classic endpoint
                              (one image per ~45 s per IP; we wait as long as the server asks)
"""
import base64
import colorsys
import io
import logging
import os
import random
import time
from functools import partial
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from . import config

log = logging.getLogger(__name__)

STYLE = "photorealistic, cinematic lighting, vivid colors, highly detailed, vertical composition, subject centered"
NEGATIVE = "text, letters, words, watermark, logo, signature, blurry, deformed, low quality"
POLLINATIONS_MIN_GAP = 46.0   # keyless classic API allows one image per 45 s per IP
KEYLESS_SIZE = (576, 1024)    # the classic API scales requests to fit a 768x768 area
_last_pollinations = 0.0


class FatalProvider(Exception):
    """A non-retryable provider error (bad request, bad credentials). Skip the provider for this run."""


_disabled: set[str] = set()


class RateLimited(Exception):
    def __init__(self, wait: float):
        super().__init__(f"rate limited; retry in {wait:.0f}s")
        self.wait = wait


def _decode(content: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(content))
    img.load()  # raises if the payload is not a real image
    return img.convert("RGB")


# --- providers ----------------------------------------------------------------

def _cloudflare_enabled() -> bool:
    return bool(os.getenv("CLOUDFLARE_ACCOUNT_ID") and os.getenv("CLOUDFLARE_API_TOKEN"))


def _fetch_cloudflare(prompt: str, seed: int, model: str | None = None) -> Image.Image:
    model = model or config.CF_IMAGE_MODELS[0]
    url = (
        f"https://api.cloudflare.com/client/v4/accounts/"
        f"{os.environ['CLOUDFLARE_ACCOUNT_ID']}/ai/run/{model}"
    )
    text = f"{prompt.strip()}. {STYLE}"[:2000]
    headers = {"Authorization": f"Bearer {os.environ['CLOUDFLARE_API_TOKEN']}"}
    if "flux-2" in model:
        # FLUX.2 takes multipart form data and a size (768x1344 = true full-screen 9:16)
        fields = {k: (None, str(v)) for k, v in {"prompt": text, "width": 768, "height": 1344}.items()}
        resp = requests.post(url, headers=headers, files=fields, timeout=180)
    else:
        body: dict = {"prompt": text}
        if "flux" in model:
            body["steps"] = 4  # FLUX.1 schnell documents only prompt + steps (square output)
        else:
            body.update(width=768, height=1344, negative_prompt=NEGATIVE)  # SDXL-style models
        resp = requests.post(url, headers=headers, json=body, timeout=180)
    if resp.status_code == 429:
        raise RateLimited(float(resp.headers.get("retry-after", 20)))
    if resp.status_code in (400, 401, 403, 404, 410, 422):
        raise FatalProvider(f"Cloudflare HTTP {resp.status_code}: {getattr(resp, 'text', '')[:400]}")
    resp.raise_for_status()
    if "json" in resp.headers.get("content-type", ""):
        data = resp.json()
        b64 = (data.get("result") or {}).get("image")
        if not data.get("success", True) or not b64:
            raise RuntimeError(f"Cloudflare returned no image: {str(data)[:300]}")
        return _decode(base64.b64decode(b64))
    return _decode(resp.content)


def _fetch_pollinations(prompt: str, seed: int) -> Image.Image:
    global _last_pollinations
    full_prompt = f"{prompt.strip()}. {STYLE}"[:900]
    token = config.POLLINATIONS_TOKEN
    if token:
        url = f"https://gen.pollinations.ai/image/{quote(full_prompt, safe='')}"
        params = {
            "width": config.WIDTH, "height": config.HEIGHT, "seed": seed,
            "model": config.POLLINATIONS_MODEL, "nologo": "true",
        }
        headers = {"Authorization": f"Bearer {token}"}
    else:
        gap = POLLINATIONS_MIN_GAP - (time.monotonic() - _last_pollinations)
        if gap > 0 and _last_pollinations:
            time.sleep(gap)
        url = f"https://image.pollinations.ai/prompt/{quote(full_prompt, safe='')}"
        params = {"width": KEYLESS_SIZE[0], "height": KEYLESS_SIZE[1], "seed": seed}
        headers = {}
    headers["User-Agent"] = "amazing-ai-shorts-bot/1.0"
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=180)
    finally:
        _last_pollinations = time.monotonic()
    if resp.status_code in (402, 429) and not token:
        try:
            wait = float(resp.headers.get("retry-after", POLLINATIONS_MIN_GAP))
        except ValueError:
            wait = POLLINATIONS_MIN_GAP
        raise RateLimited(wait)
    resp.raise_for_status()
    return _decode(resp.content)


def _providers():
    chain = []
    if _cloudflare_enabled():
        for model in config.CF_IMAGE_MODELS:
            name = f"cloudflare:{model.rsplit('/', 1)[-1]}"
            if name not in _disabled:
                chain.append((name, partial(_fetch_cloudflare, model=model)))
    if "pollinations" not in _disabled:
        chain.append(("pollinations", _fetch_pollinations))
    return chain


# --- composition --------------------------------------------------------------

def _hsv(h: float, s: float, v: float) -> tuple[int, int, int]:
    return tuple(int(c * 255) for c in colorsys.hsv_to_rgb(h, s, v))


def _fallback_image(seed: int) -> Image.Image:
    """Abstract vertical gradient with soft glowing blobs. Deterministic per seed."""
    rnd = random.Random(seed)
    w, h = config.WIDTH, config.HEIGHT
    hue = rnd.random()
    top = _hsv(hue, 0.7, 0.30)
    bottom = _hsv((hue + 0.18 + rnd.random() * 0.15) % 1, 0.75, 0.85)

    column = Image.new("RGB", (1, h))
    for y in range(h):
        t = y / (h - 1)
        column.putpixel((0, y), tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))
    base = column.resize((w, h)).convert("RGBA")

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for _ in range(6):
        r = rnd.randint(200, 520)
        cx, cy = rnd.randint(0, w), rnd.randint(0, h)
        color = _hsv((hue + rnd.random() * 0.4) % 1, 0.6, 1.0) + (70,)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    overlay = overlay.filter(ImageFilter.GaussianBlur(90))
    return Image.alpha_composite(base, overlay).convert("RGB")


def compose_vertical(img: Image.Image) -> Image.Image:
    """Fit any image into the 9:16 frame.

    Tall images are cropped to fill. Square or wide images (e.g. FLUX) are shown whole,
    centred over a darkened, blurred copy of themselves so nothing important is cut off.
    """
    w, h = img.size
    size = (config.WIDTH, config.HEIGHT)
    if w / h <= 0.8:
        return ImageOps.fit(img, size, method=Image.LANCZOS)
    background = ImageOps.fit(img, size, method=Image.LANCZOS).filter(ImageFilter.GaussianBlur(40))
    background = Image.blend(background, Image.new("RGB", size, (0, 0, 0)), 0.35)
    foreground = img.resize((config.WIDTH, round(h * config.WIDTH / w)), Image.LANCZOS)
    top = (config.HEIGHT - foreground.height) // 2 - 140  # nudge up, captions sit below centre
    background.paste(foreground, (0, max(top, 0)))
    return background


def _save(img: Image.Image, path: Path) -> None:
    compose_vertical(img).save(path, "JPEG", quality=92)


# --- driver -------------------------------------------------------------------

def _generate_one(prompt: str, seed: int, tries: int = 4) -> Image.Image | None:
    for name, fetch in _providers():
        for attempt in range(1, tries + 1):
            try:
                img = fetch(prompt, seed)
                log.info("Image from %s", name)
                return img
            except FatalProvider as exc:
                log.error("%s disabled for this run: %s", name, exc)
                _disabled.add(name)
                break
            except RateLimited as exc:
                wait = min(exc.wait, 120) + 1
                log.warning("%s rate limited (attempt %d/%d); waiting %.0fs", name, attempt, tries, wait)
                if attempt < tries:
                    time.sleep(wait)
            except Exception as exc:
                log.warning("%s attempt %d/%d failed: %s", name, attempt, tries, exc)
                if attempt < tries:
                    time.sleep(5 * attempt)
        log.warning("Giving up on %s for this image", name)
    return None


def fetch_all(prompts: list[str], out_dir: Path) -> list[Path]:
    """Download one image per prompt. Raises if too many had to use the fallback."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _disabled.clear()
    base_seed = random.randint(1, 10_000)
    paths: list[Path] = []
    fallbacks = 0

    for i, prompt in enumerate(prompts):
        seed = base_seed + i
        path = out_dir / f"scene_{i:02d}.jpg"
        img = _generate_one(prompt, seed)
        if img is None:
            fallbacks += 1
            log.warning("Using gradient fallback for scene %d", i + 1)
            img = _fallback_image(seed)
        _save(img, path)
        paths.append(path)
        time.sleep(1)

    if fallbacks > config.MAX_FALLBACK_IMAGES:
        raise RuntimeError(
            f"{fallbacks}/{len(prompts)} images failed to generate "
            f"(limit {config.MAX_FALLBACK_IMAGES}); not producing a low-quality video."
        )
    return paths
