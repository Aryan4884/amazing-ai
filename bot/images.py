"""Scene images from Pollinations, with a gradient fallback so the run never dies on one image."""
import colorsys
import io
import logging
import random
import time
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from . import config

log = logging.getLogger(__name__)

STYLE = (
    "vertical 9:16 composition, cinematic lighting, rich saturated colors, highly detailed, "
    "photorealistic digital art, no text, no letters, no watermark"
)


def _fetch_pollinations(prompt: str, seed: int) -> Image.Image:
    full_prompt = f"{prompt.strip()}. {STYLE}"[:900]
    url = f"https://image.pollinations.ai/prompt/{quote(full_prompt, safe='')}"
    params = {
        "width": config.WIDTH,
        "height": config.HEIGHT,
        "seed": seed,
        "model": config.POLLINATIONS_MODEL,
        "nologo": "true",
        "private": "true",
    }
    headers = {"User-Agent": "amazing-ai-shorts-bot/1.0"}
    if config.POLLINATIONS_TOKEN:
        headers["Authorization"] = f"Bearer {config.POLLINATIONS_TOKEN}"
    resp = requests.get(url, params=params, headers=headers, timeout=180)
    resp.raise_for_status()
    img = Image.open(io.BytesIO(resp.content))
    img.load()  # raises if the payload is not a real image
    return img.convert("RGB")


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


def _save(img: Image.Image, path: Path) -> None:
    fitted = ImageOps.fit(img, (config.WIDTH, config.HEIGHT), method=Image.LANCZOS)
    fitted.save(path, "JPEG", quality=92)


def fetch_all(prompts: list[str], out_dir: Path, tries: int = 3) -> list[Path]:
    """Download one image per prompt. Raises if too many had to use the fallback."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base_seed = random.randint(1, 10_000)
    paths: list[Path] = []
    fallbacks = 0

    for i, prompt in enumerate(prompts):
        seed = base_seed + i
        path = out_dir / f"scene_{i:02d}.jpg"
        img = None
        for attempt in range(1, tries + 1):
            try:
                img = _fetch_pollinations(prompt, seed)
                break
            except Exception as exc:
                log.warning("Image %d attempt %d/%d failed: %s", i + 1, attempt, tries, exc)
                if attempt < tries:
                    time.sleep(5 * attempt * attempt)
        if img is None:
            fallbacks += 1
            log.warning("Using gradient fallback for scene %d", i + 1)
            img = _fallback_image(seed)
        _save(img, path)
        paths.append(path)
        time.sleep(1)  # be polite to the free service

    if fallbacks > config.MAX_FALLBACK_IMAGES:
        raise RuntimeError(
            f"{fallbacks}/{len(prompts)} images failed to generate "
            f"(limit {config.MAX_FALLBACK_IMAGES}); not producing a low-quality video."
        )
    return paths
