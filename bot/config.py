"""Central configuration. Tunables are constants here or environment variables."""
import os
from pathlib import Path


def _env(name: str, default: str) -> str:
    """Like os.getenv, but treats an empty value (common in CI) as unset."""
    return os.getenv(name) or default


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
HISTORY_FILE = DATA_DIR / "history.json"
OUTPUT_DIR = ROOT / "output"
WORK_DIR = OUTPUT_DIR / "work"
FINAL_VIDEO = OUTPUT_DIR / "short.mp4"

# --- LLM (free tiers: Groq or Gemini) ---------------------------------------
# Provider: set LLM_PROVIDER=groq|gemini, or it picks Groq when GROQ_API_KEY exists.
# Model lists are comma-separated and tried in order if one is unavailable or out of quota.
def _models(name: str, default: str) -> list[str]:
    return [m.strip() for m in _env(name, default).split(",") if m.strip()]


GROQ_MODELS = _models("GROQ_MODEL", "openai/gpt-oss-120b,openai/gpt-oss-20b")
GROQ_FACTCHECK_MODELS = _models("GROQ_FACTCHECK_MODEL", ",".join(GROQ_MODELS))
# Comma-separated; models are tried in order if one is unavailable or out of quota.
GEMINI_MODELS = [m.strip() for m in _env("GEMINI_MODEL", "gemini-2.5-flash,gemini-2.5-flash-lite").split(",") if m.strip()]
GEMINI_FACTCHECK_MODELS = [
    m.strip() for m in _env("GEMINI_FACTCHECK_MODEL", ",".join(GEMINI_MODELS)).split(",") if m.strip()
]
# Verify claims with Google Search grounding; falls back to ungrounded if unavailable.
FACTCHECK_GROUNDING = _env("FACTCHECK_GROUNDING", "true").lower() == "true"
MAX_SCRIPT_ATTEMPTS = int(_env("MAX_SCRIPT_ATTEMPTS", "8"))
HISTORY_PROMPT_SIZE = 150  # how many past topics to show the model

# --- Posting ---------------------------------------------------------------
DAILY_POSTS = max(1, int(_env("DAILY_POSTS", "3")))  # Shorts per (UTC) day; scheduled runs stop at this

# --- Script limits --------------------------------------------------------
MIN_WORDS = 72
MAX_WORDS = 135
MIN_SCENES = 5
MAX_SCENES = 8

# --- Video ----------------------------------------------------------------
WIDTH = 1080
HEIGHT = 1920
FPS = 30
MAX_AUDIO_SECONDS = 55.0       # narration is sped up if it runs longer
TAIL_SECONDS = 0.5             # silence/visual hold after the last word
HARD_MAX_VIDEO_SECONDS = 59.0  # Shorts must stay under 60s

# --- Voice (edge-tts, gTTS as a last resort) ---------------------------------
VOICE = _env("TTS_VOICE", "en-US-AndrewNeural")
# Tried in rotation on retries: the service sometimes refuses one voice or one connection.
VOICE_FALLBACKS = _models("TTS_VOICE_FALLBACKS", "en-US-GuyNeural,en-US-ChristopherNeural")
TTS_FALLBACK_GTTS = _env("TTS_FALLBACK_GTTS", "true").lower() == "true"
VOICE_RATE_PERCENT = int(_env("TTS_RATE_PERCENT", "0"))
MAX_RATE_PERCENT = 35

# --- Images ---------------------------------------------------------------
# Cloudflare Workers AI (free daily allowance) is used when CLOUDFLARE_ACCOUNT_ID and
# CLOUDFLARE_API_TOKEN are set. Comma-separated, tried in order. FLUX.2 klein takes a width/height
# (true full-screen 9:16); FLUX.1 schnell is square-only (shown over a blurred background).
CF_IMAGE_MODELS = _models(
    "CF_IMAGE_MODEL",
    "@cf/black-forest-labs/flux-2-klein-4b,@cf/black-forest-labs/flux-1-schnell",
)
POLLINATIONS_MODEL = _env("POLLINATIONS_MODEL", "flux")
POLLINATIONS_TOKEN = _env("POLLINATIONS_TOKEN", "")  # optional key from enter.pollinations.ai
# If more than this many scenes fall back to a plain gradient, abort instead
# of uploading an ugly video.
MAX_FALLBACK_IMAGES = int(_env("MAX_FALLBACK_IMAGES", "2"))

# --- Background music (generated locally: royalty-free, no downloads) -----------
MUSIC_ENABLED = _env("MUSIC", "true").lower() == "true"
MUSIC_GAIN_DB = float(_env("MUSIC_GAIN_DB", "-15"))        # starting level before ducking
MUSIC_TARGET_MARGIN_DB = float(_env("MUSIC_MARGIN_DB", "20"))  # music this far below the voice
MUSIC_MARGIN_TOLERANCE_DB = 3.0                              # remix if more than this off target

# --- Captions -------------------------------------------------------------
FONT_NAME = _env("CAPTION_FONT", "DejaVu Sans")

# --- YouTube --------------------------------------------------------------
YT_CATEGORY_ID = _env("YT_CATEGORY_ID", "27")  # 27 = Education
YT_DISCLOSE_SYNTHETIC = _env("YT_DISCLOSE_SYNTHETIC", "true").lower() == "true"

CATEGORIES = [
    "space and astronomy",
    "the ocean and marine life",
    "the human body",
    "animals and insects",
    "ancient and modern history",
    "physics and everyday science",
    "food and cooking science",
    "geography and the planet Earth",
    "technology and inventions",
    "psychology and the brain",
    "plants and fungi",
    "language and words",
    "weather and natural phenomena",
    "mathematics and numbers",
]
