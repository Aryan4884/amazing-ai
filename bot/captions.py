"""Word-by-word highlighted captions as an ASS subtitle file (burned in by ffmpeg)."""
from pathlib import Path

from . import config

HIGHLIGHT = r"{\c&H0000FFFF&}"  # yellow (ASS colours are BGR)
NORMAL = r"{\c&H00FFFFFF&}"     # white

HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},84,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,8,2,2,70,70,520,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _ts(seconds: float) -> str:
    cs = int(round(max(seconds, 0) * 100))
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6_000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _clean(text: str) -> str:
    return text.replace("{", "").replace("}", "").replace("\\", "").upper()


def chunk_words(words: list[dict], max_words: int = 3, max_chars: int = 18) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    current: list[dict] = []
    for word in words:
        current.append(word)
        text = word["text"].strip()
        chars = sum(len(w["text"]) + 1 for w in current)
        ends_phrase = bool(text) and text[-1] in ".!?,;:"
        if len(current) >= max_words or chars >= max_chars or ends_phrase:
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks


def build_ass(words: list[dict]) -> str:
    lines = [HEADER.format(w=config.WIDTH, h=config.HEIGHT, font=config.FONT_NAME)]
    chunks = chunk_words(words)
    for ci, chunk in enumerate(chunks):
        next_chunk_start = chunks[ci + 1][0]["start"] if ci + 1 < len(chunks) else None
        chunk_end = chunk[-1]["end"] + 0.15
        if next_chunk_start is not None:
            chunk_end = min(chunk_end, next_chunk_start)
        for wi, word in enumerate(chunk):
            start = word["start"]
            end = chunk[wi + 1]["start"] if wi + 1 < len(chunk) else chunk_end
            if end <= start:
                end = start + 0.05
            text = " ".join(
                (HIGHLIGHT if j == wi else NORMAL) + _clean(w["text"])
                for j, w in enumerate(chunk)
            )
            lines.append(f"Dialogue: 0,{_ts(start)},{_ts(end)},Default,,0,0,0,,{text}\n")
    return "".join(lines)


def write_ass(words: list[dict], path: Path) -> Path:
    path.write_text(build_ass(words), "utf-8")
    return path
