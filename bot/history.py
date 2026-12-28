"""Posting history stored in data/history.json (committed back by the workflow)."""
import datetime as dt
import difflib
import json
import re
from pathlib import Path

from . import config


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", (text or "").lower()).strip()


def today() -> str:
    return dt.datetime.now(dt.timezone.utc).date().isoformat()


def load(path: Path = config.HISTORY_FILE) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text("utf-8") or "[]")
    except json.JSONDecodeError as exc:
        # Never silently reset: that would let the bot repeat old facts.
        raise RuntimeError(f"{path} is not valid JSON; fix or restore it.") from exc
    if not isinstance(data, list):
        raise RuntimeError(f"{path} must contain a JSON list.")
    return data


def save(entries: list[dict], path: Path = config.HISTORY_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", "utf-8")
    tmp.replace(path)


def count_on(entries: list[dict], day: str | None = None) -> int:
    day = day or today()
    return sum(1 for e in entries if e.get("date") == day)


def posted_today(entries: list[dict], day: str | None = None) -> bool:
    return count_on(entries, day) > 0


def recent_topics(entries: list[dict], n: int) -> list[str]:
    out = []
    for e in entries[-n:]:
        topic = e.get("topic") or e.get("title") or ""
        if topic:
            out.append(topic)
    return out


def find_duplicate(
    entries: list[dict], topic: str, fact: str, threshold: float = 0.62
) -> str | None:
    """Return a human-readable reason if topic/fact repeats something posted before."""
    nt, nf = _norm(topic), _norm(fact)
    for e in entries:
        if nt and nt == _norm(e.get("topic", "")):
            return f"topic '{topic}' was already posted on {e.get('date')}"
        old = _norm(e.get("fact", ""))
        if nf and old and difflib.SequenceMatcher(None, nf, old).ratio() >= threshold:
            return f"fact is too similar to the one posted on {e.get('date')} ({e.get('topic')})"
    return None
