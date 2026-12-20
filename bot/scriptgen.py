"""Claude-powered script generation plus an independent fact-check pass."""
import datetime as dt
import logging

import anthropic

from . import align, config, history

log = logging.getLogger(__name__)

GENERATE_SYSTEM = """You write scripts for a daily "amazing facts" YouTube Short: vertical video, \
about 40-50 seconds, read aloud by a text-to-speech voice over a sequence of AI-generated images.

Content rules
- Exactly one surprising, TRUE, well-established fact. Prefer facts found in textbooks, major \
encyclopedias or statements from scientific bodies. No myths, no "some say", no contested or \
disputed claims, no numbers you are not certain of. Use "about" or "roughly" where a figure is \
approximate. Avoid medical or financial advice and politically charged topics.
- Structure: a hook in the first sentence (a question or startling statement, under 12 words), \
two to four sentences that develop it, then a short closing line.
- Total narration across all scenes: 90 to 125 words. Write for the ear: short sentences, no \
abbreviations, symbols or emoji; write numbers and units the way they are spoken.
- 5 to 8 scenes. Each scene has 1-2 sentences of narration and an image prompt. Read together, \
the scene narrations form one continuous script.

Image prompts
- 25-45 words, English, describing one concrete, visually striking vertical scene that matches \
the narration of that scene.
- Never ask for text, letters, numbers, logos, captions or real identifiable people.

Packaging
- title: curiosity-driven, under 60 characters, no hashtags, accurate (no false clickbait).
- description: two short sentences summarising the fact.
- tags: 6 to 10 lowercase tags.

Always deliver the result by calling the submit_short tool."""

FACTCHECK_SYSTEM = """You are a meticulous, skeptical fact-checker for an educational trivia \
channel. You receive the narration of a short video. Identify every factual claim (including \
numbers, dates, comparisons and cause-and-effect statements) and judge each against well-established \
knowledge.

Return verdict "pass" only if every claim is accurate and not overstated. Return "fail" if any \
claim is false, outdated, a common myth, misleading, disputed, or if you are not at least 95% \
confident it is correct. Also fail anything that gives medical or financial advice or is politically \
charged. In `issues`, state each problem precisely and how to fix or avoid it. Always deliver the \
result by calling the report_verdict tool."""

SUBMIT_TOOL = {
    "name": "submit_short",
    "description": "Submit the finished YouTube Short package.",
    "input_schema": {
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "description": "2-5 word subject of the fact, e.g. 'octopus hearts'.",
            },
            "fact": {
                "type": "string",
                "description": "The single core fact as one precise sentence.",
            },
            "title": {"type": "string"},
            "scenes": {
                "type": "array",
                "minItems": config.MIN_SCENES,
                "maxItems": config.MAX_SCENES,
                "items": {
                    "type": "object",
                    "properties": {
                        "narration": {"type": "string"},
                        "image_prompt": {"type": "string"},
                    },
                    "required": ["narration", "image_prompt"],
                },
            },
            "description": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["topic", "fact", "title", "scenes", "description", "tags"],
    },
}

VERDICT_TOOL = {
    "name": "report_verdict",
    "description": "Report the fact-check result.",
    "input_schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["pass", "fail"]},
            "issues": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["verdict", "issues"],
    },
}


def narration_of(draft: dict) -> str:
    return " ".join(s["narration"].strip() for s in draft["scenes"])


def pick_category(now: dt.date | None = None) -> str:
    now = now or dt.date.today()
    return config.CATEGORIES[now.toordinal() % len(config.CATEGORIES)]


def validate(draft: dict) -> list[str]:
    """Structural checks that don't need an LLM."""
    problems = []
    scenes = draft.get("scenes") or []
    if not config.MIN_SCENES <= len(scenes) <= config.MAX_SCENES:
        problems.append(
            f"needs {config.MIN_SCENES}-{config.MAX_SCENES} scenes, got {len(scenes)}"
        )
    for i, scene in enumerate(scenes, 1):
        if not str(scene.get("narration", "")).strip():
            problems.append(f"scene {i} has no narration")
        if not str(scene.get("image_prompt", "")).strip():
            problems.append(f"scene {i} has no image prompt")
    if not problems:
        n_words = len(align.tokens(narration_of(draft)))
        if not config.MIN_WORDS <= n_words <= config.MAX_WORDS:
            problems.append(
                f"narration is {n_words} words; it must be {config.MIN_WORDS}-{config.MAX_WORDS}"
            )
    title = str(draft.get("title", "")).strip()
    if not title or len(title) > 100:
        problems.append("title is missing or longer than 100 characters")
    for key in ("topic", "fact"):
        if not str(draft.get(key, "")).strip():
            problems.append(f"{key} is missing")
    return problems


def _tool_input(response, name: str) -> dict:
    for block in response.content:
        if block.type == "tool_use" and block.name == name:
            return block.input
    raise RuntimeError(f"Model did not call the {name} tool (stop_reason={response.stop_reason})")


def _generate(client, category: str, entries: list[dict], feedback: list[str]) -> dict:
    parts = [
        f"Today's category: {category}.",
        f"Today's date: {dt.date.today().isoformat()}.",
    ]
    covered = history.recent_topics(entries, config.HISTORY_PROMPT_SIZE)
    if covered:
        parts.append(
            "Already covered. Do not repeat or closely paraphrase any of these:\n"
            + "\n".join(f"- {c}" for c in covered)
        )
    if feedback:
        parts.append(
            "Earlier drafts today were rejected. Avoid these problems and these topics:\n"
            + "\n".join(f"- {f}" for f in feedback)
        )
    parts.append("Write today's Short and submit it with the submit_short tool.")
    response = client.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=3000,
        system=GENERATE_SYSTEM,
        tools=[SUBMIT_TOOL],
        tool_choice={"type": "tool", "name": "submit_short"},
        messages=[{"role": "user", "content": "\n\n".join(parts)}],
    )
    return _tool_input(response, "submit_short")


def _factcheck(client, draft: dict) -> dict:
    content = (
        f"Title: {draft['title']}\n"
        f"Core fact: {draft['fact']}\n\n"
        f"Narration:\n{narration_of(draft)}"
    )
    response = client.messages.create(
        model=config.FACTCHECK_MODEL,
        max_tokens=1500,
        temperature=0.0,
        system=FACTCHECK_SYSTEM,
        tools=[VERDICT_TOOL],
        tool_choice={"type": "tool", "name": "report_verdict"},
        messages=[{"role": "user", "content": content}],
    )
    return _tool_input(response, "report_verdict")


def create_script(entries: list[dict], client: anthropic.Anthropic | None = None) -> dict:
    """Generate a script, validate it, and fact-check it. Retries with feedback."""
    client = client or anthropic.Anthropic(max_retries=3)
    category = pick_category()
    feedback: list[str] = []

    for attempt in range(1, config.MAX_SCRIPT_ATTEMPTS + 1):
        log.info("Script attempt %d/%d (category: %s)", attempt, config.MAX_SCRIPT_ATTEMPTS, category)
        draft = _generate(client, category, entries, feedback)
        topic = draft.get("topic", "unknown")

        problems = validate(draft)
        if not problems:
            dup = history.find_duplicate(entries, draft["topic"], draft["fact"])
            if dup:
                problems.append(dup)
        if problems:
            log.warning("Draft '%s' rejected: %s", topic, "; ".join(problems))
            feedback.append(f"Draft about '{topic}': {'; '.join(problems)}")
            continue

        verdict = _factcheck(client, draft)
        if verdict.get("verdict") == "pass":
            log.info("Fact-check passed for '%s'", topic)
            draft["category"] = category
            draft["narration"] = narration_of(draft)
            draft["factcheck"] = verdict
            return draft

        issues = verdict.get("issues") or ["unspecified problem"]
        log.warning("Fact-check failed for '%s': %s", topic, "; ".join(issues))
        feedback.append(f"Topic '{topic}' failed fact-checking: {'; '.join(issues)}")

    raise RuntimeError(
        f"No acceptable script after {config.MAX_SCRIPT_ATTEMPTS} attempts. "
        f"Last feedback: {feedback[-1] if feedback else 'n/a'}"
    )
