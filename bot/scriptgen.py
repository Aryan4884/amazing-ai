"""Gemini-powered script generation plus an independent fact-check pass (free tier)."""
import datetime as dt
import json
import logging
import re

from . import align, config, history, llm

log = logging.getLogger(__name__)

GENERATE_SYSTEM = """You write scripts for a daily "amazing facts" YouTube Short: vertical video, \
about 40-50 seconds, read aloud by a text-to-speech voice over a sequence of AI-generated images.

Content rules
- Exactly one surprising, TRUE, well-established fact. Prefer facts found in textbooks, major \
encyclopedias or statements from scientific bodies. No myths, no "some say", no contested or \
disputed claims, no numbers you are not certain of. Use "about" or "roughly" where a figure is \
approximate. Avoid precise statistics and 'X times more than Y' comparisons unless you are certain; \
prefer a vivid qualitative fact. Avoid medical or financial advice and politically charged topics.
- THE HOOK decides whether a scroller stays, so it is the most important sentence. The first \
sentence must be 6 to 12 words and stop the scroll in the first two seconds by using ONE of these: \
a shocking contrast ("Your stomach dissolves itself every few days."), a direct challenge to what \
people believe ("Everything you know about lightning is wrong."), a vivid impossible-sounding image, \
or a question the viewer cannot help but want answered ("What happens if you fall into a black hole?"). \
Speak straight to the viewer with "you" or "your" where natural. NEVER open with "Did you know", \
"Today", "Here is a fact", "Let's talk about", "Welcome" or any greeting or throat-clearing. The hook \
must be true and must be paid off by the fact, with no false clickbait.
- Structure: the hook, then an open loop (a teaser such as "And the reason is stranger than you think") \
only if it reads naturally, two to four sentences that develop the fact with the best detail saved for \
late, then a punchy closing line that lands the surprise. Keep every sentence short so the pace never drops.
- Total narration across all scenes: 95 to 125 words (never fewer than 90). Write for the ear: short sentences, no \
abbreviations, symbols or emoji; write numbers and units the way they are spoken.
- 5 to 8 scenes. Each scene has 1-2 sentences of narration and an image prompt. Read together, \
the scene narrations form one continuous script.

Image prompts
- 25-45 words, English, describing one concrete, visually striking vertical scene that matches \
the narration of that scene.
- Never ask for text, letters, numbers, logos, captions or real identifiable people.

Packaging
- topic: 2-5 word subject of the fact, e.g. "octopus hearts".
- fact: the single core fact as one precise sentence.
- title: curiosity-driven and punchy, under 60 characters, no hashtags, accurate (no false clickbait). \
Its first words should echo the hook.
- description: two short sentences summarising the fact.
- tags: 6 to 10 lowercase tags.

Reply with a single JSON object and nothing else, shaped exactly like this example (the values \
here only show the format):
{"topic": "octopus hearts", "fact": "An octopus has three hearts.", "title": "Why octopuses have 3 hearts", \
"scenes": [{"narration": "An octopus has three hearts, and two stop when it swims.", "image_prompt": "A glowing \
octopus drifting in deep blue water, cinematic lighting, vertical composition"}], \
"description": "Two short sentences.", "tags": ["octopus", "ocean", "facts"]}"""

FACTCHECK_SYSTEM = """You are a meticulous, skeptical fact-checker for an educational trivia \
channel. You receive the narration of a short video. Identify every factual claim (including \
numbers, dates, comparisons and cause-and-effect statements) and judge each against well-established \
knowledge{grounding_note}.

Verdict PASS only if every claim is accurate and not overstated. Verdict FAIL if any claim is false, \
outdated, a common myth, misleading, disputed, or if you are not at least 95% confident it is correct. \
Also FAIL anything that gives medical or financial advice or is politically charged.

Format your reply as: one bullet per problem (state precisely what is wrong and how to fix or avoid \
it; write "none" if there are no problems), then a final line that is exactly `VERDICT: PASS` or \
`VERDICT: FAIL`."""

SCRIPT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "topic": {"type": "STRING"},
        "fact": {"type": "STRING"},
        "title": {"type": "STRING"},
        "scenes": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "narration": {"type": "STRING"},
                    "image_prompt": {"type": "STRING"},
                },
                "required": ["narration", "image_prompt"],
            },
        },
        "description": {"type": "STRING"},
        "tags": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": ["topic", "fact", "title", "scenes", "description", "tags"],
}


def narration_of(draft: dict) -> str:
    return " ".join(s["narration"].strip() for s in draft["scenes"])


def pick_category(now: dt.date | None = None, slot: int = 0) -> str:
    """Rotate through categories; `slot` (posts already made today) varies it within a day."""
    now = now or dt.date.today()
    return config.CATEGORIES[(now.toordinal() * config.DAILY_POSTS + slot) % len(config.CATEGORIES)]


WEAK_OPENERS = ("did you know", "today", "here is a fact", "here's a fact", "let's talk", "welcome",
                "hello", "hi ", "hey ", "in this video", "have you ever wondered")


def _hook_problems(first_scene: str) -> list[str]:
    """The opening sentence must be short and must not start with a stale opener."""
    text = first_scene.strip()
    first = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    problems = []
    if text.lower().startswith(WEAK_OPENERS):
        problems.append("the hook opens with a stale phrase; start with a shocking statement or a sharp question")
    n = len(first.split())
    if n > 15:
        problems.append(f"the hook sentence is {n} words; make it 6-12 punchy words")
    return problems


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
    if not problems:
        problems.extend(_hook_problems(str(scenes[0].get("narration", ""))))
    title = str(draft.get("title", "")).strip()
    if not title or len(title) > 100:
        problems.append("title is missing or longer than 100 characters")
    for key in ("topic", "fact"):
        if not str(draft.get(key, "")).strip():
            problems.append(f"{key} is missing")
    return problems


def parse_verdict(text: str) -> dict:
    """Parse the fact-checker's free-text reply. Anything unclear counts as a fail."""
    matches = re.findall(r"VERDICT:\s*(PASS|FAIL)", text, flags=re.IGNORECASE)
    if not matches:
        return {"verdict": "fail", "issues": ["fact-checker gave no clear verdict"]}
    verdict = matches[-1].lower()
    body = re.split(r"VERDICT:", text, flags=re.IGNORECASE)[0]
    issues = [
        line.strip(" -*•\t")
        for line in body.splitlines()
        if line.strip(" -*•\t") and line.strip(" -*•\t").lower() != "none"
    ]
    if verdict == "fail" and not issues:
        issues = ["unspecified problem"]
    return {"verdict": verdict, "issues": issues if verdict == "fail" else []}


def _generate(category: str, entries: list[dict], feedback: list[str]) -> dict:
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
    parts.append("Write today's Short.")
    return llm.generate_json(GENERATE_SYSTEM, "\n\n".join(parts), SCRIPT_SCHEMA)


def _factcheck(draft: dict) -> dict:
    content = (
        f"Title: {draft['title']}\n"
        f"Core fact: {draft['fact']}\n\n"
        f"Narration:\n{narration_of(draft)}"
    )
    if config.FACTCHECK_GROUNDING and llm.supports_grounding():
        try:
            system = FACTCHECK_SYSTEM.format(
                grounding_note=" and verify them with Google Search"
            )
            return parse_verdict(llm.generate_text(system, content, grounded=True))
        except (llm.LLMError, KeyError) as exc:
            log.warning("Grounded fact-check unavailable (%s); using ungrounded check", exc)
    system = FACTCHECK_SYSTEM.format(grounding_note="")
    return parse_verdict(llm.generate_text(system, content, grounded=False))


def create_script(entries: list[dict]) -> dict:
    """Generate a script, validate it, and fact-check it. Retries with feedback."""
    category = pick_category(slot=history.count_on(entries))
    feedback: list[str] = []

    for attempt in range(1, config.MAX_SCRIPT_ATTEMPTS + 1):
        log.info("Script attempt %d/%d (category: %s)", attempt, config.MAX_SCRIPT_ATTEMPTS, category)
        try:
            draft = _generate(category, entries, feedback)
            if not isinstance(draft, dict):
                raise ValueError("model returned JSON that is not an object")
        except (llm.LLMOutputError, json.JSONDecodeError, ValueError) as exc:
            log.warning("Unusable model output (%s); retrying", str(exc)[:200])
            feedback.append("Your previous reply was not valid JSON. Reply with strictly valid JSON only.")
            continue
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

        verdict = _factcheck(draft)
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
