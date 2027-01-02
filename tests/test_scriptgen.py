from bot import scriptgen


def _draft(n_scenes=6, words_per_scene=18):
    return {
        "topic": "honey",
        "fact": "Honey never spoils.",
        "title": "Honey never spoils",
        "scenes": [
            {"narration": "Honey never spoils. " + " ".join(["word"] * max(words_per_scene - 3, 0)), "image_prompt": "a jar of golden honey"}
            for _ in range(n_scenes)
        ],
    }


def test_valid_draft_has_no_problems():
    assert scriptgen.validate(_draft()) == []


def test_too_few_scenes_rejected():
    assert scriptgen.validate(_draft(n_scenes=2))


def test_word_count_bounds_enforced():
    assert scriptgen.validate(_draft(words_per_scene=3))
    assert scriptgen.validate(_draft(words_per_scene=40))


def test_missing_image_prompt_rejected():
    d = _draft()
    d["scenes"][0]["image_prompt"] = " "
    assert scriptgen.validate(d)


def test_narration_joins_scenes_in_order():
    d = _draft(n_scenes=2, words_per_scene=1)
    d["scenes"][0]["narration"] = "First."
    d["scenes"][1]["narration"] = "Second."
    assert scriptgen.narration_of(d) == "First. Second."


def test_categories_differ_across_slots_in_one_day():
    import datetime as dt

    day = dt.date(2026, 12, 29)
    picks = {scriptgen.pick_category(day, slot) for slot in range(scriptgen.config.DAILY_POSTS)}
    assert len(picks) == scriptgen.config.DAILY_POSTS


def test_weak_or_long_hooks_are_rejected():
    from bot.scriptgen import _hook_problems
    assert _hook_problems("Did you know octopuses have three hearts?")
    assert _hook_problems("Have you ever wondered why the sky is blue and what it means for us all today?")
    assert not _hook_problems("Your stomach dissolves itself every few days. It is true.")
