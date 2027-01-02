"""Entry point: python -m bot.main [--dry-run] [--privacy public|unlisted|private] [--force]"""
import argparse
import json
import logging
import os
import shutil
import sys

from . import align, captions, config, history, images, music, scriptgen, video, voice, youtube

log = logging.getLogger("bot")


def _write_summary(lines: list[str]) -> None:
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Generate and upload today's facts Short.")
    p.add_argument("--dry-run", action="store_true", help="build the video but do not upload or touch history")
    p.add_argument("--privacy", default="public", choices=["public", "unlisted", "private"])
    p.add_argument("--force", action="store_true", help="post even if something was already posted today")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    required = []
    if not args.dry_run:
        required += ["YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN"]
    missing = [name for name in required if not os.getenv(name)]
    if not (os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY")):
        missing.insert(0, "GROQ_API_KEY (or GEMINI_API_KEY)")
    if missing:
        log.error(
            "Missing required secrets/env vars: %s. Add them under Settings > Secrets and "
            "variables > Actions (see README).",
            ", ".join(missing),
        )
        _write_summary([f"**Missing secrets:** {', '.join(missing)}"])
        return 1

    entries = history.load()
    done = history.count_on(entries)
    if not args.dry_run and not args.force and done >= config.DAILY_POSTS:
        log.info(
            "Already posted %d/%d Shorts today (%s); nothing to do. Use --force to override.",
            done, config.DAILY_POSTS, history.today(),
        )
        _write_summary([f"Already posted {done}/{config.DAILY_POSTS} today; skipped."])
        return 0

    work = config.WORK_DIR
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    # 1. Script + fact-check
    draft = scriptgen.create_script(entries)
    (config.OUTPUT_DIR / "script.json").write_text(json.dumps(draft, indent=2, ensure_ascii=False), "utf-8")
    log.info("Topic: %s | Title: %s", draft["topic"], draft["title"])

    # 2. Voice
    narration = draft["narration"]
    words, duration = voice.synthesize(narration, work / "voice.mp3")
    log.info("Narration: %d words, %.1fs", len(words), duration)

    # 3. Timing + captions
    scene_texts = [s["narration"] for s in draft["scenes"]]
    durations = align.scene_durations(scene_texts, words, duration)
    captions.write_ass(align.display_words(narration, words), work / "captions.ass")

    # 4. Images
    image_paths = images.fetch_all([s["image_prompt"] for s in draft["scenes"]], work / "images")

    # 5. Background music (optional; any failure falls back to the plain voice track)
    audio = work / "voice.mp3"
    if config.MUSIC_ENABLED:
        try:
            track = music.generate(
                duration + config.TAIL_SECONDS, draft["title"], draft.get("category", ""), work / "music.wav"
            )
            audio = music.mix(work / "voice.mp3", track, work / "mixed.wav")
        except Exception as exc:  # noqa: BLE001 - never lose a video over the music
            log.warning("Background music skipped (%s); using voice only", exc)
            audio = work / "voice.mp3"

    # 6. Video
    final = video.build_video(
        image_paths, durations, audio, work / "captions.ass", config.FINAL_VIDEO, work
    )

    summary = [f"### {draft['title']}", f"Topic: {draft['topic']}  ", f"Fact: {draft['fact']}"]

    if args.dry_run:
        log.info("Dry run: video saved to %s, skipping upload.", final)
        _write_summary(summary + ["", "_Dry run: nothing uploaded._"])
        return 0

    # 7. Upload + record history
    video_id = youtube.upload(final, draft, privacy=args.privacy)
    entries.append(
        {
            "date": history.today(),
            "topic": draft["topic"],
            "category": draft["category"],
            "fact": draft["fact"],
            "title": draft["title"],
            "video_id": video_id,
            "url": f"https://youtube.com/shorts/{video_id}",
            "privacy": args.privacy,
        }
    )
    history.save(entries)
    _write_summary(summary + ["", f"Uploaded: https://youtube.com/shorts/{video_id} ({args.privacy})"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
