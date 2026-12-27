"""Assemble the Short with ffmpeg: Ken Burns clips -> concat -> audio + burned-in captions."""
import logging
from pathlib import Path

from . import config, media

log = logging.getLogger(__name__)


def _render_clip(image: Path, duration: float, index: int, out: Path) -> None:
    frames = max(1, round(duration * config.FPS))
    # Alternate zoom-in / zoom-out so consecutive scenes feel different.
    zoom = f"1+0.16*on/{frames}" if index % 2 == 0 else f"1.16-0.16*on/{frames}"
    vf = (
        "scale=1620:2880:force_original_aspect_ratio=increase,crop=1620:2880,"
        f"zoompan=z='{zoom}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        f":d={frames}:s={config.WIDTH}x{config.HEIGHT}:fps={config.FPS},format=yuv420p"
    )
    media.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(image),
            "-vf", vf,
            "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-r", str(config.FPS),
            str(out),
        ]
    )


def build_video(
    images: list[Path],
    durations: list[float],
    audio: Path,
    ass: Path,
    out: Path,
    workdir: Path,
) -> Path:
    """workdir must contain the audio and ass files (ffmpeg runs from there)."""
    if len(images) != len(durations):
        raise ValueError("images and durations must have the same length")

    clips = []
    for i, (img, dur) in enumerate(zip(images, durations)):
        clip = workdir / f"clip_{i:02d}.mp4"
        log.info("Rendering clip %d/%d (%.1fs)", i + 1, len(images), dur)
        _render_clip(img.resolve(), dur, i, clip)
        clips.append(clip)

    concat_list = workdir / "clips.txt"
    concat_list.write_text("".join(f"file '{c.name}'\n" for c in clips), "utf-8")

    out.parent.mkdir(parents=True, exist_ok=True)
    media.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", concat_list.name,
            "-i", audio.name,
            "-vf", f"ass={ass.name}",
            "-af", f"apad=pad_dur={config.TAIL_SECONDS}",
            "-map", "0:v", "-map", "1:a",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-r", str(config.FPS),
            "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart",
            "-shortest",
            str(out.resolve()),
        ],
        cwd=workdir,
    )

    length = media.probe_duration(out)
    if length > config.HARD_MAX_VIDEO_SECONDS:
        raise RuntimeError(f"Final video is {length:.1f}s, too long for a Short")
    width, height = media.probe_video(out)
    if (width, height) != (config.WIDTH, config.HEIGHT):
        raise RuntimeError(f"Final video is {width}x{height}, expected {config.WIDTH}x{config.HEIGHT}")
    log.info("Built %s (%dx%d, %.1fs)", out, width, height, length)
    return out
