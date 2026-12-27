"""Small subprocess helpers around ffmpeg / ffprobe."""
import json
import subprocess
from pathlib import Path


def run(cmd: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({cmd[0]}, exit {result.returncode}):\n{result.stderr[-2000:]}"
        )
    return result.stdout


def probe_duration(path: Path) -> float:
    out = run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json", str(path),
        ]
    )
    return float(json.loads(out)["format"]["duration"])


def probe_video(path: Path) -> tuple[int, int]:
    """Return (width, height) of the first video stream."""
    out = run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "json", str(path),
        ]
    )
    stream = json.loads(out)["streams"][0]
    return int(stream["width"]), int(stream["height"])
