"""Raw clip previews for the review step.

Extracts the *raw* source segment for a [start, end] window — no reframe, no
captions — as a small, fast-to-make 480p mp4 the UI can play. This lets the user
preview and re-trim a clip before committing to the full reframe+caption export.
Cached by (fingerprint, start, end) so re-previews of the same bounds are instant.
"""
from __future__ import annotations

from pathlib import Path

import config
from utils import LogFn, null_log, run_command

PREVIEW_DIR = config.CACHE_DIR / "clip_previews"


def extract_raw_clip(
    source_path: str,
    start: float,
    end: float,
    fingerprint: str,
    log: LogFn = null_log,
    *,
    force: bool = False,
) -> str:
    """Write source[start:end] to a small 480p mp4 and return its path."""
    start = max(0.0, float(start))
    end = max(start + 0.5, float(end))
    dur = end - start

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    out = PREVIEW_DIR / f"{fingerprint}_{start:.1f}_{end:.1f}.mp4"
    if out.exists() and out.stat().st_size > 0 and not force:
        return str(out)

    # Input-seek (-ss before -i) for speed; scale to 480p; ultrafast encode.
    run_command(
        [
            config.FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start:.3f}", "-i", str(source_path), "-t", f"{dur:.3f}",
            "-vf", "scale=-2:480",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
            str(out),
        ],
        log=log, capture=True,
    )
    return str(out)


def clear_previews(fingerprint: str) -> int:
    """Delete all raw previews for one video (called after its clips are saved)."""
    n = 0
    if PREVIEW_DIR.exists():
        for f in PREVIEW_DIR.glob(f"{fingerprint}_*.mp4"):
            try:
                f.unlink(); n += 1
            except OSError:
                pass
    return n


def clear_all_previews() -> int:
    """Delete every raw preview (they're transient review-only artifacts)."""
    n = 0
    if PREVIEW_DIR.exists():
        for f in PREVIEW_DIR.glob("*.mp4"):
            try:
                f.unlink(); n += 1
            except OSError:
                pass
    return n
