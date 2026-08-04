"""Clip previews for the review step.

:func:`extract_raw_clip` cuts the *raw* source segment for a [start, end] window —
no reframe, no captions — as a small, fast-to-make 480p mp4 the UI can play, so the
user can preview and re-trim a clip before committing to the full export.
:func:`extract_captioned_clip` adds the other half of the picture: the same window
cropped to 9:16 with the current caption style burned in, so a style can be judged
on real footage without paying for an export.

Both are cached by (fingerprint, bounds[, style]) so repeats are instant.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import config
from utils import LogFn, null_log, run_command

from . import captions as captions_mod

PREVIEW_DIR = config.CACHE_DIR / "clip_previews"
# Height of a review preview. 480p keeps the cut fast and the file small; the
# captioned variant is 9:16 at this height, matching the export's framing.
PREVIEW_HEIGHT = 480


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


def extract_captioned_clip(
    source_path: str,
    start: float,
    end: float,
    fingerprint: str,
    words: list[dict],
    style=None,
    log: LogFn = null_log,
    *,
    force: bool = False,
) -> Optional[str]:
    """Cut [start, end] to 9:16 with captions burned in — a preview of the export.

    One ffmpeg pass: centre-crop to 9:16 → scale down → burn the ASS. The framing
    approximates the export (which face-tracks the crop instead of centring it),
    but the caption style, timing and placement are exactly what will be rendered:
    ``PlayResX/Y`` are the export's target size, so libass scales the whole layout
    to the preview for free.
    """
    style = style or captions_mod.resolve_style()
    start = max(0.0, float(start))
    end = max(start + 0.5, float(end))
    dur = end - start

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    # The style is part of the identity: the same window looks different per template.
    style_key = hashlib.sha1(
        repr(sorted(asdict(style).items())).encode("utf-8")).hexdigest()[:8]
    stem = f"{fingerprint}_{start:.1f}_{end:.1f}_cap{style_key}"
    out = PREVIEW_DIR / f"{stem}.mp4"
    if out.exists() and out.stat().st_size > 0 and not force:
        return str(out)

    ass_path = captions_mod.generate_ass(
        words, {"start": start, "end": end}, str(PREVIEW_DIR / f"{stem}.ass"),
        style, log)
    if not ass_path:
        return None

    ass = Path(ass_path)
    w = int(round(PREVIEW_HEIGHT * config.TARGET_W / config.TARGET_H))
    w -= w % 2
    try:
        run_command(
            [
                config.FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{start:.3f}", "-i", str(Path(source_path).resolve()),
                "-t", f"{dur:.3f}",
                # ffmpeg runs with cwd=the .ass folder and the file is referenced by
                # bare name — libavfilter path escaping on Windows is a minefield.
                "-vf", f"crop='min(iw,ih*{config.TARGET_W}/{config.TARGET_H})':ih,"
                       f"scale={w}:{PREVIEW_HEIGHT},ass={ass.name}",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                str(out.resolve()),
            ],
            log=log, capture=True, cwd=str(ass.parent),
        )
    except Exception as e:
        log(f"  captioned preview failed: {e}")
        return None
    finally:
        try:
            ass.unlink()
        except OSError:
            pass
    return str(out) if out.exists() else None


def clear_previews(fingerprint: str) -> int:
    """Delete all previews for one video (called after its clips are saved)."""
    return _unlink_matching(f"{fingerprint}_*")


def clear_all_previews() -> int:
    """Delete every preview (they're transient review-only artifacts)."""
    return _unlink_matching("*")


def _unlink_matching(stem_glob: str) -> int:
    n = 0
    if PREVIEW_DIR.exists():
        # .mp4 raw + captioned cuts, .png energy strips, and any .ass left behind
        # by an interrupted captioned preview.
        for ext in ("mp4", "png", "ass"):
            for f in PREVIEW_DIR.glob(f"{stem_glob}.{ext}"):
                try:
                    f.unlink(); n += 1
                except OSError:
                    pass
    return n
