"""Stage 1 — acquire a local video file.

Accepts either a path to an existing local video or a URL (anything yt-dlp can
fetch, including YouTube). Returns a :class:`SourceVideo` describing the local
file plus a stable ``fingerprint`` used as the cache key for later stages and a
``video_id`` used to name the output folder.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import config
from utils import LogFn, null_log, slugify, file_fingerprint, ffprobe_duration

_URL_RE = re.compile(r"^(https?://|www\.)", re.IGNORECASE)
_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


@dataclass
class SourceVideo:
    path: str          # absolute path to the local video file
    video_id: str      # filesystem-safe id, names the output folder
    title: str         # human title (from yt-dlp metadata or filename)
    fingerprint: str   # content hash, cache key for transcript/scores
    duration: float    # seconds
    source: str        # original url or path
    is_url: bool

    def as_dict(self) -> dict:
        return asdict(self)


def is_url(source: str) -> bool:
    return bool(_URL_RE.match(source.strip()))


def download(source: str, log: LogFn = null_log, *, force: bool = False,
             progress=None) -> SourceVideo:
    """Resolve ``source`` to a local file. ``progress(frac)`` tracks a URL fetch."""
    source = source.strip().strip('"').strip("'")
    if is_url(source):
        return _from_url(source, log, force=force, progress=progress)
    return _from_file(source, log, progress=progress)


# ---------------------------------------------------------------------------
def _from_file(path_str: str, log: LogFn, *, progress=None) -> SourceVideo:
    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.suffix.lower() not in _VIDEO_EXTS:
        log(f"WARNING: '{path.suffix}' is not a typical video extension; trying anyway.")
    log(f"Using local file: {path}")
    fp = file_fingerprint(path)
    dur = ffprobe_duration(path, config.FFPROBE_BIN)
    if progress:
        progress(1.0)
    vid = f"{slugify(path.stem)}-{fp[:8]}"
    return SourceVideo(
        path=str(path), video_id=vid, title=path.stem,
        fingerprint=fp, duration=dur, source=str(path), is_url=False,
    )


def _from_url(url: str, log: LogFn, *, force: bool, progress=None) -> SourceVideo:
    try:
        from yt_dlp import YoutubeDL
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("yt-dlp is not installed. `pip install yt-dlp`") from e

    out_tmpl = str(config.DOWNLOADS_DIR / "%(id)s.%(ext)s")

    # yt-dlp fires this every few hundred ms; the log line is throttled to one a
    # second (a 40-minute video is otherwise hundreds of near-identical lines)
    # while the progress bar still gets every update.
    last_log = [0.0]

    def hook(d):
        if d.get("status") == "downloading":
            got = d.get("downloaded_bytes") or 0
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if progress and total:
                progress(min(1.0, float(got) / float(total)))
            pct = d.get("_percent_str", "").strip()
            spd = d.get("_speed_str", "").strip()
            now = time.monotonic()
            if pct and now - last_log[0] >= 1.0:
                last_log[0] = now
                eta = d.get("_eta_str", "").strip()
                log(f"  downloading… {pct} {spd}" + (f" · ETA {eta}" if eta else ""))
        elif d.get("status") == "finished":
            if progress:
                progress(1.0)
            log("  download finished, merging…")

    ydl_opts = {
        # Prefer <=1080p mp4 video + m4a audio; the vertical output is 1080x1920
        # so higher source resolution just wastes time.
        "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
                  "bestvideo[height<=1080]+bestaudio/best[ext=mp4]/best",
        "outtmpl": out_tmpl,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
    }

    log(f"Resolving URL: {url}")
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        vid = info["id"]
        title = info.get("title", vid)

        # Cache: reuse an already-downloaded file unless forced.
        existing = sorted(config.DOWNLOADS_DIR.glob(f"{vid}.*"))
        existing = [p for p in existing if p.suffix.lower() in _VIDEO_EXTS]
        if existing and not force:
            path = existing[0]
            log(f"Cached download found: {path.name}")
        else:
            log(f"Downloading: {title}")
            info = ydl.extract_info(url, download=True)
            # Determine the produced file path.
            path = Path(info.get("requested_downloads", [{}])[0].get("filepath")
                        or ydl.prepare_filename(info))
            if not path.exists():
                cands = sorted(config.DOWNLOADS_DIR.glob(f"{vid}.*"))
                cands = [p for p in cands if p.suffix.lower() in _VIDEO_EXTS]
                if not cands:
                    raise RuntimeError(f"Download succeeded but no file found for id {vid}")
                path = cands[0]

    path = path.resolve()
    fp = file_fingerprint(path)
    dur = float(info.get("duration") or ffprobe_duration(path, config.FFPROBE_BIN))
    log(f"Saved: {path}  ({dur:.0f}s)")
    return SourceVideo(
        path=str(path), video_id=str(vid), title=str(title),
        fingerprint=fp, duration=dur, source=url, is_url=True,
    )
