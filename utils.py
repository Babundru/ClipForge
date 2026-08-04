"""Small shared helpers used across pipeline stages.

Kept deliberately dependency-light (stdlib only) so importing it never pulls in
heavy ML libraries — stages import those lazily inside the functions that need
them, which keeps the CLI/UISnappy and lets cpu-only users avoid GPU deps.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Optional

# Windows consoles default to a legacy code page (e.g. cp1252) that can't encode
# the arrows/ellipses used in our log messages. Make stdout/stderr UTF-8 and
# never crash on an un-encodable glyph.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass

# A log sink: any callable taking a single string. The UI passes one that
# appends to its log panel; the CLI uses ``console_log`` below.
LogFn = Callable[[str], None]


class Cancelled(Exception):
    """Raised to abort the pipeline when the user requests a stop."""


def console_log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def null_log(msg: str) -> None:  # pragma: no cover - intentional no-op
    pass


def slugify(text: str, max_len: int = 60) -> str:
    """Filesystem-safe slug for titles / ids."""
    text = (text or "").strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "-", text).strip("-")
    return (text or "clip")[:max_len]


def file_fingerprint(path: str | Path) -> str:
    """Fast, stable content fingerprint for cache keys.

    Hashes the file size plus a sample of bytes from the head, middle and tail
    rather than the whole file, so multi-GB videos fingerprint near-instantly
    while still distinguishing different inputs reliably.
    """
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha1()
    h.update(str(size).encode())
    chunk = 1 << 20  # 1 MiB
    with path.open("rb") as f:
        # head
        h.update(f.read(chunk))
        if size > 2 * chunk:
            # middle
            f.seek(size // 2)
            h.update(f.read(chunk))
            # tail
            f.seek(max(0, size - chunk))
            h.update(f.read(chunk))
    return h.hexdigest()[:16]


def read_json(path: str | Path) -> Optional[object]:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def write_json(path: str | Path, data: object) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def run_command(
    cmd: list[str],
    log: LogFn = null_log,
    *,
    capture: bool = False,
    check: bool = True,
    cwd: Optional[str] = None,
) -> subprocess.CompletedProcess:
    """Run a subprocess, streaming a friendly one-line summary to ``log``.

    With ``capture=True`` stdout/stderr are captured and returned; otherwise the
    child inherits the parent's streams (useful for long ffmpeg runs). ``cwd`` is
    needed when burning ASS captions: ffmpeg must run from the subtitle's folder so
    the filter can reference it by bare name (libavfilter path escaping on Windows).
    """
    log(f"$ {' '.join(str(c) for c in cmd)}")
    proc = subprocess.run(
        [str(c) for c in cmd],
        capture_output=capture,
        text=True,
        check=False,
        cwd=cwd,
    )
    if check and proc.returncode != 0:
        detail = ""
        if capture and proc.stderr:
            detail = "\n" + proc.stderr.strip()[-2000:]
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(map(str, cmd))}{detail}"
        )
    return proc


def ffprobe_duration(path: str | Path, ffprobe_bin: str = "ffprobe") -> float:
    """Return media duration in seconds (0.0 if it cannot be determined)."""
    try:
        proc = subprocess.run(
            [
                ffprobe_bin, "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True, text=True, check=True,
        )
        return float(proc.stdout.strip())
    except (subprocess.CalledProcessError, ValueError, FileNotFoundError):
        return 0.0


def mmss(seconds: float) -> str:
    """Seconds -> ``M:SS`` for logs, clip titles and the review UI."""
    try:
        s = int(round(max(0.0, float(seconds))))
    except (TypeError, ValueError):
        return "0:00"
    return f"{s // 60:d}:{s % 60:02d}"


def format_timestamp(seconds: float, *, comma: bool = False) -> str:
    """Seconds -> ``HH:MM:SS.mmm`` (or ``,mmm`` for SRT-style)."""
    if seconds < 0:
        seconds = 0.0
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    sep = "," if comma else "."
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def which_or_none(name: str) -> Optional[str]:
    from shutil import which
    return which(name)


def die(msg: str, code: int = 1) -> None:
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(code)
