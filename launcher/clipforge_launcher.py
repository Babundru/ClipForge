"""ClipForge.exe — tiny double-click launcher for the desktop app.

Compiled with PyInstaller (see scripts/build_exe.ps1) and dropped next to
``app.py`` in the clipforge/ folder. It deliberately does NOT bundle the app:
the ML stack (gradio, mediapipe, faster-whisper, opencv…) freezes badly and
would weigh gigabytes, while the pipeline already depends on this machine's
ffmpeg / LM Studio / whisper.cpp anyway. Instead the exe finds the installed
Python, spawns ``python app.py`` window-less with output captured to
``cache/app.log``, and pops a message box if startup fails.
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
import time
from pathlib import Path

CREATE_NO_WINDOW = 0x08000000
STARTUP_GRACE_SECONDS = 8  # how long to watch for an instant crash


def _alert(text: str) -> None:
    ctypes.windll.user32.MessageBoxW(None, text, "ClipForge", 0x10)


def _project_dir() -> Path:
    if getattr(sys, "frozen", False):  # running as the PyInstaller exe
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def _log_tail(log: Path, lines: int = 15) -> str:
    try:
        return "\n".join(log.read_text(encoding="utf-8", errors="replace")
                         .splitlines()[-lines:])
    except OSError:
        return "(no log written)"


def main() -> int:
    root = _project_dir()
    app = root / "app.py"
    if not app.exists():
        _alert(f"app.py not found next to the exe.\n\nClipForge.exe must live in "
               f"the clipforge folder.\nLooked in: {root}")
        return 1

    python = shutil.which("python") or shutil.which("python3")
    if not python:
        _alert("Python was not found on PATH.\n\nInstall Python (or fix PATH) "
               "and try again.")
        return 1

    log = root / "cache" / "app.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as fh:
        fh.write(f"ClipForge launcher: {python} {app}\n")
        fh.flush()
        proc = subprocess.Popen(
            [python, str(app)],
            cwd=str(root), stdout=fh, stderr=fh,
            creationflags=CREATE_NO_WINDOW,
        )

    # If the app dies straight away (missing package, port conflict, …), tell
    # the user instead of failing silently; otherwise leave it running.
    for _ in range(STARTUP_GRACE_SECONDS * 4):
        time.sleep(0.25)
        code = proc.poll()
        if code is not None:
            if code == 0:
                return 0
            _alert(f"ClipForge failed to start (exit {code}).\n\n"
                   f"{_log_tail(log)}\n\nFull log: {log}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
