"""ClipForge desktop app — the Gradio UI in a native window (no browser).

Starts the same Gradio server as ``python ui.py`` on a local port, then opens it
inside a pywebview window (Edge WebView2 — Chromium, so the Liquid-Glass CSS,
uploads and h264 playback all work). Closing the window shuts the server down.

Run directly (``python app.py``) or via the packaged ``ClipForge.exe`` launcher,
which spawns this with stdout/stderr captured to ``cache/app.log``.

``python app.py --smoke`` boots the server, checks it answers, and exits without
opening a window (used to verify the desktop wrapper headlessly).
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_PATH = ROOT / "cache" / "app.log"

# The pipeline resolves prompts/models/cache relative to the project dir, and a
# double-click launch can start anywhere — pin the cwd before importing it.
os.chdir(ROOT)

# Under a window-less interpreter (pythonw / a detached spawn) the std streams
# can be None, which crashes anything that prints. Route them to the log file
# BEFORE importing ui/main (utils.py reconfigures stdout at import).
if sys.stdout is None or sys.stderr is None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _fh = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _fh
    if sys.stderr is None:
        sys.stderr = _fh

WINDOW_TITLE = "ClipForge"
WINDOW_SIZE = (1320, 900)
MIN_SIZE = (980, 700)


def _alert(text: str) -> None:
    """Last-resort error popup (the app has no console when launched as an exe)."""
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, WINDOW_TITLE, 0x10)
    except Exception:
        print(text)


def _start_server():
    """Boot the Gradio app without blocking; return (demo, url)."""
    import ui
    from pipeline import preview as pv

    # Raw review previews are transient; if the last session was closed without
    # exporting they were never cleaned. Sweep them now (the review state that
    # referenced them is gone anyway).
    try:
        stale = pv.clear_all_previews()
        if stale:
            print(f"Cleaned {stale} stale preview file(s) from the last session.")
    except Exception:
        pass

    demo = ui.build_demo()
    demo.queue()
    # Gradio picks the first free port from 7860 upward; prevent_thread_lock
    # hands control back so we can run the native window on the main thread.
    demo.launch(
        css=ui.GLASS_CSS,
        head=ui.FORCE_DARK_HEAD,
        allowed_paths=ui.ALLOWED_PATHS,
        prevent_thread_lock=True,
        inbrowser=False,
        show_error=True,
        quiet=True,
    )
    url = f"{demo.local_url.rstrip('/')}/?__theme=dark"
    print(f"ClipForge UI at {url}")
    return demo, url


def _smoke() -> int:
    """Start the server, verify it answers, shut down. No window."""
    from urllib.request import urlopen

    demo, url = _start_server()
    try:
        with urlopen(url, timeout=10) as resp:
            ok = resp.status == 200
    finally:
        demo.close()
    print(f"smoke: HTTP {'OK' if ok else 'FAILED'} at {url}")
    return 0 if ok else 1


def main() -> int:
    if "--smoke" in sys.argv:
        return _smoke()

    import webview  # imported late: not needed for --smoke / CI

    demo, url = _start_server()
    try:
        webview.create_window(
            WINDOW_TITLE, url,
            width=WINDOW_SIZE[0], height=WINDOW_SIZE[1], min_size=MIN_SIZE,
        )
        webview.start()  # blocks until the window is closed
    finally:
        demo.close()
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        err = traceback.format_exc()
        print(err)
        _alert(f"ClipForge failed to start:\n\n{err[-1200:]}\n\nFull log: {LOG_PATH}")
        code = 1
    # Worker threads (transcribe/encode) are daemons of the UI process; make
    # sure none of them keeps a closed app alive in the background. Flush first:
    # _exit skips buffered-stream teardown.
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.flush()
        except Exception:
            pass
    os._exit(code)
