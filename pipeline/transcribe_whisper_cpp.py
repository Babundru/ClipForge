"""GPU transcription backend — whisper.cpp (Vulkan) via subprocess.

whisper.cpp's CLI reads 16 kHz mono PCM WAV, so we transcode first (cached). We
ask for one word per segment (``--max-len 1 --split-on-word``) which yields clean
word-level timestamps directly from the segment offsets — no token merging.
"""
from __future__ import annotations

import json
import re
import subprocess
from collections import deque
from pathlib import Path

import config
from utils import LogFn, null_log, mmss

from . import audio as audio_mod

# whisper-cli prints each result segment as `[HH:MM:SS.mmm --> HH:MM:SS.mmm]  text`
# while it works. That end timestamp, against the known WAV length, is a free and
# flag-free progress signal — the alternative (--print-progress) would mean adding
# a CLI flag that an older build might reject and fail the whole run over.
_SEG_END_RE = re.compile(r"-->\s*(\d{2}):(\d{2}):(\d{2})\.(\d{3})\]")


def _group_segments(words: list[dict], max_words: int = 14) -> list[dict]:
    """Coarse sentence-ish segments from word list (reference/metadata only)."""
    segs: list[dict] = []
    buf: list[dict] = []
    for w in words:
        buf.append(w)
        ends_sentence = w["word"][-1:] in ".!?"
        if ends_sentence or len(buf) >= max_words:
            segs.append({
                "start": buf[0]["start"], "end": buf[-1]["end"],
                "text": " ".join(b["word"] for b in buf),
            })
            buf = []
    if buf:
        segs.append({
            "start": buf[0]["start"], "end": buf[-1]["end"],
            "text": " ".join(b["word"] for b in buf),
        })
    return segs


def _parse(data: dict) -> dict:
    words: list[dict] = []
    texts: list[str] = []
    last_end = 0.0
    for seg in data.get("transcription", []):
        off = seg.get("offsets") or {}
        token = (seg.get("text") or "").strip()
        if not token:
            continue
        start = float(off.get("from", 0)) / 1000.0
        end = float(off.get("to", 0)) / 1000.0
        words.append({"start": start, "end": end, "word": token})
        texts.append(token)
        last_end = max(last_end, end)

    lang = (data.get("result") or {}).get("language", "en")
    return {
        "language": lang,
        "duration": last_end,
        "text": " ".join(texts).strip(),
        "segments": _group_segments(words),
        "words": words,
    }


def _run_cli(cmd: list[str], total_seconds: float, log: LogFn, progress=None) -> None:
    """Run whisper-cli, streaming its output for progress instead of blocking.

    ``--max-len 1`` makes the CLI emit one line per *word*, so the output is far
    too chatty to forward verbatim: only a throttled position line goes to the log,
    while every parsed timestamp updates the progress bar. stderr is merged into
    stdout so a single reader can't deadlock on a full pipe, and the last lines are
    kept to explain a non-zero exit.
    """
    log(f"$ {' '.join(str(c) for c in cmd)}")
    proc = subprocess.Popen(
        [str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    tail: deque = deque(maxlen=40)
    logged_at = 0.0
    try:
        for raw in proc.stdout:  # type: ignore[union-attr]
            line = raw.rstrip()
            if not line:
                continue
            tail.append(line)
            m = _SEG_END_RE.search(line)
            if not m:
                continue
            pos = (int(m.group(1)) * 3600 + int(m.group(2)) * 60
                   + int(m.group(3)) + int(m.group(4)) / 1000.0)
            if total_seconds > 0:
                if progress:
                    progress(min(1.0, pos / total_seconds))
                # One line per 30 s of audio: enough to see it moving, few enough
                # to leave room in the console for everything else.
                if pos - logged_at >= 30.0:
                    logged_at = pos
                    log(f"  … {mmss(pos)}/{mmss(total_seconds)} transcribed")
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(
            f"whisper.cpp failed (exit {rc}):\n" + "\n".join(tail)[-2000:])


def transcribe_whisper_cpp(video_path: str, fingerprint: str, log: LogFn = null_log,
                           progress=None) -> dict:
    binary = config.whisper_cpp_bin()
    model = config.whisper_model_path()
    if not Path(binary).exists():
        raise RuntimeError(
            f"whisper.cpp binary not found at '{binary}'.\n"
            f"Build it with scripts/install_whisper_cpp.(sh|ps1) or set WHISPER_CPP_BIN."
        )
    if not Path(model).exists():
        raise RuntimeError(
            f"whisper model not found at '{model}'.\n"
            f"Run the install script or set WHISPER_MODEL_PATH."
        )

    wav = audio_mod.extract_pcm16k(video_path, fingerprint, log)
    out_prefix = config.CACHE_DIR / f"{fingerprint}.whispercpp"
    out_json = Path(str(out_prefix) + ".json")

    total = audio_mod.wav_duration(wav)
    log(f"whisper.cpp: {Path(binary).name} on {wav.name} "
        f"({mmss(total)} of audio, Vulkan auto-offload)")
    _run_cli(
        [binary, "-m", str(model), "-f", str(wav),
         "-l", "en", "-oj", "-of", str(out_prefix),
         "--max-len", "1", "--split-on-word"],
        total, log, progress,
    )

    if not out_json.exists():
        raise RuntimeError(f"whisper.cpp produced no JSON output at {out_json}")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    result = _parse(data)

    # Free disk: the transcript is about to be cached (transcript.json), so the
    # raw whisper.cpp JSON is no longer needed. The 16 kHz WAV is kept — gaming
    # moment detection reuses it; export.export_clips cleans it up at the end.
    try:
        out_json.unlink()
    except OSError:
        pass
    return result
