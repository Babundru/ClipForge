"""GPU transcription backend — whisper.cpp (Vulkan) via subprocess.

whisper.cpp's CLI reads 16 kHz mono PCM WAV, so we transcode first (cached). We
ask for one word per segment (``--max-len 1 --split-on-word``) which yields clean
word-level timestamps directly from the segment offsets — no token merging.
"""
from __future__ import annotations

import json
from pathlib import Path

import config
from utils import LogFn, null_log, run_command

from . import audio as audio_mod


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


def transcribe_whisper_cpp(video_path: str, fingerprint: str, log: LogFn = null_log) -> dict:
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

    log(f"whisper.cpp: {Path(binary).name} on {wav.name} (Vulkan auto-offload)")
    run_command(
        [binary, "-m", str(model), "-f", str(wav),
         "-l", "en", "-oj", "-of", str(out_prefix),
         "--max-len", "1", "--split-on-word"],
        log=log, capture=True,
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
