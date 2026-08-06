"""Stage 2 — transcription dispatcher.

Produces a backend-independent transcript dict and caches it to disk keyed by the
video fingerprint, so re-runs (and the other compute mode) reuse it.

Transcript schema (the contract every backend must satisfy)::

    {
      "language": "en",
      "duration": 1234.5,            # seconds
      "text": "full transcript ...",
      "backend": "faster-whisper (CPU)",
      "segments": [ {"start": s, "end": e, "text": "..."} , ... ],
      "words":    [ {"start": s, "end": e, "word": "Hello"}, ... ]   # word-level
    }
"""
from __future__ import annotations

from pathlib import Path

import config
from utils import LogFn, null_log, read_json, write_json


def cache_path(fingerprint: str) -> Path:
    return config.CACHE_DIR / f"{fingerprint}.transcript.json"


def transcribe(
    video_path: str, fingerprint: str, log: LogFn = null_log, *, force: bool = False,
    progress=None,
) -> dict:
    """Transcribe (or load from cache). ``progress(frac)`` is the fraction of the
    audio decoded so far — transcription is the longest stage of an analyze run,
    so both backends report it rather than leaving the UI bar parked."""
    cache = cache_path(fingerprint)
    if not force:
        cached = read_json(cache)
        if isinstance(cached, dict) and cached.get("words"):
            log(f"Transcript cache hit: {cache.name} ({len(cached['words'])} words)")
            if progress:
                progress(1.0)
            return cached

    if config.is_gpu():
        from .transcribe_whisper_cpp import transcribe_whisper_cpp as backend_fn
        backend = "whisper.cpp (Vulkan)"
    else:
        from .transcribe_faster_whisper import transcribe_faster_whisper as backend_fn
        backend = "faster-whisper (CPU)"

    log(f"Transcribing with {backend} …")
    result = backend_fn(video_path, fingerprint, log, progress=progress)
    result.setdefault("backend", backend)
    if progress:
        progress(1.0)

    if not result.get("words"):
        raise RuntimeError("Transcription produced no word-level timestamps.")

    write_json(cache, result)
    log(f"Transcript ready: {len(result['words'])} words "
        f"({result.get('duration', 0):.0f}s) → cached {cache.name}")
    return result
