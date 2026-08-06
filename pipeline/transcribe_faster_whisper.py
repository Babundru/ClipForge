"""CPU transcription backend — faster-whisper (medium.en, int8).

The model is loaded once per process and cached, so the Gradio UI doesn't reload
it on every run.
"""
from __future__ import annotations

import config
from utils import LogFn, null_log, mmss

_MODEL_CACHE: dict = {}


def _get_model():
    key = (config.faster_whisper_model(), config.faster_whisper_compute_type())
    model = _MODEL_CACHE.get(key)
    if model is None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "faster-whisper is not installed. `pip install faster-whisper`"
            ) from e
        name, ctype = key
        # Keep only the active model: each one pins 1–2 GB of RAM and the
        # desktop-app process is long-lived, so switching models must release
        # the previous one instead of accumulating them.
        _MODEL_CACHE.clear()
        # First load downloads the model from HF into the local cache.
        model = WhisperModel(name, device="cpu", compute_type=ctype)
        _MODEL_CACHE[key] = model
    return model


def _run(model, path: str, use_vad: bool, log: LogFn, progress=None):
    segments, info = model.transcribe(
        path,
        language="en",
        word_timestamps=True,
        vad_filter=use_vad,
        beam_size=5,
    )
    # `info` is available before iteration starts, so the media length is known
    # up front and every segment can be turned into a real completion fraction.
    total = float(getattr(info, "duration", 0.0) or 0.0)
    words: list[dict] = []
    segs: list[dict] = []
    texts: list[str] = []
    for i, seg in enumerate(segments):  # iteration drives the actual decoding
        seg_text = (seg.text or "").strip()
        segs.append({"start": float(seg.start), "end": float(seg.end), "text": seg_text})
        if seg_text:
            texts.append(seg_text)
        for w in (seg.words or []):
            token = (w.word or "").strip()
            if token and w.start is not None and w.end is not None:
                words.append(
                    {"start": float(w.start), "end": float(w.end), "word": token}
                )
        if progress and total > 0:
            progress(min(1.0, float(seg.end) / total))
        if (i + 1) % 25 == 0:
            pos = f"{mmss(seg.end)}/{mmss(total)}" if total else f"{seg.end:.0f}s"
            log(f"  … {pos} transcribed ({len(words)} words)")
    return info, words, segs, texts


def transcribe_faster_whisper(video_path: str, fingerprint: str, log: LogFn = null_log,
                              progress=None) -> dict:
    model = _get_model()
    log(f"faster-whisper model='{config.faster_whisper_model()}' "
        f"compute='{config.faster_whisper_compute_type()}' (CPU)")
    try:
        info, words, segs, texts = _run(model, str(video_path), True, log, progress)
    except Exception as e:  # VAD requires onnxruntime; degrade gracefully.
        log(f"  VAD path failed ({e!r}); retrying without VAD…")
        info, words, segs, texts = _run(model, str(video_path), False, log, progress)

    return {
        "language": getattr(info, "language", "en"),
        "duration": float(getattr(info, "duration", 0.0)),
        "text": " ".join(texts).strip(),
        "segments": segs,
        "words": words,
    }
