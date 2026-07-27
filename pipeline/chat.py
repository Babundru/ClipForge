"""Chat-reaction detection (Phase 2, optional) — OCR a stream's chat column.

When stream chat blows up — fast scrolling, spam of ``LOL`` / ``W`` / ``POG`` /
``?!?!`` — that's a strong "clip this" signal for gaming/streams. We locate the
chat region, OCR it every few seconds, and turn two things into a 0..1 activity
track that :mod:`pipeline.moments` fuses with loudness + speech:

- **text churn** — how much the OCR'd text changes between consecutive samples
  (fast-scrolling chat ⇒ high churn). Robust without parsing individual messages.
- **hype density** — share of hype keywords (``lol``, ``pog``, ``w`` …) and
  ``!``/``?`` spam in the text.

**Optional.** Needs ``pytesseract`` + a Tesseract install. If either is missing
(or no chat region is found) the signal is skipped gracefully and gaming mode
still runs on loudness + speech. Enabled by ``CHAT_OCR_ENABLED``.

OCR is slow, so sampling is coarse (``CHAT_SAMPLE_INTERVAL``) and results are
cached to ``cache/<fp>.chat.json``.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Optional

import config
from utils import LogFn, null_log, read_json, write_json, Cancelled


# Hype tokens common in fast chat. Twitch emotes render as images (OCR can't read
# them), so this leans on the *text* spam that accompanies hype moments.
_HYPE = {
    "lol", "lmao", "lmfao", "rofl", "kekw", "omegalul", "lul", "pog", "pogchamp",
    "poggers", "pepega", "ez", "gg", "ggs", "wtf", "omg", "w", "ws", "l",
    "ratio", "hype", "sheesh", "rip", "f", "clip", "clipped", "insane",
    "actual", "actually", "letsgo", "lets", "go", "noway", "no", "way", "bro",
    "sus", "fr", "based", "goated", "yo", "damn", "holy",
}

# Candidate chat regions to auto-probe, as (x, y, w, h) frame fractions.
_CANDIDATES = {
    "right": (0.76, 0.0, 0.24, 1.0),
    "left": (0.0, 0.0, 0.24, 1.0),
}


@dataclass
class ChatTrack:
    times: list[float]
    values: list[float]
    region: Optional[tuple]  # (x,y,w,h) fractions


# ---------------------------------------------------------------------------
# Pure helpers (no OCR — unit-testable)
# ---------------------------------------------------------------------------
def _tokenize(text: str) -> list[str]:
    return [t for t in re.split(r"[^0-9a-z]+", (text or "").lower()) if t]


def _churn(prev_tokens: Optional[list[str]], cur_tokens: list[str]) -> float:
    """Jaccard distance between two token sets: 0 (static) … 1 (fully changed)."""
    if prev_tokens is None:
        return 0.0
    a, b = set(prev_tokens), set(cur_tokens)
    union = a | b
    if not union:
        return 0.0
    return 1.0 - len(a & b) / len(union)


def _hype_density(text: str, tokens: list[str]) -> float:
    hype = sum(1 for t in tokens if t in _HYPE)
    punct = (text or "").count("!") + (text or "").count("?")
    denom = max(4, len(tokens))
    return min(1.0, (hype + 0.5 * punct) / denom)


def _region_px(region: tuple, src_w: int, src_h: int) -> tuple:
    x, y, w, h = region
    return (int(x * src_w), int(y * src_h),
            max(1, int(w * src_w)), max(1, int(h * src_h)))


def _parse_region(spec: str) -> Optional[tuple]:
    """Parse a 'x,y,w,h' fraction string; return None for 'auto'/invalid."""
    if not spec or spec.strip().lower() == "auto":
        return None
    try:
        parts = [float(p) for p in spec.split(",")]
        if len(parts) == 4:
            return tuple(parts)
    except ValueError:
        pass
    return None


def _smooth(values: list[float], win: int = 3) -> list[float]:
    if win <= 1 or len(values) < win:
        return list(values)
    import numpy as np
    k = np.ones(win) / win
    return list(np.convolve(np.asarray(values, dtype="float64"), k, mode="same"))


def _normalize(values: list[float]) -> list[float]:
    import numpy as np
    a = np.asarray(values, dtype="float64")
    if a.size == 0:
        return []
    hi = np.percentile(a, 90)
    if hi < 1e-9:
        return [0.0] * a.size
    return list(np.clip(a / hi, 0.0, 1.0))


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------
def _load_tesseract(log: LogFn):
    try:
        import pytesseract
    except Exception:
        return None
    binp = config.tesseract_bin()
    if binp:
        pytesseract.pytesseract.tesseract_cmd = binp
    try:
        pytesseract.get_tesseract_version()
    except Exception as e:
        log(f"  chat OCR: Tesseract not runnable ({e}); skipping chat signal.")
        return None
    return pytesseract


def _ocr(pt, frame, rx: tuple) -> str:
    import cv2
    x, y, w, h = rx
    crop = frame[y:y + h, x:x + w]
    if crop.size == 0:
        return ""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    try:
        return pt.image_to_string(gray)
    except Exception:
        return ""


def _detect_region(cap, src_w: int, src_h: int, duration: float, pt, log: LogFn) -> Optional[tuple]:
    """Probe a few frames; pick the side column with the most text (the chat)."""
    import cv2
    import numpy as np
    ts = list(np.linspace(0.0, max(0.0, duration * 0.9), 8)) if duration > 0 else [0.0]
    scores = {name: [] for name in _CANDIDATES}
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        for name, frac in _CANDIDATES.items():
            scores[name].append(len(_tokenize(_ocr(pt, frame, _region_px(frac, src_w, src_h)))))
    avg = {n: (sum(v) / len(v) if v else 0.0) for n, v in scores.items()}
    best = max(avg, key=avg.get)
    log(f"  chat OCR: region probe avg tokens {dict((k, round(v, 1)) for k, v in avg.items())}")
    if avg[best] < 6.0:  # not enough text anywhere → probably no on-screen chat
        return None
    return _CANDIDATES[best]


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------
def _signature() -> str:
    raw = f"chat-v1|{config.CHAT_REGION}|{config.CHAT_SAMPLE_INTERVAL}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def analyze_chat(
    source_path: str,
    fingerprint: str,
    duration: float,
    log: LogFn = null_log,
    *,
    force: bool = False,
    cancel_event=None,
) -> Optional[ChatTrack]:
    """Build a 0..1 chat-activity track, or ``None`` if OCR/chat is unavailable."""
    if not config.CHAT_OCR_ENABLED:
        return None
    pt = _load_tesseract(log)
    if pt is None:
        log("  chat OCR: pytesseract/Tesseract not available; skipping chat signal.")
        return None

    cache = config.CACHE_DIR / f"{fingerprint}.chat.json"
    sig = _signature()
    if not force:
        cached = read_json(cache)
        if isinstance(cached, dict) and cached.get("signature") == sig and cached.get("times"):
            log(f"  chat OCR cache hit: {cache.name}")
            region = tuple(cached["region"]) if cached.get("region") else None
            return ChatTrack(cached["times"], cached["values"], region)

    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        log(f"  chat OCR: could not open {source_path}; skipping.")
        return None
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    region = _parse_region(config.CHAT_REGION)
    if region is None:
        region = _detect_region(cap, src_w, src_h, duration, pt, log)
    if region is None:
        cap.release()
        log("  chat OCR: no chat region found; skipping chat signal.")
        write_json(cache, {"signature": sig, "region": None, "times": [], "values": []})
        return None

    rx = _region_px(region, src_w, src_h)
    interval = config.CHAT_SAMPLE_INTERVAL
    if duration > 0 and duration / interval > 2000:  # bound OCR time
        interval = duration / 2000.0
    ts = list(np.arange(0.0, max(interval, duration), interval)) if duration > 0 else [0.0]

    log(f"  chat OCR: scanning {len(ts)} samples in region {tuple(round(f, 2) for f in region)} "
        f"(this is slow)…")
    prev_tokens: Optional[list[str]] = None
    times: list[float] = []
    raw: list[float] = []
    try:
        for t in ts:
            if cancel_event is not None and cancel_event.is_set():
                raise Cancelled("Stopped by user")
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            text = _ocr(pt, frame, rx)
            toks = _tokenize(text)
            activity = _churn(prev_tokens, toks) + 0.7 * _hype_density(text, toks)
            raw.append(activity)
            times.append(float(t))
            prev_tokens = toks
    finally:
        cap.release()

    values = _normalize(_smooth(raw))
    write_json(cache, {"signature": sig, "region": list(region),
                       "times": times, "values": values})
    log(f"  chat OCR: built activity track ({len(times)} samples).")
    return ChatTrack(times, values, region)
