"""Audio analysis for gaming moment detection (+ shared 16 kHz WAV extraction).

Two responsibilities, both dependency-light (stdlib ``wave`` + ``numpy``, which
are already required):

1. :func:`extract_pcm16k` — extract a cached 16 kHz mono PCM WAV for a video.
   Shared by the whisper.cpp transcription backend and the loudness analysis so
   the (potentially large) audio decode happens at most once per video.
2. :func:`analyze_loudness` — turn that WAV into a normalised **loudness
   envelope**. This is the strongest, cheapest signal for gaming clips: streamer
   hype/screams and in-game booms all spike the audio. Consumed by
   ``pipeline.moments`` as the "loud reactions" signal.
"""
from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import config
from utils import LogFn, null_log, mmss, run_command, read_json, write_json


# ---------------------------------------------------------------------------
# Shared 16 kHz mono WAV extraction (cached by fingerprint)
# ---------------------------------------------------------------------------
def extract_pcm16k(video_path: str, fingerprint: str, log: LogFn = null_log) -> Path:
    """Extract (and cache) a 16 kHz mono PCM WAV for ``video_path``.

    Reused across transcription (whisper.cpp) and loudness analysis. The file is
    left in ``cache/`` for the duration of a run; ``export.export_clips`` cleans
    it up at the end alongside the other transient artifacts.
    """
    wav = config.CACHE_DIR / f"{fingerprint}.16k.wav"
    if wav.exists() and wav.stat().st_size > 1024:
        log(f"  reusing extracted audio: {wav.name}")
        return wav
    log("  extracting 16 kHz mono WAV …")
    run_command(
        [config.FFMPEG_BIN, "-y", "-i", str(video_path),
         "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)],
        log=log, capture=True,
    )
    return wav


def wav_duration(wav_path: str | Path) -> float:
    """Length of a PCM WAV in seconds, straight from its header (0.0 if unreadable).

    Cheap enough to call inline: it reads the header, not the samples. The
    whisper.cpp backend uses it to turn streamed segment timestamps into a
    completion fraction.
    """
    try:
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate() or 0
            return wf.getnframes() / float(rate) if rate else 0.0
    except (wave.Error, OSError, ValueError):
        return 0.0


# ---------------------------------------------------------------------------
# Loudness envelope
# ---------------------------------------------------------------------------
@dataclass
class LoudnessTrack:
    """A normalised (0..1) loudness value sampled every ``hop`` seconds."""
    hop: float
    times: list[float]
    loudness: list[float]
    duration: float

    def values_in(self, start: float, end: float) -> list[float]:
        """Loudness samples falling inside ``[start, end)``.

        ``times`` is regularly sampled and ascending, so the slice is found by
        arithmetic rather than by scanning the whole track.
        """
        if not self.times or end <= start:
            return []
        t0 = self.times[0]
        hop = self.hop or 0.25
        lo = max(0, int((start - t0) / hop))
        hi = min(len(self.times), int((end - t0) / hop) + 2)
        return [l for t, l in zip(self.times[lo:hi], self.loudness[lo:hi])
                if start <= t < end]

    def window_score(self, start: float, end: float) -> float:
        """Mean normalised loudness over ``[start, end]`` (0..1)."""
        if end <= start or not self.times:
            return 0.0
        vals = self.values_in(start, end)
        if vals:
            return sum(vals) / len(vals)
        # window narrower than the hop: fall back to the nearest sample
        mid = (start + end) / 2.0
        i = min(range(len(self.times)), key=lambda k: abs(self.times[k] - mid))
        return self.loudness[i]

    def peak_score(self, start: float, end: float) -> float:
        """Loudest moment within ``[start, end]`` (0..1)."""
        vals = self.values_in(start, end)
        return max(vals) if vals else self.window_score(start, end)


def analyze_loudness(
    wav_path: str | Path,
    log: LogFn = null_log,
    *,
    window_sec: float | None = None,
    hop_sec: float | None = None,
) -> LoudnessTrack:
    """Compute a robustly-normalised loudness envelope from a 16 kHz mono WAV.

    RMS energy is measured over short overlapping windows, converted to dBFS,
    then min-max scaled between the 5th and 95th percentiles so the result is
    comparable across clips regardless of absolute recording level. Energy is
    accumulated per ``hop``-sized block (then summed across the window via a
    cumulative sum over those small per-block energies), so memory stays flat
    even for long videos.
    """
    import numpy as np

    window_sec = float(window_sec if window_sec is not None else config.AUDIO_WINDOW_SEC)
    hop_sec = float(hop_sec if hop_sec is not None else config.AUDIO_HOP_SEC)

    def _to_float(raw: bytes, sw: int) -> "np.ndarray":
        if sw == 2:
            return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if sw == 1:
            return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        return np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate() or 16000
        n = wf.getnframes()
        sw = wf.getsampwidth()
        ch = wf.getnchannels() or 1
        duration = n / float(sr)
        block = max(1, int(round(hop_sec * sr)))
        win_blocks = max(1, int(round(window_sec / hop_sec)))

        # Stream the file a couple of MB at a time instead of decoding it all at
        # once — a multi-hour VOD is ~1 GB as float32. Only the tiny per-hop
        # energies are kept; a trailing partial block is dropped (as before).
        energies: list["np.ndarray"] = []
        leftover = np.empty(0, dtype=np.float32)
        frames_per_read = block * 256
        while True:
            raw = wf.readframes(frames_per_read)
            if not raw:
                break
            chunk = _to_float(raw, sw)
            if ch > 1:
                chunk = chunk.reshape(-1, ch).mean(axis=1)
            if leftover.size:
                chunk = np.concatenate([leftover, chunk])
            nb = len(chunk) // block
            if nb:
                b = chunk[: nb * block].reshape(nb, block)
                energies.append(np.sum(b * b, axis=1))
                leftover = chunk[nb * block:]
            else:
                leftover = chunk

    block_energy = (np.concatenate(energies) if energies
                    else np.empty(0, dtype=np.float64))
    n_blocks = len(block_energy)
    if n_blocks < 1:
        return LoudnessTrack(hop_sec, [0.0], [0.0], duration)

    csum = np.concatenate([[0.0], np.cumsum(block_energy)])
    n_frames = max(1, n_blocks - win_blocks + 1)
    win_energy = csum[win_blocks : win_blocks + n_frames] - csum[0:n_frames]
    rms = np.sqrt(win_energy / float(win_blocks * block) + 1e-9)

    db = np.clip(20.0 * np.log10(rms + 1e-9), -60.0, 0.0)
    lo, hi = np.percentile(db, 5), np.percentile(db, 95)
    if hi - lo < 1e-3:
        norm = np.zeros_like(db)
    else:
        norm = np.clip((db - lo) / (hi - lo), 0.0, 1.0)

    times = (block * np.arange(n_frames) + (win_blocks * block) / 2.0) / float(sr)
    log(f"  loudness: {n_frames} windows over {duration:.0f}s "
        f"({window_sec:.2f}s/{hop_sec:.2f}s win/hop)")
    return LoudnessTrack(hop_sec, times.tolist(), norm.tolist(), duration)


# ---------------------------------------------------------------------------
# Cached track + review-UI context timeline
# ---------------------------------------------------------------------------
def _track_cache_path(fingerprint: str) -> Path:
    return config.CACHE_DIR / f"{fingerprint}.loudness.json"


def load_track(
    video_path: str,
    fingerprint: str,
    log: LogFn = null_log,
    *,
    force: bool = False,
) -> Optional["LoudnessTrack"]:
    """Loudness envelope for a whole video, cached across runs.

    Unlike the transient 16 kHz WAV this survives ``export_clips`` cleanup, so the
    review UI can draw a clip's energy without re-extracting audio every session.
    Returns ``None`` (never raises) when ffmpeg or the audio is unavailable — it
    only powers a UI nicety.
    """
    cache = _track_cache_path(fingerprint)
    if not force:
        data = read_json(cache)
        if isinstance(data, dict) and data.get("loudness") and data.get("times"):
            return LoudnessTrack(float(data.get("hop") or config.AUDIO_HOP_SEC),
                                 data["times"], data["loudness"],
                                 float(data.get("duration") or 0.0))
    try:
        wav = extract_pcm16k(video_path, fingerprint, log)
        track = analyze_loudness(wav, log)
    except Exception as e:
        log(f"  loudness unavailable ({e})")
        return None
    write_json(cache, {
        "hop": track.hop,
        "duration": round(track.duration, 3),
        # Rounded: this is a display curve, and full float repr triples the file.
        "times": [round(t, 2) for t in track.times],
        "loudness": [round(v, 3) for v in track.loudness],
    })
    return track


# Pixel width the timeline is rendered at. The click handler converts an x back
# to a time against this, so both sides must use the same number.
TIMELINE_WIDTH = 900
TIMELINE_HEIGHT = 110


def timeline_window(start: float, end: float, pad: float,
                    duration: float = 0.0) -> tuple[float, float]:
    """The time span a clip's context timeline covers: ``[start-pad, end+pad]``,
    clamped to the video.

    Shared by the renderer and the click handler — a click maps back to a time
    through this same window, so the two must never disagree about what span the
    picture represents. Near the start or end of the video the window is
    asymmetric (it simply stops), which is correct: there is no footage to show.
    """
    start = max(0.0, float(start))
    end = max(start, float(end))
    pad = max(0.0, float(pad))
    w0 = max(0.0, start - pad)
    w1 = end + pad
    if duration and duration > 0:
        w1 = min(w1, float(duration))
        w0 = min(w0, max(0.0, w1 - 1.0))
    if w1 <= w0:
        w1 = w0 + max(1.0, end - start)
    return w0, w1


def timeline_time_at(x: float, width: int, w0: float, w1: float) -> float:
    """Pixel column -> time, the exact inverse of the renderer's t -> x mapping."""
    if width <= 1:
        return w0
    frac = min(max(float(x) / float(width - 1), 0.0), 1.0)
    return w0 + frac * (w1 - w0)


def _x_of(t: float, width: int, w0: float, w1: float) -> int:
    span = (w1 - w0) or 1.0
    return int(round(min(max((t - w0) / span, 0.0), 1.0) * (width - 1)))


def render_timeline(
    track: Optional["LoudnessTrack"],
    start: float,
    end: float,
    *,
    pad: float,
    duration: float = 0.0,
    words: Optional[list] = None,
    word_index: Optional[list] = None,
    width: int = TIMELINE_WIDTH,
    height: int = TIMELINE_HEIGHT,
):
    """Draw the clip in its surrounding context as an RGB ndarray, or None.

    Shows ``[start-pad, end+pad]``: audio energy across the whole window, the clip
    region at full brightness with the padding dimmed, edge markers, a speech row
    showing where words fall, and mm:ss labels. The point is to make the two
    questions you actually have answerable at a glance — does the sentence carry
    on past the end, and does the interesting part start before the beginning.

    Returned as an array rather than a file or data URI because ``gr.Image`` only
    fires ``.select()`` (used for click-to-retime) when it is a real Image
    component, and handing Gradio an array keeps these out of the preview cache
    and away from the ``allowed_paths`` file-serving rules entirely.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None

    w0, w1 = timeline_window(start, end, pad, duration)
    span = w1 - w0
    if span <= 0:
        return None
    has_audio = track is not None and bool(getattr(track, "times", None))
    if not has_audio and not words:
        return None

    # --- geometry ---------------------------------------------------------
    lab_h, bar_top, bar_bot = 19, 24, 86
    speech_top, speech_bot = 91, 99
    img = np.full((height, width, 3), (18, 21, 31), dtype="uint8")

    sx = _x_of(max(w0, float(start)), width, w0, w1)
    ex = _x_of(min(w1, float(end)), width, w0, w1)

    # clip region tint, so the selection reads before anything else does
    img[lab_h:height - 4, sx:max(sx + 1, ex)] = (28, 38, 58)

    # --- audio energy -----------------------------------------------------
    if has_audio:
        vals = track.values_in(w0, w1)
        if vals:
            src = np.asarray(vals, dtype="float32")
            if len(src) > 1:
                xs = np.linspace(0, len(src) - 1, num=width)
                cols = np.interp(xs, np.arange(len(src)), src)
            else:
                cols = np.repeat(src, width)
            cols = np.clip(cols, 0.0, 1.0)
            usable = bar_bot - bar_top
            bars = np.clip((cols * usable).astype("int32"), 1, usable)
            for x in range(width):
                inside = sx <= x <= ex
                img[bar_bot - int(bars[x]):bar_bot, x] = (
                    (59, 157, 255) if inside else (72, 92, 122))

    # --- speech row: where words actually are ------------------------------
    if words:
        # Start from the window rather than the top of the transcript: with an
        # index this is a binary search, without one it still stops early.
        if word_index:
            from bisect import bisect_left as _bl
            lo = max(0, _bl(word_index, w0) - 4)
        else:
            lo = 0
        # Walk by index: slicing `words[lo:]` would copy the rest of the
        # transcript (tens of thousands of dicts) on every single render.
        for wi in range(lo, len(words)):
            w = words[wi]
            try:
                ws, we = float(w["start"]), float(w["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if we < w0:
                continue
            if ws > w1:
                break
            a = _x_of(max(ws, w0), width, w0, w1)
            b = max(a + 1, _x_of(min(we, w1), width, w0, w1))
            inside = sx <= a <= ex
            img[speech_top:speech_bot, a:b] = (
                (196, 226, 255) if inside else (104, 122, 148))

    # --- clip edges --------------------------------------------------------
    for x in (sx, ex):
        img[lab_h:height - 4, max(0, x - 1):x + 1] = (255, 255, 255)

    # --- labels ------------------------------------------------------------
    # Drawn at 900px but displayed around 60% of that, so the labels need
    # to be larger here than they look at full size.
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1
    dim, bright = (128, 140, 162), (210, 226, 250)

    def _text(x, s, colour, anchor="left"):
        (tw, _), _ = cv2.getTextSize(s, font, scale, thick)
        if anchor == "right":
            x -= tw
        elif anchor == "mid":
            x -= tw // 2
        cv2.putText(img, s, (int(min(max(x, 2), width - tw - 2)), 15),
                    font, scale, colour, thick, cv2.LINE_AA)

    _text(2, mmss(w0), dim)
    _text(width - 2, mmss(w1), dim, anchor="right")
    _text(sx, mmss(start), bright, anchor="mid")
    _text(ex, mmss(end), bright, anchor="mid")
    return img
