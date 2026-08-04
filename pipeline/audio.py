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
from utils import LogFn, null_log, run_command, read_json, write_json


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
# Cached track + review-UI strip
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


def render_strip(
    track: Optional["LoudnessTrack"],
    start: float,
    end: float,
    *,
    width: int = 460,
    height: int = 54,
) -> Optional[str]:
    """Draw the audio energy across ``[start, end]`` as a ``data:`` PNG URI.

    Shown under each review clip so it's obvious where the peak sits — i.e. which
    edge to trim. Returned inline rather than as a file: at ~2 KB it costs less
    than the HTTP round trip, and it keeps these purely decorative images out of
    the preview cache (nothing to clean up, nothing to serve). Best-effort:
    returns None if there's nothing to draw.
    """
    if track is None or end <= start:
        return None
    vals = track.values_in(start, end)
    if not vals:
        return None
    try:
        import base64

        import cv2
        import numpy as np
    except ImportError:
        return None

    # Resample the window onto one value per output column.
    src = np.asarray(vals, dtype="float32")
    xs = np.linspace(0, len(src) - 1, num=width) if len(src) > 1 else np.zeros(width)
    cols = np.interp(xs, np.arange(len(src)), src) if len(src) > 1 else np.repeat(src, width)
    cols = np.clip(cols, 0.0, 1.0)

    img = np.zeros((height, width, 4), dtype="uint8")  # BGRA, transparent
    bar = np.clip((cols * (height - 6)).astype("int32"), 1, height - 6)
    peak_x = int(np.argmax(cols))
    for x in range(width):
        h = int(bar[x])
        # Apple-blue bars, brighter at the loudest column.
        colour = (255, 132, 10, 235) if abs(x - peak_x) <= 1 else (255, 178, 90, 170)
        img[height - 2 - h: height - 2, x] = colour

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return None
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
