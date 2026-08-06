"""Stage 4 — reframe a clip to 9:16 by tracking the dominant speaker.

MediaPipe Face Detection is run on frames sampled every ``FACE_SAMPLE_INTERVAL``
seconds; the dominant (largest) face's centre drives a crop window. Centres are
EMA-smoothed across samples to kill jitter, then interpolated per frame. When a
sample has no face, the crop falls back to the frame centre (center-crop), and
the EMA glides smoothly between tracked and centered states.

This module owns crop *geometry* and yields cropped+resized BGR frames. Encoding
(audio mux, captions, mode-aware codec) lives in ``export.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Optional

import config
from utils import LogFn, null_log


# ---------------------------------------------------------------------------
# Crop geometry / plan
# ---------------------------------------------------------------------------
@dataclass
class CropPlan:
    src_w: int
    src_h: int
    fps: float
    crop_w: int
    crop_h: int
    # smoothed centre track: list of {"t", "cx", "cy", "has_face"}
    samples: list[dict] = field(default_factory=list)
    faces_found: int = 0


def _even(n: int) -> int:
    n = int(round(n))
    return n - (n % 2)


def compute_crop_size(src_w: int, src_h: int) -> tuple[int, int]:
    """Largest 9:16 rectangle that fits inside the source frame."""
    ar = config.TARGET_W / config.TARGET_H  # 0.5625
    crop_w = min(src_w, int(round(src_h * ar)))
    crop_h = min(src_h, int(round(crop_w / ar)))
    return max(2, _even(crop_w)), max(2, _even(crop_h))


# ---------------------------------------------------------------------------
# Smoothing (pure, independently testable)
# ---------------------------------------------------------------------------
def smooth_centers(
    raw: list[Optional[tuple[float, float]]],
    default: tuple[float, float],
    alpha: float,
) -> list[tuple[float, float]]:
    """Exponential moving average over the raw centre track.

    ``None`` entries (no face) are replaced by ``default`` (frame centre) before
    smoothing, so gaps glide rather than jump.
    """
    out: list[tuple[float, float]] = []
    prev: Optional[tuple[float, float]] = None
    for r in raw:
        target = r if r is not None else default
        if prev is None:
            s = target
        else:
            s = (
                alpha * target[0] + (1 - alpha) * prev[0],
                alpha * target[1] + (1 - alpha) * prev[1],
            )
        out.append(s)
        prev = s
    return out


def interp_center(samples: list[dict], t: float) -> tuple[float, float]:
    """Linear interpolation of the smoothed centre track at time ``t``."""
    if not samples:
        return (0.0, 0.0)
    if t <= samples[0]["t"]:
        return (samples[0]["cx"], samples[0]["cy"])
    if t >= samples[-1]["t"]:
        return (samples[-1]["cx"], samples[-1]["cy"])
    # linear scan (sample count is small: ~2/sec)
    for i in range(1, len(samples)):
        b = samples[i]
        if t <= b["t"]:
            a = samples[i - 1]
            span = b["t"] - a["t"]
            f = 0.0 if span <= 0 else (t - a["t"]) / span
            return (a["cx"] + f * (b["cx"] - a["cx"]),
                    a["cy"] + f * (b["cy"] - a["cy"]))
    return (samples[-1]["cx"], samples[-1]["cy"])


def _box_from_center(plan: CropPlan, cx: float, cy: float) -> tuple[int, int, int, int]:
    x = _even(min(max(cx - plan.crop_w / 2, 0), plan.src_w - plan.crop_w))
    y = _even(min(max(cy - plan.crop_h / 2, 0), plan.src_h - plan.crop_h))
    return x, y, plan.crop_w, plan.crop_h


def crop_box_at(plan: CropPlan, t: float) -> tuple[int, int, int, int]:
    cx, cy = interp_center(plan.samples, t)
    return _box_from_center(plan, cx, cy)


def iter_crop_boxes(plan: CropPlan, times) -> Iterator[tuple[int, int, int, int]]:
    """Crop boxes for an **ascending** sequence of times.

    Equivalent to :func:`crop_box_at` per time, but walks the sample track with a
    cursor instead of rescanning it from the start for every frame (a 90 s clip is
    ~2700 frames against ~180 samples).
    """
    samples = plan.samples
    if not samples:
        yield from (_box_from_center(plan, 0.0, 0.0) for _ in times)
        return
    i = 1
    n = len(samples)
    for t in times:
        if t <= samples[0]["t"]:
            cx, cy = samples[0]["cx"], samples[0]["cy"]
        elif t >= samples[-1]["t"]:
            cx, cy = samples[-1]["cx"], samples[-1]["cy"]
        else:
            while i < n and samples[i]["t"] < t:
                i += 1
            a, b = samples[i - 1], samples[i]
            span = b["t"] - a["t"]
            f = 0.0 if span <= 0 else (t - a["t"]) / span
            cx = a["cx"] + f * (b["cx"] - a["cx"])
            cy = a["cy"] + f * (b["cy"] - a["cy"])
        yield _box_from_center(plan, cx, cy)


# ---------------------------------------------------------------------------
# Face detection — supports both the modern MediaPipe *Tasks* API (the only one
# shipped in some Python 3.13 builds) and the legacy ``mp.solutions`` API.
# ---------------------------------------------------------------------------
def ensure_face_model(log: LogFn = null_log) -> str:
    """Download the BlazeFace .tflite asset once (needed by the Tasks API)."""
    import urllib.request
    from pathlib import Path

    path = Path(config.face_model_path())
    if path.is_file() and path.stat().st_size > 0:
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    log(f"  downloading face-detector model → {path.name} (one-time setup)")
    urllib.request.urlretrieve(config.FACE_MODEL_URL, str(path))
    return str(path)


class FaceCenterDetector:
    """Returns the dominant (largest) face centre in source pixels, or None."""

    def __init__(self, log: LogFn = null_log):
        import mediapipe as mp
        self._mp = mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
            self.mode = "legacy"
            self._impl = mp.solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=config.FACE_MIN_CONFIDENCE)
        else:
            self.mode = "tasks"
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            opts = vision.FaceDetectorOptions(
                base_options=mp_python.BaseOptions(model_asset_path=ensure_face_model(log)),
                running_mode=vision.RunningMode.IMAGE,
                min_detection_confidence=config.FACE_MIN_CONFIDENCE,
            )
            self._impl = vision.FaceDetector.create_from_options(opts)

    def detect(self, frame_bgr, src_w, src_h):
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        best, best_area = None, 0.0
        if self.mode == "legacy":
            res = self._impl.process(rgb)
            for d in getattr(res, "detections", None) or []:
                b = d.location_data.relative_bounding_box
                area = max(0.0, b.width) * max(0.0, b.height)
                if area > best_area:
                    best_area = area
                    best = ((b.xmin + b.width / 2.0) * src_w,
                            (b.ymin + b.height / 2.0) * src_h)
        else:  # tasks — bounding box is already in pixels
            import numpy as np
            mp_img = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = self._impl.detect(mp_img)
            for d in getattr(res, "detections", None) or []:
                bb = d.bounding_box
                area = float(bb.width) * float(bb.height)
                if area > best_area:
                    best_area = area
                    best = (bb.origin_x + bb.width / 2.0, bb.origin_y + bb.height / 2.0)
        return best

    def detect_box(self, frame_bgr, src_w, src_h):
        """Largest face as (x, y, w, h) in source pixels, or None.

        Like :meth:`detect` but returns the full bounding box, used by the
        gaming facecam detector to locate and crop a webcam region.
        """
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        best, best_area = None, 0.0
        if self.mode == "legacy":
            res = self._impl.process(rgb)
            for d in getattr(res, "detections", None) or []:
                b = d.location_data.relative_bounding_box
                w = max(0.0, b.width) * src_w
                h = max(0.0, b.height) * src_h
                area = w * h
                if area > best_area:
                    best_area = area
                    best = (b.xmin * src_w, b.ymin * src_h, w, h)
        else:
            import numpy as np
            mp_img = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = self._impl.detect(mp_img)
            for d in getattr(res, "detections", None) or []:
                bb = d.bounding_box
                area = float(bb.width) * float(bb.height)
                if area > best_area:
                    best_area = area
                    best = (float(bb.origin_x), float(bb.origin_y),
                            float(bb.width), float(bb.height))
        if best is None:
            return None
        x, y, w, h = best
        return (int(round(x)), int(round(y)), int(round(w)), int(round(h)))

    def detect_all_boxes(self, frame_bgr, img_w, img_h):
        """Every detected face as (x, y, w, h) in pixels of the given image.

        Unlike :meth:`detect_box` (largest face only), this returns all faces so
        the gaming facecam detector can find a small webcam even when bigger
        in-game "faces" are present. ``img_w``/``img_h`` are the dimensions of
        ``frame_bgr`` (used only by the legacy API, whose boxes are relative).
        """
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        out: list[tuple[float, float, float, float]] = []
        if self.mode == "legacy":
            res = self._impl.process(rgb)
            for d in getattr(res, "detections", None) or []:
                b = d.location_data.relative_bounding_box
                out.append((b.xmin * img_w, b.ymin * img_h,
                            max(0.0, b.width) * img_w, max(0.0, b.height) * img_h))
        else:
            import numpy as np
            mp_img = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = self._impl.detect(mp_img)
            for d in getattr(res, "detections", None) or []:
                bb = d.bounding_box
                out.append((float(bb.origin_x), float(bb.origin_y),
                            float(bb.width), float(bb.height)))
        return out

    def close(self):
        try:
            self._impl.close()
        except Exception:
            pass


def _make_detector(log: LogFn = null_log) -> FaceCenterDetector:
    return FaceCenterDetector(log)


# BlazeFace runs on a 128px input, so anything past this is detail the detector
# throws away — while every extra pixel costs a full-frame BGR→RGB conversion and
# copy per sample. Speaker faces are large, so the downscale is free accuracy-wise.
# (The gaming facecam probe in layout.py deliberately does NOT use this: it hunts
# for a tiny corner cam and upscales instead.)
DETECT_MAX_WIDTH = 640


def _detect_scaled(det: FaceCenterDetector, frame, src_w: int, src_h: int):
    """Detect the dominant face on a downscaled frame; return source-pixel centre.

    Both detector APIs are handed the *small* frame's dimensions, so each returns
    coordinates in that same small space — one ratio converts back either way.
    """
    if src_w <= DETECT_MAX_WIDTH:
        return det.detect(frame, src_w, src_h)
    import cv2
    scale = DETECT_MAX_WIDTH / float(src_w)
    small_w = DETECT_MAX_WIDTH
    small_h = max(1, int(round(src_h * scale)))
    small = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA)
    center = det.detect(small, small_w, small_h)
    if center is None:
        return None
    return (center[0] / scale, center[1] / scale)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------
def plan_crop(source: str, clip: dict, log: LogFn = null_log,
              detector: Optional[FaceCenterDetector] = None) -> CropPlan:
    """Sample faces over the clip window and build the smoothed crop track.

    ``detector`` lets the caller share one FaceCenterDetector across many clips
    (MediaPipe graph init isn't free, and repeated create/close cycles churn
    native memory); when omitted, one is created and closed locally.
    """
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    crop_w, crop_h = compute_crop_size(src_w, src_h)

    start = float(clip["start"])
    end = float(clip["end"])
    sample_ts = list(np.arange(start, max(start + 0.001, end), config.FACE_SAMPLE_INTERVAL))

    own_detector = detector is None
    det = detector if detector is not None else _make_detector(log)
    raw: list[Optional[tuple[float, float]]] = []
    try:
        # One seek to the clip start, then walk forward: seeking per sample forces
        # the decoder to restart from the preceding keyframe every time, which for
        # a 0.5 s sample interval costs far more than simply decoding the frames in
        # between. grab() advances without the (expensive) colour conversion, so
        # only the frames we actually detect on are retrieved.
        step = max(1, int(round(config.FACE_SAMPLE_INTERVAL * fps)))
        cap.set(cv2.CAP_PROP_POS_MSEC, float(start) * 1000.0)
        for i in range(len(sample_ts)):
            if i:  # skip ahead to the next sample
                skipped = True
                for _ in range(step):
                    if not cap.grab():
                        skipped = False
                        break
                if not skipped:
                    raw.append(None)
                    continue
                ok, frame = cap.retrieve()
            else:
                ok, frame = cap.read()
            if not ok or frame is None:
                raw.append(None)
                continue
            raw.append(_detect_scaled(det, frame, src_w, src_h))
    finally:
        if own_detector:
            det.close()
        cap.release()

    faces_found = sum(1 for r in raw if r is not None)
    default = (src_w / 2.0, src_h / 2.0)
    smoothed = smooth_centers(raw, default, config.EMA_ALPHA)
    samples = [
        {"t": float(t), "cx": float(cx), "cy": float(cy), "has_face": raw[i] is not None}
        for i, (t, (cx, cy)) in enumerate(zip(sample_ts, smoothed))
    ]

    log(f"  reframe plan: {src_w}x{src_h}@{fps:.2f} → crop {crop_w}x{crop_h}; "
        f"faces in {faces_found}/{len(raw)} samples"
        + ("" if faces_found else " (center-crop)"))
    return CropPlan(src_w, src_h, fps, crop_w, crop_h, samples, faces_found)


# ---------------------------------------------------------------------------
# Frame generation (consumed by export.encode_from_frames)
# ---------------------------------------------------------------------------
def iter_reframed_frames(
    source: str, clip: dict, plan: CropPlan, log: LogFn = null_log
) -> Iterator["object"]:
    """Yield 1080x1920 (TARGET_W x TARGET_H) BGR frames for the clip range."""
    import cv2

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {source}")
    fps = plan.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    start = float(clip["start"])
    end = float(clip["end"])
    start_f = int(round(start * fps))
    end_f = int(round(end * fps))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    tw, th = config.TARGET_W, config.TARGET_H
    idx = start_f
    emitted = 0
    boxes = iter_crop_boxes(plan, (i / fps for i in range(start_f, end_f)))
    try:
        while idx < end_f:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            x, y, cw, ch = next(boxes)
            crop = frame[y:y + ch, x:x + cw]
            if crop.shape[0] != ch or crop.shape[1] != cw:
                # Defensive fallback to a safe center crop.
                cx0 = max(0, (plan.src_w - cw) // 2)
                cy0 = max(0, (plan.src_h - ch) // 2)
                crop = frame[cy0:cy0 + ch, cx0:cx0 + cw]
            out = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
            yield out
            idx += 1
            emitted += 1
    finally:
        cap.release()
    log(f"  reframed {emitted} frames")
