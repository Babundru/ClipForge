"""Gaming reframe — facecam-aware 9:16 layouts.

The podcast reframe (:mod:`pipeline.reframe`) assumes the face *is* the subject
and crops to it. For gaming that's wrong: the only face is a small **facecam** in
a corner, and the subject is the gameplay. This module:

1. **detects a facecam** by sampling the whole video and asking whether a small,
   stable face sits in roughly the same spot (vs. a large centered talking-head,
   vs. no face at all), and
2. composes one of two 9:16 layouts per frame:
   - **stacked** — facecam across the top, gameplay cropped below (the classic
     gaming-clip look),
   - **gameplay** — gameplay center-cropped to 9:16 (no facecam).

A third decision, **speaker**, means "this is really a talking head" → the caller
falls back to the existing :mod:`pipeline.reframe` face-tracking crop. The
decision (+ facecam box) is cached to ``cache/<fp>.layout.json`` at analyze time
and read back at export time, so detection runs once per video.

Frame iterators yield plain ``TARGET_W×TARGET_H`` BGR frames, so
``export.encode_from_frames`` consumes them unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import config
from utils import LogFn, null_log, read_json, write_json

from . import reframe as reframe_mod


# ---------------------------------------------------------------------------
# Decision data + cache
# ---------------------------------------------------------------------------
@dataclass
class LayoutPlan:
    mode: str                 # "stacked" | "gameplay"
    src_w: int
    src_h: int
    fps: float
    facecam: Optional[tuple]  # (x, y, w, h) in source px, padded; None for gameplay


# Bumped whenever the detection logic changes, so decisions cached by an older
# version are ignored (re-probed) instead of silently reused.
DETECTOR_VERSION = 2


def _layout_cache_path(fingerprint: str) -> Path:
    return config.CACHE_DIR / f"{fingerprint}.layout.json"


def load_decision(fingerprint: str) -> Optional[dict]:
    d = read_json(_layout_cache_path(fingerprint))
    if not isinstance(d, dict):
        return None
    # A decision from an older detector is stale; force a recompute.
    if d.get("detector_version") != DETECTOR_VERSION:
        return None
    return d


def clear_decision(fingerprint: str) -> None:
    """Remove any cached layout decision so export falls back to the podcast crop.

    Used when a video is (re)processed in podcast mode after a prior gaming run.
    """
    try:
        _layout_cache_path(fingerprint).unlink()
    except OSError:
        pass


def _even(n: int) -> int:
    n = int(round(n))
    return n - (n % 2)


# ---------------------------------------------------------------------------
# Facecam detection
# ---------------------------------------------------------------------------
def _region_to_box(spec: str, src_w: int, src_h: int) -> Optional[list]:
    """Parse a ``"x,y,w,h"`` fraction spec into a clamped pixel box, or None."""
    try:
        parts = [float(p) for p in str(spec).split(",")]
    except (ValueError, AttributeError):
        return None
    if len(parts) != 4:
        return None
    fx, fy, fw, fh = parts
    x = max(0, min(int(round(fx * src_w)), src_w - 2))
    y = max(0, min(int(round(fy * src_h)), src_h - 2))
    w = max(2, min(int(round(fw * src_w)), src_w - x))
    h = max(2, min(int(round(fh * src_h)), src_h - y))
    return [x, y, w, h]


# Corner sub-regions (as frame fractions) searched at 2× upscale so a small
# corner facecam appears large enough for the short-range detector to catch.
_CORNER_REGIONS = [(0.0, 0.0), (0.4, 0.0), (0.0, 0.4), (0.4, 0.4)]
_CORNER_SIZE = 0.6  # each region is 0.6×0.6 of the frame (they overlap centrally)


def _detect_multi(detector, frame, src_w: int, src_h: int) -> list[tuple]:
    """All faces in ``frame`` (source px), from the full frame + upscaled corners."""
    import cv2
    out = list(detector.detect_all_boxes(frame, src_w, src_h))
    rw, rh = int(src_w * _CORNER_SIZE), int(src_h * _CORNER_SIZE)
    if rw < 8 or rh < 8:
        return out
    for fx, fy in _CORNER_REGIONS:
        ox, oy = int(src_w * fx), int(src_h * fy)
        sub = frame[oy:oy + rh, ox:ox + rw]
        if sub.size == 0:
            continue
        up = cv2.resize(sub, (rw * 2, rh * 2), interpolation=cv2.INTER_LINEAR)
        for (x, y, w, h) in detector.detect_all_boxes(up, rw * 2, rh * 2):
            out.append((x / 2.0 + ox, y / 2.0 + oy, w / 2.0, h / 2.0))
    return out


def _dominant_cluster(boxes: list[tuple], frame_ids: list[int],
                      src_w: int, src_h: int) -> tuple[Optional[tuple], int]:
    """Densest spatial cluster of face boxes by centre.

    Returns ``(median_box, distinct_frame_count)`` — the median (x,y,w,h) of the
    tightest group of detections and how many distinct sampled frames fed it.
    Robust to scattered spurious faces: the real facecam sits in one fixed spot,
    so it forms the densest, most-recurring cluster.
    """
    import numpy as np
    if not boxes:
        return None, 0
    arr = np.array(boxes, dtype="float64")
    cx = arr[:, 0] + arr[:, 2] / 2.0
    cy = arr[:, 1] + arr[:, 3] / 2.0
    radius = 0.10 * float(np.hypot(src_w, src_h))
    best_i, best_count = 0, -1
    for i in range(len(boxes)):
        d = np.hypot(cx - cx[i], cy - cy[i])
        # count distinct frames within the radius (presence, not raw detections)
        cnt = len({frame_ids[j] for j in np.nonzero(d <= radius)[0]})
        if cnt > best_count:
            best_count, best_i = cnt, i
    d = np.hypot(cx - cx[best_i], cy - cy[best_i])
    members = np.nonzero(d <= radius)[0]
    mbox = tuple(float(np.median(arr[members, k])) for k in range(4))
    distinct = len({frame_ids[m] for m in members})
    return mbox, distinct


def _pad_clamp_box(box: tuple, src_w: int, src_h: int) -> list:
    mx, my, mw, mh = box
    pad = config.FACECAM_BOX_PADDING
    bx = max(0, int(round(mx - mw * pad)))
    by = max(0, int(round(my - mh * pad)))
    bw = min(src_w - bx, int(round(mw * (1 + 2 * pad))))
    bh = min(src_h - by, int(round(mh * (1 + 2 * pad))))
    return [bx, by, bw, bh]


def detect_facecam(source: str, duration: float, log: LogFn = null_log,
                   progress=None) -> dict:
    """Sample the whole video and classify the face situation.

    Returns ``{"kind": "facecam"|"talking_head"|"none", "box": [x,y,w,h]|None,
    "presence": float, "area_frac": float}``. ``box`` is the padded facecam
    rectangle in source pixels (only for kind=="facecam").

    A small webcam is found by **clustering** small-face detections (gathered from
    the full frame plus upscaled corner crops) into the densest, most-recurring
    spot — so a tiny corner cam survives even when big in-game faces are present.
    A ``FACECAM_REGION`` env override short-circuits detection entirely.
    """
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {source}")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_area = float(max(1, src_w * src_h))

    # Manual override wins — no probing.
    override = config.facecam_region()
    if override and override.lower() != "auto":
        box = _region_to_box(override, src_w, src_h)
        cap.release()
        if box:
            log(f"  facecam: FACECAM_REGION override → box={box} → stacked")
            return {"kind": "facecam", "box": box, "presence": 1.0,
                    "area_frac": (box[2] * box[3]) / frame_area}
        log(f"  facecam: FACECAM_REGION={override!r} is invalid; falling back to auto-detect")

    interval = config.FACECAM_SAMPLE_INTERVAL
    if duration > 0:
        ts = list(np.arange(0.0, duration, max(0.5, interval)))
    else:
        ts = [0.0]
    # Cap the number of samples (each runs 5 detections) to bound probe time.
    if len(ts) > config.FACECAM_MAX_SAMPLES:
        step = len(ts) / float(config.FACECAM_MAX_SAMPLES)
        ts = [ts[int(i * step)] for i in range(config.FACECAM_MAX_SAMPLES)]
    log(f"  detecting facecam: sampling {len(ts)} frames (full frame + corners)…")

    detector = reframe_mod.FaceCenterDetector(log)
    all_boxes: list[tuple] = []      # every face, any size (source px)
    all_ids: list[int] = []
    small_boxes: list[tuple] = []    # only facecam-sized faces
    small_ids: list[int] = []
    largest_per_frame: list[tuple] = []
    n_read = 0
    try:
        for fi, t in enumerate(ts):
            # The probe is minutes long on a full VOD (FACECAM_MAX_SAMPLES frames
            # × 5 detections each); report per sample so it isn't a dead bar.
            if progress:
                progress(fi / float(len(ts) or 1))
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            n_read += 1
            faces = _detect_multi(detector, frame, src_w, src_h)
            if not faces:
                continue
            biggest = max(faces, key=lambda b: b[2] * b[3])
            largest_per_frame.append(biggest)
            for b in faces:
                all_boxes.append(b); all_ids.append(fi)
                if (b[2] * b[3]) / frame_area <= config.FACECAM_MAX_AREA_FRAC:
                    small_boxes.append(b); small_ids.append(fi)
    finally:
        detector.close()
        cap.release()

    n = max(1, n_read)
    if not all_boxes:
        log(f"  facecam: no faces in {n} samples → gameplay-only")
        return {"kind": "none", "box": None, "presence": 0.0, "area_frac": 0.0}

    # 1) Look for a small, tightly-clustered, recurring face = a facecam.
    mbox, distinct = _dominant_cluster(small_boxes, small_ids, src_w, src_h)
    cluster_presence = distinct / float(n)
    if mbox is not None and cluster_presence >= config.FACECAM_MIN_PRESENCE:
        area_frac = (mbox[2] * mbox[3]) / frame_area
        box = _pad_clamp_box(mbox, src_w, src_h)
        log(f"  facecam: cluster found (area≈{area_frac:.1%}, "
            f"presence={cluster_presence:.0%}) box={box} → stacked")
        return {"kind": "facecam", "box": box,
                "presence": cluster_presence, "area_frac": area_frac}

    # 2) No small cluster — decide talking-head (big central face) vs none.
    larr = np.array(largest_per_frame, dtype="float64")
    big_presence = len(largest_per_frame) / float(n)
    med_area = float(np.median((larr[:, 2] * larr[:, 3]) / frame_area)) if len(larr) else 0.0
    if med_area >= config.TALKING_HEAD_MIN_AREA_FRAC and big_presence >= config.FACECAM_MIN_PRESENCE:
        log(f"  facecam: large face (area≈{med_area:.1%}, presence={big_presence:.0%}) "
            f"→ talking-head (speaker crop)")
        return {"kind": "talking_head", "box": None,
                "presence": big_presence, "area_frac": med_area}

    log(f"  facecam: no stable small-face cluster "
        f"(best presence={cluster_presence:.0%}, med large area≈{med_area:.1%}) → gameplay-only")
    return {"kind": "none", "box": None, "presence": cluster_presence, "area_frac": med_area}


def decide_layout(
    source: str,
    fingerprint: str,
    layout_choice: str,
    duration: float,
    log: LogFn = null_log,
    *,
    force: bool = False,
    progress=None,
) -> dict:
    """Resolve and cache the reframe decision for a gaming video.

    ``layout_choice`` is one of ``auto|stacked|gameplay|speaker`` (config.LAYOUT).
    Writes ``cache/<fp>.layout.json`` and returns the decision dict with a
    resolved ``layout_mode`` ∈ {stacked, gameplay, speaker}. A valid cached
    decision for the same choice is reused (detection runs once per video) unless
    ``force`` is set or a ``FACECAM_REGION`` override is active.
    """
    choice = (layout_choice or "auto").strip().lower()

    # Reuse a prior decision (the facecam probe is slow) when nothing relevant
    # changed. A manual region override or --force always re-resolves.
    if not force and not config.facecam_region():
        cached = load_decision(fingerprint)
        if cached and cached.get("layout_choice") == choice:
            log(f"  layout decision (cached): {cached.get('layout_mode')} (choice={choice})")
            if progress:
                progress(1.0)
            return cached

    decision = {"detector_version": DETECTOR_VERSION,
                "layout_choice": choice, "layout_mode": "gameplay",
                "facecam": None, "facecam_kind": "none"}

    if choice == "speaker":
        decision["layout_mode"] = "speaker"
    elif choice == "gameplay":
        decision["layout_mode"] = "gameplay"
    else:
        # auto or stacked → we need to know where (if anywhere) the facecam is.
        info = detect_facecam(source, duration, log, progress=progress)
        decision["facecam_kind"] = info["kind"]
        decision["facecam"] = info["box"]
        if choice == "stacked":
            decision["layout_mode"] = "stacked" if info["box"] else "gameplay"
        else:  # auto
            if info["kind"] == "talking_head":
                decision["layout_mode"] = "speaker"
            elif info["kind"] == "facecam":
                decision["layout_mode"] = "stacked"
            else:
                decision["layout_mode"] = "gameplay"

    write_json(_layout_cache_path(fingerprint), decision)
    log(f"  layout decision: {decision['layout_mode']} (choice={choice})")
    if progress:
        progress(1.0)
    return decision


# ---------------------------------------------------------------------------
# Planning + frame composition
# ---------------------------------------------------------------------------
def plan_layout(source: str, decision: dict, log: LogFn = null_log) -> LayoutPlan:
    import cv2
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    box = decision.get("facecam")
    facecam = tuple(box) if box else None
    mode = decision.get("layout_mode", "gameplay")
    if mode == "stacked" and not facecam:
        mode = "gameplay"
    log(f"  layout plan: {src_w}x{src_h}@{fps:.2f} → {mode}"
        + (f" (cam {facecam})" if facecam else ""))
    return LayoutPlan(mode, src_w, src_h, fps, facecam)


def _crop_resize(frame, cx: float, cy: float, crop_w: float, crop_h: float,
                 src_w: int, src_h: int, out_w: int, out_h: int):
    """Crop a (crop_w×crop_h) box centered at (cx,cy), clamp to frame, resize."""
    import cv2
    cw = _even(min(crop_w, src_w))
    ch = _even(min(crop_h, src_h))
    x = int(min(max(cx - cw / 2, 0), src_w - cw))
    y = int(min(max(cy - ch / 2, 0), src_h - ch))
    crop = frame[y:y + ch, x:x + cw]
    if crop.shape[0] != ch or crop.shape[1] != cw or ch <= 0 or cw <= 0:
        x0 = max(0, (src_w - cw) // 2); y0 = max(0, (src_h - ch) // 2)
        crop = frame[y0:y0 + ch, x0:x0 + cw]
    return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)


def _crop_to_aspect_params(box, target_ar: float, src_w: int, src_h: int):
    """Return (cx, cy, crop_w, crop_h) for a crop of aspect ``target_ar``.

    If ``box`` (a facecam rect) is given, frame it (expand to the aspect around
    its center); otherwise center-crop the whole frame to the aspect.
    """
    if box is not None:
        x, y, w, h = box
        cx, cy = x + w / 2.0, y + h / 2.0
        if w / max(1.0, h) > target_ar:
            crop_w = float(w); crop_h = w / target_ar
        else:
            crop_h = float(h); crop_w = h * target_ar
    else:
        cx, cy = src_w / 2.0, src_h / 2.0
        crop_h = float(src_h); crop_w = src_h * target_ar
        if crop_w > src_w:
            crop_w = float(src_w); crop_h = src_w / target_ar
    return cx, cy, crop_w, crop_h


def iter_layout_frames(
    source: str, clip: dict, plan: LayoutPlan, log: LogFn = null_log
) -> Iterator["object"]:
    """Yield composed TARGET_W×TARGET_H BGR frames for the clip range."""
    import cv2
    import numpy as np

    tw, th = config.TARGET_W, config.TARGET_H
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {source}")
    fps = plan.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    start_f = int(round(float(clip["start"]) * fps))
    end_f = int(round(float(clip["end"]) * fps))

    if plan.mode == "stacked":
        cam_h = _even(th * config.STACKED_CAM_FRACTION)
        game_h = _even(th - cam_h)
        cam_ar = tw / float(cam_h)
        game_ar = tw / float(game_h)
        cam_params = _crop_to_aspect_params(plan.facecam, cam_ar, plan.src_w, plan.src_h)
        game_params = _crop_to_aspect_params(None, game_ar, plan.src_w, plan.src_h)
    else:  # gameplay-only
        gw, gh = reframe_mod.compute_crop_size(plan.src_w, plan.src_h)
        game_params = (plan.src_w / 2.0, plan.src_h / 2.0, gw, gh)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    idx, emitted = start_f, 0
    try:
        while idx < end_f:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if plan.mode == "stacked":
                cam = _crop_resize(frame, *cam_params, plan.src_w, plan.src_h, tw, cam_h)
                game = _crop_resize(frame, *game_params, plan.src_w, plan.src_h, tw, game_h)
                out = np.vstack([cam, game])
            else:
                out = _crop_resize(frame, *game_params, plan.src_w, plan.src_h, tw, th)
            yield out
            idx += 1
            emitted += 1
    finally:
        cap.release()
    log(f"  composed {emitted} {plan.mode} frames")
