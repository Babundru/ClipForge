"""Stage 6 — encoding & export.

The low-level :func:`encode_from_frames` is the single encode pass used by the
whole pipeline: it consumes reframed BGR frames from a generator, optionally
burns ASS captions, muxes the clip's audio, and encodes with the mode-aware codec
(libx264 on CPU, h264_amf on AMD GPU). The high-level :func:`export_clips`
orchestration (metadata.json, thumbnails, filenames) is added on top.
"""
from __future__ import annotations

import hashlib
import json
import queue
import subprocess
import threading
import time
from dataclasses import asdict
from pathlib import Path

import config
from utils import LogFn, null_log, read_json, write_json, run_command, Cancelled

from . import reframe as reframe_mod
from . import captions as captions_mod
from . import preview as preview_mod
from . import layout as layout_mod

# Frames buffered between the decode/reframe producer and the ffmpeg writer. Each
# is a full TARGET_W x TARGET_H BGR frame (~6 MB at 1080x1920), so keep it small:
# enough to ride out a slow encode hiccup, not enough to matter for memory.
_FRAME_QUEUE_DEPTH = 8


def _close_quiet(stream) -> None:
    """Close a subprocess pipe; the handle otherwise lingers until GC."""
    try:
        if stream is not None:
            stream.close()
    except OSError:
        pass


def _encoder_args(settings: dict) -> list[str]:
    """Translate a config.video_encoder_settings() dict into ffmpeg args."""
    args = ["-c:v", settings["vcodec"]]
    if "preset" in settings:
        args += ["-preset", str(settings["preset"])]
    if "crf" in settings:
        args += ["-crf", str(settings["crf"])]
    if "quality" in settings:          # h264_amf
        args += ["-quality", str(settings["quality"])]
    if "rc" in settings:               # h264_amf rate control
        args += ["-rc", str(settings["rc"])]
    if "video_bitrate" in settings:
        args += ["-b:v", str(settings["video_bitrate"])]
    return args


def encode_from_frames(
    frames,
    *,
    fps: float,
    width: int,
    height: int,
    out_path: str,
    audio_source: str | None = None,
    audio_start: float = 0.0,
    audio_dur: float | None = None,
    ass_path: str | None = None,
    settings: dict | None = None,
    log: LogFn = null_log,
    cancel_event=None,
) -> str:
    """Pipe BGR frames to ffmpeg → optional captions → audio mux → encode."""
    settings = settings or config.video_encoder_settings()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        config.FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error",
        # input 0: raw frames on stdin
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", f"{fps:.5f}", "-i", "pipe:0",
    ]

    have_audio = bool(audio_source)
    if have_audio:
        cmd += ["-ss", f"{max(0.0, audio_start):.3f}"]
        if audio_dur is not None:
            cmd += ["-t", f"{audio_dur:.3f}"]
        cmd += ["-i", str(Path(audio_source).resolve())]

    # Captions: run ffmpeg with cwd set to the .ass folder and reference it by
    # bare filename — sidesteps libavfilter path-escaping on Windows (drive
    # colons, spaces, backslashes).
    cwd = None
    if ass_path is not None:
        ass = Path(ass_path).resolve()
        cwd = str(ass.parent)
        cmd += ["-vf", f"ass={ass.name}"]

    cmd += _encoder_args(settings)
    cmd += ["-pix_fmt", settings.get("pix_fmt", "yuv420p")]

    if have_audio:
        cmd += ["-map", "0:v:0", "-map", "1:a:0",
                "-c:a", "aac", "-b:a", "192k", "-shortest"]
    else:
        cmd += ["-map", "0:v:0", "-an"]

    cmd += ["-movflags", "+faststart", str(out_path.resolve())]

    log(f"  encoding → {out_path.name} "
        f"[{settings['vcodec']}{', captions' if ass_path else ''}"
        f"{', audio' if have_audio else ''}]")

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd)

    # Drain stderr in a thread so a chatty ffmpeg can't deadlock the stdin pipe.
    err_chunks: list[bytes] = []
    drainer = threading.Thread(
        target=lambda: err_chunks.append(proc.stderr.read() or b""), daemon=True
    )
    drainer.start()

    # Decode/reframe runs in its own thread so it overlaps the ffmpeg write:
    # otherwise OpenCV decoding and the encoder take turns idling each other.
    # The queue is bounded, so a slow encoder still throttles the producer.
    frame_q: "queue.Queue" = queue.Queue(maxsize=_FRAME_QUEUE_DEPTH)
    stop = threading.Event()
    done = object()
    producer_err: list[BaseException] = []

    def _produce():
        try:
            for frame in frames:
                if stop.is_set():
                    break
                # Block until there's room, but stay responsive to a stop.
                while not stop.is_set():
                    try:
                        frame_q.put(frame, timeout=0.25)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:  # re-raised on the consumer side
            producer_err.append(e)
        finally:
            # Run the generator's own finally (cap.release()) deterministically
            # instead of leaving the capture open until GC.
            closer = getattr(frames, "close", None)
            if closer is not None:
                try:
                    closer()
                except Exception:
                    pass
            frame_q.put(done)

    producer = threading.Thread(target=_produce, daemon=True)
    producer.start()

    frames_written = 0
    cancelled = False
    try:
        while True:
            item = frame_q.get()
            if item is done:
                break
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            # An ndarray exposes the buffer protocol, so a contiguous frame can
            # be written directly — skipping a ~6 MB tobytes() copy per frame.
            if item.flags["C_CONTIGUOUS"]:
                proc.stdin.write(item)
            else:
                proc.stdin.write(item.tobytes())
            frames_written += 1
    except BrokenPipeError:
        pass  # ffmpeg died early; the error surfaces from stderr below
    finally:
        # Drain whatever the producer still holds so it can never block on a full
        # queue, then let it unwind (releasing the VideoCapture) before we move on.
        stop.set()
        while True:
            try:
                if frame_q.get(timeout=0.1) is done:
                    break
            except queue.Empty:
                if not producer.is_alive():
                    break
        producer.join(timeout=10)
        try:
            proc.stdin.close()
        except OSError:
            pass

    if cancelled:
        proc.kill()
        proc.wait()
        drainer.join(timeout=5)
        _close_quiet(proc.stderr)
        raise Cancelled("Stopped by user")

    if producer_err:
        proc.kill()
        proc.wait()
        drainer.join(timeout=5)
        _close_quiet(proc.stderr)
        raise producer_err[0]

    rc = proc.wait()
    drainer.join(timeout=5)
    _close_quiet(proc.stderr)
    err = b"".join(err_chunks).decode("utf-8", "ignore")

    if rc != 0:
        raise RuntimeError(f"ffmpeg encode failed (exit {rc}):\n{err[-2000:]}")
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg produced no output for {out_path}\n{err[-1000:]}")
    log(f"  wrote {frames_written} frames → {out_path.name} "
        f"({out_path.stat().st_size/1e6:.1f} MB)")
    return str(out_path)


# ---------------------------------------------------------------------------
# High-level orchestration: reframe + caption + encode each clip, write metadata
# ---------------------------------------------------------------------------
def _render_signature(clip: dict, *, use_captions: bool, style, settings: dict,
                      layout_mode: str) -> str:
    """Fingerprint everything that changes the rendered pixels of one clip.

    The output filename is ``clip_<rank>_<score>.mp4``, which encodes neither the
    clip bounds nor the caption style — so an existence check alone would happily
    reuse a stale render after the user trimmed the clip in the review grid or
    switched caption template. This signature is what the skip-if-cached test
    actually compares.
    """
    payload = {
        "start": round(float(clip["start"]), 3),
        "end": round(float(clip["end"]), 3),
        "captions": bool(use_captions),
        "style": asdict(style) if (use_captions and style is not None) else None,
        "layout": layout_mode,
        "vcodec": settings.get("vcodec"),
        "size": [config.TARGET_W, config.TARGET_H],
    }
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _render_index_path(out_dir: Path) -> Path:
    return out_dir / ".render.json"


def _load_render_index(out_dir: Path) -> dict:
    data = read_json(_render_index_path(out_dir))
    return data if isinstance(data, dict) else {}


def _make_thumbnail(clip_path: Path, thumb_path: Path, log: LogFn) -> bool:
    try:
        run_command(
            [config.FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error",
             "-ss", "1", "-i", str(clip_path), "-frames:v", "1",
             "-q:v", "3", str(thumb_path)],
            log=null_log, capture=True,
        )
        return thumb_path.exists()
    except Exception as e:  # thumbnail is non-essential
        log(f"  (thumbnail failed: {e})")
        return False


def export_clips(
    source,
    transcript: dict,
    clips: list[dict],
    log: LogFn = null_log,
    *,
    use_captions: bool = True,
    caption_style=None,
    force: bool = False,
    progress=None,
    cancel_event=None,
) -> dict:
    """Render every selected clip to saved_clips/<video_id>/ and write metadata.json.

    ``source`` is a download.SourceVideo. ``caption_style`` is an optional
    captions.CaptionStyle (defaults to the configured template). ``progress``
    (optional) is called as ``progress(done, total)`` after each clip.
    """
    out_dir = config.SAVED_DIR / source.video_id
    out_dir.mkdir(parents=True, exist_ok=True)
    words = transcript.get("words", [])
    settings = config.video_encoder_settings()
    style = caption_style or captions_mod.resolve_style()
    total = len(clips)
    results: list[dict] = []

    # Gaming reframe: if analyze recorded a facecam-aware layout for this video,
    # use it (stacked / gameplay-only). Otherwise fall back to the podcast
    # face-tracking crop. The geometry is video-wide, so plan it once.
    decision = layout_mod.load_decision(source.fingerprint)
    use_layout = bool(decision and decision.get("layout_mode") in ("stacked", "gameplay"))
    layout_plan = layout_mod.plan_layout(source.path, decision, log) if use_layout else None
    if use_layout:
        log(f"Reframe: gaming layout '{layout_plan.mode}'")
    layout_mode = layout_plan.mode if use_layout else "speaker"

    # What each already-rendered file was rendered *from*, so edits aren't lost.
    render_index = {} if force else _load_render_index(out_dir)
    new_index: dict = {}
    # One word index for the whole batch: every clip's captions slice the same
    # transcript, and a full scan per clip is ~3 ms on a 3 h VOD.
    word_index = captions_mod.build_word_index(transcript.get("words") or [])

    if use_captions:
        log(f"Caption template: {style.name} (animation={style.animation}, "
            f"font={style.font} {style.font_size}, position={captions_mod.alignment_to_position(style.alignment)})")

    # One face detector for the whole run (podcast crop only): creating a
    # MediaPipe graph per clip is slow and churns native memory.
    face_detector = None
    try:
        for idx, clip in enumerate(clips, 1):
            if cancel_event is not None and cancel_event.is_set():
                raise Cancelled("Stopped by user")
            score = int(clip.get("score", 0))
            start, end = float(clip["start"]), float(clip["end"])
            dur = end - start
            stem = f"clip_{idx}_{score}"
            clip_path = out_dir / f"{stem}.mp4"
            thumb_path = out_dir / f"{stem}.jpg"
            log(f"[clip {idx}/{total}] {clip.get('title','')!r} "
                f"score={score} {start:.1f}–{end:.1f}s ({dur:.1f}s)")

            sig = _render_signature(clip, use_captions=use_captions, style=style,
                                    settings=settings, layout_mode=layout_mode)
            new_index[stem] = sig
            up_to_date = (clip_path.exists() and clip_path.stat().st_size > 0
                          and not force and render_index.get(stem) == sig)
            if up_to_date:
                log(f"  cached: {clip_path.name} (unchanged bounds + style)")
            else:
                ass_path = None
                if use_captions:
                    ass_path = captions_mod.generate_ass(
                        words, clip,
                        str(config.CACHE_DIR / f"{source.fingerprint}_{stem}.ass"),
                        style, log, index=word_index)
                if use_layout:
                    fps = layout_plan.fps
                    frames = layout_mod.iter_layout_frames(source.path, clip, layout_plan, log)
                else:
                    if face_detector is None:
                        face_detector = reframe_mod.FaceCenterDetector(log)
                    plan = reframe_mod.plan_crop(source.path, clip, log,
                                                 detector=face_detector)
                    fps = plan.fps
                    frames = reframe_mod.iter_reframed_frames(source.path, clip, plan, log)
                encode_from_frames(
                    frames, fps=fps, width=config.TARGET_W, height=config.TARGET_H,
                    out_path=str(clip_path), audio_source=source.path,
                    audio_start=start, audio_dur=dur, ass_path=ass_path,
                    settings=settings, log=log, cancel_event=cancel_event,
                )

            if not thumb_path.exists() or force or not up_to_date:
                _make_thumbnail(clip_path, thumb_path, log)

            results.append({
                "rank": idx,
                "title": clip.get("title", ""),
                "score": score,
                "reason": clip.get("reason", ""),
                "start": round(start, 2),
                "end": round(end, 2),
                "duration": round(dur, 2),
                "file": clip_path.name,
                "path": str(clip_path),
                "thumbnail": thumb_path.name if thumb_path.exists() else None,
                "thumbnail_path": str(thumb_path) if thumb_path.exists() else None,
            })
            if progress:
                progress(idx, total)
    finally:
        if face_detector is not None:
            face_detector.close()

    metadata = {
        "video_id": source.video_id,
        "title": source.title,
        "source": source.source,
        "compute_mode": config.get_compute_mode(),
        "encoder": settings["vcodec"],
        "captions": use_captions,
        "caption_template": style.name if use_captions else None,
        "caption_animation": style.animation if use_captions else None,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "num_clips": len(results),
        "clips": results,
    }
    meta_path = out_dir / "metadata.json"
    write_json(meta_path, metadata)
    write_json(_render_index_path(out_dir), new_index)
    log(f"Saved {len(results)} clip(s) + {meta_path.name} → {out_dir}")

    # Clips from an earlier export that this run didn't produce (the user unticked
    # them, or renumbering moved them). They're stale relative to metadata.json —
    # point them out, but don't delete files the user may already have published.
    current = {r["file"] for r in results}
    orphans = sorted(p.name for p in out_dir.glob("clip_*.mp4") if p.name not in current)
    if orphans:
        log(f"Note: {len(orphans)} clip file(s) from a previous export are still in "
            f"{out_dir.name} and are NOT in this metadata.json: {', '.join(orphans[:6])}"
            + (" …" if len(orphans) > 6 else ""))

    # Free disk: the raw review previews (incl. the ones the user didn't keep) and
    # the per-clip temp caption files are no longer needed — the kept clips are now
    # saved in saved_clips/.
    removed = preview_mod.clear_previews(source.fingerprint)
    for _ass in config.CACHE_DIR.glob(f"{source.fingerprint}_*.ass"):
        try:
            _ass.unlink(); removed += 1
        except OSError:
            pass
    # The shared 16 kHz WAV (transcription + gaming loudness) is no longer needed.
    _wav = config.CACHE_DIR / f"{source.fingerprint}.16k.wav"
    if _wav.exists():
        try:
            _wav.unlink(); removed += 1
        except OSError:
            pass
    if removed:
        log(f"Cleaned {removed} temporary preview/caption/audio file(s).")

    metadata["output_dir"] = str(out_dir)
    metadata["metadata_path"] = str(meta_path)
    return metadata

