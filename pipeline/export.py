"""Stage 6 — encoding & export.

The low-level :func:`encode_from_frames` is the single encode pass used by the
whole pipeline: it consumes reframed BGR frames from a generator, optionally
burns ASS captions, muxes the clip's audio, and encodes with the mode-aware codec
(libx264 on CPU, h264_amf on AMD GPU). The high-level :func:`export_clips`
orchestration (metadata.json, thumbnails, filenames) is added on top.
"""
from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path

import config
from utils import LogFn, null_log, write_json, run_command, Cancelled

from . import reframe as reframe_mod
from . import captions as captions_mod
from . import preview as preview_mod
from . import layout as layout_mod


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

    frames_written = 0
    cancelled = False
    try:
        for frame in frames:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            # An ndarray exposes the buffer protocol, so a contiguous frame can
            # be written directly — skipping a ~6 MB tobytes() copy per frame.
            if frame.flags["C_CONTIGUOUS"]:
                proc.stdin.write(frame)
            else:
                proc.stdin.write(frame.tobytes())
            frames_written += 1
    except BrokenPipeError:
        pass  # ffmpeg died early; the error surfaces from stderr below
    finally:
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

            if clip_path.exists() and clip_path.stat().st_size > 0 and not force:
                log(f"  cached: {clip_path.name} (skipping encode)")
            else:
                ass_path = None
                if use_captions:
                    ass_path = captions_mod.generate_ass(
                        words, clip,
                        str(config.CACHE_DIR / f"{source.fingerprint}_{stem}.ass"),
                        style, log)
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

            if not thumb_path.exists() or force:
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
    log(f"Saved {len(results)} clip(s) + {meta_path.name} → {out_dir}")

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

