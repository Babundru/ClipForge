"""ClipForge CLI.

Usage:
    python main.py <url-or-path> [--mode cpu|gpu] [--model NAME]
                   [--top-n N] [--no-captions] [--force]
    python main.py --list-models
"""
from __future__ import annotations

import argparse
import sys

import config
from utils import console_log, LogFn, null_log, Cancelled
from pipeline import download as dl
from pipeline import transcribe as tr
from pipeline import score as sc
from pipeline import export as ex
from pipeline import captions as cap
from pipeline import preview as pv
from pipeline import moments as moments_mod
from pipeline import layout as layout_mod
from pipeline import chat as chat_mod
from pipeline import audio as audio_mod


def _checker(cancel_event):
    def _ck():
        if cancel_event is not None and cancel_event.is_set():
            raise Cancelled("Stopped by user")
    return _ck


def _resolve_selection(src, transcript: dict, log: LogFn, force: bool = False,
                       progress=None) -> str:
    """Decide podcast vs gaming and record the reframe layout for export.

    ``CONTENT_MODE`` may be ``podcast`` / ``gaming`` (explicit) or ``auto``. In
    auto mode we probe the video for a facecam (via ``layout.decide_layout``):
    a large centered face → talking-head → **podcast**; a small corner facecam or
    no face → **gaming**. The layout decision is cached for the export stage.
    """
    cm = config.get_content_mode()
    duration = float(transcript.get("duration") or getattr(src, "duration", 0.0) or 0.0)
    if cm == "podcast":
        layout_mod.clear_decision(src.fingerprint)  # drop any stale gaming layout
        return "podcast"
    if cm == "gaming":
        layout_mod.decide_layout(src.path, src.fingerprint, config.get_layout(),
                                 duration, log, force=force, progress=progress)
        return "gaming"
    # auto: the facecam probe also tells us the content type.
    log("Detecting content type (facecam probe)…")
    decision = layout_mod.decide_layout(src.path, src.fingerprint, config.get_layout(),
                                        duration, log, force=force, progress=progress)
    selection = "podcast" if decision.get("layout_mode") == "speaker" else "gaming"
    log(f"Auto content type → {selection}")
    return selection


def analyze(
    source: str,
    *,
    mode: str | None = None,
    model: str | None = None,
    top_n: int | None = None,
    content_mode: str | None = None,
    layout: str | None = None,
    min_seconds: float | None = None,
    max_seconds: float | None = None,
    pool_extra: int | None = None,
    force: bool = False,
    log: LogFn = console_log,
    progress=None,
    models: list[str] | None = None,
    cancel_event=None,
    make_previews: bool = False,
) -> dict:
    """Stages 1–3: download → transcribe → select clips (NO reframe/caption/export).

    Returns ``{"src": SourceVideo, "transcript": dict, "clips": [clip dicts],
    "loudness": LoudnessTrack|None}``.
    Selection is podcast (LLM transcript scoring) or gaming (signal-based moment
    detection) per ``CONTENT_MODE``. The list holds the top-N picks
    (``selected=True``) plus up to ``pool_extra`` runner-up alternates
    (``selected=False``) for the review UI. ``min_seconds``/``max_seconds``
    override the clip-length window for BOTH modes. Each clip is annotated with
    ``orig_start``/``orig_end`` and, when ``make_previews`` is set, a raw 480p
    ``preview`` path for the review step.
    """
    _ck = _checker(cancel_event)

    def _p(stage, frac):
        if progress:
            progress(stage, frac)

    if mode:
        config.set_compute_mode(mode)
    if model:
        config.set_lm_studio_model(model)
    if content_mode:
        config.set_content_mode(content_mode)
    if layout:
        config.set_layout(layout)
    if top_n:
        config.TOP_N_CLIPS = int(top_n)
    if pool_extra is not None:
        config.CANDIDATE_POOL_EXTRA = max(0, int(pool_extra))
    # Clip-length overrides apply to both the podcast window and the (longer by
    # default) gaming window, so one pair of UI sliders covers either mode.
    if min_seconds is not None:
        config.MIN_CLIP_SECONDS = float(min_seconds)
        config.MOMENT_MIN_SECONDS = float(min_seconds)
    if max_seconds is not None:
        ms = max(float(max_seconds), config.MIN_CLIP_SECONDS + 5.0)
        config.MAX_CLIP_SECONDS = ms
        config.MOMENT_MAX_SECONDS = ms

    log(f"ClipForge — {config.summary()}")

    _ck()
    log("\n=== 1/3 Download ===")
    _p("download", 0.0)
    src = dl.download(source, log, force=force,
                      progress=lambda f: _p("download", f))

    _ck()
    log("\n=== 2/3 Transcribe ===")
    _p("transcribe", 0.0)
    transcript = tr.transcribe(src.path, src.fingerprint, log, force=force,
                               progress=lambda f: _p("transcribe", f))

    _ck()
    _p("layout", 0.0)
    selection = _resolve_selection(src, transcript, log, force=force,
                                   progress=lambda f: _p("layout", f))

    _ck()
    if selection == "gaming":
        log("\n=== 3/3 Find moments (signals) ===")
        _p("score", 0.0)
        # LM Studio is optional here — it only titles the clips.
        gm_models = models
        if gm_models is None and config.GAMING_TITLES:
            try:
                gm_models = sc.ensure_server(log)
            except Exception as e:
                log(f"LM Studio unavailable ({e}); using generic titles.")
                gm_models = None
        # Optional Phase 2: chat-reaction OCR (off unless CHAT_OCR_ENABLED).
        chat_track = None
        if config.CHAT_OCR_ENABLED:
            dur = float(transcript.get("duration") or getattr(src, "duration", 0.0) or 0.0)
            chat_track = chat_mod.analyze_chat(
                src.path, src.fingerprint, dur, log,
                force=force, cancel_event=cancel_event)
        clips = moments_mod.find_moments(
            transcript, src.fingerprint, src.path, log, force=force,
            models=gm_models, cancel_event=cancel_event, chat_track=chat_track)
    else:
        log("\n=== 3/3 Score (LM Studio) ===")
        _p("score", 0.0)
        if models is None:
            models = sc.ensure_server(log)
        clips = sc.score(transcript, src.fingerprint, log, force=force,
                         models=models, cancel_event=cancel_event,
                         progress=lambda f: _p("score", f))

    for c in clips:
        c.setdefault("orig_start", c["start"])
        c.setdefault("orig_end", c["end"])
        c.setdefault("selected", True)  # pre-pool caches have no alternates

    loudness = None
    if make_previews and clips:
        # Audio energy for the review UI's per-clip strip. Cached across runs, and
        # in gaming mode find_moments already built it — so it's paid once per video.
        _ck()
        loudness = audio_mod.load_track(src.path, src.fingerprint, log, force=force)

        pv.clear_all_previews()  # transient review artifacts; keep only this run's
        log(f"\nGenerating {len(clips)} raw preview(s)…")
        _p("preview", 0.0)
        # The cuts are short, ultrafast-encoded ffmpeg runs — a few in parallel
        # cuts the wait roughly in half without saturating the machine.
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _cut(c: dict) -> str:
            return pv.extract_raw_clip(src.path, c["start"], c["end"],
                                       src.fingerprint, log)

        done = 0
        with ThreadPoolExecutor(max_workers=min(3, len(clips))) as pool:
            futures = {pool.submit(_cut, c): c for c in clips}
            try:
                for fut in as_completed(futures):
                    _ck()
                    c = futures[fut]
                    try:
                        c["preview"] = fut.result()
                    except Exception as e:
                        log(f"  preview failed for clip at {c.get('start', '?')}s: {e}")
                        c["preview"] = None
                    done += 1
                    _p("preview", done / len(clips))
            except Cancelled:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
        _p("preview", 1.0)

    return {"src": src, "transcript": transcript, "clips": clips,
            "loudness": loudness}


def export_selected(
    src,
    transcript: dict,
    clips: list[dict],
    *,
    use_captions: bool = True,
    caption_template: str | None = None,
    caption_overrides: dict | None = None,
    force: bool = False,
    log: LogFn = console_log,
    progress=None,
    cancel_event=None,
) -> dict:
    """Stage 4: reframe + caption + encode the given (user-edited) clips."""
    style = cap.resolve_style(caption_template, caption_overrides)

    def _p(frac):
        if progress:
            progress("export", frac)

    if not clips:
        log("No clips to export.")
        return {"clips": [], "output_dir": None}

    log("\n=== Reframe + Caption + Export ===")
    _p(0.0)
    return ex.export_clips(
        src, transcript, clips, log,
        use_captions=use_captions, caption_style=style, force=force,
        progress=lambda done, tot: _p(done / tot if tot else 1.0),
        cancel_event=cancel_event,
    )


def process(
    source: str,
    *,
    mode: str | None = None,
    model: str | None = None,
    top_n: int | None = None,
    content_mode: str | None = None,
    layout: str | None = None,
    min_seconds: float | None = None,
    max_seconds: float | None = None,
    use_captions: bool = True,
    caption_template: str | None = None,
    caption_overrides: dict | None = None,
    force: bool = False,
    log: LogFn = console_log,
    progress=None,
    models: list[str] | None = None,
    cancel_event=None,
) -> dict:
    """Full one-shot pipeline (CLI): analyze then export everything."""
    data = analyze(
        source, mode=mode, model=model, top_n=top_n,
        content_mode=content_mode, layout=layout,
        min_seconds=min_seconds, max_seconds=max_seconds, force=force,
        log=log, progress=progress, models=models, cancel_event=cancel_event,
    )
    # The pool may contain unselected alternates (review-UI material); the
    # one-shot CLI exports only the model's top-N picks.
    clips = [c for c in data["clips"] if c.get("selected", True)]
    if not clips:
        log("No clips selected. Try another video/model or tune prompts/scoring.md.")
        return {"clips": [], "output_dir": None}
    result = export_selected(
        data["src"], data["transcript"], clips,
        use_captions=use_captions, caption_template=caption_template,
        caption_overrides=caption_overrides, force=force,
        log=log, progress=progress, cancel_event=cancel_event,
    )
    if progress:
        progress("done", 1.0)
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="clipforge",
        description="Auto-extract engaging 9:16 captioned clips from long videos.",
    )
    p.add_argument("source", nargs="?", help="local video file path or a URL (e.g. YouTube)")
    p.add_argument("--mode", choices=["cpu", "gpu"], help="override COMPUTE_MODE for this run")
    p.add_argument("--content-mode", dest="content_mode",
                   choices=["auto", "podcast", "gaming"],
                   help="selection strategy: podcast (LLM) or gaming (signals); auto-detects")
    p.add_argument("--layout", choices=["auto", "stacked", "gameplay", "speaker"],
                   help="gaming reframe layout (auto = stacked if a facecam is found)")
    p.add_argument("--model", help="scoring model: a bare id for LM Studio, or "
                                   "provider:id (e.g. openai:gpt-4o-mini). "
                                   "See --list-models")
    p.add_argument("--top-n", type=int, dest="top_n", help="number of clips to produce")
    p.add_argument("--min-seconds", type=float, dest="min_seconds",
                   help="minimum clip length (overrides both podcast and gaming windows)")
    p.add_argument("--max-seconds", type=float, dest="max_seconds",
                   help="maximum clip length (overrides both podcast and gaming windows)")
    p.add_argument("--no-captions", action="store_true", help="skip burned-in captions")
    p.add_argument("--force", action="store_true", help="ignore caches and recompute")
    p.add_argument("--list-models", action="store_true",
                   help="list every selectable scoring model and exit")

    cap_grp = p.add_argument_group("captions")
    cap_grp.add_argument("--caption-template", choices=cap.template_names(),
                         help="caption style preset (default: normal or .env CAPTION_TEMPLATE)")
    cap_grp.add_argument("--caption-font", help="font family override")
    cap_grp.add_argument("--caption-size", type=int, help="font size override")
    cap_grp.add_argument("--caption-position", choices=["bottom", "center", "top"],
                         help="vertical placement override")
    cap_grp.add_argument("--caption-animation",
                         choices=["highlight", "box", "pop", "bounce", "fade", "karaoke", "none"],
                         help="word animation override")
    cap_grp.add_argument("--caption-color", help="highlight colour hex, e.g. #FFD400")
    cap_grp.add_argument("--caption-text-color", help="inactive-word colour hex")
    cap_grp.add_argument("--list-templates", action="store_true",
                         help="list caption templates and exit")
    args = p.parse_args(argv)

    if args.list_templates:
        print("Caption templates:")
        for n in cap.template_names():
            t = cap.TEMPLATES[n]
            print(f"  - {n:8s} (font={t.font}, anim={t.animation})")
        return 0

    caption_overrides = {}
    for flag, key in (
        ("caption_font", "font"), ("caption_size", "font_size"),
        ("caption_position", "position"), ("caption_animation", "animation"),
        ("caption_color", "highlight_color"), ("caption_text_color", "primary_color"),
    ):
        val = getattr(args, flag)
        if val is not None:
            caption_overrides[key] = val

    if args.mode:
        config.set_compute_mode(args.mode)
    if args.model:
        config.set_lm_studio_model(args.model)

    if args.list_models:
        entries = sc.available_models(log=console_log)
        if not entries:
            console_log("No scoring models found. Is LM Studio running?")
            return 1
        print("Scoring models (⭐ recommended, 🖥 local, ☁ cloud):")
        shown = None
        for e in entries:
            if e["provider"] != shown:
                shown = e["provider"]
                print(f"\n  {shown}")
            mark = "⭐" if e["recommended"] else "  "
            where = "🖥" if e["local"] else "☁"
            if e["available"]:
                note = ""
            else:
                pid = e["value"].split(":", 1)[0]
                pv_ = config.PROVIDERS[pid]
                note = ("   (server not running)" if pv_.local
                        else f"   (set {pv_.api_key_env})")
            print(f"    {mark} {where} {e['value']}{note}")
        print("\nPass one with --model, e.g. --model openai:gpt-4o-mini")
        return 0

    if not args.source:
        p.error("the 'source' argument is required (a local video path or a URL)")

    try:
        result = process(
            args.source,
            mode=args.mode, model=args.model, top_n=args.top_n,
            content_mode=args.content_mode, layout=args.layout,
            min_seconds=args.min_seconds, max_seconds=args.max_seconds,
            use_captions=not args.no_captions,
            caption_template=args.caption_template, caption_overrides=caption_overrides,
            force=args.force, log=console_log,
        )
    except KeyboardInterrupt:
        console_log("Interrupted.")
        return 130
    except Exception as e:
        console_log(f"FAILED: {e}")
        return 1

    clips = result.get("clips", [])
    if clips:
        console_log("")
        console_log(f"Done — {len(clips)} clip(s) in {result.get('output_dir')}:")
        for c in clips:
            console_log(f"  #{c['rank']} [score {c['score']}] {c['file']} — {c['title']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
