"""ClipForge Gradio UI.

Wraps the same pipeline as the CLI (main.process). Provides file-upload OR URL
input, a CPU/GPU radio that flips COMPUTE_MODE at runtime, a model dropdown
auto-populated from LM Studio, live per-stage progress + log streaming, a results
gallery with thumbnails/scores/reasons/downloads, and a full **caption studio**:
pick an Opus-style template, customise font/size/position/colours/animation, and
see a live preview before rendering.

The review step shows the top-N picks plus runner-up **alternates** (unticked) in
a two-column card grid: per clip a raw 480p preview, an audio-energy strip, an
editable title, Keep, Start/End, four trim steppers per edge (−5/−1/+1/+5 s, so
each edge both widens and shortens), a live duration line, a 🎬 captioned-preview
button, the model's reason, and the transcript of the window. A toolbar gives
Keep all / Keep none, score↔timeline sorting and a "keeping X of Y · total length"
summary. The "🎯 Clip selection" panel controls clip count, alternates and min/max
clip length before analysis.
"""
from __future__ import annotations

import queue
import threading
import time

import gradio as gr

import config
import main
from utils import Cancelled, mmss
from pipeline import audio as au
from pipeline import score as sc
from pipeline import captions as cap
from pipeline import preview as pv

MAX_SLOTS = 12  # max number of clips shown/editable in the review step
# Trim steps offered per clip edge. Negative moves the edge earlier, positive
# later — so on Start they widen/shorten the lead-in and on End the payoff.
NUDGE_STEPS = (-5.0, -1.0, 1.0, 5.0)

# Set by the Stop button; the pipeline checks it between stages/clips/frames.
_CANCEL = threading.Event()


def request_stop() -> str:
    _CANCEL.set()
    return "⏹ Stopping… (halts at the next step)"

# Map pipeline stages onto an overall 0–100% progress bar (per phase): (base, span)
_ANALYZE_STAGE = {"download": (0, 10), "transcribe": (10, 40), "score": (50, 25), "preview": (75, 25)}
_EXPORT_STAGE = {"export": (0, 100), "done": (100, 0)}

_FONTS = ["Arial", "Arial Black", "Impact", "Comic Sans MS", "Verdana",
          "Georgia", "Tahoma", "Times New Roman", "Montserrat", "Bebas Neue"]
_ANIMATIONS = ["highlight", "box", "pop", "bounce", "fade", "karaoke", "none"]
_PREVIEW_DIR = config.CACHE_DIR / "previews"

# The glass theme is designed for light mode. Force it (Gradio otherwise follows
# the OS, and dark mode renders dark form controls on our light glass).
FORCE_LIGHT_HEAD = (
    "<script>(function(){try{var u=new URL(window.location.href);"
    "if(u.searchParams.get('__theme')!=='light'){u.searchParams.set('__theme','light');"
    "window.location.replace(u.href);}}catch(e){}})();</script>"
)

# Apple "Liquid Glass" styling: vibrant animated mesh behind frosted, blurred
# translucent cards with specular edges and squircle radii.
GLASS_CSS = r"""
/* ---------- base ---------- */
#cf-app, .gradio-container { background: transparent !important;
  max-width: 1200px !important; margin: 0 auto !important; }
gradio-app, body {
  background: linear-gradient(135deg,#d8e2ff 0%,#ecd9ff 48%,#ffd6ea 100%) !important;
  font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","Segoe UI",system-ui,sans-serif !important;
  min-height:100vh;
}
body::before{
  content:"";position:fixed;inset:-25%;z-index:-1;pointer-events:none;
  background:
    radial-gradient(40% 40% at 20% 22%, rgba(70,220,255,0.85), transparent 68%),
    radial-gradient(44% 44% at 82% 16%, rgba(168,110,255,0.82), transparent 68%),
    radial-gradient(48% 48% at 26% 82%, rgba(255,108,170,0.80), transparent 68%),
    radial-gradient(44% 44% at 84% 80%, rgba(86,240,180,0.72), transparent 68%),
    radial-gradient(36% 36% at 55% 50%, rgba(255,214,120,0.45), transparent 70%);
  filter:blur(55px) saturate(160%);
  /* static (no animation): a continuously-animated blurred full-screen layer
     pegs the GPU. The mesh stays vibrant without motion. */
}

/* text */
.gradio-container, .gradio-container label, .gradio-container .prose,
.gradio-container h1,.gradio-container h2,.gradio-container h3,
.gradio-container p, .gradio-container span{ color:#1d1d1f !important; }
/* darken secondary/helper text + recolour Gradio's accent to Apple blue so
   checkboxes, radios and slider fills match the theme (default is orange). */
.gradio-container{ --block-info-text-color:#5c5c66 !important;
  --body-text-color-subdued:#6b6b73 !important;
  --color-accent:#0a84ff !important; --color-accent-soft:rgba(10,132,255,0.18) !important;
  --checkbox-background-color-selected:#0a84ff !important;
  --checkbox-border-color-selected:#0a84ff !important;
  --slider-color:#0a84ff !important; }
.gradio-container input[type=checkbox], .gradio-container input[type=radio]{ accent-color:#0a84ff !important; }

/* hero */
.hero h1{font-size:40px !important;font-weight:700 !important;letter-spacing:-0.02em;margin:4px 0 6px !important;}
.hero p{ color:#5c5c66 !important; font-size:16px !important; }

/* ---------- glass cards ---------- */
/* backdrop-filter lives on ::before, NOT the card itself, so the card does not
   create a stacking context / containing block that hides or mis-positions the
   dropdown menus rendered inside it. */
.glass-card{
  position:relative; background:transparent !important;
  border:1px solid rgba(255,255,255,0.70) !important; border-radius:30px !important;
  box-shadow:0 16px 50px rgba(31,38,135,0.20), inset 0 1px 0 rgba(255,255,255,0.9),
             inset 0 -1px 0 rgba(255,255,255,0.18) !important;
  padding:22px !important;
}
.glass-card::before{
  content:""; position:absolute; inset:0; z-index:-1; border-radius:inherit;
  background:rgba(255,255,255,0.55);
  backdrop-filter:blur(40px) saturate(190%); -webkit-backdrop-filter:blur(40px) saturate(190%);
}
.glass-inner{
  background:rgba(255,255,255,0.32) !important; border:1px solid rgba(255,255,255,0.60) !important;
  border-radius:22px !important; box-shadow:inset 0 1px 0 rgba(255,255,255,0.8) !important;
  padding:6px 14px 14px !important; margin-top:8px;
}
/* let the card glass show through gradio's inner wrappers */
.glass-card .block, .glass-card .form, .glass-card .gr-group, .glass-card .panel,
.glass-inner .block, .glass-inner .form, .glass-card .gap{
  background:transparent !important; border:none !important; box-shadow:none !important; }

/* ---------- fields ---------- */
.gradio-container input[type=text], .gradio-container input[type=number],
.gradio-container textarea, .gradio-container select,
.gradio-container .wrap.svelte-1ipelgc, .gradio-container [data-testid="block-label"]+div input{
  background:rgba(255,255,255,0.62) !important; border:1px solid rgba(255,255,255,0.78) !important;
  border-radius:14px !important; color:#1d1d1f !important;
  box-shadow:inset 0 1px 2px rgba(255,255,255,0.6) !important; }
.gradio-container input::placeholder, .gradio-container textarea::placeholder{ color:#9a9aa2 !important; }
/* colour-picker swatch: Gradio renders a .dialog-button with inline bg colour;
   keep that colour, just size it and give it a visible border (so white shows). */
.gradio-container button.dialog-button{ width:100% !important; height:46px !important;
  border-radius:14px !important; border:1px solid rgba(0,0,0,0.18) !important;
  box-shadow:inset 0 1px 2px rgba(0,0,0,0.08) !important; cursor:pointer; }

/* ---------- buttons ---------- */
.gradio-container button{ border-radius:16px !important; font-weight:600 !important; }
.gradio-container button.primary{
  background:linear-gradient(135deg,#0a84ff,#0066ff) !important; color:#fff !important; border:none !important;
  box-shadow:0 8px 22px rgba(10,132,255,0.45), inset 0 1px 0 rgba(255,255,255,0.45) !important;
  transition:transform .15s ease, box-shadow .15s ease; }
.gradio-container button.primary:hover{ transform:translateY(-2px);
  box-shadow:0 12px 30px rgba(10,132,255,0.55) !important; }
.gradio-container button.secondary,
.gradio-container button:not(.primary):not(.dialog-button){
  background:rgba(255,255,255,0.60) !important; color:#1d1d1f !important;
  border:1px solid rgba(255,255,255,0.78) !important; box-shadow:inset 0 1px 0 rgba(255,255,255,0.8) !important; }

/* ---------- range sliders ---------- */
.gradio-container input[type=range]{ -webkit-appearance:none; appearance:none; height:8px; border-radius:8px;
  background:rgba(120,120,140,0.25) !important; }
.gradio-container input[type=range]::-webkit-slider-thumb{ -webkit-appearance:none; width:22px; height:22px;
  border-radius:50%; background:#fff; box-shadow:0 2px 6px rgba(0,0,0,0.25); cursor:pointer; margin-top:-7px; }

/* dropdown menu (open) — solid + high z-index so it's readable and on top */
.gradio-container ul[role="listbox"], .gradio-container .options{
  z-index:9999 !important; background:#ffffff !important;
  border:1px solid rgba(0,0,0,0.08) !important; border-radius:14px !important;
  box-shadow:0 14px 44px rgba(31,38,135,0.28) !important; }
.gradio-container ul[role="listbox"] li, .gradio-container .options li,
.gradio-container ul[role="listbox"] .item{ color:#1d1d1f !important; background:transparent !important; }
.gradio-container ul[role="listbox"] li:hover, .gradio-container .options li:hover,
.gradio-container ul[role="listbox"] li[aria-selected="true"],
.gradio-container .options li.selected{ background:rgba(10,132,255,0.12) !important; }

/* log (dark glass) */
.logbox textarea{
  background:rgba(20,22,30,0.78) !important; color:#cfeaff !important;
  font-family:ui-monospace,Menlo,Consolas,monospace !important; font-size:12.5px !important;
  border:1px solid rgba(255,255,255,0.18) !important; border-radius:16px !important; }

/* gallery */
.glass-gallery, .glass-gallery .grid-wrap, .glass-gallery .preview{ background:transparent !important; border:none !important; }
.glass-gallery img, .glass-gallery .thumbnail-item{ border-radius:16px !important; }

/* ---------- review clip cards ---------- */
/* each clip is its own frosted card inside the review glass-card */
.clip-card{
  background:rgba(255,255,255,0.45) !important;
  border:1px solid rgba(255,255,255,0.72) !important;
  border-radius:22px !important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,0.85), 0 6px 18px rgba(31,38,135,0.10) !important;
  padding:14px !important; margin:6px !important;
}
.clip-card .block, .clip-card .form, .clip-card .gap{
  background:transparent !important; border:none !important; box-shadow:none !important; }
.clip-card video{ border-radius:14px !important; }
.review-summary p, .review-summary h3{ margin:2px 0 !important; }
/* per-clip audio energy strip: sits flush under the video, no image chrome */
.level-strip, .level-strip .image-container, .level-strip img{
  background:transparent !important; border:none !important; box-shadow:none !important; }
.level-strip img{ width:100% !important; object-fit:fill !important; opacity:0.9; }
.level-strip button{ display:none !important; }   /* download/fullscreen overlays */
/* compact trim rows: 4 small steppers per edge */
.nudge-row{ gap:4px !important; align-items:center !important; margin:2px 0 !important; }
.nudge-row button{ padding:4px 2px !important; font-size:12.5px !important; }
.nudge-label p{ margin:0 !important; font-size:12.5px !important; color:#5c5c66 !important;
  min-width:42px; text-align:right; }

.gradio-container input[type=checkbox]{ accent-color:#0a84ff; }
"""


# ---------------------------------------------------------------------------
# LM Studio model dropdown
# ---------------------------------------------------------------------------
def fetch_models():
    try:
        models = sc.list_models()
    except Exception as e:
        return gr.update(choices=[], value=None), f"⚠️ {e}"
    if not models:
        return gr.update(choices=[], value=None), "⚠️ LM Studio is up but no model is loaded."
    current = config.lm_studio_model()
    value = current if current in models else models[0]
    return gr.update(choices=models, value=value), f"✅ LM Studio: {len(models)} model(s) available."


def on_mode_change(mode: str) -> str:
    config.set_compute_mode(mode)
    enc = "h264_amf (AMD GPU)" if mode == "gpu" else "libx264 (CPU)"
    tx = "whisper.cpp (Vulkan)" if mode == "gpu" else "faster-whisper (CPU)"
    return f"Mode → {mode}: transcribe with {tx}, encode with {enc}."


# ---------------------------------------------------------------------------
# Caption controls <-> CaptionStyle
# ---------------------------------------------------------------------------
def _overrides(font, size, vpos, animation, hl_color, text_color,
               words, upper, bold, outline) -> dict:
    # 'vpos' is the caption's vertical margin from the bottom (px); captions are
    # bottom-anchored, so a larger margin moves them up.
    return {
        "font": font, "font_size": size, "margin_v": vpos,
        "animation": animation, "highlight_color": hl_color,
        "primary_color": text_color, "max_words_per_line": words,
        "uppercase": upper, "bold": bold, "outline": outline,
    }


def style_to_controls(style: cap.CaptionStyle):
    """Return values for the customization controls from a style."""
    return (
        style.font, style.font_size, int(style.margin_v),
        style.animation, style.highlight_color, style.primary_color,
        style.max_words_per_line, style.uppercase, style.bold, int(style.outline),
    )


def on_template_change(name: str):
    return style_to_controls(cap.resolve_style(name))


def preview_caption(template, font, size, vpos, animation, hl_color,
                    text_color, words, upper, bold, outline):
    style = cap.resolve_style(
        template, _overrides(font, size, vpos, animation, hl_color,
                             text_color, words, upper, bold, outline))
    _PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    # Unique filename per render so the browser always reloads the new image
    # (a fixed name would be cached). Clean up the previous ones.
    for old in _PREVIEW_DIR.glob("_ui_preview_*.png"):
        try:
            old.unlink()
        except OSError:
            pass
    out = cap.render_preview(style, str(_PREVIEW_DIR / f"_ui_preview_{int(time.time()*1000)}.png"))
    return out


# ---------------------------------------------------------------------------
# Streaming runners (the pipeline runs in a worker thread; we stream the log)
# ---------------------------------------------------------------------------
def _pct(stage_map, stage, frac):
    base, span = stage_map.get(stage, (0, 0))
    return int(base + span * frac)


def analyze_fn(url, file_path, mode, content_mode, layout, model,
               top_n, alternates, auto_len, min_len, max_len, force):
    """Phase ①: download → transcribe → select clips (+ raw previews). No export.
    Outputs: log, status, progress, clips_state, src_state, transcript_state,
    loudness_state."""
    source = (url or "").strip() or (file_path or None)
    if not source:
        yield "Provide a URL or upload a video file.", "idle", 0, [], None, None, None
        return
    config.set_compute_mode(mode)
    config.set_content_mode(content_mode)
    config.set_layout(layout)
    if model:
        config.set_lm_studio_model(model)
    n_clips = max(1, min(int(top_n) if top_n else config.TOP_N_CLIPS, MAX_SLOTS))
    # Picks + alternates share the fixed review slots, so cap the extras.
    extras = max(0, min(int(alternates or 0), MAX_SLOTS - n_clips))
    _CANCEL.clear()
    q: "queue.Queue" = queue.Queue()
    holder: dict = {}

    def log(m): q.put(("log", str(m)))
    def prog(stage, frac): q.put(("prog", (stage, frac)))

    def worker():
        try:
            holder["data"] = main.analyze(
                source, mode=mode, model=(model or None),
                content_mode=content_mode, layout=layout,
                top_n=n_clips, pool_extra=extras,
                min_seconds=(None if auto_len else float(min_len)),
                max_seconds=(None if auto_len else float(max_len)),
                force=bool(force),
                log=log, progress=prog, models=None, cancel_event=_CANCEL,
                make_previews=True,
            )
        except Exception as e:
            holder["error"] = e
        finally:
            q.put(("done", None))

    threading.Thread(target=worker, daemon=True).start()
    lines: list[str] = []
    out_log, status, pct = "", "starting…", 0
    while True:
        kind, payload = q.get()
        if kind == "log":
            lines.append(payload)
            if len(lines) > 500:  # cap the buffer itself, not just the display
                del lines[: len(lines) - 500]
            out_log = "\n".join(lines)
            yield out_log, status, pct, [], None, None, None
        elif kind == "prog":
            stage, frac = payload
            status = f"{stage} — {int(frac * 100)}%"
            pct = _pct(_ANALYZE_STAGE, stage, frac)
            yield out_log, status, pct, [], None, None, None
        elif kind == "done":
            break

    if "error" in holder:
        err = holder["error"]
        stopped = isinstance(err, Cancelled)
        tag = "⏹ Stopped." if stopped else f"❌ FAILED: {err}"
        yield (out_log + "\n\n" + tag, ("stopped" if stopped else "error"),
               pct, [], None, None, None)
        return

    data = holder.get("data", {}) or {}
    clips = data.get("clips", [])
    n_sel = sum(1 for c in clips if c.get("selected", True))
    n_alt = len(clips) - n_sel
    alt_txt = f" + {n_alt} alternate(s)" if n_alt else ""
    msg = (f"✅ {n_sel} clip(s){alt_txt} found — review & edit below, then export"
           if clips else "No clips found. Try another video/model or tune the prompt.")
    yield (out_log, msg, 100, clips, data.get("src"), data.get("transcript"),
           data.get("loudness"))


def export_fn(src, transcript, clips, use_caps, force, *rest):
    """Phase ②: reframe + caption + encode the kept/edited clips.
    Outputs: log, status, progress, gallery, files, results_md."""
    M = MAX_SLOTS
    keeps, starts, ends, titles = (rest[0:M], rest[M:2 * M],
                                   rest[2 * M:3 * M], rest[3 * M:4 * M])
    (template, font, size, vpos, animation, hl_color, text_color,
     words, upper, bold, outline) = rest[4 * M:4 * M + 11]

    if not src or not clips:
        yield "Run ① Find clips first.", "idle", 0, [], None, ""
        return
    selected = []
    for i, c in enumerate(clips):
        if i < M and keeps[i]:
            cc = dict(c)
            try:
                cc["start"], cc["end"] = float(starts[i]), float(ends[i])
            except (TypeError, ValueError):
                pass
            # The user's edited title wins; it lands in metadata.json + results.
            if titles[i] and str(titles[i]).strip():
                cc["title"] = str(titles[i]).strip()
            selected.append(cc)
    if not selected:
        yield "No clips kept — tick 'Keep' on at least one clip.", "idle", 0, [], None, ""
        return

    overrides = _overrides(font, size, vpos, animation, hl_color, text_color,
                           words, upper, bold, outline)
    _CANCEL.clear()
    q: "queue.Queue" = queue.Queue()
    holder: dict = {}

    def log(m): q.put(("log", str(m)))
    def prog(stage, frac): q.put(("prog", (stage, frac)))

    def worker():
        try:
            holder["result"] = main.export_selected(
                src, transcript, selected, use_captions=bool(use_caps),
                caption_template=template, caption_overrides=overrides,
                force=bool(force), log=log, progress=prog, cancel_event=_CANCEL,
            )
        except Exception as e:
            holder["error"] = e
        finally:
            q.put(("done", None))

    threading.Thread(target=worker, daemon=True).start()
    lines: list[str] = []
    out_log, status, pct = "", f"exporting {len(selected)} clip(s)…", 0
    while True:
        kind, payload = q.get()
        if kind == "log":
            lines.append(payload)
            if len(lines) > 500:  # cap the buffer itself, not just the display
                del lines[: len(lines) - 500]
            out_log = "\n".join(lines)
            yield out_log, status, pct, gr.update(), gr.update(), gr.update()
        elif kind == "prog":
            stage, frac = payload
            status = f"{stage} — {int(frac * 100)}%"
            pct = _pct(_EXPORT_STAGE, stage, frac)
            yield out_log, status, pct, gr.update(), gr.update(), gr.update()
        elif kind == "done":
            break

    if "error" in holder:
        err = holder["error"]
        if isinstance(err, Cancelled):
            yield out_log + "\n\n⏹ Stopped by user.", "stopped", pct, [], None, "_Stopped by user._"
        else:
            yield out_log + f"\n\n❌ FAILED: {err}", "error", pct, [], None, f"**Failed:** {err}"
        return

    result = holder.get("result", {}) or {}
    rclips = result.get("clips", [])
    gallery = [(c["thumbnail_path"], f"#{c['rank']} · {c['score']} · {c['title']}")
               for c in rclips if c.get("thumbnail_path")]
    files = [c["path"] for c in rclips if c.get("path")]
    yield out_log, f"done — exported {len(rclips)} clip(s)", 100, gallery, files, _results_md(rclips)


def _clip_preview(src, start, end):
    """Re-extract the raw cut for a clip after the user changes Start/End."""
    if not src:
        return None
    try:
        return pv.extract_raw_clip(src.path, float(start), float(end), src.fingerprint)
    except Exception:
        return None


def _captioned_preview(src, transcript, start, end, *caption_values):
    """Burn the current caption style into this clip's window (9:16, 480p).

    Lets a template be judged on the real footage instead of the synthetic still in
    the caption studio — the export is the only other way to see it.
    """
    if not src:
        return gr.update(), "Run ① Find clips first."
    template, rest = caption_values[0], caption_values[1:]
    style = cap.resolve_style(template, _overrides(*rest))
    words = (transcript or {}).get("words") or []
    if not words:
        return gr.update(), "No transcript words — nothing to caption."
    try:
        out = pv.extract_captioned_clip(
            src.path, float(start), float(end), src.fingerprint, words, style)
    except Exception as e:
        return gr.update(), f"⚠️ Captioned preview failed: {e}"
    if not out:
        return gr.update(), "No speech in this window — nothing to caption."
    return out, f"🎬 Captioned preview ({style.name}) — 9:16, centre-cropped."


def _dur_md(start, end) -> str:
    """Live time-range + duration line shown under each clip's video."""
    try:
        d = float(end) - float(start)
    except (TypeError, ValueError):
        return ""
    if d <= 0:
        return "⚠️ **End must be after Start**"
    return f"⏱ {mmss(start)} → {mmss(end)} · **{d:.0f}s**"


def _clip_words(transcript, start, end, max_chars: int = 420) -> str:
    """What's said inside [start, end] — helps judge a clip without watching it."""
    words = (transcript or {}).get("words") or []
    toks = [str(w.get("word", "")) for w in cap.words_in_range(words, start, end)]
    text = " ".join(toks).strip()
    if not text:
        return "_(no speech in this window)_"
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + " …"
    return text


def _image_kwargs(**kw) -> dict:
    """Keep only the gr.Image kwargs this Gradio build accepts.

    The energy strip is decorative, so a component flag that a given Gradio version
    doesn't know about must not take the whole UI down at build time.
    """
    import inspect
    try:
        allowed = inspect.signature(gr.Image.__init__).parameters
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return kw
    return {k: v for k, v in kw.items() if k in allowed}


def _strip_image(loudness, src, start, end):
    """Per-clip audio-energy PNG (where the peak sits → which edge to trim)."""
    if loudness is None or src is None:
        return None
    try:
        out = pv.PREVIEW_DIR / f"{src.fingerprint}_{float(start):.1f}_{float(end):.1f}_lvl.png"
        return au.render_strip(loudness, float(start), float(end), str(out))
    except Exception:
        return None


def _summary_line(n_clips: int, kept: int, total_s: float) -> str:
    if not n_clips:
        return ""
    return (f"### Keeping **{kept} / {n_clips}** clips · "
            f"total export length ≈ **{mmss(total_s)}**")


def _summary_from_clips(clips) -> str:
    clips = clips or []
    kept = [c for c in clips if c.get("keep", c.get("selected", True))]
    total = sum(max(0.0, float(c.get("end", 0)) - float(c.get("start", 0)))
                for c in kept)
    return _summary_line(len(clips), len(kept), total)


def selection_summary(clips, *rest):
    """Recompute the keep-count/length summary from the live slot values."""
    M = MAX_SLOTS
    keeps, starts, ends = rest[0:M], rest[M:2 * M], rest[2 * M:3 * M]
    n = min(len(clips or []), M)
    kept, total = 0, 0.0
    for i in range(n):
        if keeps[i]:
            kept += 1
            try:
                total += max(0.0, float(ends[i]) - float(starts[i]))
            except (TypeError, ValueError):
                pass
    return _summary_line(n, kept, total)


def _make_reset(idx):
    def _reset(clips):
        if clips and idx < len(clips):
            c = clips[idx]
            s = round(float(c.get("orig_start", c["start"])), 1)
            e = round(float(c.get("orig_end", c["end"])), 1)
            return s, e, _dur_md(s, e)
        return gr.update(), gr.update(), gr.update()
    return _reset


# Never let a nudge collapse a clip past this (the export needs real footage).
_MIN_CLIP_LEN = 1.0


def _make_nudge(edge: str, delta: float):
    """Move one edge of a clip by ``delta`` seconds and re-cut its preview.

    Negative moves the edge earlier, positive later — so the same four buttons both
    widen and *shorten*, depending on which edge they sit under. Previously only the
    widening direction existed and trimming a clip in meant typing exact numbers.
    The moved edge is clamped to the video and can never cross the other edge.
    """
    def fn(src, start, end):
        try:
            s, e = float(start), float(end)
        except (TypeError, ValueError):
            return gr.update(), gr.update(), gr.update()
        limit = float(getattr(src, "duration", 0.0) or 0.0)
        if edge == "start":
            s = max(0.0, min(s + delta, e - _MIN_CLIP_LEN))
        else:
            e = max(e + delta, s + _MIN_CLIP_LEN)
            if limit:
                e = min(e, limit)
        s, e = round(s, 1), round(e, 1)
        return (s if edge == "start" else e), _dur_md(s, e), _clip_preview(src, s, e)
    return fn


def _set_keeps(value: bool):
    """'Keep all' / 'Keep none' — tick or untick every populated slot."""
    def fn(clips):
        n = len(clips or [])
        return [gr.update(value=bool(value) and i < n) for i in range(MAX_SLOTS)]
    return fn


def _make_slot_refresh(i):
    """Start/End edited by hand → refresh that card's duration + the summary."""
    def fn(clips, *rest):
        M = MAX_SLOTS
        starts, ends = rest[M:2 * M], rest[2 * M:3 * M]
        return _dur_md(starts[i], ends[i]), selection_summary(clips, *rest)
    return fn


def populate_slots(clips, transcript, loudness=None, src=None):
    """Fill the fixed review slots from the analyzed clips. Returns updates for
    [review_section, summary] + per-slot
    [card, header, title, video, keep, start, end, duration, reason, transcript,
    level strip]."""
    clips = clips or []
    out = [gr.update(visible=bool(clips)), _summary_from_clips(clips)]
    for i in range(MAX_SLOTS):
        if i < len(clips):
            c = clips[i]
            s, e = float(c.get("start", 0)), float(c.get("end", 0))
            keep = bool(c.get("keep", c.get("selected", True)))
            tag = "" if c.get("selected", True) else " · 💡 alternate"
            out += [
                gr.update(visible=True),
                gr.update(value=f"### #{i + 1} · 🔥 {c.get('score', 0)}{tag}"),
                gr.update(value=c.get("title", "")),
                gr.update(value=c.get("preview")),
                gr.update(value=keep),
                gr.update(value=round(s, 1)),
                gr.update(value=round(e, 1)),
                gr.update(value=_dur_md(s, e)),
                gr.update(value=f"_{c.get('reason', '')}_"),
                gr.update(value=_clip_words(transcript, s, e)),
                gr.update(value=_strip_image(loudness, src, s, e)),
            ]
        else:
            out += [gr.update(visible=False), gr.update(), gr.update(value=""),
                    gr.update(value=None), gr.update(value=False),
                    gr.update(), gr.update(), gr.update(value=""),
                    gr.update(), gr.update(value=""), gr.update(value=None)]
    return out


def resort_clips(order, clips, transcript, loudness, src, *rest):
    """Re-order the review cards by score or timeline position, carrying over the
    user's current Keep/Title/Start/End edits (videos revert to the analyzed
    preview — hit ▶ Preview to re-cut an edited one)."""
    M = MAX_SLOTS
    keeps, starts, ends, titles = rest[0:M], rest[M:2 * M], rest[2 * M:3 * M], rest[3 * M:4 * M]
    clips = [dict(c) for c in (clips or [])]
    for i, c in enumerate(clips[:M]):
        c["keep"] = bool(keeps[i])
        if titles[i]:
            c["title"] = str(titles[i])
        try:
            c["start"], c["end"] = float(starts[i]), float(ends[i])
        except (TypeError, ValueError):
            pass
    if order == "timeline":
        clips.sort(key=lambda c: float(c.get("start", 0)))
    else:
        clips.sort(key=lambda c: float(c.get("score", 0)), reverse=True)
    return [clips] + populate_slots(clips, transcript, loudness, src)


def _results_md(clips: list[dict]) -> str:
    if not clips:
        return "_No clips produced._"
    rows = ["| # | Score | Title | Length | Why |", "|---|---|---|---|---|"]
    for c in clips:
        reason = (c.get("reason", "") or "").replace("|", "\\|")
        title = (c.get("title", "") or "").replace("|", "\\|")
        rows.append(f"| {c['rank']} | {c['score']} | {title} | {c['duration']:.0f}s | {reason} |")
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
def build_demo() -> "gr.Blocks":
    default_style = cap.resolve_style(config.caption_template())
    d = style_to_controls(default_style)

    with gr.Blocks(title="ClipForge", elem_id="cf-app") as demo:
        gr.Markdown(
            "# 🎬 ClipForge\nLocal, offline Opus-Clips clone — long video → "
            "engaging 9:16 captioned clips. Scoring runs on your local LM Studio.",
            elem_classes=["hero"],
        )
        # Carries the analyze() results between the Find-clips and Export phases.
        clips_state = gr.State([])
        src_state = gr.State(None)
        transcript_state = gr.State(None)
        # Whole-video audio energy, sliced per clip for the review strips.
        loudness_state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1, elem_classes=["glass-card"]):
                url = gr.Textbox(label="Video URL (YouTube, etc.)", placeholder="https://…")
                file_in = gr.File(
                    label="…or upload a video",
                    file_types=[".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"],
                    type="filepath",
                )
                mode = gr.Radio(["cpu", "gpu"], value=config.get_compute_mode(),
                                label="Compute mode",
                                info="gpu = AMD (whisper.cpp Vulkan + h264_amf)")
                with gr.Row():
                    content_mode = gr.Radio(
                        ["auto", "podcast", "gaming"], value=config.get_content_mode(),
                        label="Content type",
                        info="gaming = loud/funny moment detection + facecam layout", scale=3)
                    layout = gr.Dropdown(
                        ["auto", "stacked", "gameplay", "speaker"], value=config.get_layout(),
                        label="Gaming layout", scale=2)
                with gr.Row():
                    model = gr.Dropdown(label="LM Studio model", choices=[], value=None, scale=4)
                    refresh = gr.Button("⟳", scale=1, min_width=40)
                with gr.Row():
                    captions = gr.Checkbox(value=True, label="Burn captions")
                    force = gr.Checkbox(value=False, label="Ignore cache")

                with gr.Accordion("🎯 Clip selection", open=False, elem_classes=["glass-inner"]):
                    top_n = gr.Slider(1, MAX_SLOTS, value=min(config.TOP_N_CLIPS, MAX_SLOTS),
                                      step=1, label="Number of clips")
                    alternates = gr.Slider(
                        0, 6, value=min(config.CANDIDATE_POOL_EXTRA, 6), step=1,
                        label="Extra alternates",
                        info="runner-up moments shown unticked in the review — swap one in if you like it better")
                    auto_len = gr.Checkbox(
                        value=True, label="Auto clip length",
                        info="podcast 25–70 s · gaming 30–90 s — untick to set your own")
                    with gr.Row():
                        min_len = gr.Slider(10, 90, value=int(config.MIN_CLIP_SECONDS),
                                            step=5, label="Min length (s)", interactive=False)
                        max_len = gr.Slider(20, 180, value=int(config.MAX_CLIP_SECONDS),
                                            step=5, label="Max length (s)", interactive=False)

                with gr.Accordion("✏️ Caption studio", open=True, elem_classes=["glass-inner"]):
                    template = gr.Dropdown(
                        cap.template_names(), value=default_style.name,
                        label="Template (Opus-style preset)")
                    with gr.Row():
                        font = gr.Dropdown(_FONTS, value=d[0], allow_custom_value=True, label="Font")
                        animation = gr.Dropdown(_ANIMATIONS, value=d[3], label="Animation")
                    size = gr.Slider(40, 170, value=d[1], step=2, label="Font size")
                    vpos = gr.Slider(0, 1700, value=d[2], step=10,
                                     label="Vertical position (px from bottom — higher = up the frame)")
                    with gr.Row():
                        words = gr.Slider(1, 6, value=d[6], step=1, label="Max words / line")
                        outline = gr.Slider(0, 16, value=d[9], step=1, label="Outline width")
                    with gr.Row():
                        hl_color = gr.ColorPicker(value=d[4], label="Highlight colour")
                        text_color = gr.ColorPicker(value=d[5], label="Text colour")
                    with gr.Row():
                        upper = gr.Checkbox(value=d[7], label="UPPERCASE")
                        bold = gr.Checkbox(value=d[8], label="Bold")
                    preview_btn = gr.Button("👁 Refresh preview")
                    preview_img = gr.Image(label="Live caption preview", height=300)

                with gr.Row():
                    analyze_btn = gr.Button("① Find clips", variant="primary", scale=3)
                    stop_btn = gr.Button("⏹ Stop", variant="stop", scale=1)

            with gr.Column(scale=1, elem_classes=["glass-card"]):
                status = gr.Textbox(label="Status", value="idle", interactive=False)
                progress = gr.Slider(0, 100, value=0, label="Overall progress", interactive=False)
                log = gr.Textbox(label="Log", lines=18, max_lines=18,
                                 interactive=False, autoscroll=True, elem_classes=["logbox"])

        # ---- ② Review: preview raw cuts, trim length, cut clips, then export ----
        clip_rows = []
        with gr.Column(visible=False, elem_classes=["glass-card"]) as review_section:
            gr.Markdown(
                "## ② Review & edit clips\nPreview the **raw cut** (no captions yet). "
                "💡 **Alternates** are runner-up moments — tick **Keep** to swap one in. "
                "Use **⏪ −5s / +5s ⏩** to widen a clip (more lead-in / payoff) or type "
                "exact Start/End. Captions & reframe are applied only on export.")
            summary_md = gr.Markdown(elem_classes=["review-summary"])
            with gr.Row():
                keep_all_btn = gr.Button("✅ Keep all", scale=1)
                keep_none_btn = gr.Button("🚫 Keep none", scale=1)
                sort_order = gr.Radio(["score", "timeline"], value="score",
                                      label="Sort clips by", scale=2)
            for _row in range(0, MAX_SLOTS, 2):
                with gr.Row(equal_height=False):
                    for _col in range(2):
                        with gr.Column(scale=1, visible=False,
                                       elem_classes=["clip-card"]) as _card:
                            _hdr = gr.Markdown()
                            _title = gr.Textbox(label="Title", lines=1,
                                                placeholder="clip title (used in metadata)")
                            _vid = gr.Video(interactive=False, height=240)
                            _strip = gr.Image(**_image_kwargs(
                                show_label=False, height=54, interactive=False,
                                container=False, show_download_button=False,
                                show_fullscreen_button=False,
                                elem_classes=["level-strip"]))
                            _dur = gr.Markdown()
                            with gr.Row():
                                _keep = gr.Checkbox(value=True, label="Keep", scale=1)
                                _start = gr.Number(label="Start (s)", step=0.5, scale=1)
                                _end = gr.Number(label="End (s)", step=0.5, scale=1)
                            # Both edges move both ways: negative = earlier, positive
                            # = later, so these widen AND trim.
                            _snudge, _enudge = [], []
                            with gr.Row(elem_classes=["nudge-row"]):
                                gr.Markdown("**Start**", elem_classes=["nudge-label"])
                                for _d in NUDGE_STEPS:
                                    _snudge.append(gr.Button(f"{_d:+g}s", scale=1,
                                                             min_width=52))
                            with gr.Row(elem_classes=["nudge-row"]):
                                gr.Markdown("**End**", elem_classes=["nudge-label"])
                                for _d in NUDGE_STEPS:
                                    _enudge.append(gr.Button(f"{_d:+g}s", scale=1,
                                                             min_width=52))
                            with gr.Row():
                                _prev = gr.Button("▶ Preview", scale=2)
                                _capprev = gr.Button("🎬 Captions", scale=2)
                                _reset = gr.Button("↺", scale=0, min_width=44)
                            with gr.Accordion("📝 Transcript", open=False):
                                _script = gr.Markdown()
                            _reason = gr.Markdown()
                        clip_rows.append({
                            "card": _card, "hdr": _hdr, "title": _title,
                            "vid": _vid, "strip": _strip, "dur": _dur,
                            "keep": _keep, "start": _start, "end": _end,
                            "snudge": _snudge, "enudge": _enudge,
                            "prev": _prev, "capprev": _capprev, "reset": _reset,
                            "script": _script, "reason": _reason})
            with gr.Row():
                export_btn = gr.Button("② Export kept clips (reframe + captions)",
                                       variant="primary", scale=3)
                stop_btn2 = gr.Button("⏹ Stop", variant="stop", scale=1)

        with gr.Column(elem_classes=["glass-card"]):
            gr.Markdown("## Results")
            gallery = gr.Gallery(label="Clips", columns=4, height="auto",
                                 object_fit="contain", elem_classes=["glass-gallery"])
            results_md = gr.Markdown()
            files = gr.Files(label="Download clips")

        caption_controls = [template, font, size, vpos, animation,
                            hl_color, text_color, words, upper, bold, outline]
        custom_controls = [font, size, vpos, animation, hl_color,
                           text_color, words, upper, bold, outline]

        # Events
        demo.load(fetch_models, outputs=[model, status])
        demo.load(preview_caption, inputs=caption_controls, outputs=preview_img)
        refresh.click(fetch_models, outputs=[model, status])
        mode.change(on_mode_change, inputs=mode, outputs=status)

        # Live caption preview: re-render whenever any caption setting changes.
        # Dropdowns/colours/checkboxes fire on change; sliders fire on release so
        # we don't re-render on every pixel of a drag. queue=False keeps it snappy
        # and independent of the main job queue.
        for _c in (font, animation, hl_color, text_color, upper, bold):
            _c.change(preview_caption, inputs=caption_controls, outputs=preview_img, queue=False)
        for _s in (size, vpos, words, outline):
            _s.release(preview_caption, inputs=caption_controls, outputs=preview_img, queue=False)
        template.change(
            on_template_change, inputs=template, outputs=custom_controls, queue=False
        ).then(preview_caption, inputs=caption_controls, outputs=preview_img, queue=False)
        preview_btn.click(preview_caption, inputs=caption_controls, outputs=preview_img)

        # Custom clip length: the sliders only apply when Auto is unticked.
        auto_len.change(
            lambda v: (gr.update(interactive=not v), gr.update(interactive=not v)),
            inputs=auto_len, outputs=[min_len, max_len], queue=False)

        # Phase ① Find clips → stream log/progress, then populate review slots.
        # populate_slots emits 11 updates per slot — keep this list in the same
        # order or every downstream event lands in the wrong component.
        slot_outputs = [review_section, summary_md]
        for r in clip_rows:
            slot_outputs += [r["card"], r["hdr"], r["title"], r["vid"], r["keep"],
                             r["start"], r["end"], r["dur"], r["reason"],
                             r["script"], r["strip"]]
        analyze_btn.click(
            analyze_fn,
            inputs=[url, file_in, mode, content_mode, layout, model,
                    top_n, alternates, auto_len, min_len, max_len, force],
            outputs=[log, status, progress, clips_state, src_state, transcript_state,
                     loudness_state],
        ).then(populate_slots,
               inputs=[clips_state, transcript_state, loudness_state, src_state],
               outputs=slot_outputs)

        keeps = [r["keep"] for r in clip_rows]
        starts = [r["start"] for r in clip_rows]
        ends = [r["end"] for r in clip_rows]
        titles = [r["title"] for r in clip_rows]
        summary_inputs = [clips_state] + keeps + starts + ends

        # Per-clip: preview/trim/reset the cut; keep duration, strip and summary
        # live. `.input` (not `.change`) on the fields so programmatic refills from
        # populate_slots don't trigger an event cascade.
        for i, r in enumerate(clip_rows):
            bounds = [src_state, r["start"], r["end"]]
            strip_in = [loudness_state, src_state, r["start"], r["end"]]

            def _wire_after_trim(ev):
                """Every bound change refreshes the summary and the energy strip."""
                return ev.then(
                    selection_summary, inputs=summary_inputs,
                    outputs=summary_md, queue=False,
                ).then(_strip_image, inputs=strip_in, outputs=r["strip"], queue=False)

            r["prev"].click(_clip_preview, inputs=bounds, outputs=r["vid"], queue=False)
            r["capprev"].click(
                _captioned_preview,
                inputs=[src_state, transcript_state, r["start"], r["end"]] + caption_controls,
                outputs=[r["vid"], status])
            _wire_after_trim(
                r["reset"].click(_make_reset(i), inputs=[clips_state],
                                 outputs=[r["start"], r["end"], r["dur"]], queue=False)
                .then(_clip_preview, inputs=bounds, outputs=r["vid"], queue=False))
            for _edge, _btns in (("start", r["snudge"]), ("end", r["enudge"])):
                _target = r["start"] if _edge == "start" else r["end"]
                for _delta, _btn in zip(NUDGE_STEPS, _btns):
                    _wire_after_trim(
                        _btn.click(_make_nudge(_edge, _delta), inputs=bounds,
                                   outputs=[_target, r["dur"], r["vid"]], queue=False))
            _refresh = _make_slot_refresh(i)
            _wire_after_trim(
                r["start"].input(_refresh, inputs=summary_inputs,
                                 outputs=[r["dur"], summary_md], queue=False))
            _wire_after_trim(
                r["end"].input(_refresh, inputs=summary_inputs,
                               outputs=[r["dur"], summary_md], queue=False))
            r["keep"].input(selection_summary, inputs=summary_inputs,
                            outputs=summary_md, queue=False)

        # Toolbar: bulk keep/unkeep + re-sort (edits are carried over).
        keep_all_btn.click(_set_keeps(True), inputs=[clips_state],
                           outputs=keeps, queue=False).then(
            selection_summary, inputs=summary_inputs, outputs=summary_md, queue=False)
        keep_none_btn.click(_set_keeps(False), inputs=[clips_state],
                            outputs=keeps, queue=False).then(
            selection_summary, inputs=summary_inputs, outputs=summary_md, queue=False)
        sort_order.input(
            resort_clips,
            inputs=([sort_order, clips_state, transcript_state, loudness_state, src_state]
                    + keeps + starts + ends + titles),
            outputs=[clips_state] + slot_outputs, queue=False)

        # Phase ② Export kept/edited clips (reframe + captions).
        export_inputs = [src_state, transcript_state, clips_state, captions, force]
        export_inputs += keeps + starts + ends + titles
        export_inputs += caption_controls
        export_btn.click(export_fn, inputs=export_inputs,
                         outputs=[log, status, progress, gallery, files, results_md])

        # Stop (queue=False so it fires immediately and the pipeline aborts).
        for _stop in (stop_btn, stop_btn2):
            _stop.click(request_stop, outputs=[status], queue=False)
    return demo


if __name__ == "__main__":
    # Gradio 6 takes css/head on launch() rather than the Blocks constructor.
    build_demo().queue().launch(css=GLASS_CSS, head=FORCE_LIGHT_HEAD)
