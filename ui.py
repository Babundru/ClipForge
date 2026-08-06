"""ClipForge Gradio UI.

Wraps the same pipeline as the CLI (main.process). Provides file-upload OR URL
input, a CPU/GPU radio that flips COMPUTE_MODE at runtime, a model dropdown
auto-populated from LM Studio, live per-stage progress + log streaming, a results
gallery with thumbnails/scores/reasons/downloads, and a full **caption studio**:
pick an Opus-style template, customise font/size/position/colours/animation, and
see a live preview before rendering.

The review step shows the top-N picks plus runner-up **alternates** (unticked) in
a two-column card grid: per clip a raw 480p preview, a **context timeline** showing
the clip inside the surrounding ±N seconds (click it to retime the nearer edge), an
editable title, Keep, Start/End, four trim steppers per edge (−5/−1/+1/+5 s, so
each edge both widens and shortens), a live duration line, ▶ +ctx and 🎬 caption
previews, the model's reason, and the transcript of the window. A toolbar gives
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
import console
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
# The console of the run in flight, so Stop can acknowledge itself immediately
# instead of waiting for the pipeline to reach its next checkpoint.
_ACTIVE: dict = {"console": None}


def request_stop() -> str:
    _CANCEL.set()
    rc = _ACTIVE.get("console")
    if rc is not None:
        rc.note = "⏹ Stopping at the next checkpoint…"
        rc.log("⏹ Stop requested.")
        return rc.render()
    return console.idle_html("⏹ Stopping…")


def _idle(message: str):
    """Console HTML for a one-off status line — unless a run is streaming.

    Every status sink (model probe, mode switch, caption preview) reports through
    the same console as the pipeline. Those handlers can land *mid-run*: the
    page-load provider probe takes seconds whenever a configured cloud provider
    is unreachable, and it was observed blanking a running analyze back to the
    idle card. When a run owns the console, leave it alone.
    """
    rc = _ACTIVE.get("console")
    if rc is not None and rc.state == "running":
        return gr.update()
    return console.idle_html(message)

_FONTS = ["Arial", "Arial Black", "Impact", "Comic Sans MS", "Verdana",
          "Georgia", "Tahoma", "Times New Roman", "Montserrat", "Bebas Neue"]
_ANIMATIONS = ["highlight", "box", "pop", "bounce", "fade", "karaoke", "none"]
_PREVIEW_DIR = config.CACHE_DIR / "previews"

# Gradio will only serve files from the launch cwd, the system temp dir, or an
# explicit allowlist. Review previews and energy strips live under cache/ and
# exported clips under saved_clips/, so declare both: relying on the cwd happening
# to be the project root breaks the review grid (and the results gallery) whenever
# the app is started from anywhere else.
ALLOWED_PATHS = [str(config.CACHE_DIR), str(config.SAVED_DIR)]

# The glass theme is designed for dark mode. Force it (Gradio otherwise follows
# the OS, and light mode renders white form controls on our dark glass).
FORCE_DARK_HEAD = (
    "<script>(function(){try{var u=new URL(window.location.href);"
    "if(u.searchParams.get('__theme')!=='dark'){u.searchParams.set('__theme','dark');"
    "window.location.replace(u.href);}}catch(e){}})();</script>"
)

# Apple "Liquid Glass" styling: vibrant animated mesh behind frosted, blurred
# translucent cards with specular edges and squircle radii.
GLASS_CSS = r"""
/* ---------- base ---------- */
#cf-app, .gradio-container { background: transparent !important;
  max-width: 1280px !important; margin: 0 auto !important; }
gradio-app, body {
  /* Colour mesh as real background layers over the base — a ::before at
     z-index:-1 renders behind the body background and never shows. */
  background:
    radial-gradient(46% 42% at 14% 12%, rgba(0,132,255,0.34), transparent 62%),
    radial-gradient(48% 44% at 88% 8%,  rgba(140,72,255,0.32), transparent 62%),
    radial-gradient(52% 46% at 18% 88%, rgba(255,46,132,0.24), transparent 64%),
    radial-gradient(50% 44% at 92% 86%, rgba(0,220,170,0.20), transparent 64%),
    radial-gradient(40% 36% at 54% 46%, rgba(255,170,60,0.10), transparent 68%),
    #080a10 !important;
  background-attachment:fixed !important;
  font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","Segoe UI",system-ui,sans-serif !important;
  min-height:100vh;
}
/* Faint vignette so the cards read as floating above the mesh. Deliberately
   STATIC: an animated blur/backdrop-filter layer this large pegs the GPU. */
body::after{
  content:"";position:fixed;inset:0;z-index:0;pointer-events:none;
  background:radial-gradient(130% 100% at 50% -10%, rgba(8,10,16,0.00), rgba(8,10,16,0.55) 78%);
}
.gradio-container{ position:relative; z-index:1; }

/* ---------- text ---------- */
.gradio-container, .gradio-container label, .gradio-container .prose,
.gradio-container h1,.gradio-container h2,.gradio-container h3,
.gradio-container p, .gradio-container span, .gradio-container li{
  color:#e9edf7 !important; }
.gradio-container{
  --block-info-text-color:#98a1b5 !important;
  --body-text-color-subdued:#98a1b5 !important;
  --body-text-color:#e9edf7 !important;
  --color-accent:#3b9dff !important; --color-accent-soft:rgba(59,157,255,0.22) !important;
  --checkbox-background-color-selected:#3b9dff !important;
  --checkbox-border-color-selected:#3b9dff !important;
  --checkbox-background-color:rgba(255,255,255,0.08) !important;
  --checkbox-border-color:rgba(255,255,255,0.22) !important;
  --slider-color:#3b9dff !important;
  --border-color-primary:rgba(255,255,255,0.12) !important;
  --background-fill-primary:transparent !important;
  --background-fill-secondary:transparent !important;
  --block-background-fill:transparent !important;
  --panel-background-fill:transparent !important;
  --input-background-fill:rgba(255,255,255,0.07) !important;
}
.gradio-container input[type=checkbox], .gradio-container input[type=radio]{
  accent-color:#3b9dff !important; }

/* hero */
.hero h1{font-size:40px !important;font-weight:700 !important;letter-spacing:-0.02em;
  margin:4px 0 6px !important;
  background:linear-gradient(100deg,#ffffff 10%,#9fd0ff 55%,#c9a6ff 90%);
  -webkit-background-clip:text; background-clip:text;
  -webkit-text-fill-color:transparent; color:transparent !important;}
.hero p{ color:#9aa4ba !important; font-size:15.5px !important; }

/* ---------- glass cards ---------- */
/* backdrop-filter lives on ::before, NOT the card itself, so the card does not
   create a stacking context / containing block that hides or mis-positions the
   dropdown menus rendered inside it. */
.glass-card{
  position:relative; background:transparent !important;
  border:1px solid rgba(255,255,255,0.13) !important; border-radius:26px !important;
  box-shadow:0 20px 60px rgba(0,0,0,0.55), inset 0 1px 0 rgba(255,255,255,0.14),
             inset 0 -1px 0 rgba(255,255,255,0.04) !important;
  padding:22px !important;
}
.glass-card::before{
  content:""; position:absolute; inset:0; z-index:-1; border-radius:inherit;
  background:linear-gradient(160deg, rgba(30,36,54,0.78), rgba(14,17,26,0.72));
  backdrop-filter:blur(40px) saturate(150%); -webkit-backdrop-filter:blur(40px) saturate(150%);
}
.glass-inner{
  background:rgba(255,255,255,0.045) !important;
  border:1px solid rgba(255,255,255,0.10) !important;
  border-radius:18px !important; box-shadow:inset 0 1px 0 rgba(255,255,255,0.08) !important;
  padding:6px 14px 14px !important; margin-top:10px;
}
/* let the card glass show through gradio's inner wrappers */
.glass-card .block, .glass-card .form, .glass-card .gr-group, .glass-card .panel,
.glass-inner .block, .glass-inner .form, .glass-card .gap{
  background:transparent !important; border:none !important; box-shadow:none !important; }

/* ---------- fields ---------- */
.gradio-container input[type=text], .gradio-container input[type=number],
.gradio-container input[type=password], .gradio-container textarea,
.gradio-container select, .gradio-container .wrap.svelte-1ipelgc,
.gradio-container [data-testid="block-label"]+div input{
  background:rgba(255,255,255,0.07) !important;
  border:1px solid rgba(255,255,255,0.14) !important;
  border-radius:13px !important; color:#e9edf7 !important;
  box-shadow:inset 0 1px 2px rgba(0,0,0,0.30) !important; }
.gradio-container input:focus, .gradio-container textarea:focus{
  border-color:rgba(59,157,255,0.75) !important;
  box-shadow:0 0 0 3px rgba(59,157,255,0.20) !important; outline:none !important; }
.gradio-container input::placeholder, .gradio-container textarea::placeholder{
  color:#6b7488 !important; }
/* upload dropzone */
.gradio-container .file-preview, .gradio-container [data-testid="block-label"],
.gradio-container .upload-container, .gradio-container .wrap.center{
  background:transparent !important; color:#c3cadb !important; }
.gradio-container .upload-container .wrap, .gradio-container .dropzone{
  border:1.5px dashed rgba(255,255,255,0.20) !important; border-radius:16px !important;
  background:rgba(255,255,255,0.035) !important; }
/* colour-picker swatch: Gradio renders a .dialog-button with inline bg colour;
   keep that colour, just size it and give it a visible border. */
.gradio-container button.dialog-button{ width:100% !important; height:44px !important;
  border-radius:13px !important; border:1px solid rgba(255,255,255,0.28) !important;
  box-shadow:inset 0 1px 2px rgba(0,0,0,0.25) !important; cursor:pointer; }

/* ---------- buttons ---------- */
.gradio-container button{ border-radius:14px !important; font-weight:600 !important; }
.gradio-container button.primary{
  background:linear-gradient(135deg,#3b9dff,#0a63e8) !important; color:#fff !important;
  border:none !important;
  box-shadow:0 10px 26px rgba(10,99,232,0.45), inset 0 1px 0 rgba(255,255,255,0.30) !important;
  transition:transform .15s ease, box-shadow .15s ease; }
.gradio-container button.primary:hover{ transform:translateY(-2px);
  box-shadow:0 14px 34px rgba(10,99,232,0.60) !important; }
.gradio-container button.stop{
  background:linear-gradient(135deg,#ff5f57,#d32f2f) !important; color:#fff !important;
  border:none !important; box-shadow:0 8px 22px rgba(211,47,47,0.40) !important; }
.gradio-container button.secondary,
.gradio-container button:not(.primary):not(.stop):not(.dialog-button){
  background:rgba(255,255,255,0.08) !important; color:#e9edf7 !important;
  border:1px solid rgba(255,255,255,0.14) !important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,0.08) !important; }
.gradio-container button:not(.primary):not(.stop):not(.dialog-button):hover{
  background:rgba(255,255,255,0.15) !important; }

/* ---------- radios / checkboxes as pills ---------- */
.gradio-container [data-testid="radio-group"] label,
.gradio-container .gr-check-radio, .gradio-container fieldset label{
  background:rgba(255,255,255,0.06) !important;
  border:1px solid rgba(255,255,255,0.12) !important;
  border-radius:12px !important; color:#dfe5f2 !important; }

/* ---------- range sliders ---------- */
.gradio-container input[type=range]{ -webkit-appearance:none; appearance:none;
  height:6px; border-radius:8px; background:rgba(255,255,255,0.14) !important; }
.gradio-container input[type=range]::-webkit-slider-thumb{ -webkit-appearance:none;
  width:20px; height:20px; border-radius:50%; background:#fff;
  box-shadow:0 2px 8px rgba(0,0,0,0.55); cursor:pointer; margin-top:-7px; }

/* dropdown menu (open) — solid dark + high z-index so it reads and sits on top */
.gradio-container ul[role="listbox"], .gradio-container .options{
  z-index:9999 !important; background:#161b28 !important;
  border:1px solid rgba(255,255,255,0.14) !important; border-radius:13px !important;
  box-shadow:0 18px 52px rgba(0,0,0,0.70) !important; }
.gradio-container ul[role="listbox"] li, .gradio-container .options li,
.gradio-container ul[role="listbox"] .item{ color:#e9edf7 !important;
  background:transparent !important; }
.gradio-container ul[role="listbox"] li:hover, .gradio-container .options li:hover,
.gradio-container ul[role="listbox"] li[aria-selected="true"],
.gradio-container .options li.selected{ background:rgba(59,157,255,0.26) !important; }

/* Run console: the gr.HTML wrapper must contribute NO chrome of its own — the
   console draws its own card (see console.CONSOLE_CSS, appended below), and a
   second Gradio border around it reads as a box in a box. */
.run-console{
  background:transparent !important; border:none !important;
  box-shadow:none !important; padding:0 !important; overflow:visible !important; }
/* `:not(.cf-console)` matters: Gradio renders the HTML string as a DIRECT child
   here, so a blanket `> div` reset paints out the console's own background. */
.run-console > div:not(.cf-console){ background:transparent !important;
  border:none !important; padding:0 !important; }

/* Gradio's own footer is noise inside the desktop window */
footer, .gradio-container footer{ display:none !important; }

/* gallery */
.glass-gallery, .glass-gallery .grid-wrap, .glass-gallery .preview{
  background:transparent !important; border:none !important; }
.glass-gallery img, .glass-gallery .thumbnail-item{ border-radius:14px !important; }

/* ---------- review clip cards ---------- */
.clip-card{
  background:rgba(255,255,255,0.05) !important;
  border:1px solid rgba(255,255,255,0.11) !important;
  border-radius:20px !important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,0.10), 0 10px 26px rgba(0,0,0,0.40) !important;
  padding:14px !important; margin:6px !important;
}
.clip-card .block, .clip-card .form, .clip-card .gap{
  background:transparent !important; border:none !important; box-shadow:none !important; }
.clip-card video{ border-radius:12px !important; background:#05070c !important; }
.review-summary p, .review-summary h3{ margin:2px 0 !important; }
/* per-clip context timeline: flush under the video, no component chrome, and
   clickable (the cursor has to say so — clicking retimes the nearest edge). */
.level-strip{ background:transparent !important; border:none !important;
  box-shadow:none !important; margin:4px 0 2px !important; padding:0 !important;
  min-height:0 !important; line-height:0; }
.level-strip img{ display:block; width:100% !important; height:auto !important;
  max-height:78px; object-fit:fill !important; border-radius:8px;
  cursor:crosshair; }
/* Hide only Gradio's image toolbar (download / fullscreen) — NOT every button:
   the image itself is wrapped in one, so `.level-strip button {display:none}`
   hides the timeline entirely. */
.level-strip .icon-buttons, .level-strip .top-panel, .level-strip .download-link{
  display:none !important; }
.level-strip button{ display:block !important; width:100% !important;
  padding:0 !important; margin:0 !important; background:transparent !important;
  border:none !important; box-shadow:none !important; cursor:crosshair; }
.level-strip .image-container, .level-strip .image-frame{
  background:transparent !important; border:none !important;
  min-height:0 !important; padding:0 !important; }
/* compact trim rows: 4 small steppers per edge */
.nudge-row{ gap:4px !important; align-items:center !important; margin:2px 0 !important; }
.nudge-row button{ padding:4px 2px !important; font-size:12.5px !important; }
.nudge-label p{ margin:0 !important; font-size:12.5px !important; color:#98a1b5 !important;
  min-width:42px; text-align:right; }
""" + console.CONSOLE_CSS


# ---------------------------------------------------------------------------
# LM Studio model dropdown
# ---------------------------------------------------------------------------
def _model_choices() -> tuple:
    """Build the scoring-model menu: (choices, default_value, status line).

    Every configured provider is probed live, so the menu lists what can actually
    be used right now. Recommended picks are starred and sorted first; a provider
    with no API key still shows its suggestions, greyed with the variable to set,
    so it's obvious what is missing rather than the option simply not existing.
    """
    entries = sc.available_models()
    choices, first_local = [], None
    n_ok = n_cloud = 0
    for e in entries:
        star = "⭐ " if e["recommended"] else ""
        where = "🖥" if e["local"] else "☁"
        if e["available"]:
            n_ok += 1
            label = f"{star}{where} {e['label']}  ·  {e['provider']}"
            # Only ever auto-select a LOCAL model. Defaulting to a reachable cloud
            # one just because no local server is up would quietly start sending
            # transcripts off the machine — that has to be a deliberate pick.
            if e["local"] and first_local is None:
                first_local = e["value"]
            if not e["local"]:
                n_cloud += 1
        else:
            pid = e["value"].split(":", 1)[0]
            pv_ = config.PROVIDERS[pid]
            need = "server not running" if pv_.local else f"set {pv_.api_key_env}"
            label = f"{star}{where} {e['label']}  ·  {e['provider']} ({need})"
        choices.append((label, e["value"]))

    current = config.lm_studio_model()
    values = [v for _l, v in choices]
    if current:
        pid, mid = config.split_model(current)
        current = f"{pid}:{mid}"
    # An explicit earlier choice wins; otherwise fall back to a local model only.
    value = current if current in values else first_local
    if not choices:
        return [], None, "⚠️ No scoring models found. Is LM Studio running?"
    if n_ok == 0:
        status = "⚠️ No model reachable — start LM Studio/Ollama, or set an API key."
    elif first_local is None:
        status = (f"⚠️ No local model running. {n_cloud} ☁ cloud model(s) are "
                  f"available — picking one sends transcript text off this machine.")
    else:
        status = f"✅ {n_ok} model(s) ready"
    return choices, value, status


def fetch_models():
    choices, value, status = _model_choices()
    return gr.update(choices=choices, value=value), _idle(status)


def on_model_change(spec: str) -> str:
    """Remember the pick, and say plainly when it stops being a local-only run."""
    if not spec:
        return gr.update()      # don't clobber whatever fetch_models just reported
    config.set_lm_studio_model(spec)
    pid, mid = config.split_model(spec)
    provider = config.PROVIDERS.get(pid)
    if provider and not provider.local:
        return _idle(
            f"☁ Using {provider.label} · {mid} — transcript text will be sent to "
            f"{provider.label}. Pick a 🖥 local model to keep everything local.")
    return _idle(
        f"🖥 Using {provider.label if provider else pid} · {mid} — stays on this machine.")


def on_mode_change(mode: str) -> str:
    config.set_compute_mode(mode)
    enc = "h264_amf (AMD GPU)" if mode == "gpu" else "libx264 (CPU)"
    tx = "whisper.cpp (Vulkan)" if mode == "gpu" else "faster-whisper (CPU)"
    return _idle(f"Mode → {mode}: transcribe with {tx}, encode with {enc}.")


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
    try:
        out = cap.render_preview(
            style, str(_PREVIEW_DIR / f"_ui_preview_{int(time.time()*1000)}.png"))
    except Exception:
        return None      # ffmpeg unavailable: show nothing, not a traceback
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
    Outputs: console html, clips_state, src_state, transcript_state, loudness_state."""
    source = (url or "").strip() or (file_path or None)
    if not source:
        yield console.idle_html("Provide a URL or upload a video file."), [], None, None, None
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
    rc = console.RunConsole("analyze")
    _ACTIVE["console"] = rc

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
    yield rc.render(), [], None, None, None
    last = 0.0
    while True:
        kind, payload = q.get()
        if kind == "log":
            rc.log(payload)
        elif kind == "prog":
            rc.progress(*payload)
        elif kind == "done":
            break
        # Re-rendering on every single line is wasted work when ffmpeg is chatty;
        # a few frames a second reads as live and costs a fraction of the effort.
        now = time.monotonic()
        if now - last >= 0.2:
            last = now
            yield rc.render(), [], None, None, None

    _ACTIVE["console"] = None
    if "error" in holder:
        err = holder["error"]
        stopped = isinstance(err, Cancelled)
        rc.finish("stopped" if stopped else "error",
                  "Stopped by user." if stopped else str(err))
        yield rc.render(), [], None, None, None
        return

    data = holder.get("data", {}) or {}
    clips = data.get("clips", [])
    n_sel = sum(1 for c in clips if c.get("selected", True))
    n_alt = len(clips) - n_sel
    if clips:
        note = (f"{n_sel} clip(s)" + (f" + {n_alt} alternate(s)" if n_alt else "")
                + " — review & edit below, then export")
    else:
        note = "No clips found. Try another video/model or tune the prompt."
    rc.finish("done", note)
    yield (rc.render(), clips, data.get("src"), data.get("transcript"),
           data.get("loudness"))


def export_fn(src, transcript, clips, use_caps, force, *rest):
    """Phase ②: reframe + caption + encode the kept/edited clips.
    Outputs: console html, gallery, files, results_md, results_section."""
    M = MAX_SLOTS
    keeps, starts, ends, titles = (rest[0:M], rest[M:2 * M],
                                   rest[2 * M:3 * M], rest[3 * M:4 * M])
    (template, font, size, vpos, animation, hl_color, text_color,
     words, upper, bold, outline) = rest[4 * M:4 * M + 11]

    if not src or not clips:
        yield console.idle_html("Run ① Find clips first."), [], None, "", gr.update()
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
        yield (console.idle_html("No clips kept — tick 'Keep' on at least one."),
               [], None, "", gr.update())
        return

    overrides = _overrides(font, size, vpos, animation, hl_color, text_color,
                           words, upper, bold, outline)
    _CANCEL.clear()
    q: "queue.Queue" = queue.Queue()
    holder: dict = {}
    rc = console.RunConsole("export")
    _ACTIVE["console"] = rc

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
    rc.log(f"Exporting {len(selected)} clip(s)…")
    yield rc.render(), gr.update(), gr.update(), gr.update(), gr.update()
    last = 0.0
    while True:
        kind, payload = q.get()
        if kind == "log":
            rc.log(payload)
        elif kind == "prog":
            rc.progress(*payload)
        elif kind == "done":
            break
        now = time.monotonic()
        if now - last >= 0.2:
            last = now
            yield rc.render(), gr.update(), gr.update(), gr.update(), gr.update()

    _ACTIVE["console"] = None
    if "error" in holder:
        err = holder["error"]
        stopped = isinstance(err, Cancelled)
        rc.finish("stopped" if stopped else "error",
                  "Stopped by user." if stopped else str(err))
        yield (rc.render(), [], None,
               "_Stopped._" if stopped else f"**Failed:** {err}", gr.update())
        return

    result = holder.get("result", {}) or {}
    rclips = result.get("clips", [])
    gallery = [(c["thumbnail_path"], f"#{c['rank']} · {c['score']} · {c['title']}")
               for c in rclips if c.get("thumbnail_path")]
    files = [c["path"] for c in rclips if c.get("path")]
    rc.finish("done", f"{len(rclips)} clip(s) exported → {result.get('output_dir')}")
    yield (rc.render(), gallery, files, _results_md(rclips),
           gr.update(visible=True))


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
        return gr.update(), _idle("Run ① Find clips first.")
    template, rest = caption_values[0], caption_values[1:]
    style = cap.resolve_style(template, _overrides(*rest))
    words = (transcript or {}).get("words") or []
    if not words:
        return gr.update(), _idle("No transcript words — nothing to caption.")
    try:
        out = pv.extract_captioned_clip(
            src.path, float(start), float(end), src.fingerprint, words, style)
    except Exception as e:
        return gr.update(), _idle(f"⚠️ Captioned preview failed: {e}")
    if not out:
        return gr.update(), _idle("No speech in this window — nothing to caption.")
    return out, _idle(
        f"🎬 Captioned preview ({style.name}) — 9:16, centre-cropped.")


def _dur_md(start, end) -> str:
    """Live time-range + duration line shown under each clip's video."""
    try:
        d = float(end) - float(start)
    except (TypeError, ValueError):
        return ""
    if d <= 0:
        return "⚠️ **End must be after Start**"
    return f"⏱ {mmss(start)} → {mmss(end)} · **{d:.0f}s**"


def _clip_words(transcript, start, end, max_chars: int = 420, index=None) -> str:
    """What's said inside [start, end] — helps judge a clip without watching it."""
    words = (transcript or {}).get("words") or []
    toks = [str(w.get("word", "")) for w in cap.words_in_range(words, start, end, index)]
    text = " ".join(toks).strip()
    if not text:
        return "_(no speech in this window)_"
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + " …"
    return text


def _timeline_image(loudness, transcript, src, start, end, pad, index=None):
    """The clip drawn inside its surrounding context — see audio.render_timeline.

    Handed to a ``gr.Image`` as an ndarray so the component can report clicks
    (`.select`) for retiming, and so Gradio serialises it itself rather than
    serving a file out of ``cache/`` (which needs `allowed_paths` and silently
    renders nothing when it isn't set).
    """
    try:
        return au.render_timeline(
            loudness, float(start), float(end),
            pad=float(pad or 0.0),
            duration=float(getattr(src, "duration", 0.0) or 0.0),
            words=(transcript or {}).get("words") or None,
            word_index=index,
        )
    except Exception:
        return None      # a decoration: never take the review grid down with it


def _redraw_timelines(clips, transcript, loudness, src, pad, *rest):
    """Re-render every populated slot's timeline after the context window changes.

    Reads the *live* Start/End boxes rather than `clips`, so timelines redrawn at a
    new zoom still reflect edits the user has made since the analysis.
    """
    M = MAX_SLOTS
    starts, ends = rest[0:M], rest[M:2 * M]
    n = min(len(clips or []), M)
    w_index = cap.build_word_index((transcript or {}).get("words") or [])
    out = []
    for i in range(M):
        if i < n:
            out.append(_timeline_image(loudness, transcript, src,
                                       starts[i], ends[i], pad, index=w_index))
        else:
            out.append(None)
    return out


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


def _apply_edge(edge: str, value: float, s: float, e: float, src) -> tuple:
    """Move one edge to ``value``, clamped to the video and to the other edge.

    Shared by the ±s steppers and by clicking the timeline, so the two can't drift
    apart on what a legal clip is: never before 0, never past the video's end,
    never within `_MIN_CLIP_LEN` of the opposite edge.
    """
    limit = float(getattr(src, "duration", 0.0) or 0.0)
    if edge == "start":
        s = max(0.0, min(float(value), e - _MIN_CLIP_LEN))
    else:
        e = max(float(value), s + _MIN_CLIP_LEN)
        if limit:
            e = min(e, limit)
    return round(s, 1), round(e, 1)


def _make_nudge(edge: str, delta: float):
    """Move one edge of a clip by ``delta`` seconds and re-cut its preview.

    Negative moves the edge earlier, positive later — so the same four buttons both
    widen and *shorten*, depending on which edge they sit under. Previously only the
    widening direction existed and trimming a clip in meant typing exact numbers.
    """
    def fn(src, start, end):
        try:
            s, e = float(start), float(end)
        except (TypeError, ValueError):
            return gr.update(), gr.update(), gr.update()
        s, e = _apply_edge(edge, (s if edge == "start" else e) + delta, s, e, src)
        return (s if edge == "start" else e), _dur_md(s, e), _clip_preview(src, s, e)
    return fn


def _timeline_click(evt: "gr.SelectData", src, loudness, transcript, pad, start, end):
    """Click the timeline to retime whichever clip edge is nearer to that point.

    A single click can't say *which* edge you meant, so it moves the closer one —
    which is what you want in practice: you click near the front to change where the
    clip opens, near the back to change where it ends. No mode to remember.

    ``evt.index`` is (x, y) in the image's own pixels, and the x → time mapping is
    the exact inverse of the one the renderer drew with (audio.timeline_time_at),
    so the click lands where it looks like it should.
    """
    try:
        s, e = float(start), float(end)
        x = int(evt.index[0])
    except (TypeError, ValueError, IndexError):
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()

    duration = float(getattr(src, "duration", 0.0) or 0.0)
    w0, w1 = au.timeline_window(s, e, float(pad or 0.0), duration)
    t = au.timeline_time_at(x, au.TIMELINE_WIDTH, w0, w1)
    edge = "start" if abs(t - s) <= abs(t - e) else "end"
    s, e = _apply_edge(edge, t, s, e, src)
    return (s, e, _dur_md(s, e),
            _timeline_image(loudness, transcript, src, s, e, pad),
            _clip_preview(src, s, e))


def _context_preview(src, start, end, pad):
    """Play the padded window — the clip plus the lead-in and tail around it.

    Reuses the ordinary preview cutter with wider bounds, so it is cached by those
    bounds like any other preview and needs no new pipeline code.
    """
    if not src:
        return gr.update()
    duration = float(getattr(src, "duration", 0.0) or 0.0)
    try:
        w0, w1 = au.timeline_window(float(start), float(end), float(pad or 0.0), duration)
    except (TypeError, ValueError):
        return gr.update()
    return _clip_preview(src, w0, w1)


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


def populate_slots(clips, transcript, loudness=None, src=None, pad=None):
    """Fill the fixed review slots from the analyzed clips. Returns updates for
    [review_section, summary] + per-slot
    [card, header, title, video, keep, start, end, duration, reason, transcript,
    context timeline]."""
    clips = clips or []
    pad = config.CLIP_CONTEXT_SECONDS if pad is None else pad
    # One word index for all 12 slots: each slot slices the same transcript twice
    # (its transcript excerpt and its timeline's speech row).
    w_index = cap.build_word_index((transcript or {}).get("words") or [])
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
                gr.update(value=_clip_words(transcript, s, e, index=w_index)),
                gr.update(value=_timeline_image(loudness, transcript, src, s, e, pad,
                                                index=w_index)),
            ]
        else:
            # The last entry is the timeline, now a gr.Image: it must be cleared
            # with None, not "". Gradio reads a string as a file path, and the
            # empty one resolves to the cwd — which raises IsADirectoryError and
            # takes the whole slot refresh down with it.
            out += [gr.update(visible=False), gr.update(), gr.update(value=""),
                    gr.update(value=None), gr.update(value=False),
                    gr.update(), gr.update(), gr.update(value=""),
                    gr.update(), gr.update(value=""), gr.update(value=None)]
    return out


def resort_clips(order, clips, transcript, loudness, src, pad, *rest):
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
    return [clips] + populate_slots(clips, transcript, loudness, src, pad)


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
                content_mode = gr.Radio(
                    ["auto", "podcast", "gaming"], value=config.get_content_mode(),
                    label="Content type",
                    info="gaming = loud/funny moment detection + facecam layout")
                with gr.Row(equal_height=True):
                    layout = gr.Dropdown(
                        ["auto", "stacked", "gameplay", "speaker"], value=config.get_layout(),
                        label="Gaming layout", scale=2, min_width=90)
                    model = gr.Dropdown(
                        label="Scoring model", choices=[], value=None,
                        scale=3, min_width=110,
                        info="⭐ recommended · 🖥 local · ☁ cloud (sends transcript)")
                    refresh = gr.Button("⟳", scale=0, min_width=44)
                with gr.Row():
                    captions = gr.Checkbox(value=True, label="Burn captions")
                    force = gr.Checkbox(value=False, label="Ignore cache")

                with gr.Row():
                    analyze_btn = gr.Button("① Find clips", variant="primary", scale=3)
                    stop_btn = gr.Button("⏹ Stop", variant="stop", scale=1)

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
                                            step=5, label="Min (s)", interactive=False)
                        max_len = gr.Slider(20, 180, value=int(config.MAX_CLIP_SECONDS),
                                            step=5, label="Max (s)", interactive=False)

                with gr.Accordion("✏️ Caption studio", open=False, elem_classes=["glass-inner"]):
                    template = gr.Dropdown(
                        cap.template_names(), value=default_style.name,
                        label="Template (Opus-style preset)")
                    with gr.Row():
                        font = gr.Dropdown(_FONTS, value=d[0], allow_custom_value=True, label="Font")
                        animation = gr.Dropdown(_ANIMATIONS, value=d[3], label="Animation")
                    size = gr.Slider(40, 170, value=d[1], step=2, label="Font size")
                    vpos = gr.Slider(0, 1700, value=d[2], step=10,
                                     label="Vertical position (px from bottom)")
                    with gr.Row():
                        words = gr.Slider(1, 6, value=d[6], step=1, label="Words / line")
                        outline = gr.Slider(0, 16, value=d[9], step=1, label="Outline")
                    with gr.Row():
                        hl_color = gr.ColorPicker(value=d[4], label="Highlight colour")
                        text_color = gr.ColorPicker(value=d[5], label="Text colour")
                    with gr.Row():
                        upper = gr.Checkbox(value=d[7], label="UPPERCASE")
                        bold = gr.Checkbox(value=d[8], label="Bold")
                    preview_btn = gr.Button("👁 Refresh preview")
                    preview_img = gr.Image(label="Live caption preview", height=300)

            with gr.Column(scale=1, elem_classes=["glass-card"]):
                # One live console instead of a status line, a fake progress
                # slider and an undifferentiated log box (see console.py).
                console_html = gr.HTML(console.idle_html(),
                                       elem_classes=["run-console"])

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
                context_s = gr.Slider(
                    0, 120, value=config.CLIP_CONTEXT_SECONDS, step=5, scale=2,
                    label="Timeline context ± (s)",
                    info="how much either side of each clip the timeline shows")
            for _row in range(0, MAX_SLOTS, 2):
                with gr.Row(equal_height=False):
                    for _col in range(2):
                        with gr.Column(scale=1, visible=False,
                                       elem_classes=["clip-card"]) as _card:
                            _hdr = gr.Markdown()
                            _title = gr.Textbox(label="Title", lines=1,
                                                placeholder="clip title (used in metadata)")
                            _vid = gr.Video(interactive=False, height=240)
                            # A real Image (not HTML) so clicks can retime an
                            # edge; fed an ndarray, so nothing is served off disk.
                            _strip = gr.Image(
                                show_label=False, interactive=False,
                                container=False, elem_classes=["level-strip"])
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
                            # Two rows of two: four buttons on one row wraps the
                            # last one onto a line of its own in a narrow card.
                            with gr.Row():
                                _prev = gr.Button("▶ Clip", scale=1, min_width=80)
                                _ctxprev = gr.Button("▶ +context", scale=1, min_width=80)
                            with gr.Row():
                                _capprev = gr.Button("🎬 Captions", scale=1, min_width=80)
                                _reset = gr.Button("↺ Reset", scale=1, min_width=80)
                            with gr.Accordion("📝 Transcript", open=False):
                                _script = gr.Markdown()
                            _reason = gr.Markdown()
                        clip_rows.append({
                            "card": _card, "hdr": _hdr, "title": _title,
                            "vid": _vid, "strip": _strip, "dur": _dur,
                            "keep": _keep, "start": _start, "end": _end,
                            "snudge": _snudge, "enudge": _enudge,
                            "prev": _prev, "ctxprev": _ctxprev,
                            "capprev": _capprev, "reset": _reset,
                            "script": _script, "reason": _reason})
            with gr.Row():
                export_btn = gr.Button("② Export kept clips (reframe + captions)",
                                       variant="primary", scale=3)
                stop_btn2 = gr.Button("⏹ Stop", variant="stop", scale=1)

        with gr.Column(visible=False, elem_classes=["glass-card"]) as results_section:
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
        demo.load(fetch_models, outputs=[model, console_html])
        demo.load(preview_caption, inputs=caption_controls, outputs=preview_img)
        refresh.click(fetch_models, outputs=[model, console_html])
        # `.input` (not `.change`): fetch_models refills this dropdown
        # programmatically, and .change would fire then too, clobbering the
        # status line it had just written.
        model.input(on_model_change, inputs=model, outputs=console_html, queue=False)
        mode.change(on_mode_change, inputs=mode, outputs=console_html)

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
            outputs=[console_html, clips_state, src_state, transcript_state,
                     loudness_state],
        ).then(populate_slots,
               inputs=[clips_state, transcript_state, loudness_state, src_state,
                       context_s],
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
            tl_in = [loudness_state, transcript_state, src_state,
                     r["start"], r["end"], context_s]

            def _wire_after_trim(ev):
                """Every bound change refreshes the summary and the timeline."""
                return ev.then(
                    selection_summary, inputs=summary_inputs,
                    outputs=summary_md, queue=False,
                ).then(_timeline_image, inputs=tl_in, outputs=r["strip"], queue=False)

            r["prev"].click(_clip_preview, inputs=bounds, outputs=r["vid"], queue=False)
            # Clicking the timeline retimes whichever edge is nearer. It emits both
            # bounds, so it goes through the same summary/timeline refresh as a trim.
            _wire_after_trim(r["strip"].select(
                _timeline_click,
                inputs=[src_state, loudness_state, transcript_state, context_s,
                        r["start"], r["end"]],
                outputs=[r["start"], r["end"], r["dur"], r["strip"], r["vid"]],
                queue=False))
            r["ctxprev"].click(
                _context_preview,
                inputs=[src_state, r["start"], r["end"], context_s],
                outputs=r["vid"], queue=False)
            r["capprev"].click(
                _captioned_preview,
                inputs=[src_state, transcript_state, r["start"], r["end"]] + caption_controls,
                outputs=[r["vid"], console_html])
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
            inputs=([sort_order, clips_state, transcript_state, loudness_state,
                     src_state, context_s] + keeps + starts + ends + titles),
            outputs=[clips_state] + slot_outputs, queue=False)

        # Widening/narrowing the context window redraws every visible timeline.
        # .change (not .release) so typing a value in the slider's number box works
        # too, not just dragging. A full 12-slot redraw measures ~40 ms, so the
        # extra fires during a drag are affordable for a localhost desktop app.
        context_s.change(
            _redraw_timelines,
            inputs=[clips_state, transcript_state, loudness_state, src_state,
                    context_s] + starts + ends,
            outputs=[r["strip"] for r in clip_rows], queue=False)

        # Phase ② Export kept/edited clips (reframe + captions).
        export_inputs = [src_state, transcript_state, clips_state, captions, force]
        export_inputs += keeps + starts + ends + titles
        export_inputs += caption_controls
        export_btn.click(export_fn, inputs=export_inputs,
                         outputs=[console_html, gallery, files, results_md,
                                  results_section])

        # Stop (queue=False so it fires immediately and the pipeline aborts).
        for _stop in (stop_btn, stop_btn2):
            _stop.click(request_stop, outputs=[console_html], queue=False)
    return demo


if __name__ == "__main__":
    # Gradio 6 takes css/head on launch() rather than the Blocks constructor.
    build_demo().queue().launch(css=GLASS_CSS, head=FORCE_DARK_HEAD,
                                allowed_paths=ALLOWED_PATHS)
