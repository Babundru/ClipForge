"""Stage 5 — animated word-by-word captions (ASS), Opus-Clips style.

Provides a library of named caption **templates** (Normal, MrBeast, Hormozi,
Karaoke, Pop, Comic, Minimal) and full per-field customization (font, size,
colours, position, outline, words-per-line, uppercase, and the *animation* used
to emphasise the spoken word). A :class:`CaptionStyle` fully describes a look;
:func:`resolve_style` merges a template with overrides (from env, CLI, or the UI).

Animations
----------
- ``highlight`` : active word recoloured to the highlight colour
- ``box``       : active word sits on a coloured highlight blob (MrBeast)
- ``pop``       : active word recoloured and scaled up
- ``bounce``    : active word overshoots then settles
- ``fade``      : like highlight, with each line fading in
- ``karaoke``   : word fills with the highlight colour as it is spoken
- ``none``      : static lines, no per-word emphasis

The resulting ASS is burned in by ``export.encode_from_frames`` (ffmpeg ``ass``
filter); timestamps here are clip-local (0 = clip start).
"""
from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import config
from utils import LogFn, null_log


# ===========================================================================
# Style model
# ===========================================================================
@dataclass
class CaptionStyle:
    name: str = "normal"
    font: str = "Arial"
    font_size: int = 92
    primary_color: str = "#FFFFFF"      # inactive words
    highlight_color: str = "#FFD400"    # active word
    outline_color: str = "#000000"
    back_color: str = "#000000"         # shadow / box back
    box_text_color: str = "#000000"     # text colour when on a highlight box
    bold: bool = True
    italic: bool = False
    uppercase: bool = False
    outline: float = 4.0
    shadow: float = 1.0
    box_outline: float = 14.0           # halo thickness for the "box" animation
    pop_scale: float = 120.0            # % scale for pop/bounce
    spacing: float = 0.0
    alignment: int = 2                  # ASS numpad: 2=bottom-C, 5=mid-C, 8=top-C
    margin_v: int = 330
    margin_l: int = 60
    margin_r: int = 60
    max_words_per_line: int = 4
    min_words_per_line: int = 2
    animation: str = "highlight"
    highlight_palette: Optional[list[str]] = None  # cycles per word (Hormozi)


# ---------------------------------------------------------------------------
# Templates (Opus-Clips-inspired)
# ---------------------------------------------------------------------------
TEMPLATES: dict[str, CaptionStyle] = {
    "normal": CaptionStyle(
        name="normal", font="Arial", font_size=92,
        highlight_color="#FFD400", outline=4, shadow=1,
        animation="highlight", max_words_per_line=4, min_words_per_line=2,
    ),
    "mrbeast": CaptionStyle(
        name="mrbeast", font="Impact", font_size=120, uppercase=True, bold=True,
        primary_color="#FFFFFF", highlight_color="#FFE000", box_text_color="#000000",
        outline=8, shadow=3, box_outline=16, animation="box",
        max_words_per_line=3, min_words_per_line=1, margin_v=360,
    ),
    "hormozi": CaptionStyle(
        name="hormozi", font="Arial Black", font_size=110, uppercase=True, bold=True,
        primary_color="#FFFFFF", outline=6, shadow=2, pop_scale=122,
        animation="pop", highlight_palette=["#39FF14", "#FFE000", "#00E5FF"],
        max_words_per_line=3, min_words_per_line=1, margin_v=380,
    ),
    "karaoke": CaptionStyle(
        name="karaoke", font="Arial", font_size=92, bold=True,
        primary_color="#FFFFFF", highlight_color="#00E5FF", outline=4, shadow=1,
        animation="karaoke", max_words_per_line=5, min_words_per_line=3,
    ),
    "pop": CaptionStyle(
        name="pop", font="Arial Black", font_size=104, bold=True,
        primary_color="#FFFFFF", highlight_color="#FF4D4D", outline=5, shadow=2,
        pop_scale=126, animation="pop", max_words_per_line=3, min_words_per_line=2,
    ),
    "comic": CaptionStyle(
        name="comic", font="Comic Sans MS", font_size=92, bold=True,
        primary_color="#FFFFFF", highlight_color="#FF66CC", outline=4, shadow=2,
        animation="highlight", max_words_per_line=4, min_words_per_line=2,
    ),
    "minimal": CaptionStyle(
        name="minimal", font="Arial", font_size=64, bold=False,
        primary_color="#FFFFFF", highlight_color="#FFFFFF", outline=3, shadow=0,
        animation="none", max_words_per_line=6, min_words_per_line=3, margin_v=280,
    ),
}

DEFAULT_TEMPLATE = "normal"


def template_names() -> list[str]:
    return list(TEMPLATES.keys())


# ===========================================================================
# Colour + time helpers
# ===========================================================================
def _norm_hex(value) -> str:
    """Accept '#rrggbb', 'rrggbb', 'rgb(r,g,b)' or 'rgba(...)'; return '#RRGGBB'."""
    if not value:
        return "#FFFFFF"
    s = str(value).strip()
    m = re.match(r"rgba?\(([^)]+)\)", s, re.IGNORECASE)
    if m:
        parts = [p.strip() for p in m.group(1).split(",")]
        try:
            r, g, b = (int(round(float(parts[i]))) for i in range(3))
            return f"#{r:02X}{g:02X}{b:02X}"
        except (ValueError, IndexError):
            return "#FFFFFF"
    s = s.lstrip("#")
    if len(s) == 3:  # #abc shorthand
        s = "".join(c * 2 for c in s)
    if len(s) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", s):
        return "#FFFFFF"
    return "#" + s.upper()


def hex_to_ass_color(hex_rgb: str, alpha: str = "00") -> str:
    """'#RRGGBB' -> ASS '&HAABBGGRR' (ASS colour is alpha-blue-green-red)."""
    h = _norm_hex(hex_rgb).lstrip("#")
    rr, gg, bb = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha}{bb}{gg}{rr}".upper()


def ass_time(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    cs = int(round(seconds * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def _escape(text: str) -> str:
    return text.replace("\\", "⧵").replace("{", "(").replace("}", ")")


def _prep(word: str, style: CaptionStyle) -> str:
    w = _escape(word)
    return w.upper() if style.uppercase else w


# ===========================================================================
# Style overrides / resolution
# ===========================================================================
def _to_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on", "y")


def _position_to_alignment(value, fallback: int) -> int:
    s = str(value).strip().lower()
    return {"bottom": 2, "center": 5, "middle": 5, "top": 8}.get(
        s, int(value) if s.isdigit() else fallback
    )


def alignment_to_position(alignment: int) -> str:
    return {2: "bottom", 5: "center", 8: "top"}.get(int(alignment), "bottom")


def _apply_override(style: CaptionStyle, key: str, val) -> None:
    if val is None or (isinstance(val, str) and val.strip() == ""):
        return
    if key == "position":
        style.alignment = _position_to_alignment(val, style.alignment)
    elif key == "alignment":
        style.alignment = int(val)
    elif key in ("font_size", "margin_v", "margin_l", "margin_r",
                 "max_words_per_line", "min_words_per_line"):
        setattr(style, key, int(float(val)))
    elif key in ("outline", "shadow", "spacing", "pop_scale", "box_outline"):
        setattr(style, key, float(val))
    elif key in ("bold", "italic", "uppercase"):
        setattr(style, key, _to_bool(val))
    elif key in ("primary_color", "highlight_color", "outline_color",
                 "back_color", "box_text_color"):
        setattr(style, key, _norm_hex(val))
    elif key == "highlight_palette":
        items = re.split(r"[,\s]+", val) if isinstance(val, str) else list(val)
        cleaned = [_norm_hex(v) for v in items if str(v).strip()]
        style.highlight_palette = cleaned or None
    elif key in ("font", "animation", "name"):
        setattr(style, key, str(val))


def resolve_style(template: Optional[str] = None, overrides: Optional[dict] = None) -> CaptionStyle:
    """Build a CaptionStyle from a template name plus env + explicit overrides."""
    name = (template or config.caption_template() or DEFAULT_TEMPLATE).strip().lower()
    base = TEMPLATES.get(name, TEMPLATES[DEFAULT_TEMPLATE])
    style = replace(base)  # shallow copy of the dataclass
    style.name = name

    merged: dict = dict(config.caption_env_overrides())
    if overrides:
        merged.update(overrides)
    for key, val in merged.items():
        _apply_override(style, key, val)
    if style.min_words_per_line > style.max_words_per_line:
        style.min_words_per_line = style.max_words_per_line
    return style


# ===========================================================================
# Word selection + line grouping
# ===========================================================================
def build_word_index(words: list[dict]) -> list[float]:
    """Sorted word start times, for :func:`words_in_range` to binary-search.

    Build this **once** and pass it in when slicing the same transcript many
    times — captioning every clip, building every re-rank excerpt, refilling every
    review slot. Without it each slice walks the whole transcript, which on a 3 h
    VOD (~30k words) is ~3 ms a call and turns into tens of ms per UI refresh.
    """
    return [float(w["start"]) for w in words]


def words_in_range(words: list[dict], start: float, end: float,
                   index: Optional[list[float]] = None) -> list[dict]:
    """Words overlapping ``[start, end]``, re-timed relative to ``start``.

    With ``index`` (see :func:`build_word_index`) the window is found by binary
    search; without one this falls back to a full scan, which is fine for a
    one-off call.
    """
    if index is None:
        candidates = enumerate(words)
    else:
        # First word that *starts* at/after the window, then walk back over any
        # that began earlier but are still sounding at `start`.
        lo = bisect_left(index, start)
        while lo > 0 and float(words[lo - 1]["end"]) > start:
            lo -= 1
        hi = bisect_left(index, end, lo)
        candidates = ((i, words[i]) for i in range(lo, hi))

    out: list[dict] = []
    for _i, w in candidates:
        ws, we = float(w["start"]), float(w["end"])
        if we <= start or ws >= end:
            continue
        out.append({
            "word": w["word"],
            "start": max(0.0, ws - start),
            "end": max(0.0, min(end, we) - start),
        })
    return out


def group_into_lines(words: list[dict], min_w: int, max_w: int) -> list[list[dict]]:
    lines: list[list[dict]] = []
    buf: list[dict] = []
    for w in words:
        buf.append(w)
        ends_sentence = w["word"][-1:] in ".!?"
        if len(buf) >= max_w or (len(buf) >= min_w and ends_sentence):
            lines.append(buf)
            buf = []
    if buf:
        if lines and len(buf) < min_w:
            lines[-1].extend(buf)
        else:
            lines.append(buf)
    return lines


# ===========================================================================
# ASS document
# ===========================================================================
def style_line(style: CaptionStyle) -> str:
    # Karaoke fills from SecondaryColour -> PrimaryColour, so swap roles.
    if style.animation == "karaoke":
        primary = hex_to_ass_color(style.highlight_color)
        secondary = hex_to_ass_color(style.primary_color)
    else:
        primary = hex_to_ass_color(style.primary_color)
        secondary = hex_to_ass_color(style.highlight_color)
    outline = hex_to_ass_color(style.outline_color)
    back = hex_to_ass_color(style.back_color)
    bold = -1 if style.bold else 0
    italic = -1 if style.italic else 0
    return (
        f"Style: Default,{style.font},{style.font_size},{primary},{secondary},"
        f"{outline},{back},{bold},{italic},0,0,100,100,{style.spacing:g},0,1,"
        f"{style.outline:g},{style.shadow:g},{style.alignment},"
        f"{style.margin_l},{style.margin_r},{style.margin_v},1"
    )


def _header(style: CaptionStyle) -> str:
    return (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {config.TARGET_W}\n"
        f"PlayResY: {config.TARGET_H}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
        "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding\n"
        f"{style_line(style)}\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )


def _hl_color(style: CaptionStyle, global_idx: int) -> str:
    if style.highlight_palette:
        return hex_to_ass_color(style.highlight_palette[global_idx % len(style.highlight_palette)])
    return hex_to_ass_color(style.highlight_color)


def _active_open(style: CaptionStyle, hl: str) -> str:
    anim = style.animation
    if anim == "box":
        txt = hex_to_ass_color(style.box_text_color)
        return f"{{\\1c{txt}\\3c{hl}\\4c{hl}\\bord{style.box_outline:g}\\shad0}}"
    if anim == "pop":
        return f"{{\\1c{hl}\\fscx100\\fscy100\\t(0,110,\\fscx{style.pop_scale:g}\\fscy{style.pop_scale:g})}}"
    if anim == "bounce":
        return (f"{{\\1c{hl}\\fscx112\\fscy112"
                f"\\t(0,90,\\fscx{style.pop_scale:g}\\fscy{style.pop_scale:g})"
                f"\\t(90,180,\\fscx100\\fscy100)}}")
    return f"{{\\1c{hl}}}"  # highlight / fade


def _dialogue(start: float, end: float, text: str) -> str:
    return f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Default,,0,0,0,,{text}"


def _perword_events(lines, style, clip_dur):
    events = []
    global_idx = 0
    for li, line in enumerate(lines):
        tokens = [_prep(w["word"], style) for w in line]
        n = len(line)
        next_start = lines[li + 1][0]["start"] if li + 1 < len(lines) else clip_dur
        for i, w in enumerate(line):
            a = float(w["start"])
            b = float(line[i + 1]["start"]) if i + 1 < n else float(next_start)
            if b <= a:
                b = max(float(w["end"]), a + 0.05)
            hl = _hl_color(style, global_idx + i)
            parts = []
            if i == 0 and style.animation == "fade":
                parts.append("{\\fad(150,0)}")
            for j, tok in enumerate(tokens):
                if j == i:
                    parts.append(f"{_active_open(style, hl)}{tok}{{\\r}}")
                else:
                    parts.append(tok)
            events.append(_dialogue(a, b, " ".join(parts)))
        global_idx += n
    return events


def _static_events(lines, style, clip_dur):
    events = []
    for li, line in enumerate(lines):
        a = float(line[0]["start"])
        b = float(lines[li + 1][0]["start"]) if li + 1 < len(lines) else clip_dur
        if b <= a:
            b = max(float(line[-1]["end"]), a + 0.05)
        text = " ".join(_prep(w["word"], style) for w in line)
        events.append(_dialogue(a, b, text))
    return events


def _karaoke_events(lines, style, clip_dur):
    events = []
    for li, line in enumerate(lines):
        start = float(line[0]["start"])
        next_start = lines[li + 1][0]["start"] if li + 1 < len(lines) else clip_dur
        parts = []
        prev_end = start
        for w in line:
            gap = float(w["start"]) - prev_end
            if gap > 0.02:
                parts.append(f"{{\\k{int(round(gap * 100))}}}")
            dur = max(1, int(round((float(w["end"]) - float(w["start"])) * 100)))
            parts.append(f"{{\\kf{dur}}}{_prep(w['word'], style)} ")
            prev_end = float(w["end"])
        end = max(prev_end, float(next_start))
        events.append(_dialogue(start, end, "".join(parts).strip()))
    return events


def _build_events(lines, style, clip_dur):
    if style.animation == "karaoke":
        return _karaoke_events(lines, style, clip_dur)
    if style.animation == "none":
        return _static_events(lines, style, clip_dur)
    return _perword_events(lines, style, clip_dur)


def build_ass(words: list[dict], clip_dur: float, style: CaptionStyle) -> str:
    lines = group_into_lines(words, style.min_words_per_line, style.max_words_per_line)
    return _header(style) + "\n".join(_build_events(lines, style, clip_dur)) + "\n"


def generate_ass(
    transcript_words: list[dict],
    clip: dict,
    out_path: str,
    style: Optional[CaptionStyle] = None,
    log: LogFn = null_log,
    index: Optional[list[float]] = None,
) -> Optional[str]:
    """Write an ASS file for ``clip`` using ``style``; return its path or None.

    ``index`` is a prebuilt word index (see :func:`build_word_index`); pass one
    when captioning many clips from the same transcript."""
    style = style or resolve_style()
    start, end = float(clip["start"]), float(clip["end"])
    local = words_in_range(transcript_words, start, end, index)
    if not local:
        log("  no words in clip range; skipping captions")
        return None

    body = build_ass(local, end - start, style)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(body, encoding="utf-8")
    n_lines = body.count("\nDialogue:") + body.count("Dialogue:", 0, 1)
    log(f"  captions[{style.name}/{style.animation}]: {len(local)} words "
        f"→ {out_path.name}")
    return str(out_path)


# ===========================================================================
# Preview (single still showing the style)
# ===========================================================================
_PREVIEW_WORDS = "your captions will look exactly like this on screen".split()


def render_preview(style: CaptionStyle, out_path: str, log: LogFn = null_log) -> Optional[str]:
    """Burn the style onto one sample frame → PNG, for the UI preview."""
    import subprocess

    words = []
    t = 0.0
    for w in _PREVIEW_WORDS:
        words.append({"word": w, "start": t, "end": t + 0.4})
        t += 0.45
    clip_dur = t
    ass = Path(out_path).with_suffix(".ass")
    body = build_ass(words, clip_dur, style)
    ass.parent.mkdir(parents=True, exist_ok=True)
    ass.write_text(body, encoding="utf-8")

    # pick a moment where a middle word is active
    snap = words[len(words) // 2]["start"] + 0.05
    out_path = str(Path(out_path).resolve())
    cmd = [
        config.FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi",
        "-i", f"color=c=0x202733:s={config.TARGET_W}x{config.TARGET_H}:d={clip_dur + 1.0:.2f}",
        "-ss", f"{snap:.3f}", "-vf", f"ass={ass.name}", "-frames:v", "1", out_path,
    ]
    try:
        subprocess.run(cmd, cwd=str(ass.parent), check=True,
                       capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        log(f"  preview failed: {e.stderr[-400:] if e.stderr else e}")
        return None
    except OSError as e:
        # ffmpeg missing from PATH raises here, not CalledProcessError — without
        # this the UI surfaces a raw traceback instead of just skipping the preview.
        log(f"  preview failed: cannot run {config.FFMPEG_BIN} ({e})")
        return None
    return out_path if Path(out_path).exists() else None
