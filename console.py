"""The run console — ClipForge's live status/progress terminal.

The UI's right-hand card used to be three disconnected widgets: a one-line status
textbox showing a raw stage key (``"transcribe — 0%"``), a read-only *slider*
standing in for a progress bar, and a plain textbox of undifferentiated log text.
This module replaces all three with one component that answers the three questions
you actually have while a run is going: **where am I, how long has it taken, and
what is it doing right now.**

It is deliberately Gradio-free and stdlib-only: it owns the run's *state* (stages,
timings, log buffer) and renders it to a self-contained HTML string. ``ui.py``
feeds it and drops the HTML into a ``gr.HTML``.

Two details worth knowing before editing:

* **Auto-scroll without JavaScript.** Gradio re-renders the HTML component by
  replacing its markup, and inline ``<script>`` never runs, so the log cannot
  scroll itself. The log body is therefore a ``flex-direction: column-reverse``
  scroller and :func:`RunConsole.render` emits lines **newest-first**: the newest
  line sits at the visual bottom and a fresh render lands there by default.
* **Weights, not stage counts, drive the bar.** Each stage carries a share of the
  phase (transcription is nearly half of an analyze run), and activating a stage
  completes every earlier one — so a skipped stage (the facecam probe never runs
  in podcast mode) closes its share instead of stranding the bar.
"""
from __future__ import annotations

import html
import re
import time
from dataclasses import dataclass, field

# Lines held in memory. The rendered window is smaller: a 3 h VOD emits thousands
# of ffmpeg lines and re-serialising all of them several times a second is waste.
MAX_LINES = 600
MAX_VISIBLE = 260


@dataclass(frozen=True)
class Stage:
    key: str        # the key the pipeline reports via progress(stage, frac)
    label: str      # what the user reads
    weight: float   # share of this phase's 0-100% bar


# Phase → ordered stages. The keys match main.analyze()/export_selected()'s
# progress() calls; an unknown key is ignored rather than breaking the bar.
PHASES: dict[str, list[Stage]] = {
    "analyze": [
        Stage("download", "Download", 8),
        Stage("transcribe", "Transcribe", 44),
        Stage("layout", "Detect layout", 8),
        Stage("score", "Select clips", 26),
        Stage("preview", "Previews", 14),
    ],
    "export": [
        Stage("export", "Reframe · caption · encode", 100),
    ],
}

PHASE_TITLES = {"analyze": "① Finding clips", "export": "② Exporting clips"}

# state → (dot/label colour class, headline suffix)
_STATE_WORD = {
    "idle": "Idle",
    "running": "Running",
    "done": "Finished",
    "error": "Failed",
    "stopped": "Stopped",
}

# ---------------------------------------------------------------------------
# Log line classification — colour is the whole point of a terminal
# ---------------------------------------------------------------------------
_RE_ERR = re.compile(r"(?i)(❌|\bfailed\b|\berror\b|traceback|exit \d+|no such file)")
_RE_WARN = re.compile(
    r"(?i)(⚠|\bwarn(?:ing)?\b|unavailable|giving up|invalid json|not running|"
    r"skipped|falling back|retrying|could not)")
_RE_OK = re.compile(
    r"(?i)(✅|✔|\bcache hit\b|\bcached\b|\bsaved\b|\bwrote\b|\bready\b|"
    r"\bfinished\b|\bcleaned\b|\bok\b)")
_RE_STOP = re.compile(r"(⏹|stopped by user)", re.IGNORECASE)


def classify(line: str) -> str:
    """Severity class for one log line: cmd/stop/err/warn/step/ok/info."""
    s = line.strip()
    if s.startswith("$ "):
        return "cmd"          # a subprocess command line: present, but dimmed
    if _RE_STOP.search(s):
        return "stop"
    if _RE_ERR.search(s):
        return "err"
    if _RE_WARN.search(s):
        return "warn"
    if s.startswith("===") or s.startswith("ClipForge —"):
        return "step"
    if _RE_OK.search(s):
        return "ok"
    return "info"


def fmt_duration(seconds: float) -> str:
    """Seconds → ``M:SS`` (or ``H:MM:SS`` past an hour). Elapsed/ETA use this."""
    try:
        s = int(max(0.0, float(seconds)))
    except (TypeError, ValueError):
        return "0:00"
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


@dataclass
class _StageState:
    stage: Stage
    state: str = "pending"          # pending | active | done
    frac: float = 0.0
    t0: float | None = None
    t1: float | None = None

    def elapsed(self, now: float) -> float:
        if self.t0 is None:
            return 0.0
        return (self.t1 or now) - self.t0


class RunConsole:
    """Live state of one pipeline run, renderable to HTML.

    Feed it from the UI's streaming loop: :meth:`log` per log line, :meth:`progress`
    per pipeline progress callback, :meth:`finish` once. :meth:`render` is cheap
    enough to call several times a second.
    """

    def __init__(self, phase: str = "analyze", *, headline: str = ""):
        self.phase = phase
        self.stages = [_StageState(s) for s in PHASES.get(phase, [])]
        self.lines: list[tuple[str, str, str]] = []   # (timestamp, level, text)
        self.state = "running"
        self.headline = headline or PHASE_TITLES.get(phase, "Working")
        self.note = ""
        self.started = time.monotonic()
        self.ended: float | None = None

    # -- ingest --------------------------------------------------------------
    def log(self, message: str) -> None:
        """Append a pipeline log message (may contain embedded newlines)."""
        ts = time.strftime("%H:%M:%S")
        for raw in str(message).split("\n"):
            if not raw.strip():
                continue
            self.lines.append((ts, classify(raw), raw.rstrip()))
        if len(self.lines) > MAX_LINES:
            del self.lines[: len(self.lines) - MAX_LINES]

    def progress(self, stage_key: str, frac: float) -> None:
        """Record ``stage_key`` as the active stage, ``frac`` of the way through.

        Activating a stage closes every earlier one, so stages the run legitimately
        skips (the facecam probe outside auto/gaming mode) hand their share to the
        bar instead of leaving a permanent gap.
        """
        idx = next((i for i, s in enumerate(self.stages)
                    if s.stage.key == stage_key), None)
        if idx is None:
            return
        now = time.monotonic()
        try:
            frac = min(1.0, max(0.0, float(frac)))
        except (TypeError, ValueError):
            frac = 0.0
        for s in self.stages[:idx]:
            if s.state != "done":
                s.state, s.frac = "done", 1.0
                s.t0 = s.t0 if s.t0 is not None else now
                s.t1 = s.t1 if s.t1 is not None else now
        cur = self.stages[idx]
        if cur.state == "pending":
            cur.state, cur.t0 = "active", now
        cur.t1 = None
        cur.frac = max(cur.frac, frac)   # never rewind: caches report 0.0 late

    def finish(self, state: str, note: str = "") -> None:
        """Close the run. ``state`` is one of done / error / stopped."""
        now = time.monotonic()
        self.state = state if state in _STATE_WORD else "done"
        self.ended = now
        self.note = note or ""
        for s in self.stages:
            if s.state == "active":
                if self.state == "done":
                    s.state, s.frac = "done", 1.0
                s.t1 = now
            elif s.state == "pending" and self.state == "done":
                # A finished run implies the tail stages ran (or were skipped as
                # cached) even if the last progress call never arrived.
                s.state, s.frac = "done", 1.0

    # -- derived -------------------------------------------------------------
    @property
    def elapsed(self) -> float:
        return (self.ended or time.monotonic()) - self.started

    def overall(self) -> float:
        """Whole-phase completion, 0-100."""
        if self.state == "done":
            return 100.0
        total = sum(s.stage.weight for s in self.stages) or 100.0
        acc = sum(s.stage.weight * (1.0 if s.state == "done" else
                                    s.frac if s.state == "active" else 0.0)
                  for s in self.stages)
        return max(0.0, min(100.0, 100.0 * acc / total))

    def eta(self) -> float | None:
        """Seconds remaining, extrapolated from the bar. None when meaningless."""
        if self.state != "running":
            return None
        pct = self.overall()
        if pct < 6.0 or pct >= 99.5:
            return None
        el = self.elapsed
        if el < 5.0:
            return None
        return el * (100.0 - pct) / pct

    def active_label(self) -> str:
        for s in self.stages:
            if s.state == "active":
                return s.stage.label
        return ""

    # -- render --------------------------------------------------------------
    def render(self) -> str:
        now = time.monotonic()
        pct = self.overall()
        running = self.state == "running"

        if running:
            head = self.headline
            sub = self.active_label() or "starting…"
        else:
            head = f"{self.headline} · {_STATE_WORD.get(self.state, '')}"
            sub = self.note or ""

        bits = [
            f'<span class="cf-clock" title="elapsed">{fmt_duration(self.elapsed)}</span>'
        ]
        eta = self.eta()
        if eta is not None:
            bits.append(f'<span class="cf-eta">~{fmt_duration(eta)} left</span>')
        bits.append(f'<span class="cf-pct">{pct:.0f}%</span>')

        chips = []
        for s in self.stages:
            mark = {"done": "✓", "active": "●", "pending": "○"}[s.state]
            timing = ""
            if s.state != "pending":
                timing = f'<b>{fmt_duration(s.elapsed(now))}</b>'
            pctxt = ""
            if s.state == "active" and 0.0 < s.frac < 1.0:
                pctxt = f'<u>{s.frac * 100:.0f}%</u>'
            chips.append(
                f'<span class="cf-chip cf-{s.state}"><i>{mark}</i>'
                f'{html.escape(s.stage.label)}{pctxt}{timing}</span>')

        if self.lines:
            # Newest-first: the log body is column-reverse, which is what keeps it
            # pinned to the newest line without any JavaScript.
            body = "".join(
                f'<div class="cf-l cf-{lvl}"><span class="cf-ts">{ts}</span>'
                f'<span class="cf-tx">{html.escape(text)}</span></div>'
                for ts, lvl, text in reversed(self.lines[-MAX_VISIBLE:]))
            if len(self.lines) > MAX_VISIBLE:
                body += (f'<div class="cf-l cf-muted"><span class="cf-ts"></span>'
                         f'<span class="cf-tx">… {len(self.lines) - MAX_VISIBLE} '
                         f'earlier line(s) trimmed</span></div>')
        else:
            body = ('<div class="cf-l cf-muted"><span class="cf-ts"></span>'
                    '<span class="cf-tx">waiting for output…</span></div>')

        return (
            f'<div class="cf-console cf-run-{self.state}">'
            f'<div class="cf-top"><span class="cf-dot"></span>'
            f'<span class="cf-head">{html.escape(head)}</span>'
            f'<span class="cf-sub">{html.escape(sub)}</span>'
            f'<span class="cf-grow"></span>{"".join(bits)}</div>'
            f'<div class="cf-track"><div class="cf-fill" style="width:{pct:.1f}%"></div></div>'
            f'<div class="cf-chips">{"".join(chips)}</div>'
            f'<div class="cf-log">{body}</div>'
            f'</div>'
        )


def idle_html(message: str = "Idle — pick a video and press ① Find clips.") -> str:
    """The console before anything has run (and after a reset)."""
    chips = "".join(
        f'<span class="cf-chip cf-pending"><i>○</i>{html.escape(s.label)}</span>'
        for s in PHASES["analyze"])
    return (
        '<div class="cf-console cf-run-idle">'
        '<div class="cf-top"><span class="cf-dot"></span>'
        f'<span class="cf-head">{html.escape(message)}</span>'
        '<span class="cf-grow"></span><span class="cf-pct">0%</span></div>'
        '<div class="cf-track"><div class="cf-fill" style="width:0%"></div></div>'
        f'<div class="cf-chips">{chips}</div>'
        '<div class="cf-log"><div class="cf-l cf-muted"><span class="cf-ts"></span>'
        '<span class="cf-tx">Pipeline output will stream here.</span></div></div>'
        '</div>'
    )


# ---------------------------------------------------------------------------
# Styling — appended to ui.GLASS_CSS
# ---------------------------------------------------------------------------
# Note on animation: CLAUDE.md's hard rule is *never animate a large blur() /
# backdrop-filter layer* (it pegged the GPU at ~70%). The two animations here are
# an 8 px dot and a 260 px sheen inside the progress bar — no blur, no
# backdrop-filter, negligible repaint area — and they only run while a run is
# active (.cf-run-running). Don't grow them onto the card itself.
CONSOLE_CSS = r"""
/* ---------- run console (status + progress + log) ---------- */
.cf-console{
  border:1px solid rgba(255,255,255,0.12); border-radius:18px;
  background:rgba(4,6,11,0.66);
  box-shadow:inset 0 1px 0 rgba(255,255,255,0.07), 0 10px 30px rgba(0,0,0,0.35);
  padding:12px 12px 10px; overflow:hidden;
  font-family:ui-monospace,Menlo,Consolas,"SF Mono",monospace;
}
.cf-top{ display:flex; align-items:center; gap:8px; flex-wrap:wrap;
  font-size:13px; line-height:1.5; }
.cf-grow{ flex:1 1 auto; }
.cf-dot{ width:9px; height:9px; border-radius:50%; flex:0 0 auto;
  background:#5a6478; box-shadow:0 0 0 3px rgba(255,255,255,0.05); }
.cf-run-running .cf-dot{ background:#3b9dff; animation:cf-pulse 1.6s ease-in-out infinite; }
.cf-run-done .cf-dot{ background:#39d98a; }
.cf-run-error .cf-dot{ background:#ff5f57; }
.cf-run-stopped .cf-dot{ background:#ffb02e; }
@keyframes cf-pulse{ 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:.45;transform:scale(.82)} }

.cf-head{ color:#eef2fb !important; font-weight:700; letter-spacing:.01em; }
.cf-sub{ color:#8f9ab1 !important; }
.cf-sub:not(:empty)::before{ content:"· "; }
.cf-clock{ color:#c8d3e8 !important; font-variant-numeric:tabular-nums; }
.cf-eta{ color:#8f9ab1 !important; font-variant-numeric:tabular-nums; }
.cf-pct{ color:#eef2fb !important; font-weight:700; font-variant-numeric:tabular-nums;
  min-width:38px; text-align:right; }

/* progress bar (a real bar — this replaced a read-only gr.Slider) */
.cf-track{ position:relative; height:8px; margin:9px 0 10px; border-radius:99px;
  background:rgba(255,255,255,0.09); overflow:hidden;
  box-shadow:inset 0 1px 2px rgba(0,0,0,0.4); }
/* position:relative + overflow:hidden so the running sheen below is clipped to
   the *filled* part of the bar rather than sweeping the empty track too. */
.cf-fill{ position:relative; overflow:hidden; height:100%; border-radius:99px;
  transition:width .35s ease; background:linear-gradient(90deg,#3b9dff,#7a5cff); }
.cf-run-done .cf-fill{ background:linear-gradient(90deg,#26c281,#39d98a); }
.cf-run-error .cf-fill{ background:linear-gradient(90deg,#e0453c,#ff7a72); }
.cf-run-stopped .cf-fill{ background:linear-gradient(90deg,#e2921a,#ffc457); }
.cf-run-running .cf-fill::after{
  content:""; position:absolute; inset:0; width:260px;
  background:linear-gradient(90deg,transparent,rgba(255,255,255,0.38),transparent);
  animation:cf-sheen 1.8s linear infinite; }
@keyframes cf-sheen{ from{transform:translateX(-260px)} to{transform:translateX(560px)} }

/* per-stage chips: what is done, what is running, and how long each took */
.cf-chips{ display:flex; flex-wrap:wrap; gap:5px; margin-bottom:9px; }
.cf-chip{ display:inline-flex; align-items:center; gap:5px; font-size:11.5px;
  padding:3px 9px; border-radius:99px; border:1px solid rgba(255,255,255,0.10);
  background:rgba(255,255,255,0.045); color:#98a1b5 !important; }
.cf-chip i{ font-style:normal; font-size:10px; opacity:.9; }
.cf-chip b{ font-weight:600; opacity:.75; font-variant-numeric:tabular-nums; }
.cf-chip u{ text-decoration:none; opacity:.9; font-variant-numeric:tabular-nums; }
.cf-chip.cf-done{ color:#7fe0b0 !important; border-color:rgba(57,217,138,0.28);
  background:rgba(57,217,138,0.10); }
.cf-chip.cf-active{ color:#bcd9ff !important; border-color:rgba(59,157,255,0.45);
  background:rgba(59,157,255,0.16); box-shadow:0 0 0 1px rgba(59,157,255,0.12); }

/* log body — column-reverse so the newest line stays pinned to the bottom
   without JavaScript (Gradio replaces the markup and never runs inline script). */
.cf-log{ display:flex; flex-direction:column-reverse; overflow-y:auto;
  height:330px; padding:6px 2px 2px; border-top:1px solid rgba(255,255,255,0.08);
  font-size:12.5px; line-height:1.55; user-select:text; }
.cf-log::-webkit-scrollbar{ width:8px; }
.cf-log::-webkit-scrollbar-thumb{ background:rgba(255,255,255,0.14); border-radius:8px; }
.cf-l{ display:flex; gap:9px; padding:0 4px; }
.cf-l:hover{ background:rgba(255,255,255,0.035); border-radius:5px; }
.cf-ts{ flex:0 0 auto; color:#5c6478 !important; font-size:11.5px; padding-top:1px;
  font-variant-numeric:tabular-nums; }
.cf-tx{ flex:1 1 auto; white-space:pre-wrap; word-break:break-word;
  color:#a9d8ff !important; }
.cf-step .cf-tx{ color:#ffffff !important; font-weight:700; }
.cf-ok   .cf-tx{ color:#7fe0b0 !important; }
.cf-warn .cf-tx{ color:#ffc457 !important; }
.cf-err  .cf-tx{ color:#ff8079 !important; font-weight:600; }
.cf-stop .cf-tx{ color:#ffb02e !important; }
.cf-cmd  .cf-tx{ color:#6c7689 !important; }
.cf-muted .cf-tx{ color:#6c7689 !important; font-style:italic; }
"""
