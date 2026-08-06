# ClipForge — Handoff

Branch `claude/claude-md-docs-2sjud5`. Covers all work through `4a0ab4f`
("Rebalance gaming moment detection away from loudness"), which is the last
commit before this file was added.

This is the "picking it back up" document: what the app does, how it's put
together, what changed recently and why, and — importantly — what has and has not
actually been proven to work. The other two docs have narrower jobs:

| Doc | For | Contains |
|---|---|---|
| `README.md` | end users | install, prerequisites, usage, troubleshooting |
| `CLAUDE.md` | AI assistants / maintainers | architecture invariants, gotchas that bite |
| **`HANDOFF.md`** | whoever picks this up next | features, structure, recent work, status |

---

## 1. What ClipForge is

A fully-offline "Opus Clips" clone. Feed it a long video (local file or YouTube
URL) and it finds the most engaging moments and exports **9:16 vertical clips
with burned-in word-by-word captions** for TikTok / Shorts / Reels.

Nothing leaves the machine. Transcription is local (faster-whisper or
whisper.cpp), clip selection runs against a **local LM Studio** model, all video
work is local ffmpeg. MIT licensed.

Primary target is **Windows + AMD GPU** (the owner's machine: RX 6750 XT, Vulkan
whisper.cpp, `h264_amf`). The Python is cross-platform; the `.ps1` scripts and
`ClipForge.exe` are not.

**Status:** working end-to-end on CPU and AMD GPU. Roughly 6,200 lines of Python
across 20 modules, plus 3 editable prompts. No test suite, no CI — see
§7 for how things actually get verified.

---

## 2. Quick start

```powershell
ClipForge.exe                                  # desktop app — the main entry point
python app.py                                  # same window, started manually
python app.py --smoke                          # boot + HTTP health-check, no window
python ui.py                                   # Gradio UI in a browser instead
python main.py "C:\path\video.mp4"             # one-shot CLI
python main.py "https://youtu.be/ID" --mode gpu --content-mode gaming
python main.py --list-models                   # ping LM Studio
python main.py --list-templates                # list caption presets
```

Run everything **from the repo root**. Copy `.env.example` → `.env` first; every
knob is documented inline there.

Prerequisites: Python 3.11+ (3.13 works), ffmpeg on PATH, LM Studio running with
a model loaded. GPU mode additionally needs whisper.cpp built with Vulkan. Full
setup instructions are in `README.md`.

---

## 3. Project structure

```
ClipForge/
├── app.py            133  Desktop app: Gradio server inside a native pywebview window
├── ui.py            1039  Gradio interface — review grid, caption studio, dark theme
├── main.py           387  CLI + orchestration: analyze() / export_selected() / process()
├── config.py         424  Every setting; env loading; runtime-settable modes
├── utils.py          172  Stdlib-only helpers (fingerprint, logging, ffprobe, Cancelled)
├── launcher/
│   └── clipforge_launcher.py  82   Source of ClipForge.exe (tiny spawner)
├── pipeline/
│   ├── download.py            125  local file / yt-dlp URL → SourceVideo
│   ├── transcribe.py           56  dispatch by COMPUTE_MODE + transcript cache
│   ├── transcribe_faster_whisper.py  78  CPU backend (medium.en, int8)
│   ├── transcribe_whisper_cpp.py    102  GPU backend (Vulkan subprocess)
│   ├── score.py               697  LLM transcript scoring + global re-rank (podcast)
│   ├── moments.py             475  signal-based moment detection (gaming)
│   ├── audio.py               267  16 kHz WAV, loudness envelope, review strip
│   ├── chat.py                255  optional chat-reaction OCR (gaming, opt-in)
│   ├── layout.py              424  facecam detection + stacked/gameplay layouts
│   ├── reframe.py             419  MediaPipe face-tracking 9:16 crop
│   ├── captions.py            462  ASS caption templates + animations
│   ├── preview.py             154  raw + captioned 480p review previews
│   └── export.py              438  encode + metadata.json + thumbnails
├── prompts/                        scoring.md, rerank.md, titling_gaming.md
├── scripts/                        install_whisper_cpp.{ps1,sh}, build_exe.ps1, make_icon.py
├── assets/                         app icon (.ico/.png)
└── .env.example  requirements.txt  README.md  CLAUDE.md  HANDOFF.md  LICENSE
```

Generated at runtime and gitignored: `.env`, `cache/`, `saved_clips/`,
`models/*.bin|gguf|tflite`, `ClipForge.exe`, `build/`, `whisper.cpp/`.

### The two entry paths

- **CLI** — `main.process()` runs everything in one shot and exports the model's
  top-N picks.
- **UI** — calls `main.analyze()` (stages 1–3) and `main.export_selected()`
  (stages 4–6) separately, with the human review step in between. This split is
  the reason the review editor can exist at all: reframing and captioning are
  expensive, so they're deferred until the user has settled on the clips.

---

## 4. Feature reference

### 4.1 Input
Local file, or any URL yt-dlp handles (YouTube etc.). Produces a `SourceVideo`
carrying path, `video_id`, duration, title and a **fingerprint** — a sha1 over
the file size plus head/middle/tail 1 MiB samples. That fingerprint is the cache
key for every later stage, so a multi-GB file identifies near-instantly.

### 4.2 Transcription — two backends, one contract
Selected by `COMPUTE_MODE`:

| | CPU | GPU (AMD) |
|---|---|---|
| Transcribe | faster-whisper `medium.en`, int8 | whisper.cpp, Vulkan |
| Encode | libx264 crf 20, preset medium | `h264_amf`, vbr_peak 8M |

GPU targets **AMD (Vulkan + h264_amf), never CUDA**. MediaPipe always runs on
CPU. Both backends must return the same transcript dict — `language`, `duration`,
`text`, `backend`, `segments`, and crucially **word-level** `words` with
timestamps, which everything downstream depends on. Cached to
`cache/<fp>.transcript.json`, so switching compute modes reuses the transcript.

### 4.3 Clip selection
`CONTENT_MODE` = `auto` | `podcast` | `gaming`. It picks both the selection
strategy *and* the reframe style.

**Podcast — LLM transcript scoring (`score.py`)**
Words are grouped into timestamped lines, chunked to fit the model's context,
and sent to LM Studio asking for strict JSON clip candidates. Malformed JSON is
repaired and retried. Candidates are clamped to the length window, snapped to
word boundaries, then merged/deduped (overlap by IoU > 0.4 **or** containment >
0.75 of the shorter clip, which catches nested near-duplicates).

**Global re-rank.** Chunks are scored independently, so a score from chunk 1 is
only calibrated against chunk 1 — across a long video the ranking was close to
arbitrary. After merge, one extra request re-scores the whole shortlist
head-to-head on a single scale. It never hard-fails a run: a *partial* answer is
rejected outright rather than mixing two scales, and any error keeps the
original scores. Skipped automatically for single-chunk videos.
`RERANK_ENABLED=0` turns it off.

**Gaming — signal fusion (`moments.py`), no LLM scoring**
Three signals are fused into a moment-score curve:

| Signal | What it catches | Default weight |
|---|---|---|
| loudness | screams, hype, in-game booms | 0.6 |
| excitement | reaction lexicon: exclamations, laughter, swearing, SHOUTING | 1.0 |
| speech density | how much is being said — quiet but engaged explanation | 0.5 |
| chat (opt-in) | chat churn + hype-keyword density | 0.8 |

Each signal is first converted to its excursion **above its own median**
(`_relative_spike`, anchored at the 99th percentile) *before* weighting. This
normalisation is load-bearing, not cosmetic: `analyze_loudness` min-max scales dB
across the video, so raw loudness sits mid-scale through all ordinary speech and
would dominate at *any* weight, while the speech signals sit near zero. That is
exactly how quiet-but-good moments used to be lost.

The curve is then peak-picked, each peak expanded by `MOMENT_PRE_SECONDS` /
`MOMENT_POST_SECONDS` (lead-in longer than tail, because the payoff sits ~55–60%
in), **edges aligned to speech lulls** so cuts land on a pause rather than
mid-sentence, clamped to 30–90 s and deduped. Gaming clips run long on purpose —
easier to trim in review than to lose context.

The LLM is used **only to title** the winners and to contribute
`GAMING_LLM_SCORE_WEIGHT` (0.35) of the final score — it reads the transcript, so
it's the one content-aware part of gaming selection and the counterweight to
picking on noise. **Gaming mode still works with LM Studio down** (generic
titles).

**Auto** probes the video once for a facecam: a large centred face → podcast; a
small corner cam or no face → gaming.

**Candidate pool.** Both modes return the top-N picks plus
`CANDIDATE_POOL_EXTRA` runner-up **alternates**, shown unticked with a 💡 tag so
a weak pick can be swapped for a better runner-up.

### 4.4 Reframe to 9:16
- **Podcast/speaker** (`reframe.py`) — MediaPipe face detection every 0.5 s,
  dominant face drives an EMA-smoothed crop track, interpolated per frame.
  Center-crop when no face is found.
- **Gaming** (`layout.py`) — `detect_facecam()` finds a small webcam by spatial
  clustering of faces gathered from the full frame *plus* four upscaled corner
  crops, so a tiny cam survives even when big in-game faces are present.
  Dispatches to **stacked** (facecam over gameplay), **gameplay** (centre crop)
  or **speaker**. `FACECAM_REGION="x,y,w,h"` overrides detection entirely.
  Decision cached; the probe takes ~1–2 min.

Both own crop geometry only — they yield BGR frames and never encode.

### 4.5 Captions
ASS subtitles burned in by ffmpeg. Seven templates (`normal, mrbeast, hormozi,
karaoke, pop, comic, minimal`) × seven animations (`highlight, box, pop, bounce,
fade, karaoke, none`). Everything is customisable — font, size, vertical
position, colours, words-per-line, uppercase, bold, outline — via template, env
override, CLI flag or the UI, resolved in that order of precedence.

### 4.6 Export
Frames are piped to ffmpeg, captions burned, audio muxed, encoded with the
mode-appropriate codec. Output: `saved_clips/<video_id>/clip_<rank>_<score>.mp4`
plus a `.jpg` thumbnail and `metadata.json`. Only kept clips are saved; transient
previews, per-clip `.ass` files and the shared WAV are cleaned up at the end.

**Re-export is content-aware.** The filename encodes neither the clip bounds nor
the caption style, so an existence check alone would silently reuse a stale
render after a trim or a template change. A render signature (bounds + style +
captions on/off + layout + codec + target size) is compared against
`saved_clips/<id>/.render.json`; only genuinely changed clips re-encode.

### 4.7 The UI (`ui.py`)
A dark "Liquid Glass" interface: translucent cards over a static colour mesh.
Dark mode is forced via a `head` redirect script.

**Two-phase flow.** ① *Find clips* analyses and produces raw 480p previews with
no captions → you review and edit → ② *Export kept clips* applies reframe and
captions only to what survived.

**The review grid** — up to `MAX_SLOTS` (12) cards, two per row. Each card has:
- a raw 480p preview, and a **🎬 Captions** button that burns the current caption
  style into that clip's window at 9:16 so the look can be judged on real footage
- a **context timeline** showing the clip inside the surrounding ±30 s
  (adjustable): audio energy across the window, the clip bright and the padding
  dimmed, and a speech row — so you can see whether the sentence carries on past
  the end. **Click it to move whichever edge is nearer**, and **▶ +context**
  plays the padded window so you can hear the lead-in before committing
- an **editable title** that flows through to `metadata.json` and the results table
- Keep checkbox, exact Start/End boxes, live duration readout
- **four trim steppers per edge** (`−5s −1s +1s +5s`) — on *Start* they extend or
  shorten the lead-in, on *End* the payoff, so each edge both widens and trims
- ↺ reset to the model's original bounds, the window's transcript, and the
  model's reason

Plus a toolbar (Keep all / Keep none, score ↔ timeline sorting, a live
"keeping X of Y · total length" summary), a **🎯 Clip selection** panel (clip
count, alternates, min/max length) and a **✏️ Caption studio** with a live
single-frame preview. Both config panels start collapsed so the primary action
stays above the fold; the Results card stays hidden until an export produces
something. A red ⏹ Stop cancels either phase.

### 4.8 Desktop app
`app.py` boots the Gradio server without blocking and shows it in a **pywebview**
window (Edge WebView2 — Chromium, so the glass CSS, uploads and h264 playback all
work). `ClipForge.exe` is a **tiny PyInstaller launcher** that finds `python` on
PATH and spawns `python app.py` window-less, logging to `cache/app.log` and
popping a MessageBox with the log tail if it dies early.

The heavy ML stack is deliberately **not** frozen into the exe — so **app-code
changes never need a rebuild**. Only launcher or icon changes do
(`scripts/build_exe.ps1`).

### 4.9 Caching
Everything is keyed by the video fingerprint under `cache/`:

| File | Invalidated by |
|---|---|
| `cache/downloads/` | manual delete |
| `<fp>.transcript.json` | `--force` |
| `<fp>.scores.json` | model, prompt text, length/pool settings, `--force` |
| `<fp>.moments.json` | signal weights/bounds signature, `--force` |
| `<fp>.layout.json` | layout choice, `DETECTOR_VERSION`, `FACECAM_REGION`, `--force` |
| `<fp>.chat.json` | chat-OCR signature, `--force` |
| `<fp>.loudness.json` | `--force` (survives export cleanup) |
| `<fp>.16k.wav`, `<fp>_clip_*.ass` | deleted at end of export |
| `cache/clip_previews/*` | export, next analyze, app startup |
| `saved_clips/<id>/.render.json` | per-clip render signature |

`--force` (CLI) / **Ignore cache** (UI) recomputes everything.

---

## 5. What changed in this session

Five commits on top of the initial import, totalling **18 files changed,
+1761 / −619** (measured `1facdd7..4a0ab4f`, i.e. excluding this document).

### `2d25b8b` — docs: refresh CLAUDE.md
Re-verified the assistant guide against every module. Added a repo map, the
transcript/clip-dict data contracts, a cache-file table, and the UI slot-output
contract. Corrected drift (`export_selected` runs stages 4–6, not stage 4).

### `ab4144a` — stale-render bug, global re-rank, review editor
**The bug:** `export_clips` decided a clip was already rendered from
`clip_<rank>_<score>.mp4` merely existing — a key encoding neither the bounds nor
the style. So trimming a clip and re-exporting **silently gave you the old cut**,
and switching caption template did nothing. Confirmed by a test that passes now
and fails on the pre-change code (the trimmed clip produced *zero* re-encodes).
Fixed with the render signature described in §4.6.

**Scoring:** added the global re-rank pass (§4.3). Also fixed two related
defects — JSON-repair retries were appending every failed attempt to the prompt
(three tries could overflow the context and turn a formatting hiccup into a 400),
and they ignored the Stop button between attempts.

**Editing:** trim steppers, editable titles, captioned preview, energy strip.

**Performance:** decode/reframe now overlaps the ffmpeg write via a bounded
producer queue (they previously took turns idling each other); `plan_crop` seeks
once and grabs forward instead of a seek per sample, each of which re-decoded
from the preceding keyframe, and detects on a 640px downscale; cursor instead of
rescanning the crop track per frame; binary search for boundary snapping.

### `4801cee` — dark theme + review UI fixes
Repainted dark, then found two real bugs by actually looking at it in a browser:
- **Review previews and energy strips never rendered unless the app was launched
  from the project root** — Gradio only serves files from the launch cwd, the temp
  dir, or `allowed_paths`, and it drops the value silently. Both `cache/` and
  `saved_clips/` are now declared.
- **A missing ffmpeg surfaced as a raw traceback** — `render_preview` caught only
  `CalledProcessError`, but an absent binary raises `FileNotFoundError`.

Also: the colour mesh had to move from a `::before` at `z-index:-1` (which paints
*behind* the body background and never shows) to real background layers; primary
action moved above the fold; Results card hidden until populated.

### `457195d` — prompts
Rewrote all three against the code that fills and parses them. `scoring.md` got
score calibration, permission to return fewer clips or `[]` rather than pad, a
skip list, and the length mechanics it was blind to (a span over MAX is truncated
and loses its ending). `rerank.md` now states the exact candidate count via a new
`<<N_CANDIDATES>>` token — its failure mode is a partial answer, which is
discarded whole. `titling_gaming.md` says the clip was chosen from audio energy
rather than words, so the moment may not be in the text.

Measured cost: the scoring prompt is resent with every chunk, so the rewrite
costs ~12% of the transcript per chunk at `LM_CONTEXT_TOKENS=4096` and **nothing**
at 15000, where `CHUNK_TOKENS` is the binding limit.

### `4a0ab4f` — rebalance gaming away from loudness
Quiet-but-substantive moments were being missed. Lowering the weight alone
wouldn't have fixed it — see §4.3 for why the baseline, not the weight, was the
cause. Word rate was promoted to a first-class signal; defaults changed
(loudness 1.0 → 0.6, excitement 0.7 → 1.0, new speech 0.5); the LLM's share of
the final score went from a hardcoded 0.25 to a configurable 0.35.

Measured on synthetic tracks: at "quiet, dense talk" the loudness share went
8.9% → 0.0%, and that moment went from scoring **0.75× ordinary background
talking** (i.e. *below* it) to **13.9×** it. End to end — before: both quiet
moments missed entirely, 5 of 6 clips were background noise scoring 100. After:
all four planted moments in rank order, zero background clips.

---

## 6. Configuration

`.env.example` documents every knob inline; copy it to `.env`. The ones that
matter most:

| Knob | Default | Why you'd touch it |
|---|---|---|
| `COMPUTE_MODE` | `cpu` | `gpu` for AMD Vulkan + h264_amf |
| `CONTENT_MODE` | `auto` | force `podcast` / `gaming` if auto-detect is wrong |
| `LM_CONTEXT_TOKENS` | 4096 | **must match** the context the model was loaded with in LM Studio, or scoring 400s |
| `TOP_N_CLIPS` / `CANDIDATE_POOL_EXTRA` | 10 / 4 | how many picks and alternates |
| `MIN/MAX_CLIP_SECONDS` | 25 / 70 | podcast clip length window |
| `MOMENT_MIN/MAX_SECONDS` | 30 / 90 | gaming clip length window |
| `SIGNAL_WEIGHT_*` | 0.6 / 1.0 / 0.5 / 0.8 | rebalance gaming selection — only the *ratio* matters |
| `GAMING_LLM_SCORE_WEIGHT` | 0.35 | how content-aware the gaming score is |
| `RERANK_ENABLED` | 1 | turn off the extra re-rank request |
| `CAPTION_TEMPLATE` | `normal` | default caption look |
| `FACECAM_REGION` | — | override facecam detection when it's unreliable |
| `CHAT_OCR_ENABLED` | 0 | opt-in chat signal; needs Tesseract |

Values the UI flips mid-session (`compute_mode`, `content_mode`, `layout`,
`lm_studio_model`) are **getter/setter functions**, not module constants — read
them at call time.

---

## 7. Verification status — read this before trusting anything

This is the part most worth being precise about.

**Verified in a real browser** (Gradio 6.22 + Chromium via Playwright, with
`main.analyze` stubbed): the UI builds and boots, the dark theme applies
(`rgb(8,10,16)`), the review grid renders, energy strips render, titles are
editable, a `−5s` trim moves Start `62 → 57` with the duration line, summary
total and strip all updating live, and dropdowns still open above the glass.

**Verified by scripted checks** (no model or ffmpeg needed): the export render
signature reacts to bounds/style/captions/layout/codec, and the re-export flow
re-renders edited clips while still skipping unchanged ones — *and fails on the
pre-change code*, so the test discriminates. The encode threading survives
cancel, producer exceptions and broken pipes with no thread leaks. The re-rank
applies full answers, rejects partial ones, keeps originals on garbage, doesn't
grow retry prompts, and honours cancellation. Prompt placeholders all resolve and
every documented example parses with the real parser. The gaming rebalance
measurements in §5.

**NOT verified — the important caveat.** Nothing here has run against real video.
This environment has no ffmpeg, no LM Studio, no GPU. That means:
- the full path (download → whisper → LM Studio → reframe → encode) has only ever
  run on the owner's machine
- **selection quality is unmeasured** — the prompt rewrites and the signal
  rebalance are informed and internally consistent, but no real model or real
  footage has judged them
- the gaming rebalance is validated on *synthetic* signal tracks shaped like the
  real ones; a real VOD will differ
- UI checks ran on Gradio 6.22; the owner's machine has 6.16

Nothing in the codebase has a test suite or CI. Verification is compile/import,
the scripted checks above, headless screenshots, and real runs on the owner's
machine.

---

## 8. Suggested next steps

1. **Run it on one real video, both modes.** That's the single highest-value
   thing left, and it's the only way to judge the prompt and rebalance work. The
   gaming cache is invalidated (`moments-v3` → `v4`), so the first gaming run
   re-analyses.
2. **A/B the re-rank** on a long podcast: run with `RERANK_ENABLED=1` and `0` and
   diff the two `cache/<fp>.scores.json` files.
3. **Tune signal weights against real footage** if gaming over- or under-selects.
   `SIGNAL_WEIGHT_SPEECH` up if quiet storytelling is skipped;
   `SIGNAL_WEIGHT_LOUDNESS` up if you only want big reactions.
4. **Consider a small test suite.** The scripted checks written this session were
   throwaway scratch files and are gone. The three worth keeping permanently are
   the re-export signature test, the encode-threading test and the prompt
   conformance test — all run without ffmpeg or a model.

---

## 9. Gotchas

`CLAUDE.md` §"Conventions & gotchas" is the authoritative list — it's specific
and hard-won, and duplicating it here would let the copies drift. The ones most
likely to bite:

- **Empty env vars**: a set-but-blank `.env` line returns `""`, not the default.
  Keep optional vars commented in `.env.example`.
- **Gradio `allowed_paths`** is required for anything served from `cache/` or
  `saved_clips/` — without it the review grid silently renders empty.
- **ASS `[Events] Format:` must include `MarginV`**, or libass prepends a stray
  comma to every caption.
- **ffmpeg + `.ass` paths**: run ffmpeg with `cwd` set to the `.ass` folder and
  reference it by bare filename.
- **Never animate a large `blur()`/`backdrop-filter` layer** — it pegged the GPU
  to ~70%. The mesh is intentionally static.
- **Windows MAX_PATH**: build whisper.cpp into a short path (`C:\wc`).
- **`.ps1` files must be pure ASCII** — PowerShell 5.1 reads BOM-less files as
  ANSI.
- **Export cache is by content, not filename** — extend `_render_signature()`
  whenever you add something that changes rendered pixels.
