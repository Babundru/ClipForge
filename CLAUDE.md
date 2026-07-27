# CLAUDE.md — ClipForge

Instructions & context for Claude Code. Read this before changing anything.
(End-user setup lives in `README.md`; this file is the assistant's mental model,
the current machine state, and the gotchas that will bite you if ignored.)

## What this is
**ClipForge** is a fully-offline "Opus Clips" clone. Input a long video (local
file or YouTube URL) → it auto-extracts the most engaging moments and exports
**9:16 vertical clips with burned-in word-by-word captions** for TikTok/Shorts/
Reels. Nothing leaves the machine: transcription is local, clip selection runs
against a **local LM Studio** model, all video work is local ffmpeg.

Project root is this `clipforge/` folder (the repo lives one level under the
working dir `…/opus clips clone/`). Run commands from inside `clipforge/`.

## Current status — where we left off
Everything is **built and working end-to-end**, including GPU. **Gaming support
(Phase 1)** has been added: a `CONTENT_MODE` switch (auto/podcast/gaming),
signal-based moment detection for gaming, and facecam-aware 9:16 layouts. See
"Content modes (podcast vs gaming)" below. **Phase 2 chat-reaction OCR is now
built** (`pipeline/chat.py`) — optional, behind `CHAT_OCR_ENABLED` + a Tesseract
install; skipped gracefully when unavailable.
- All 7 pipeline stages implemented and tested. CPU and **AMD GPU** paths both
  verified (h264_amf encode + whisper.cpp Vulkan transcription confirmed on the
  user's RX 6750 XT).
- **Caption template system** (Opus-style presets + full customization) is done.
- **Gradio UI** restyled as Apple **"Liquid Glass"**, with a **caption studio**
  (live preview, vertical-position slider), a **Stop button**, and forced light mode.
- Scoring is **context-aware** (chunks sized to the model's context window).
- **Two-phase review flow**: the UI splits into ① *Find clips* (analyze →
  raw 480p previews, NO captions) and ② *Export kept clips*. The user previews each
  raw cut, edits Start/End to change length (show more before/after), unticks
  **Keep** to cut a clip (re-tick = undo), Resets to the model's pick, then exports
  only the kept/edited clips (reframe + captions applied at export).
- Verified live: analyze produced 6 real clips + previews on the user's video, and
  edited-bounds export was confirmed.
- **Review/selection upgrade** (newest): selection now returns a candidate **pool**
  — top-N picks (`selected: true`) plus `CANDIDATE_POOL_EXTRA` (default 4)
  runner-up **alternates** (`selected: false`, shown unticked with a 💡 tag) in both
  podcast (`score.py`) and gaming (`moments.py`); dedupe also catches **nested**
  clips (containment ≥0.75 of the shorter, on top of IoU). The UI gained a
  **"🎯 Clip selection" accordion** (clip count, alternates, auto/custom min-max
  length — overrides apply to both podcast and gaming windows via
  `main.analyze(min_seconds/max_seconds/pool_extra)`), and the review step became a
  **two-column card grid** with: Keep all / Keep none, score↔timeline **sorting**
  (`resort_clips` carries Keep/Start/End edits over), per-card **⏪−5s/+5s⏩ widen**
  buttons (auto re-cut the preview), a live `⏱ start → end · Ns` duration line, a
  per-clip **transcript accordion**, and a live "Keeping X / Y · total length"
  summary. Slot events use `.input` (not `.change`) so programmatic refills don't
  cascade. The one-shot CLI (`process`) exports only `selected` clips; the CLI has
  `--min-seconds/--max-seconds`. Verified via compile/import + headless-Chrome
  screenshots of a seeded review grid.
- **Desktop app**: `app.py` + `ClipForge.exe` + a Desktop shortcut — the Gradio UI
  in a native pywebview/WebView2 window. See "How to run" below. Verified
  end-to-end (exe → launcher → server → window → clean shutdown).
- **Perf/leak pass** done across the pipeline (streamed loudness, single-model
  whisper cache, zero-copy encode writes, shared face detector, closed LLM
  clients, parallel previews, capped UI log, startup preview sweep). See
  "Perf/leak invariants" below — don't regress them.

If the user says "continue", there is no pending build step — ask what they want,
or check recent conversation. Most recent work: the desktop app and the
perf/leak pass.

## How to run
```powershell
# from clipforge/
ClipForge.exe                                 # desktop app (native window) — the user's main entry
python app.py                                 # same desktop window, manual start
python app.py --smoke                         # boot + health-check, no window (for verification)
python main.py "C:\path\video.mp4"            # CLI, uses .env COMPUTE_MODE
python main.py "https://youtu.be/ID" --mode gpu
python main.py --list-models                  # ping LM Studio
python main.py --list-templates               # caption presets
python ui.py                                  # Gradio web UI in the browser
```

**Desktop app** (newest): `app.py` boots the Gradio server (`prevent_thread_lock`)
and shows it in a **pywebview** native window (Edge WebView2 — Chromium, so the
glass CSS/uploads/h264 all work; closing the window `demo.close()`s + `os._exit`s,
flushing stdio first). `ClipForge.exe` (project root; also a Desktop shortcut) is a
**tiny PyInstaller launcher** (`launcher/clipforge_launcher.py`) that finds `python`
on PATH and spawns `python app.py` window-less with output to `cache/app.log`,
popping a MessageBox with the log tail if it dies within ~8 s. The heavy ML stack
is deliberately NOT frozen into the exe (gradio/mediapipe freeze badly, GBs, and
the pipeline depends on machine-local ffmpeg/LM Studio/whisper.cpp anyway) — so
**app-code changes need no rebuild**; rebuild via `scripts/build_exe.ps1` only for
launcher/icon changes (icon: `scripts/make_icon.py` → `assets/clipforge.ico`).
Gotcha: keep `.ps1` files **pure ASCII** — PowerShell 5.1 reads BOM-less files as
ANSI and UTF-8 em dashes decode to curly quotes that break parsing. `build/` is
PyInstaller scratch; safe to delete.
Kept clips → `saved_clips/<video_id>/clip_<rank>_<score>.mp4` + `metadata.json`
(`config.SAVED_DIR`). Only kept clips are saved; transient raw previews
(`cache/clip_previews/`), per-clip temp `.ass`, and the 16 kHz WAV + raw
whisper JSON are auto-deleted to save disk.

## Pipeline (stages → files)
`main.process()` = the one-shot CLI path; the UI calls `main.analyze()` +
`main.export_selected()` separately (see "Pipeline split" below).

1. **Download** — `pipeline/download.py`: local file or yt-dlp URL → `SourceVideo`
   (path, video_id, fingerprint, duration). Fingerprint = fast partial-hash, used
   as the cache key.
2. **Transcribe** — `pipeline/transcribe.py` dispatches by `COMPUTE_MODE`:
   - CPU → `transcribe_faster_whisper.py` (faster-whisper `medium.en`, int8).
   - GPU → `transcribe_whisper_cpp.py` (whisper.cpp Vulkan subprocess; extracts
     16 kHz WAV via ffmpeg, runs with `--max-len 1 --split-on-word -oj`, parses
     JSON → word timestamps). Cached to `cache/<fp>.transcript.json`.
3. **Score** — `pipeline/score.py`: OpenAI SDK → LM Studio. Builds timestamped
   "lines" from words, **chunks to fit the model context**, asks for strict JSON
   `[{start,end,title,score,reason}]`, repairs/retries bad JSON, clamps clips to
   25–70 s, snaps to word boundaries, merges/dedupes overlaps, keeps top-N.
   Cached to `cache/<fp>.scores.json` (keyed by model+prompt signature).
   Prompt is `prompts/scoring.md` (editable, uses `<<TOP_N_CLIPS>>` etc. tokens).
4. **Reframe** — `pipeline/reframe.py`: MediaPipe face detection on frames every
   0.5 s → dominant face → EMA-smoothed crop track → per-frame 9:16 crop. Center-
   crop when no face. Owns crop geometry + yields BGR frames; does NOT encode.
5. **Captions** — `pipeline/captions.py`: builds an ASS file (templates +
   animations). Burned in by export's ffmpeg `ass` filter.
6. **Export** — `pipeline/export.py`: `encode_from_frames()` pipes reframed frames
   to ffmpeg → optional caption burn → audio mux → **mode-aware encoder**
   (libx264 CPU / h264_amf GPU). `export_clips()` writes clips + `metadata.json`
   + thumbnails.

**Pipeline split** (for the review step): `main.analyze()` runs stages 1–3 and
returns `{src, transcript, clips}` (+ raw previews via `pipeline/preview.py`'s
`extract_raw_clip()` — fast 480p cuts cached by bounds). `main.export_selected()`
runs stage 4 on the user's kept/edited clips. `main.process()` = analyze+export
(one-shot, used by the CLI). The UI calls `analyze`/`export_selected` separately.

Top-level: `config.py` (all settings/env), `utils.py` (hashing, logging,
ffprobe, `Cancelled` exception, UTF-8 stdout).

**UI review step** (`ui.py`): `analyze_fn` streams ①, stores results in
`gr.State` (clips/src/transcript), and `populate_slots(clips, transcript)` fills a
fixed set of `MAX_SLOTS` (12) clip cards laid out 2-per-row (raw `gr.Video`,
Start/End `gr.Number`, Keep checkbox, ⏪−5s/Preview/+5s⏩/↺ buttons, duration line,
transcript accordion). Picks + alternates share the slots (extras capped to
`MAX_SLOTS - top_n` in `analyze_fn`). `populate_slots` returns
`[review_section, summary] + 9 updates/slot` — keep that count in sync with
`slot_outputs` or every event errors. `export_fn` collects the kept rows' bounds
and runs ②.

## Content modes (podcast vs gaming)
`CONTENT_MODE` = `auto` | `podcast` | `gaming` (config getter/setter mirrors
`COMPUTE_MODE`; the UI radio + `--content-mode` flip it). It selects **both the
clip-selection strategy and the reframe**:

- **podcast** — original path: `score.score()` (LLM transcript scoring) +
  `reframe.py` face-tracking crop.
- **gaming** — `moments.find_moments()` (NO LLM scoring): fuses an **audio
  loudness** envelope (`pipeline/audio.py`, RMS from the shared 16 kHz WAV) with a
  **speech-excitement** signal (exclamations/laughter/swearing/word-rate bursts)
  into a moment-score curve, peak-picks, then expands each peak by
  `MOMENT_PRE_SECONDS`/`MOMENT_POST_SECONDS` (lead-in > tail), **aligns edges to
  speech lulls** (`_phrase_boundaries`/`_align_start`/`_align_end` — cut on a pause,
  not mid-sentence), clamps to `MOMENT_MIN/MAX_SECONDS` (default 30–90 s; gaming
  clips run long on purpose so the user trims down), via `score.snap_and_clamp`
  (now takes `min_seconds`/`max_seconds`), dedupes via `score.merge_candidates`. The
  LLM is used **only to title** the winners (`prompts/titling_gaming.md`,
  `GAMING_TITLES`, optional — gaming works with LM Studio down). Cached to
  `cache/<fp>.moments.json`. **Optional 3rd signal**: chat-reaction OCR
  (`pipeline/chat.py`, `CHAT_OCR_ENABLED`) — locates the chat column, OCRs it with
  pytesseract/Tesseract, and scores **text churn + hype-keyword density**; built
  as a `chat_track` in `main.analyze` and fused via `SIGNAL_WEIGHT_CHAT` (cached
  `cache/<fp>.chat.json`; degrades to "skip" if Tesseract is absent).
- **auto** — probes the video once for a facecam and decides: large centered face
  → podcast; small corner facecam or no face → gaming.

**Gaming reframe** (`pipeline/layout.py`): `decide_layout()` runs `detect_facecam()`
(classifies facecam vs talking-head vs none) and caches a decision to
`cache/<fp>.layout.json`. **`detect_facecam` finds a small corner cam by spatial
clustering** (`_dominant_cluster`) of *all* faces gathered from the full frame **plus
4 upscaled corner crops** (`_detect_multi`, via `reframe.detect_all_boxes`) — so a
tiny cam survives even when big in-game faces are present (the old "pick the largest
face" mislabeled gameplay as talking-head). `FACECAM_REGION="x,y,w,h"` (fractions)
**manually overrides** detection. `decide_layout` now **reuses a cached decision**
(keyed by `detector_version` + `layout_choice`); `--force` or a region override
re-probes (the probe is ~1–2 min, sampled `FACECAM_MAX_SAMPLES`× the whole video).
`LAYOUT` = `auto|stacked|gameplay|speaker`. `export.export_clips` reads the cache
and dispatches: **stacked** (facecam over gameplay, composited via
`iter_layout_frames`) / **gameplay** (center 9:16 crop) / else the existing
`reframe` crop (speaker/podcast). `encode_from_frames` is unchanged — layouts just
yield plain BGR frames.

Key gotchas: the shared 16 kHz WAV (`audio.extract_pcm16k`) is now **kept** through
the run (whisper.cpp no longer deletes it) and cleaned up at the end of
`export_clips`. `find_moments` needs the WAV, so it works in CPU mode too
(faster-whisper doesn't make one — `audio.extract_pcm16k` does).

## Perf/leak invariants (don't regress these)
A leak/optimization pass (2026-06-11) established, with the desktop app being a
long-lived process in mind:
- `audio.analyze_loudness` **streams** the WAV block-by-block (verified
  bit-identical to the old whole-file path) — never `readframes(n)` the whole
  file; a 3 h VOD is ~1 GB decoded.
- `transcribe_faster_whisper._MODEL_CACHE` holds **one** model (cleared before
  loading a different one) — each pins 1–2 GB RAM.
- `export.encode_from_frames` writes C-contiguous ndarrays **directly** to ffmpeg
  stdin (buffer protocol; skips a ~6 MB/frame `tobytes()` copy) and closes the
  stderr pipe via `_close_quiet` on all paths.
- `export.export_clips` shares **one** `FaceCenterDetector` across all clips
  (`plan_crop(..., detector=)`; closed in a `finally`).
- LM Studio clients are **closed** after use (`score.score`,
  `moments._title_clips`) — httpx pools otherwise pile up per run.
- `main.analyze` cuts raw previews with a 3-worker `ThreadPoolExecutor`
  (`cancel_futures=True` on Cancelled).
- `ui.py` caps the in-memory log buffer at 500 lines (the buffer itself, not
  just the displayed slice).
- `app.py` sweeps stale `cache/clip_previews/` at startup (orphaned when the
  previous session closed without exporting).

## Compute modes
Single env var `COMPUTE_MODE` = `cpu` | `gpu`. **GPU targets AMD (Vulkan +
h264_amf), never CUDA.**
| | CPU | GPU (AMD) |
|---|---|---|
| Transcribe | faster-whisper medium.en int8 | whisper.cpp (Vulkan) |
| Encode | libx264 crf 20 | h264_amf 8M bitrate |
MediaPipe always runs on CPU. The UI radio + `--mode` flip it at runtime via
`config.set_compute_mode()`.

## Key dependencies & wiring
- **LM Studio** (the "brain"): OpenAI-compatible server at `LM_STUDIO_URL`
  (`http://localhost:1234/v1`), dummy key `"lm-studio"`, model via
  `LM_STUDIO_MODEL` (blank → first available). `score.ensure_server()` pings on
  startup and fails loudly if down.
- **faster-whisper / whisper.cpp**, **MediaPipe** (Tasks API), **ffmpeg/ffprobe**
  (system binaries), **Gradio** (UI), yt-dlp, opencv, openai SDK, numpy.

## Configuration (`.env`)
Copy `.env.example` → `.env`. All knobs there. Important ones: `COMPUTE_MODE`,
`LM_STUDIO_URL/MODEL`, `LM_CONTEXT_TOKENS` (match the model's loaded context!),
`WHISPER_CPP_BIN`, `WHISPER_MODEL_PATH`, `MIN/MAX_CLIP_SECONDS`, `CAPTION_TEMPLATE`.
Per-stage caching in `cache/`; `--force` recomputes.

## Caption system (`pipeline/captions.py`)
- `CaptionStyle` dataclass + `TEMPLATES` dict: `normal, mrbeast, hormozi, karaoke,
  pop, comic, minimal`. Animations: `highlight, box, pop, bounce, fade, karaoke,
  none`.
- `resolve_style(template, overrides)` merges template ← env overrides ← explicit.
- Position = `margin_v` (px from bottom; captions are bottom-anchored, alignment 2).
- UI "Caption studio" exposes font/size/vertical-position/animation/colours/
  words-per-line/uppercase/bold with a **live preview** (`render_preview()` burns
  one frame to PNG). Add new looks by editing `TEMPLATES`.

## This machine's setup (last known — verify if unsure)
- **Python 3.13.13** (spec said 3.11; code is compatible).
- **MediaPipe 0.10.35 = Tasks API only** (`mp.solutions` does NOT exist). reframe
  supports both APIs; Tasks needs `models/blaze_face_short_range.tflite`
  (auto-downloaded).
- **Gradio 6.16** — `css`/`head`/`theme`/`js` go on `launch()`, NOT `Blocks()`.
- **ffmpeg 8.1.1** with working `h264_amf`; GPU = **AMD Radeon RX 6750 XT**.
- **GPU stack installed**: cmake 4.3.3, **Vulkan SDK 1.4.350.0**. whisper.cpp built
  with Vulkan into **`C:\wc`** (NOT the repo — see MAX_PATH gotcha); binary
  `C:\wc\bin\Release\whisper-cli.exe`. `.env` has `COMPUTE_MODE=gpu`,
  `WHISPER_CPP_BIN=C:/wc/bin/Release/whisper-cli.exe`. Model
  `models/ggml-medium.en.bin`. If `C:\wc` is gone, rerun
  `scripts/install_whisper_cpp.ps1` (now builds to `%USERPROFILE%\wcb`).
- **LM Studio**: user runs `qwen2.5-14b-instruct-1m`, context set to **15000**
  (`.env` `LM_CONTEXT_TOKENS=15000`). Must keep this in sync with LM Studio's
  loaded context or scoring 400s.

## Conventions & gotchas (DON'T re-break these)
- **Empty env vars**: a set-but-blank `.env` line (e.g. `FACE_MODEL_PATH=`) makes
  `os.environ.get(k, default)` return `""`, not the default. Path getters in
  `config.py` use `os.environ.get(k,"").strip() or default`. Keep optional vars
  COMMENTED in `.env.example`.
- **Windows MAX_PATH (260)**: whisper.cpp's Vulkan shader gen nests deep build
  paths; building under the long project path fails (`MSB3491`). Build into a
  SHORT path (`C:\wc` / `~/wcb`).
- **ASS captions**: the `[Events] Format:` line MUST include `MarginV`, else
  libass treats a field as text and prepends a stray comma to every caption.
- **GPU/CSS**: never put an infinite CSS `animation` on a big `blur()`/
  `backdrop-filter` layer — it pegged the browser GPU to ~70%. The Liquid-Glass
  mesh background is intentionally static.
- **Gradio dropdowns + glass**: `backdrop-filter` on a card creates a stacking
  context that hides dropdown menus. It lives on `.glass-card::before`, not the
  card. Keep it that way.
- **Gradio ColorPicker** is a `button.dialog-button` with an inline `background`
  colour — exclude it from generic `button` background overrides
  (`:not(.dialog-button)`) or the swatch vanishes.
- **Light mode forced** via a `head` redirect script (the glass is light-designed).
- **h264_amf** rejects tiny resolutions (test with realistic sizes like 1080×1920,
  not 64×64).
- **Stop button**: `_CANCEL` threading.Event (set with `queue=False`) checked in
  `process`/`score`/`export_clips`/`encode_from_frames`; raises `utils.Cancelled`.

## How to verify changes
- **No browser-automation libs by default**; use **headless Chrome** to screenshot
  the live UI: `chrome --headless=new --disable-gpu --window-size=W,H
  --virtual-time-budget=8000 --screenshot=out.png http://127.0.0.1:PORT/?__theme=light`.
  For interaction (open a dropdown) use CDP via `websocket-client` +
  `--remote-allow-origins=*` (see prior sessions).
- Caption looks: `render_preview()` burns one frame to PNG — fast way to eyeball
  a style without a full clip.
- Run the server on a spare port (`GRADIO_SERVER_PORT=78xx python ui.py`), poll
  with curl, screenshot, then stop the process by its listening port.
- `python -m compileall -q .` + `import main, ui` for a quick sanity check.
