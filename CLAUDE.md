# CLAUDE.md — ClipForge

Instructions & context for AI assistants working on this repo. Read this before
changing anything. (End-user setup lives in `README.md`; a feature-by-feature tour
and the recent-work log live in `HANDOFF.md`; this file is the assistant's mental
model: architecture, invariants, and the gotchas that will bite you if ignored.)

## What this is
**ClipForge** is a fully-offline "Opus Clips" clone. Input a long video (local
file or YouTube URL) → it auto-extracts the most engaging moments and exports
**9:16 vertical clips with burned-in word-by-word captions** for TikTok/Shorts/
Reels. Nothing leaves the machine: transcription is local (faster-whisper or
whisper.cpp), clip selection runs against a **local LM Studio** model, all video
work is local ffmpeg.

The repo root **is** the project root — run every command from here. MIT
licensed. Primary target platform is **Windows + AMD GPU** (the owner's machine);
the Python code is cross-platform, the `.ps1` scripts and `ClipForge.exe` are not.

## Repo layout
```
ClipForge/
├── app.py            Desktop app: Gradio server inside a native pywebview window
├── ui.py             Gradio interface (UI, review grid, caption studio)
├── main.py           CLI + orchestration: analyze() / export_selected() / process()
├── config.py         All settings & env loading; runtime-settable modes
├── console.py        Run console: stage weights, progress/ETA, log → HTML (+ its CSS)
├── utils.py          Stdlib-only helpers (fingerprint, logging, ffprobe, Cancelled)
├── launcher/clipforge_launcher.py   Source of ClipForge.exe (tiny spawner)
├── pipeline/
│   ├── download.py                  local file / yt-dlp URL → SourceVideo
│   ├── transcribe.py                dispatch by COMPUTE_MODE + transcript cache
│   ├── transcribe_faster_whisper.py CPU backend (medium.en, int8)
│   ├── transcribe_whisper_cpp.py    GPU backend (Vulkan subprocess)
│   ├── score.py                     LLM transcript scoring + global re-rank (podcast)
│   ├── moments.py                   signal-based moment detection (gaming selection)
│   ├── audio.py                     16 kHz WAV, loudness envelope, review timeline
│   ├── chat.py                      optional chat-reaction OCR (gaming, Phase 2)
│   ├── layout.py                    facecam detection + stacked/gameplay layouts
│   ├── reframe.py                   MediaPipe face-tracking 9:16 crop
│   ├── captions.py                  ASS caption templates + animations
│   ├── preview.py                   raw + captioned 480p review previews
│   └── export.py                    encode + metadata.json + thumbnails
├── prompts/          scoring.md, rerank.md, titling_gaming.md (token-substituted)
├── scripts/          install_whisper_cpp.{ps1,sh}, build_exe.ps1, make_icon.py
├── assets/           app icon (.ico/.png)
└── .env.example  requirements.txt  README.md  LICENSE
```
Gitignored / generated at runtime: `.env`, `cache/`, `saved_clips/`, `models/*.bin|gguf|tflite`,
`ClipForge.exe`, `build/`, `whisper.cpp/`.

## Project state
Built and working end-to-end on CPU and **AMD GPU** (h264_amf encode +
whisper.cpp Vulkan transcription verified on an RX 6750 XT). Feature-complete
areas — treat these as done, not in-flight:

- **Six pipeline stages** (download → transcribe → select → reframe → captions →
  export), each independently cached under `cache/`.
- **Two content modes**: podcast (LLM transcript scoring + face-tracking crop)
  and gaming (signal-based moment detection + facecam-aware layouts), plus `auto`.
  Gaming Phase 2 chat-reaction OCR is built and optional (`CHAT_OCR_ENABLED`).
- **Caption template system** (Opus-style presets + full customization) with a
  live preview.
- **Dark "Liquid Glass" UI**: dark translucent cards over a static colour mesh,
  forced dark theme, primary action above the fold, config panels collapsed, and
  the Results card hidden until an export produces something.
- **Two-phase review flow** in the UI: ① *Find clips* (analyze → raw 480p
  previews, no captions) → user edits/keeps → ② *Export kept clips* (reframe +
  captions applied only at export).
- **Candidate pool**: selection returns top-N picks (`selected: true`) plus
  `CANDIDATE_POOL_EXTRA` runner-up **alternates** (`selected: false`, shown
  unticked with a 💡 tag) in both modes.
- **Desktop app**: `app.py` + `ClipForge.exe` (a Desktop shortcut on the owner's
  machine) — the Gradio UI in a native WebView2 window.
- **Perf/leak pass** across the pipeline — see "Perf/leak invariants"; don't regress.

## How to run
```powershell
# from the repo root
ClipForge.exe                                 # desktop app (native window) — main entry
python app.py                                 # same desktop window, manual start
python app.py --smoke                         # boot + HTTP health-check, no window
python ui.py                                  # Gradio web UI in the browser
python main.py "C:\path\video.mp4"            # CLI, uses .env COMPUTE_MODE
python main.py "https://youtu.be/ID" --mode gpu --content-mode gaming
python main.py --list-models                  # ping LM Studio
python main.py --list-templates               # caption presets
```
CLI flags: `--mode cpu|gpu`, `--content-mode auto|podcast|gaming`,
`--layout auto|stacked|gameplay|speaker`, `--model`, `--top-n`,
`--min-seconds/--max-seconds`, `--no-captions`, `--force`, plus a `captions`
group (`--caption-template/-font/-size/-position/-animation/-color/-text-color`).

**Desktop app**: `app.py` boots the Gradio server (`prevent_thread_lock`) and
shows it in a **pywebview** window (Edge WebView2 — Chromium, so the glass CSS,
uploads and h264 playback all work); closing the window `demo.close()`s and
`os._exit`s after flushing stdio. `ClipForge.exe` is a **tiny PyInstaller
launcher** (`launcher/clipforge_launcher.py`) that finds `python` on PATH and
spawns `python app.py` window-less with output to `cache/app.log`, popping a
MessageBox with the log tail if it dies within ~8 s. The heavy ML stack is
deliberately **not** frozen into the exe (gradio/mediapipe freeze badly and the
pipeline needs machine-local ffmpeg/LM Studio/whisper.cpp anyway) — so **app-code
changes need no rebuild**. Rebuild via `scripts/build_exe.ps1` only for
launcher/icon changes (icon: `scripts/make_icon.py` → `assets/clipforge.ico`).
`build/` is PyInstaller scratch; safe to delete.

Kept clips → `saved_clips/<video_id>/clip_<rank>_<score>.mp4` + `.jpg` thumbnail
+ `metadata.json` (`config.SAVED_DIR`). Only kept clips are saved; transient raw
previews, per-clip temp `.ass`, and the 16 kHz WAV are auto-deleted at the end of
`export_clips`.

## Pipeline (stages → files)
`main.process()` = the one-shot CLI path; the UI calls `main.analyze()` +
`main.export_selected()` separately (see "Pipeline split").

1. **Download** — `pipeline/download.py`: local file or yt-dlp URL → `SourceVideo`
   (path, video_id, fingerprint, duration, title, source). Fingerprint =
   size + head/middle/tail sha1 sample (`utils.file_fingerprint`), used as the
   cache key everywhere.
2. **Transcribe** — `pipeline/transcribe.py` dispatches by `COMPUTE_MODE`:
   - CPU → `transcribe_faster_whisper.py` (faster-whisper `medium.en`, int8).
   - GPU → `transcribe_whisper_cpp.py` (whisper.cpp Vulkan subprocess; extracts
     the shared 16 kHz WAV via ffmpeg, runs `--max-len 1 --split-on-word -oj`,
     parses JSON → word timestamps).
   Both must satisfy the transcript contract (below). Cached to
   `cache/<fp>.transcript.json`.
3. **Select** — podcast: `pipeline/score.py` (LM Studio). Gaming:
   `pipeline/moments.py` (signals). Both return the same clip-dict shape.
4. **Reframe** — `pipeline/reframe.py`: MediaPipe face detection every 0.5 s →
   dominant face → EMA-smoothed crop track → per-frame 9:16 crop; center-crop
   when no face. Gaming uses `pipeline/layout.py` instead. Both own crop geometry
   and **yield BGR frames; they do not encode**.
5. **Captions** — `pipeline/captions.py`: builds an ASS file (templates +
   animations), burned in by export's ffmpeg `ass` filter.
6. **Export** — `pipeline/export.py`: `encode_from_frames()` pipes frames to
   ffmpeg → optional caption burn → audio mux → **mode-aware encoder** (libx264
   CPU / h264_amf GPU). `export_clips()` picks reframe-vs-layout, writes clips,
   thumbnails and `metadata.json`, then cleans up temp files.

**Pipeline split**: `main.analyze()` runs stages 1–3 and returns
`{src, transcript, clips}` (+ raw previews via `pipeline/preview.py`'s
`extract_raw_clip()` when `make_previews=True` — fast 480p cuts cached by
bounds). `main.export_selected()` runs stages 4–6 on the user's kept/edited
clips. `main.process()` = analyze + export of the `selected` clips (CLI only).

### Data contracts (keep these stable)
Transcript dict (documented in `pipeline/transcribe.py`; every backend must match):
```python
{"language": "en", "duration": 1234.5, "text": "...", "backend": "faster-whisper (CPU)",
 "segments": [{"start": s, "end": e, "text": "..."}],
 "words":    [{"start": s, "end": e, "word": "Hello"}]}   # word-level is required
```
Clip dict (`score.ClipCandidate.as_dict()` + annotations added by `main.analyze`):
```python
{"start", "end", "duration", "title", "score" (0-100 int), "reason",
 "selected": bool,          # top-N pick vs 💡 alternate
 "orig_start", "orig_end",  # the model's original bounds (for ↺ Reset)
 "preview": "path|None"}    # raw 480p cut, only when make_previews
```
`export_clips` output rows add `rank`, `file`, `path`, `thumbnail(_path)`.

## Selection modes (podcast vs gaming)
`CONTENT_MODE` = `auto` | `podcast` | `gaming` (config getter/setter mirrors
`COMPUTE_MODE`; the UI radio and `--content-mode` flip it at runtime). It selects
**both the clip-selection strategy and the reframe**:

- **podcast** — `score.score()`: builds timestamped "lines" from words, **chunks
  to fit the model's context** (`LM_CONTEXT_TOKENS − LM_COMPLETION_RESERVE −
  system prompt`, capped by `CHUNK_TOKENS`), asks for strict JSON
  `[{start,end,title,score,reason}]`, repairs/retries bad JSON
  (`extract_json_array`/`_light_repair`), clamps to `MIN/MAX_CLIP_SECONDS`, snaps
  to word boundaries, merges/dedupes, keeps `TOP_N_CLIPS + CANDIDATE_POOL_EXTRA`.
  Prompt: `prompts/scoring.md` (uses `<<TOP_N_CLIPS>>`-style tokens). Cached to
  `cache/<fp>.scores.json`, keyed by model + prompt text + length/pool settings.
  Reframe: `reframe.py` face-tracking crop.
  **Global re-rank** (`rerank_candidates`, `RERANK_ENABLED`, `prompts/rerank.md`):
  chunks are scored independently, so a score from chunk 1 is only calibrated
  against chunk 1 — across a long video the ranking is close to arbitrary. After
  merge/dedupe, one extra request re-scores the whole shortlist head-to-head.
  Skipped for single-chunk videos. It **never** hard-fails a run: a partial answer
  (fewer scores than candidates) is rejected outright rather than mixing two
  scales, and any error keeps the original scores.
- **gaming** — `moments.find_moments()` (**no LLM scoring**): fuses three signals
  into a moment-score curve — **audio loudness** (`pipeline/audio.py`, RMS off the
  shared 16 kHz WAV), **speech excitement** (exclamations/laughter/swearing) and
  **speech density** (word rate — what a quiet but engaged explanation rides on).
  Each is first converted by `_relative_spike()` to its excursion **above its own
  median**, anchored at the `SPIKE_ANCHOR_PCT` (99th) percentile, *then* weighted
  (`SIGNAL_WEIGHT_*`, divided by their sum). This normalisation is load-bearing:
  `analyze_loudness` min-max scales dB across the video, so raw loudness sits
  mid-scale through all ordinary speech and dominates at **any** weight, while the
  speech signals sit near zero — that is how quiet-but-good moments were lost. The
  anchor matters too: at the 95th percentile 5% of every signal's bins saturate at
  1.0 and background chatter ties with real peaks. Then peak-picks, expands each
  peak by
  `MOMENT_PRE_SECONDS`/`MOMENT_POST_SECONDS` (lead-in > tail), **aligns edges to
  speech lulls** (`_phrase_boundaries`/`_align_start`/`_align_end` — cut on a
  pause, not mid-sentence), clamps to `MOMENT_MIN/MAX_SECONDS` (default 30–90 s;
  gaming clips run long on purpose so the user trims down) via
  `score.snap_and_clamp`, dedupes via `score.merge_candidates`. The LLM is used
  **only to title** the winners (`prompts/titling_gaming.md`, `GAMING_TITLES`) and
  to contribute `GAMING_LLM_SCORE_WEIGHT` (0.35) of the final score — it is the one
  content-aware part of gaming selection, so it is the counterweight to picking on
  noise. Gaming still works with LM Studio down. Cached to `cache/<fp>.moments.json`.
  **Optional 3rd signal**: chat-reaction OCR (`pipeline/chat.py`,
  `CHAT_OCR_ENABLED`) — locates the chat column, OCRs it with pytesseract, scores
  **text churn + hype-keyword density**; built as `chat_track` in `main.analyze`
  and fused via `SIGNAL_WEIGHT_CHAT` (cached `cache/<fp>.chat.json`; degrades to
  "skip" when Tesseract is absent).
- **auto** — probes the video once for a facecam (`main._resolve_selection` →
  `layout.decide_layout`) and decides: large centered face → podcast; small
  corner facecam or no face → gaming.

Dedupe (`score.merge_candidates`) drops a candidate overlapping a better one by
IoU > 0.4 **or** containment > 0.75 of the shorter clip (catches nested clips).

**Gaming reframe** (`pipeline/layout.py`): `decide_layout()` runs
`detect_facecam()` (classifies `facecam` / `talking_head` / `none`) and caches the
decision to `cache/<fp>.layout.json`. `detect_facecam` finds a small corner cam by
**spatial clustering** (`_dominant_cluster`) of *all* faces gathered from the full
frame **plus 4 upscaled corner crops** (`_detect_multi` via
`reframe.detect_all_boxes`) — so a tiny cam survives even when big in-game faces
are present (the old "pick the largest face" mislabeled gameplay as talking-head).
`FACECAM_REGION="x,y,w,h"` (frame fractions) **overrides** detection entirely.
A cached decision is reused when `layout_choice` matches and `DETECTOR_VERSION`
(currently 2) is unchanged; `--force` or a region override re-probes (the probe is
~1–2 min: `FACECAM_MAX_SAMPLES` frames × 5 detections each, spread over the video).
`LAYOUT` = `auto|stacked|gameplay|speaker`. `export.export_clips` reads the cached
decision and dispatches: **stacked** (facecam over gameplay, composited by
`iter_layout_frames`) / **gameplay** (center 9:16 crop) / else the `reframe` crop
(speaker/podcast). `encode_from_frames` is untouched — layouts just yield BGR frames.

Gotcha: the shared 16 kHz WAV (`audio.extract_pcm16k`) is **kept** through a run
(whisper.cpp no longer deletes it) and removed at the end of `export_clips`.
`find_moments` needs that WAV, so gaming works in CPU mode too (faster-whisper
never makes one — `audio.extract_pcm16k` does).

## Compute modes
Single env var `COMPUTE_MODE` = `cpu` | `gpu`. **GPU targets AMD (Vulkan +
h264_amf), never CUDA.**

| | CPU | GPU (AMD) |
|---|---|---|
| Transcribe | faster-whisper medium.en int8 | whisper.cpp (Vulkan) |
| Encode | libx264 crf 20, preset medium | h264_amf, vbr_peak 8M |

MediaPipe always runs on CPU. The UI radio and `--mode` flip the mode at runtime
via `config.set_compute_mode()`; `config.video_encoder_settings()` is read at call
time so a mid-session switch is respected.

## UI structure (`ui.py`)
`build_demo()` builds one `gr.Blocks`; `analyze_fn` streams phase ①, stores
results in `gr.State` (`clips_state` / `src_state` / `transcript_state`), and
`populate_slots(clips, transcript)` fills a fixed set of `MAX_SLOTS` (12) clip
cards laid out 2-per-row (raw `gr.Video`, Start/End `gr.Number`, Keep checkbox,
⏪−5s / ▶ Preview / +5s⏩ / ↺ buttons, live duration line, transcript accordion,
reason). Picks + alternates share the slots (extras capped to `MAX_SLOTS - top_n`
in `analyze_fn`).

- `populate_slots(clips, transcript, loudness, src)` returns
  `[review_section, summary] + 11 updates per slot` (card, hdr, title, vid, keep,
  start, end, dur, reason, script, strip) — **keep that count and order in sync
  with `slot_outputs`** or every event lands in the wrong component.
- Slot fields use `.input` (not `.change`) so programmatic refills don't cascade.
- `resort_clips` re-orders by score↔timeline, carrying over Keep/Title/Start/End
  edits. Its inputs are `[order, clips, transcript, loudness, src] + keeps +
  starts + ends + titles`; `export_fn` takes the same four `MAX_SLOTS`-long blocks
  after its five leading args, then the 11 caption controls.
- Each card has a **context timeline** (`audio.render_timeline` → an ndarray in a
  `gr.Image`), **four trim steppers per edge** (`NUDGE_STEPS = -5/-1/+1/+5 s`,
  wired via `_make_nudge`) so both edges widen *and* shorten; an editable
  **title** textbox that flows into export/metadata; and **▶ +context** /
  **🎬 Captions** previews.
- **The timeline is the clip's editing surface.** It draws `[start-pad, end+pad]`
  (`audio.timeline_window`, pad from the review panel's slider): energy across the
  window, clip region bright / padding dimmed, edge markers, a speech row, mm:ss
  labels. Clicking it moves whichever edge is nearer — `gr.Image.select` reports
  `evt.index` in **the image's own pixels** (verified: a click 25% across a
  900px-wide image displayed at 535px reports x=225, not 130), and
  `audio.timeline_time_at` is the exact inverse of the renderer's t→x mapping, so
  the two must stay in step. `_apply_edge` does the clamping for **both** the
  steppers and the clicks — don't fork it.
- `selection_summary` recomputes the live "Keeping X / Y · total length" line
  from the slot values; it takes `[clips] + keeps + starts + ends` (each `MAX_SLOTS`
  long) — the slicing (`rest[0:M]`, `rest[M:2M]`, `rest[2M:3M]`) assumes that order.
- **"🎯 Clip selection" accordion**: clip count, alternates, auto/custom min-max
  length — the overrides apply to *both* podcast and gaming windows via
  `main.analyze(min_seconds/max_seconds/pool_extra)`.
- `export_fn` collects the kept rows' bounds and runs phase ②.

## Run console (`console.py`)
One `gr.HTML` (`console_html`, `elem_classes=["run-console"]`) replaced what used
to be three widgets — a status textbox, a progress slider and a log textbox — that
each told part of the story and none of it together. `console.py` is **Gradio-free
and stdlib-only**: it owns the run's state and renders it to HTML, so it is
testable without booting a server.

- `PHASES` maps a phase → ordered `Stage(key, label, weight)`. Analyze is
  download 8 / transcribe 44 / layout 8 / score 26 / preview 14; export is a
  single 100. The keys are exactly what the pipeline passes to `progress(stage,
  frac)`; an **unknown key is ignored** rather than breaking the bar.
- **Weights, not stage counts, drive the bar.** Activating a stage closes every
  earlier one, so a stage the run legitimately skips (the facecam probe outside
  auto/gaming) hands its share over instead of leaving a permanent gap. The
  weights of a phase must keep summing to 100.
- `RunConsole(phase)` takes `.log()` / `.progress()` / `.finish(state, note)` and
  renders headline, elapsed, ETA, %, stage chips and the log. `classify()` colours
  a line from its text — `=== 1/3 Download ===` and `ClipForge — …` are the
  **`step`** form the real pipeline emits (`main.py`), so don't change one side
  without the other.
- **Auto-scroll without JS**: the log body is `flex-direction: column-reverse` and
  `render()` emits lines **newest-first**. A reversed emission order with a normal
  column would silently show the oldest lines forever.
- `CONSOLE_CSS` lives next to the markup it styles and is appended to
  `ui.GLASS_CSS`. `ui.py`'s `.run-console` reset uses `> div:not(.cf-console)` —
  Gradio renders the HTML string as a **direct child**, so a blanket `> div` reset
  paints out the console's own background (it did).
- **`ui._idle()`, not `console.idle_html()`, for status sinks.** The model probe,
  mode switch and caption preview all report through this one console, and the
  page-load provider probe takes seconds when a cloud provider is unreachable —
  it was observed blanking a *running* analyze back to the idle card. `_idle()`
  returns `gr.update()` (no change) while a run owns the console.
- `_ACTIVE["console"]` holds the run in flight so `request_stop` can annotate it
  the moment Stop is pressed (~0.2 s measured) instead of waiting for the pipeline
  to reach its next cancel checkpoint. Set it when a run starts, clear it in the
  same place the run finishes.
- Pipeline side: `download`, `transcribe` (both backends), `layout.detect_facecam`
  and `score.score` take an optional `progress=` callback; `main.analyze` wraps
  each in `lambda f: _p("<stage>", f)`. It is optional everywhere — the CLI passes
  nothing.

## Caching
Everything is keyed by the video fingerprint (`<fp>`), under `cache/`:

| File | Written by | Invalidated by |
|---|---|---|
| `cache/downloads/` | `download.py` | manual delete |
| `<fp>.transcript.json` | `transcribe.py` | `--force` |
| `<fp>.scores.json` | `score.py` | model, prompt text, min/max/top-n/pool, `--force` |
| `<fp>.moments.json` | `moments.py` | signal weights/bounds signature, `--force` |
| `<fp>.layout.json` | `layout.py` | `layout_choice`, `DETECTOR_VERSION`, `--force`, `FACECAM_REGION` |
| `<fp>.chat.json` | `chat.py` | chat-OCR signature, `--force` |
| `<fp>.loudness.json` | `audio.load_track` | `--force` (survives export cleanup) |
| `<fp>.16k.wav` | `audio.py` | deleted at end of `export_clips` |
| `<fp>_clip_*.ass` | `captions.py` | deleted at end of `export_clips` |
| `cache/clip_previews/*` | `preview.py` | cleared on export, next analyze, app startup |
| `saved_clips/<id>/.render.json` | `export.py` | per-clip render signature (see below) |
| `cache/app.log` | `ClipForge.exe` launcher | appended |

`--force` (CLI) / **Ignore cache** (UI) recomputes everything. Existing output
clips are also skipped when present unless `force`.

## Scoring-model providers
`config.PROVIDERS` maps a provider id → base URL + API-key env var + curated
`recommended` names. Every provider speaks the OpenAI chat API, so `score._client`
only swaps `base_url`/key. Model specs are **`provider:id`** (`openai:gpt-4o-mini`);
a bare id means LM Studio, which is what every pre-existing `.env` and cache key
holds — `config.split_model()` is the only place that parsing lives, and it splits
on a *known provider* prefix so Ollama tags (`qwen2.5:14b`) and OpenRouter paths
(`meta-llama/…`) survive. `score._api_model()` strips the prefix before the wire
call; forgetting it sends a model id the provider doesn't know.
`score.available_models()` builds the menu from each configured provider's live
`/v1/models` (never raises), and the curated names appear as greyed suggestions
when a provider has no key yet.

**Local stays the default on purpose.** `ui._model_choices` only ever auto-selects
a *local* model; if none is running it selects nothing and says so, rather than
quietly falling back to a reachable cloud model and shipping the transcript off
the machine. Picking a cloud model is always an explicit act and the status line
says what it means.

## Configuration (`.env`)
Copy `.env.example` → `.env`; every knob is documented there and read in
`config.py`. Most load-bearing: `COMPUTE_MODE`, `CONTENT_MODE`, `LAYOUT`,
`LM_STUDIO_URL/MODEL`, `LM_CONTEXT_TOKENS` (**must match the context the model
was loaded with in LM Studio**, else scoring 400s), `WHISPER_CPP_BIN`,
`WHISPER_MODEL_PATH`, `TOP_N_CLIPS` (10), `CANDIDATE_POOL_EXTRA` (4),
`MIN/MAX_CLIP_SECONDS` (25/70), `RERANK_*`, `MOMENT_*` (gaming windows),
`SIGNAL_WEIGHT_*` (loudness 0.6 / excitement 1.0 / speech 0.5 / chat 0.8),
`GAMING_LLM_SCORE_WEIGHT`,
`FACECAM_*`, `CAPTION_TEMPLATE` + `CAPTION_*` overrides, `CPU_CRF`,
`GPU_TARGET_BITRATE`, `FFMPEG_BIN`/`FFPROBE_BIN`.

Values the UI may flip mid-process are exposed as **getters/setters**
(`get_/set_compute_mode`, `get_/set_content_mode`, `get_/set_layout`,
`lm_studio_model`), not module constants — read them at call time. Plain
constants (`TOP_N_CLIPS`, `MIN_CLIP_SECONDS`, …) are rebound directly by
`main.analyze` when the caller passes overrides.

## Caption system (`pipeline/captions.py`)
- `CaptionStyle` dataclass + `TEMPLATES` dict: `normal, mrbeast, hormozi,
  karaoke, pop, comic, minimal`. Animations: `highlight, box, pop, bounce, fade,
  karaoke, none`. Add new looks by editing `TEMPLATES`.
- `resolve_style(template, overrides)` merges template ← env overrides ← explicit.
- Position = `margin_v` (px from bottom; captions are bottom-anchored, alignment 2).
- The UI "Caption studio" exposes font / size / vertical position / animation /
  colours / words-per-line / uppercase / bold / outline with a **live preview**
  (`render_preview()` burns one frame to PNG — the fast way to eyeball a style).

## Perf/leak invariants (don't regress these)
Established by a leak/optimization pass, with the desktop app being a long-lived
process in mind:
- `audio.analyze_loudness` **streams** the WAV block-by-block (verified
  bit-identical to the old whole-file path) — never `readframes(n)` the whole
  file; a 3 h VOD is ~1 GB decoded.
- `transcribe_faster_whisper._MODEL_CACHE` holds **one** model (cleared before
  loading a different one) — each pins 1–2 GB RAM.
- `export.encode_from_frames` writes C-contiguous ndarrays **directly** to ffmpeg
  stdin (buffer protocol; skips a ~6 MB/frame `tobytes()` copy), drains stderr in
  a thread so a chatty ffmpeg can't deadlock the pipe, and closes it via
  `_close_quiet` on all paths. Frames are produced by a **second thread** feeding a
  bounded queue (`_FRAME_QUEUE_DEPTH`) so decode/reframe overlaps the encode. The
  consumer's `finally` **must** set `stop` and drain until the `done` sentinel —
  that's what guarantees the producer can never block on a full queue — and the
  producer must `close()` the frame generator so `cap.release()` actually runs.
- `reframe.plan_crop` seeks **once** then walks forward with `cap.grab()`; a seek
  per sample re-decodes from the preceding keyframe every time. Detection runs on a
  ≤`DETECT_MAX_WIDTH` downscale (`_detect_scaled`) — BlazeFace uses a 128 px input
  anyway. `layout.detect_facecam` deliberately does NOT downscale (it hunts a tiny
  corner cam and upscales instead).
- `reframe.iter_crop_boxes` walks the sample track with a cursor; `crop_box_at`
  rescans it from the start, which is O(frames × samples) over a whole clip.
- Word/phrase boundary lookups (`score.nearest_sorted`, `moments._align_*`) are
  **binary searches over sorted lists** — a 3 h VOD has tens of thousands of words
  and every candidate boundary snaps against them. Callers must keep them sorted.
- `export.export_clips` shares **one** `FaceCenterDetector` across all clips
  (`plan_crop(..., detector=)`, closed in a `finally`).
- LM Studio clients are **closed** after use (`score.score`,
  `moments._title_clips`) — httpx pools otherwise pile up per run.
- `main.analyze` cuts raw previews with a 3-worker `ThreadPoolExecutor`
  (`cancel_futures=True` on `Cancelled`).
- `ui.py` caps the in-memory log buffer at 500 lines (the buffer itself, not just
  the displayed slice).
- `app.py` sweeps stale `cache/clip_previews/` at startup (orphaned when the
  previous session closed without exporting).
- `utils.py` stays **stdlib-only**; heavy ML imports happen lazily inside the
  functions that need them, so the CLI/UI start fast.

## Conventions & gotchas (DON'T re-break these)
- **Empty env vars**: a set-but-blank `.env` line (e.g. `FACE_MODEL_PATH=`) makes
  `os.environ.get(k, default)` return `""`, not the default. Path getters in
  `config.py` use `os.environ.get(k, "").strip() or default`. Keep optional vars
  COMMENTED in `.env.example`.
- **Windows MAX_PATH (260)**: whisper.cpp's Vulkan shader gen nests deep build
  paths; building under the long project path fails (`MSB3491`). Build into a
  SHORT path (`C:\wc` / `~/wcb`) — `scripts/install_whisper_cpp.ps1` does.
- **`.ps1` files must be pure ASCII** — PowerShell 5.1 reads BOM-less files as
  ANSI, and UTF-8 em dashes decode to curly quotes that break parsing.
- **ASS captions**: the `[Events] Format:` line MUST include `MarginV`, else
  libass treats a field as text and prepends a stray comma to every caption.
- **ffmpeg + `.ass` paths**: run ffmpeg with `cwd` set to the `.ass` folder and
  reference it by bare filename — sidesteps libavfilter path escaping on Windows.
- **GPU/CSS**: never put an infinite CSS `animation` on a big `blur()` /
  `backdrop-filter` layer — it pegged the browser GPU to ~70%. The Liquid-Glass
  mesh background is intentionally static.
- **The mesh must be a real `background`, not a `::before` at `z-index:-1`** — a
  negative-z pseudo-element paints *behind* the body's own background and simply
  never shows. It's layered radial-gradients on `gradio-app, body`.
- **Dark mode forced** via a `head` redirect script (`FORCE_DARK_HEAD`); the glass
  palette is dark-designed. `app.py` opens the window on `?__theme=dark` to match —
  keep the two in sync or the first paint flashes the wrong theme.
- **`allowed_paths` is required**: Gradio only serves files from the launch cwd,
  the temp dir, or that allowlist. Review previews live in `cache/` and exports in
  `saved_clips/`, so both are passed at `launch()` (`ui.ALLOWED_PATHS`). Without it
  the review grid silently renders empty whenever the app starts from another
  directory. Small decorative images (the energy strip) sidestep the whole problem
  by being inline `data:` URIs instead of files.
- **Gradio dropdowns + glass**: `backdrop-filter` on a card creates a stacking
  context that hides dropdown menus. It lives on `.glass-card::before`, not on
  the card. Keep it that way.
- **A `gr.Image` renders inside a `<button>`**, so `.some-class button
  {display:none}` (meant for its download/fullscreen toolbar) hides the image
  itself. Hide `.icon-buttons`/`.top-panel` instead. Equally, clearing an Image
  with `gr.update(value="")` raises `IsADirectoryError` — Gradio reads a string as
  a path and the empty one resolves to the cwd. Clear with `None`.
- **Gradio ColorPicker** is a `button.dialog-button` with an inline `background`
  colour — exclude it from generic `button` background overrides
  (`:not(.dialog-button)`) or the swatch vanishes.
- **h264_amf** rejects tiny resolutions (test with realistic sizes like
  1080×1920, not 64×64).
- **Stop button**: a module-level `_CANCEL` `threading.Event` in `ui.py` (set with
  `queue=False`) is passed down as `cancel_event` and checked in
  `analyze`/`score`/`find_moments`/`export_clips`/`encode_from_frames`; they raise
  `utils.Cancelled`.
- **Gradio 6**: `css`/`head`/`theme`/`js` go on `launch()`, **not** on `Blocks()`.
- **Export cache is by content, not filename**: `clip_<rank>_<score>.mp4` encodes
  neither the clip bounds nor the caption style, so an existence check alone
  silently reuses a stale render after the user trims a clip or switches template
  (this was a real bug). `export_clips` compares `_render_signature()` against
  `saved_clips/<id>/.render.json` — extend that signature whenever you add
  something that changes the rendered pixels.

## How to verify changes
- **Bare checkout (no deps installed, e.g. a cloud session)**: `python -m
  compileall -q .` is the only check that works — `import main, ui` needs the full
  requirements, and there is no ffmpeg / LM Studio / GPU. Don't claim runtime
  verification you couldn't perform; say what you actually ran.
- **With deps**: `python -m compileall -q .` + `python -c "import main, ui"` for a
  quick sanity check; `python app.py --smoke` boots the server and health-checks
  it headlessly.
- **UI screenshots**: no browser-automation libs are installed by default; use
  headless Chrome — `chrome --headless=new --disable-gpu --window-size=W,H
  --virtual-time-budget=8000 --screenshot=out.png
  http://127.0.0.1:PORT/?__theme=light`. For interaction (opening a dropdown) use
  CDP via `websocket-client` + `--remote-allow-origins=*`.
- Run the server on a spare port (`GRADIO_SERVER_PORT=78xx python ui.py`), poll
  with curl, screenshot, then stop the process by its listening port.
- Caption looks: `captions.render_preview()` burns one frame to PNG — much faster
  than a full clip export.
- There is no test suite and no CI. Changes are verified by compile/import,
  headless screenshots, and real runs on the owner's machine.

## Git workflow
Single-remote GitHub repo (`babundru/clipforge`), default branch `master`.
Work on a feature branch, commit with a descriptive message, and push with
`git push -u origin <branch>`. Don't commit `.env`, cache, `saved_clips/`,
model binaries, or `ClipForge.exe` — `.gitignore` already covers them.

## Owner's machine setup (last known — verify if unsure)
- **Python 3.13.13** (`requirements.txt` targets 3.11; the code runs on both).
- **MediaPipe 0.10.35 = Tasks API only** (`mp.solutions` does NOT exist).
  `reframe.py` supports both APIs; Tasks needs
  `models/blaze_face_short_range.tflite` (auto-downloaded on first use).
- **Gradio 6.16**, **ffmpeg 8.1.1** with working `h264_amf`, GPU = **AMD Radeon
  RX 6750 XT**.
- **GPU stack**: cmake 4.3.3, Vulkan SDK 1.4.350.0. whisper.cpp built with Vulkan
  into **`C:\wc`** (NOT the repo — MAX_PATH); binary
  `C:\wc\bin\Release\whisper-cli.exe`. `.env` has `COMPUTE_MODE=gpu`,
  `WHISPER_CPP_BIN=C:/wc/bin/Release/whisper-cli.exe`, model
  `models/ggml-medium.en.bin`. If `C:\wc` is gone, rerun
  `scripts/install_whisper_cpp.ps1` (it now builds to `%USERPROFILE%\wcb`).
  Linux/macOS equivalent: `bash scripts/install_whisper_cpp.sh`.
- **LM Studio**: `qwen2.5-14b-instruct-1m`, context **15000**
  (`.env LM_CONTEXT_TOKENS=15000`) — keep the two in sync or scoring 400s.
- Optional Tesseract install (+ `TESSERACT_BIN`) is required only for
  `CHAT_OCR_ENABLED=1`.
