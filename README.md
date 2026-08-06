# ClipForge 🎬

A **fully-offline** local "Opus Clips" clone. Feed it a long video (a local file
or a YouTube URL) and it automatically finds the most engaging moments and exports
them as ready-to-post **9:16 vertical clips with burned-in word-by-word captions**
for TikTok, YouTube Shorts, and Reels.

Nothing leaves your machine. Transcription runs locally (faster-whisper or
whisper.cpp), clip selection runs against a **local LM Studio** model, and all
video work is done with local ffmpeg.

```
long video  ─▶ download ─▶ transcribe ─▶ score (local LLM) ─▶ reframe 9:16
            ─▶ burn captions ─▶ export clip_<rank>_<score>.mp4 (+ metadata.json)
```

---

> **Picking this project up?** `HANDOFF.md` is the orientation document — every
> feature explained, the project structure, what changed recently and why, and an
> honest account of what has and hasn't been verified.

## Features

- 📥 Input a **local file** (`mp4/mov/mkv`) or a **YouTube URL** (via `yt-dlp`)
- 📝 **Word-level** transcription with on-disk caching keyed by video hash
- 🧠 **Local LLM scoring** through LM Studio's OpenAI-compatible API, with
  transcript chunking, candidate merge/dedupe, and JSON-repair retries
- 🎮 **Gaming mode** — finds clips by fusing **speech excitement, how much is
  being said, and audio-loudness spikes** (weighted so quiet-but-good moments
  aren't lost to whatever is merely noisy) instead of transcript text, and stacks
  the **facecam over the gameplay** in 9:16 (auto-detected). See *Content modes*.
- 🎯 **Auto-reframe to 9:16** using MediaPipe face detection with EMA-smoothed
  cropping (no jitter); center-crop fallback when no face is visible
- 💬 **Animated captions** — ASS subtitles with the current word highlighted in an
  accent color, burned in with ffmpeg
- ✂️ **Review before export** — raw previews of every candidate (plus runner-up
  **alternates**), trim/widen each clip, keep only what you like
- ⚙️ **CPU or AMD-GPU** compute modes via a single `COMPUTE_MODE` switch
- 🖥️ A **native desktop app** (`ClipForge.exe`), a browser UI, and a CLI —
  all sharing the same pipeline and cache

---


## Choosing a scoring model

The **Scoring model** menu lists everything you can pick right now, built by
querying each configured provider's `/v1/models` rather than from a hardcoded
list, so it reflects what is actually loadable:

- **🖥 local** — LM Studio and Ollama. No key, nothing leaves the machine.
- **☁ cloud** — OpenAI, Anthropic, Groq, OpenRouter, DeepSeek. Each appears once
  you set its API key (`OPENAI_API_KEY` and friends) in `.env`.
- **⭐** marks the recommended picks, which sort to the top. A provider with no
  key still shows its suggestions, greyed, so you can see what a key would unlock.

`python main.py --list-models` prints the same catalogue, and `--model` /
`LM_STUDIO_MODEL` accept the same identifiers: a bare id means LM Studio
(`qwen2.5-14b-instruct`), anything else is `provider:id`
(`openai:gpt-4o-mini`, `ollama:qwen2.5:14b`).

> **Cloud models send your transcript.** ClipForge is offline by default and stays
> that way unless you deliberately choose a ☁ model — the app never auto-selects
> one, even if no local server is running, and the status line tells you when a
> pick means transcript text leaves the machine. Video and audio never leave
> either way; only the transcript text is sent, and only for scoring.

## Compute modes

ClipForge is built for an **AMD GPU (e.g. RX 6750 XT)** — the GPU path uses Vulkan
and AMD's hardware H.264 encoder, **not CUDA**.

| Stage         | `COMPUTE_MODE=cpu`            | `COMPUTE_MODE=gpu` (AMD)                    |
|---------------|------------------------------|--------------------------------------------|
| Transcription | faster-whisper `medium.en` int8 | whisper.cpp (Vulkan) `ggml-medium.en.bin` |
| Encoding      | ffmpeg `libx264` (crf 20)    | ffmpeg `h264_amf` (8M target bitrate)      |
| Face detection| MediaPipe (CPU)              | MediaPipe (CPU)                            |

You can switch modes per run (`--mode gpu`), via `.env`, or live in the UI radio.

---

## Content modes (podcast & gaming)

ClipForge picks clips and reframes differently depending on the kind of video.
Set it with `CONTENT_MODE` (`.env`), the **Content type** radio in the UI, or
`--content-mode` on the CLI:

| Mode | Clip selection | Reframe |
|------|----------------|---------|
| `podcast` | Local **LLM scoring** of the transcript | Face-tracking 9:16 crop |
| `gaming`  | **Signal-based moment detection** — speech excitement (laughter, swearing, hype), speech density and audio-loudness spikes fused into a moment score; LLM writes the titles and contributes part of the score | **Facecam-aware layout**: facecam stacked over gameplay, or gameplay-only crop |
| `auto` *(default)* | Probes the video — a big centered face → podcast, a small corner facecam or pure gameplay → gaming | per the detected layout |

The gaming **layout** is `auto` by default (stacked when a facecam is detected,
gameplay-only crop otherwise); force it with `LAYOUT` / `--layout`
(`stacked` \| `gameplay` \| `speaker`).

```bash
# Gaming clip from a stream VOD (auto-detects the facecam, stacks it on top)
python main.py "C:/videos/stream.mp4" --content-mode gaming

# Force gameplay-only crop (no facecam handling)
python main.py "https://youtu.be/XXXX" --content-mode gaming --layout gameplay
```

> Gaming mode does **not** require LM Studio — it only uses it to write punchy
> titles (`GAMING_TITLES=0` to skip).

### Chat reactions (optional)

ClipForge can also factor in **stream chat going wild** as a third moment signal.
It locates the chat column (auto-detected, or set `CHAT_REGION`), OCRs it, and
scores moments by how fast the chat **churns** plus hype-keyword/`?!` spam.

It's **off by default** because it needs OCR:

1. Install **Tesseract** (Windows: the UB-Mannheim installer; Linux: `apt install
   tesseract-ocr`; macOS: `brew install tesseract`).
2. `pip install pytesseract`.
3. Set `CHAT_OCR_ENABLED=1` (and `TESSERACT_BIN` if `tesseract` isn't on PATH).

If Tesseract/pytesseract is missing or no chat is found, the signal is skipped
and gaming mode still runs on speech + loudness. OCR is slow, so chat scanning is
sampled every `CHAT_SAMPLE_INTERVAL` seconds.

---

## Prerequisites

### 1. Python
Python **3.11 is recommended**, but 3.12/3.13 also work. ClipForge supports both
MediaPipe APIs: the legacy `mp.solutions.face_detection` and the newer
**MediaPipe Tasks** `FaceDetector` (the only one shipped in some 3.13 builds).
When only the Tasks API is present, the small `blaze_face_short_range.tflite`
model is **auto-downloaded once** into `models/` on the first reframe. If
`pip install mediapipe` fails entirely on your Python, use a 3.11 virtualenv.

### 2. ffmpeg (with `h264_amf` for GPU mode)
Install the official builds (gyan.dev on Windows, `apt`/`brew` builds, or
ffmpeg.org). The official Windows/Linux builds ship the AMD AMF encoder. Verify:

```bash
ffmpeg -encoders | grep amf
# expect: h264_amf ... AMD AMF H.264 Encoder
```

If you don't see it, GPU encoding won't work — use `COMPUTE_MODE=cpu` or install a
full ffmpeg build.

### 3. A scoring model (LM Studio, Ollama, or a cloud provider)
1. Download and install **LM Studio**: <https://lmstudio.ai>
2. In the **Search** tab, download an instruction-tuned model. A 7B–14B model
   works well, e.g. `qwen2.5-14b-instruct` or `qwen2.5-7b-instruct`.
3. Go to the **Local Server** tab (the `</>` icon), **load** the model, and click
   **Start Server**. It listens on `http://localhost:1234` by default.
4. Confirm it's up:
   ```bash
   curl http://localhost:1234/v1/models
   ```
ClipForge pings this on startup and lists the available models; if it can't reach
the server it fails with a clear message.

### 4. (GPU mode only) whisper.cpp with Vulkan
Build whisper.cpp with the bundled script. It clones the repo, builds it with
`-DGGML_VULKAN=ON`, and downloads `ggml-medium.en.bin` into `models/`.

**Linux/macOS:**
```bash
bash scripts/install_whisper_cpp.sh
```

**Windows (PowerShell):**
```powershell
./scripts/install_whisper_cpp.ps1
```

The script prints the path to the built CLI binary. Either let ClipForge
auto-detect it under `whisper.cpp/build/bin/`, or set `WHISPER_CPP_BIN` in `.env`.

> Requires `git`, `cmake`, a C++ compiler, and the **Vulkan SDK / loader**. On
> Windows install the LunarG Vulkan SDK; on Linux install your distro's
> `vulkan` + `glslc`/`shaderc` packages. AMD's normal drivers provide the Vulkan
> runtime.

---

## Install

```bash
cd clipforge
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env      # then edit .env to taste
```

> **Desktop-app note:** `ClipForge.exe` launches whatever `python` is on your
> **PATH** — it knows nothing about virtualenvs. Either install the requirements
> into that Python, or skip the exe and run `python app.py` from your activated
> venv (same window, same app).

---

## Usage

### Desktop app (recommended)
`ClipForge.exe` isn't checked into the repo (it's a machine-specific build
artifact) — build it once with `scripts\build_exe.ps1`, then double-click it
in the project folder to open the full UI in its own native window, no
browser involved. The exe is a thin launcher: it finds the **Python on your
PATH**, runs `app.py` with it, and logs to `cache/app.log` (check there if it
won't start). Only rebuild if you change the launcher or icon; app-code
changes need **no** rebuild. (Prefer not to build an exe? `python app.py`
opens the same native window directly.)

```bash
python app.py            # same desktop window, started manually
python app.py --smoke    # boot + health-check the server, no window
```

### UI (browser)
```bash
python ui.py
```
Then open the printed local URL. Same interface, just in a browser tab.

### CLI
```bash
# Local file, CPU mode
python main.py "C:/videos/podcast.mp4" --mode cpu

# YouTube URL, AMD GPU mode
python main.py "https://www.youtube.com/watch?v=XXXXXXXXXXX" --mode gpu
```
`--mode` overrides `COMPUTE_MODE` for that run. Other handy flags:
`--model qwen2.5-14b-instruct` (LM Studio model), `--top-n 8`,
`--min-seconds 20 --max-seconds 90` (clip-length window), `--no-captions`,
`--content-mode gaming`, `--force` (ignore caches). The CLI is one-shot: it
exports the model's picks directly, without the review step.

Kept clips land in `saved_clips/<video_id>/clip_<rank>_<score>.mp4` alongside a
`metadata.json` describing every clip (title, score, reason, timestamps). Only the
clips you keep are saved; transient previews of un-kept clips are deleted.

### The interface

A dark "Liquid Glass" interface: translucent cards over a soft colour mesh. It
offers file-upload **or** URL input, a **CPU/GPU radio**, a **scoring-model menu**
(⭐ recommended, 🖥 local, ☁ cloud — see below), a **run console** — one panel with
the current stage, a progress bar, elapsed time, a time estimate and the live
pipeline log, colour-coded so warnings and errors stand out — a
**🎯 Clip selection panel** (clip count, swappable alternates, min/max clip
length), a **caption studio** (template + live preview), and a results gallery
with thumbnails, scores, reasons, and download buttons. The two config panels
start collapsed so **① Find clips** stays above the fold, and the results card
only appears once there are results.

**Two-step review flow:** click **① Find clips** to analyze and get clip
candidates with a **raw preview** of each cut (no captions yet) in a two-column
card grid — the top picks ticked, runner-up **💡 alternates** unticked. For each
clip you can:

- read the **context timeline** under the video: it shows the clip inside the
  surrounding ±30 s (adjustable), with the clip region bright and the padding
  dimmed, the audio energy across the whole window, and a row showing where
  speech is — so you can see at a glance whether the sentence carries on past
  the end, or the good part starts before the beginning. **Click it to move
  whichever edge is nearer** to that point;
- play the raw preview, hit **▶ +context** to watch the padded window (lead-in
  and tail included), or **🎬 Captions** to burn the current caption style into
  that clip's window (9:16, as it will be exported) and judge the look on real
  footage instead of the synthetic still;
- **retime either edge** with four steppers per edge (**−5s −1s +1s +5s**): on
  *Start* they extend or shorten the lead-in, on *End* the payoff — so a clip can
  be trimmed in as easily as widened. Exact *Start*/*End* boxes and a live
  duration readout are still there, and **↺** resets to the model's pick;
- read the **audio-energy strip** under the video to see where the loud moment
  sits (and therefore which edge to trim), and the **transcript** of the window;
- **edit the title** — it flows through to `metadata.json` and the results table;
- untick **Keep** to cut the clip.

A toolbar gives **Keep all / Keep none**, **score ↔ timeline sorting**, and a live
*"keeping X of Y · total length"* summary. Then click **② Export kept clips** to
render only the ones you kept, with reframing + captions applied — re-exporting
only re-renders the clips whose bounds or caption style actually changed. A red
**⏹ Stop** cancels either phase.

---

## Configuration (`.env`)

Everything is configurable; see `.env.example` for the full annotated list. Key
variables:

| Variable            | Default                     | Meaning                                   |
|---------------------|-----------------------------|-------------------------------------------|
| `COMPUTE_MODE`      | `cpu`                       | `cpu` or `gpu`                            |
| `CONTENT_MODE`      | `auto`                      | `auto`, `podcast`, or `gaming` selection strategy |
| `LM_STUDIO_URL`     | `http://localhost:1234/v1`  | LM Studio OpenAI endpoint                 |
| `LM_STUDIO_MODEL`   | *(blank → auto)*            | Model id to score with                    |
| `LM_CONTEXT_TOKENS` | `4096`                      | Context the model is **loaded with** in LM Studio (keep in sync!) |
| `WHISPER_CPP_BIN`   | *(auto-probe)*              | whisper.cpp CLI binary (GPU mode)         |
| `WHISPER_MODEL_PATH`| `models/ggml-medium.en.bin` | ggml model for whisper.cpp                |
| `TOP_N_CLIPS`       | `10`                        | Clips to pick                             |
| `CANDIDATE_POOL_EXTRA` | `4`                      | Runner-up alternates offered in the review |
| `MIN/MAX_CLIP_SECONDS` | `25` / `70`              | Clip length window (podcast)              |
| `MOMENT_MIN/MAX_SECONDS` | `30` / `90`            | Clip length window (gaming)               |
| `GPU_TARGET_BITRATE`| `8M`                        | h264_amf target bitrate                   |

All three prompts live in `prompts/` and are plain Markdown you can edit; the
`<<TOKENS>>` in them are filled in at runtime from your `.env`. Editing one
invalidates the matching cache automatically, so the next run re-scores.

| Prompt | Used for | Tokens filled in |
|---|---|---|
| [`scoring.md`](prompts/scoring.md) | picking clips from a transcript chunk (podcast) | `TOP_N_CLIPS`, `MIN_SECONDS`, `MAX_SECONDS` |
| [`rerank.md`](prompts/rerank.md) | one head-to-head pass over the shortlist | `TOP_N_CLIPS`, `N_CANDIDATES` |
| [`titling_gaming.md`](prompts/titling_gaming.md) | titling a detected gaming moment | — |

Long transcripts are scored in chunks, so scores are only calibrated within a
chunk. The **global re-rank pass** then re-scores the merged shortlist in a single
request so the top-N reflects the whole video; set `RERANK_ENABLED=0` to skip it.
Keep `scoring.md` reasonably short if you run a small context window — it is sent
with every chunk, so each extra ~1000 characters costs roughly 17% of the
transcript per chunk at `LM_CONTEXT_TOKENS=4096` (and nothing at all above ~9000,
where `CHUNK_TOKENS` is the binding limit).

The **scoring prompt** can
be tuned per niche without touching code.

---

## Caption templates & customization

ClipForge ships a library of Opus-Clips-style caption templates and lets you
customize every aspect (font, size, position, colours, animation, words-per-line,
uppercase, outline). List them with `python main.py --list-templates`:

| Template | Look | Animation |
|----------|------|-----------|
| `normal`  | Clean white text, accent-coloured active word | colour highlight |
| `mrbeast` | Bold UPPERCASE, active word on a yellow box | `box` |
| `hormozi` | Bold UPPERCASE, active word colour cycles, pops | `pop` + palette |
| `karaoke` | Word fills with colour as it's spoken | `karaoke` (`\kf`) |
| `pop`     | Active word recolours and scales up | `pop` |
| `comic`   | Comic Sans, pink highlight | colour highlight |
| `minimal` | Small, subtle, no per-word emphasis | `none` |

**Animations:** `highlight`, `box`, `pop`, `bounce`, `fade`, `karaoke`, `none`.

Pick & customize three ways:

- **UI** — the *Caption studio* panel: choose a template (it fills the controls),
  tweak font/size/position/colours/animation, and hit **Preview** to see a still
  before rendering.
- **CLI** — e.g.
  ```bash
  python main.py video.mp4 --caption-template mrbeast
  python main.py video.mp4 --caption-template normal --caption-position center \
                 --caption-color "#00E5FF" --caption-animation pop --caption-size 100
  ```
- **`.env`** — set `CAPTION_TEMPLATE`, plus optional global overrides
  (`CAPTION_FONT`, `CAPTION_ANIMATION`, `CAPTION_POSITION`, `CAPTION_ACCENT_COLOR`,
  `CAPTION_PALETTE`, …). See `.env.example`.

Fonts are resolved by name from your installed system fonts (libass), so install
the font you reference (Impact/Arial Black/Comic Sans ship with Windows). Add
your own templates by editing `TEMPLATES` in `pipeline/captions.py`.

---

## Caching

Each stage writes to `cache/` keyed by a fast content fingerprint of the input
video, so re-running skips completed work:

- `cache/downloads/` — fetched videos (kept; delete manually to reclaim disk)
- `cache/<hash>.transcript.json` — word-level transcript
- `cache/<hash>.scores.json` — LLM clip candidates (podcast)
- `cache/<hash>.moments.json` — signal-based moments (gaming)
- `cache/<hash>.layout.json` — facecam/layout decision (gaming)
- `cache/<hash>.chat.json` — chat-OCR activity track (optional)
- `cache/<hash>.loudness.json` — audio-energy envelope (drives the review strips)
- `cache/clip_previews/` — raw 480p review previews (transient; auto-cleaned on
  export, the next analyze, and desktop-app startup)

The shared 16 kHz WAV and per-clip `.ass` caption files are also transient and
cleaned up after export. Pass `--force` (CLI) or tick **Ignore cache** in the UI
to recompute.

---

## Project layout

```
clipforge/
├── ClipForge.exe        Desktop launcher (built locally by scripts/build_exe.ps1; gitignored)
├── app.py               Desktop app: Gradio server in a native window
├── main.py              CLI entrypoint (analyze/export orchestration)
├── ui.py                Gradio interface (desktop window & browser)
├── config.py            Env loading + COMPUTE/CONTENT_MODE handling
├── utils.py             Shared helpers (hashing, logging, ffprobe)
├── launcher/clipforge_launcher.py   Source of ClipForge.exe
├── pipeline/
│   ├── download.py              local file / yt-dlp URL
│   ├── transcribe.py            dispatch cpu/gpu
│   ├── transcribe_faster_whisper.py
│   ├── transcribe_whisper_cpp.py
│   ├── score.py                 LLM clip scoring (podcast)
│   ├── moments.py               signal-based moments (gaming)
│   ├── audio.py                 16 kHz WAV + loudness envelope
│   ├── layout.py                facecam detection + stacked/gameplay layouts
│   ├── chat.py                  optional chat-reaction OCR
│   ├── preview.py               raw 480p review previews
│   ├── reframe.py               face-tracking 9:16 crop
│   ├── captions.py              ASS templates + animations
│   └── export.py                encode + metadata + thumbnails
├── prompts/             scoring.md, rerank.md, titling_gaming.md (editable)
├── scripts/             install_whisper_cpp.{sh,ps1}, build_exe.ps1, make_icon.py
├── assets/              app icon
├── models/  cache/  saved_clips/
├── .env.example  requirements.txt  README.md
```

---

## Troubleshooting

- **"Cannot reach LM Studio"** — start the server (Local Server tab → Start), and
  check `LM_STUDIO_URL`. Test with `curl http://localhost:1234/v1/models`.
- **`h264_amf` not found / GPU encode fails** — your ffmpeg lacks AMF; use
  `--mode cpu` or install an official full build. Confirm with
  `ffmpeg -encoders | grep amf`.
- **whisper.cpp not found in GPU mode** — run the install script and/or set
  `WHISPER_CPP_BIN`. Verify Vulkan with `vulkaninfo`.
- **Windows build fails with `MSB3491 ... exceeds the OS max path limit` (260 chars)**
  — whisper.cpp's Vulkan shader generator nests very deep build paths. The
  install script builds into `%USERPROFILE%\wcb` to stay under the limit; if you
  still hit it (very long username) build from a short path like `C:\wc`
  (`cmake -S <repo> -B C:\wc -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release && cmake --build C:\wc --config Release`)
  and set `WHISPER_CPP_BIN=C:\wc\bin\Release\whisper-cli.exe`, or enable Windows
  long paths.
- **`ClipForge.exe` does nothing / fails to start** — read `cache/app.log`. The
  exe runs the `python` on PATH, so the requirements must be installed in *that*
  Python (see the desktop-app note under Install). If a popup says Python isn't
  found, fix PATH or run `python app.py` directly. The native window needs the
  **WebView2 runtime** (preinstalled on Windows 10/11).
- **MediaPipe install fails** — use Python 3.11.
- **Scores look weak** — edit `prompts/scoring.md` (and `prompts/rerank.md`),
  raise `LM_CONTEXT_TOKENS`
  (with the model's context in LM Studio), or use a larger model.

---

## License

[MIT](LICENSE). Respect the terms of any content you download.
