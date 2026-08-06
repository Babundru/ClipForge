"""Central configuration for ClipForge.

Every tunable lives here and is sourced from environment variables, which are
loaded from a local ``.env`` file when one is present. The single most important
setting is ``COMPUTE_MODE`` (``cpu`` or ``gpu``) which selects between the CPU
and AMD-GPU code paths throughout the pipeline.

Values that the Gradio UI is allowed to flip at runtime (currently just the
compute mode and the LM Studio model) are exposed through getter/setter
functions rather than module-level constants, so a change made in the UI is
seen by every stage on its next call.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
ENV_PATH = ROOT_DIR / ".env"

# Load .env once at import. Real (already-exported) environment variables take
# precedence over the file, so a one-off shell override such as
# ``COMPUTE_MODE=gpu python main.py ...`` wins over the persisted default.
load_dotenv(ENV_PATH, override=False)

CACHE_DIR = ROOT_DIR / "cache"
# Final, kept clips live here (only the ones the user chooses to export).
SAVED_DIR = ROOT_DIR / "saved_clips"
MODELS_DIR = ROOT_DIR / "models"
PROMPTS_DIR = ROOT_DIR / "prompts"
SCRIPTS_DIR = ROOT_DIR / "scripts"
DOWNLOADS_DIR = CACHE_DIR / "downloads"

for _d in (CACHE_DIR, SAVED_DIR, MODELS_DIR, DOWNLOADS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Compute mode  (cpu | gpu)
# ---------------------------------------------------------------------------
VALID_MODES = ("cpu", "gpu")
DEFAULT_MODE = "cpu"


def get_compute_mode() -> str:
    """Return the active compute mode, defensively normalised to cpu/gpu."""
    mode = os.environ.get("COMPUTE_MODE", DEFAULT_MODE).strip().lower()
    return mode if mode in VALID_MODES else DEFAULT_MODE


def set_compute_mode(mode: str) -> str:
    """Update the compute mode for the rest of the process (used by the UI)."""
    mode = (mode or "").strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(f"COMPUTE_MODE must be one of {VALID_MODES}, got {mode!r}")
    os.environ["COMPUTE_MODE"] = mode
    return mode


def is_gpu() -> bool:
    return get_compute_mode() == "gpu"


# ---------------------------------------------------------------------------
# Content mode  (auto | podcast | gaming)  + reframe layout
# ---------------------------------------------------------------------------
# Selects the clip-selection + reframe strategy. ``podcast`` keeps the original
# LLM-transcript scoring and face-tracking crop; ``gaming`` uses signal-based
# moment detection (loudness + speech excitement [+ chat]) and facecam-aware
# layouts; ``auto`` probes the video and picks one. Runtime-settable from the UI,
# mirroring COMPUTE_MODE.
VALID_CONTENT_MODES = ("auto", "podcast", "gaming")
DEFAULT_CONTENT_MODE = "auto"

# Reframe layout for gaming clips. ``auto`` = stacked when a facecam is found,
# else gameplay-only. Explicit values force one layout.
VALID_LAYOUTS = ("auto", "stacked", "gameplay", "speaker")
DEFAULT_LAYOUT = "auto"


def get_content_mode() -> str:
    mode = os.environ.get("CONTENT_MODE", DEFAULT_CONTENT_MODE).strip().lower()
    return mode if mode in VALID_CONTENT_MODES else DEFAULT_CONTENT_MODE


def set_content_mode(mode: str) -> str:
    mode = (mode or "").strip().lower()
    if mode not in VALID_CONTENT_MODES:
        raise ValueError(f"CONTENT_MODE must be one of {VALID_CONTENT_MODES}, got {mode!r}")
    os.environ["CONTENT_MODE"] = mode
    return mode


def get_layout() -> str:
    layout = os.environ.get("LAYOUT", DEFAULT_LAYOUT).strip().lower()
    return layout if layout in VALID_LAYOUTS else DEFAULT_LAYOUT


def set_layout(layout: str) -> str:
    layout = (layout or "").strip().lower()
    if layout not in VALID_LAYOUTS:
        raise ValueError(f"LAYOUT must be one of {VALID_LAYOUTS}, got {layout!r}")
    os.environ["LAYOUT"] = layout
    return layout


# ---------------------------------------------------------------------------
# LM Studio (OpenAI-compatible local server)
# ---------------------------------------------------------------------------
# The OpenAI SDK requires *some* API key; LM Studio ignores its value.
LM_STUDIO_API_KEY = "lm-studio"


def lm_studio_url() -> str:
    return os.environ.get("LM_STUDIO_URL", "http://localhost:1234/v1").rstrip("/")


def lm_studio_model() -> str:
    """Selected scoring model. Empty string means 'let the caller pick'.

    May be a bare id (``qwen2.5-14b-instruct`` → LM Studio, the historical form)
    or ``provider:id`` (``openai:gpt-4o-mini``). See ``PROVIDERS``.
    """
    return os.environ.get("LM_STUDIO_MODEL", "").strip()


def set_lm_studio_model(model: str) -> str:
    os.environ["LM_STUDIO_MODEL"] = (model or "").strip()
    return os.environ["LM_STUDIO_MODEL"]


# ---------------------------------------------------------------------------
# Scoring-model providers
# ---------------------------------------------------------------------------
# Every provider here speaks the OpenAI chat-completions API, so the scorer only
# ever changes `base_url` + key. Local ones need no key and keep the transcript on
# the machine; cloud ones need an API key in the environment and DO send the
# transcript text to that service — ClipForge stays local-only unless you pick one.
#
# `recommended` is a curated hint, not a hard list: the model menu is built from
# each provider's live /v1/models, and these names are only used to mark and
# order what is actually available (plus shown as suggestions when a provider has
# no key yet). Edit freely as models come and go.
@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    base_url: str
    api_key_env: str          # "" for local servers that need no key
    local: bool
    recommended: tuple = ()

    @property
    def api_key(self) -> str:
        if not self.api_key_env:
            return LM_STUDIO_API_KEY      # local servers ignore the value
        return os.environ.get(self.api_key_env, "").strip()

    @property
    def configured(self) -> bool:
        """Local servers are always worth probing; cloud needs a key first."""
        return self.local or bool(self.api_key)


PROVIDERS: dict = {p.id: p for p in (
    Provider("lmstudio", "LM Studio (local)", "", "", True,
             ("qwen2.5-14b-instruct", "qwen2.5-32b-instruct", "llama-3.1-8b-instruct")),
    Provider("ollama", "Ollama (local)", "http://localhost:11434/v1", "", True,
             ("qwen2.5:14b", "llama3.1:8b")),
    Provider("openai", "OpenAI", "https://api.openai.com/v1", "OPENAI_API_KEY", False,
             ("gpt-4o-mini", "gpt-4o")),
    Provider("anthropic", "Anthropic", "https://api.anthropic.com/v1",
             "ANTHROPIC_API_KEY", False, ()),
    Provider("groq", "Groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", False,
             ("llama-3.3-70b-versatile", "llama-3.1-8b-instant")),
    Provider("openrouter", "OpenRouter", "https://openrouter.ai/api/v1",
             "OPENROUTER_API_KEY", False, ()),
    Provider("deepseek", "DeepSeek", "https://api.deepseek.com/v1",
             "DEEPSEEK_API_KEY", False, ("deepseek-chat",)),
)}

DEFAULT_PROVIDER = "lmstudio"


def provider_base_url(pid: str) -> str:
    """LM Studio's URL stays user-configurable via LM_STUDIO_URL."""
    if pid == "lmstudio":
        return lm_studio_url()
    p = PROVIDERS.get(pid)
    return p.base_url if p else lm_studio_url()


def split_model(spec: str) -> tuple:
    """``'openai:gpt-4o-mini'`` -> ``('openai', 'gpt-4o-mini')``.

    A bare id means LM Studio, which is what every existing .env and cache key
    contains. Model ids often contain '/' (OpenRouter) and ':' (Ollama tags), so
    only split on a leading token that is a known provider.
    """
    spec = (spec or "").strip()
    if ":" in spec:
        head, rest = spec.split(":", 1)
        if head in PROVIDERS:
            return head, rest.strip()
    return DEFAULT_PROVIDER, spec


# ---------------------------------------------------------------------------
# Transcription backends
# ---------------------------------------------------------------------------
def faster_whisper_model() -> str:
    """CPU path: model size/name passed to faster-whisper."""
    return os.environ.get("FASTER_WHISPER_MODEL", "medium.en").strip()


def faster_whisper_compute_type() -> str:
    return os.environ.get("FASTER_WHISPER_COMPUTE_TYPE", "int8").strip()


def whisper_model_path() -> str:
    """GPU path: path to the ggml model consumed by whisper.cpp."""
    # A set-but-empty env var (e.g. WHISPER_MODEL_PATH= in .env) must fall back
    # to the default, not return "".
    return os.environ.get("WHISPER_MODEL_PATH", "").strip() or str(
        MODELS_DIR / "ggml-medium.en.bin"
    )


def whisper_cpp_bin() -> str:
    """Resolve the whisper.cpp CLI binary.

    Honours ``WHISPER_CPP_BIN`` when set and existing. Otherwise probes the
    locations the bundled install script builds into, across the various
    name/layout conventions whisper.cpp has used (``whisper-cli`` today,
    ``main`` historically; MSVC nests an extra ``Release`` directory).
    """
    explicit = os.environ.get("WHISPER_CPP_BIN", "").strip()
    if explicit:
        return explicit

    base = ROOT_DIR / "whisper.cpp" / "build" / "bin"
    exe = ".exe" if os.name == "nt" else ""
    # On Windows the install script builds into ~/wcb to dodge the 260-char
    # MAX_PATH limit (deep MSBuild ExternalProject paths), so probe there too.
    home_base = Path(os.path.expanduser("~")) / "wcb" / "bin"
    candidates = [
        base / f"whisper-cli{exe}",
        base / "Release" / f"whisper-cli{exe}",
        home_base / "Release" / f"whisper-cli{exe}",
        home_base / f"whisper-cli{exe}",
        base / f"main{exe}",
        base / "Release" / f"main{exe}",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    # Fall back to the modern default even if missing, so error messages are
    # actionable ("expected binary at <path>").
    return str(candidates[0])


# ---------------------------------------------------------------------------
# Scoring / clip constraints
# ---------------------------------------------------------------------------
# How much video either side of a clip the review timeline shows, so you can see
# whether the sentence carries on past the end or the good part starts earlier.
# This is the UI's starting value; the review panel has a slider to change it.
CLIP_CONTEXT_SECONDS = float(os.environ.get("CLIP_CONTEXT_SECONDS", "30"))

TOP_N_CLIPS = int(os.environ.get("TOP_N_CLIPS", "10"))
# Extra runner-up candidates returned beyond TOP_N_CLIPS. They show up in the
# review UI as unticked "alternates" the user can swap in for a weak pick.
CANDIDATE_POOL_EXTRA = int(os.environ.get("CANDIDATE_POOL_EXTRA", "4"))
MIN_CLIP_SECONDS = float(os.environ.get("MIN_CLIP_SECONDS", "25"))
MAX_CLIP_SECONDS = float(os.environ.get("MAX_CLIP_SECONDS", "70"))
CHUNK_TOKENS = int(os.environ.get("CHUNK_TOKENS", "8000"))
CHUNK_OVERLAP_TOKENS = int(os.environ.get("CHUNK_OVERLAP_TOKENS", "500"))
LM_TEMPERATURE = float(os.environ.get("LM_TEMPERATURE", "0.3"))
LM_MAX_RETRIES = int(os.environ.get("LM_MAX_RETRIES", "3"))
# The context window (tokens) the model was loaded with in LM Studio. Chunks are
# sized so the prompt fits inside this with room for the answer; CHUNK_TOKENS
# acts only as an upper cap. Many local models default to 4096 — raise this (and
# the model's context in LM Studio) for fewer chunks and better global context.
LM_CONTEXT_TOKENS = int(os.environ.get("LM_CONTEXT_TOKENS", "4096"))
# Tokens reserved within the context for the model's JSON answer.
LM_COMPLETION_RESERVE = int(os.environ.get("LM_COMPLETION_RESERVE", "1200"))
# Chars-per-token estimate for sizing chunks. Deliberately conservative (low):
# timestamped transcript lines tokenize to MORE tokens than typical prose, so a
# low value over-counts tokens and keeps prompts safely inside the context.
CHARS_PER_TOKEN = 3

SCORING_PROMPT_PATH = PROMPTS_DIR / "scoring.md"
# Prompt used to title/justify candidate moments in gaming mode.
GAMING_TITLING_PROMPT_PATH = PROMPTS_DIR / "titling_gaming.md"
# Prompt used for the global re-rank pass (podcast mode).
RERANK_PROMPT_PATH = PROMPTS_DIR / "rerank.md"

# Long transcripts are scored in separate chunks, so a score from chunk 1 is only
# calibrated against its own chunk — across the whole video the ranking is close to
# arbitrary. When enabled, one extra LM Studio call re-scores the merged shortlist
# head-to-head so top-N reflects the whole video. Costs a single request per run.
RERANK_ENABLED = os.environ.get("RERANK_ENABLED", "1").strip().lower() not in ("0", "false", "no")
# Upper bound on candidates sent to that pass (keeps the prompt inside the context).
RERANK_MAX_CANDIDATES = int(os.environ.get("RERANK_MAX_CANDIDATES", "24"))
# Transcript excerpt (characters) included per candidate; shrunk automatically when
# the assembled prompt would not fit the model's context.
RERANK_EXCERPT_CHARS = int(os.environ.get("RERANK_EXCERPT_CHARS", "320"))

# ---------------------------------------------------------------------------
# Gaming moment detection (signal-based selection)
# ---------------------------------------------------------------------------
# Loudness envelope sampling (see pipeline/audio.py).
AUDIO_WINDOW_SEC = float(os.environ.get("AUDIO_WINDOW_SEC", "0.5"))
AUDIO_HOP_SEC = float(os.environ.get("AUDIO_HOP_SEC", "0.25"))
# Hop of the fused moment-score curve (seconds) and how many candidate peaks to
# keep before length-clamping/dedupe.
MOMENT_HOP_SEC = float(os.environ.get("MOMENT_HOP_SEC", "1.0"))
# Relative weights of the fused signals. Each is measured as its excursion above
# its OWN baseline before weighting (pipeline.moments._relative_spike), so these
# numbers govern real influence and only their ratio matters.
#   loudness   — audio energy spikes: screams, hype, in-game booms.
#   excitement — reaction lexicon in the speech: exclamations, laughter, swearing.
#   speech     — how much is being said: the signal a quiet but engaged
#                explanation or a good story rides on, rather than volume.
#   chat       — only used when CHAT_OCR_ENABLED.
# Loudness is deliberately NOT the largest: on its own it favours whatever is
# merely noisy and misses moments that matter without being loud.
SIGNAL_WEIGHT_LOUDNESS = float(os.environ.get("SIGNAL_WEIGHT_LOUDNESS", "0.6"))
SIGNAL_WEIGHT_EXCITEMENT = float(os.environ.get("SIGNAL_WEIGHT_EXCITEMENT", "1.0"))
SIGNAL_WEIGHT_SPEECH = float(os.environ.get("SIGNAL_WEIGHT_SPEECH", "0.5"))
SIGNAL_WEIGHT_CHAT = float(os.environ.get("SIGNAL_WEIGHT_CHAT", "0.8"))
# Whether to ask the LLM to title/justify each gaming candidate.
GAMING_TITLES = os.environ.get("GAMING_TITLES", "1").strip().lower() not in ("0", "false", "no")
# How much of a gaming clip's final score comes from the LLM's read of the
# transcript vs. the fused signals. The LLM is the only part of gaming selection
# that understands *content*, so it is the counterweight to picking on noise
# alone; the signals still lead. Ignored when GAMING_TITLES is off.
GAMING_LLM_SCORE_WEIGHT = max(0.0, min(1.0, float(
    os.environ.get("GAMING_LLM_SCORE_WEIGHT", "0.35"))))

# ---- Gaming clip bounds ----------------------------------------------------
# Gaming clips are deliberately LONGER than podcast clips so the whole build-up
# and payoff is captured — it's easier to trim a long clip in the review UI than
# to lose context. A loudness/excitement peak typically sits ~55–60% in, so we
# take a generous lead-in before it and a shorter tail after.
MOMENT_MIN_SECONDS = float(os.environ.get("MOMENT_MIN_SECONDS", "30"))
MOMENT_MAX_SECONDS = float(os.environ.get("MOMENT_MAX_SECONDS", "90"))
MOMENT_PRE_SECONDS = float(os.environ.get("MOMENT_PRE_SECONDS", "22"))
MOMENT_POST_SECONDS = float(os.environ.get("MOMENT_POST_SECONDS", "16"))
# A silence (s) between words at least this long marks a phrase boundary; clip
# edges snap to these so a cut lands on a lull instead of mid-sentence.
MOMENT_GAP_SECONDS = float(os.environ.get("MOMENT_GAP_SECONDS", "0.5"))
# How far (s) from the desired edge to look for a phrase boundary to align to.
MOMENT_BOUNDARY_SEARCH = float(os.environ.get("MOMENT_BOUNDARY_SEARCH", "6.0"))

# ---- Chat-reaction OCR (Phase 2, optional; needs Tesseract) ----------------
CHAT_OCR_ENABLED = os.environ.get("CHAT_OCR_ENABLED", "0").strip().lower() in ("1", "true", "yes", "on")
# Where the stream chat sits: "auto" (probe the right/left columns) or explicit
# frame fractions "x,y,w,h" (e.g. "0.78,0,0.22,1" for a right-hand column).
CHAT_REGION = os.environ.get("CHAT_REGION", "auto").strip()
# Seconds between chat OCR samples. OCR is slow, so keep this coarse.
CHAT_SAMPLE_INTERVAL = float(os.environ.get("CHAT_SAMPLE_INTERVAL", "2.0"))


def tesseract_bin() -> str:
    """Path to the Tesseract executable when it isn't on PATH (e.g. on Windows
    ``C:/Program Files/Tesseract-OCR/tesseract.exe``). Empty → let pytesseract find it."""
    return os.environ.get("TESSERACT_BIN", "").strip()

# ---------------------------------------------------------------------------
# Reframe (9:16 vertical)
# ---------------------------------------------------------------------------
TARGET_W = int(os.environ.get("TARGET_W", "1080"))
TARGET_H = int(os.environ.get("TARGET_H", "1920"))
FACE_SAMPLE_INTERVAL = float(os.environ.get("FACE_SAMPLE_INTERVAL", "0.5"))
# EMA smoothing factor for the crop track: lower == smoother / more inertia.
EMA_ALPHA = float(os.environ.get("EMA_ALPHA", "0.15"))
FACE_MIN_CONFIDENCE = float(os.environ.get("FACE_MIN_CONFIDENCE", "0.5"))

# ---- Facecam detection (gaming layouts) ----------------------------------
# Sampling interval (s) when probing the whole video for a webcam/facecam.
FACECAM_SAMPLE_INTERVAL = float(os.environ.get("FACECAM_SAMPLE_INTERVAL", "3.0"))
# Upper bound on the number of frames actually sampled (detection runs on the
# full frame + 4 upscaled corner crops per sample, so this caps probe time).
FACECAM_MAX_SAMPLES = int(os.environ.get("FACECAM_MAX_SAMPLES", "120"))
# A facecam is a SMALL face below this area fraction that recurs in a tight,
# stable spot (found by spatial clustering, robust to big in-game faces).
FACECAM_MAX_AREA_FRAC = float(os.environ.get("FACECAM_MAX_AREA_FRAC", "0.12"))
# A face this large (frac of frame), present and central, is a talking-head
# → podcast-style crop. Kept above FACECAM_MAX_AREA_FRAC so the bands don't mix.
TALKING_HEAD_MIN_AREA_FRAC = float(os.environ.get("TALKING_HEAD_MIN_AREA_FRAC", "0.16"))
# Min fraction of sampled frames the facecam cluster must appear in to count.
FACECAM_MIN_PRESENCE = float(os.environ.get("FACECAM_MIN_PRESENCE", "0.3"))
# Padding (frac of box size) added around the detected facecam box when cropping.
FACECAM_BOX_PADDING = float(os.environ.get("FACECAM_BOX_PADDING", "0.18"))
# Stacked layout: fraction of the 9:16 frame height given to the facecam (top).
STACKED_CAM_FRACTION = float(os.environ.get("STACKED_CAM_FRACTION", "0.36"))


def facecam_region() -> str:
    """Manual facecam location override as frame fractions ``"x,y,w,h"`` (e.g.
    ``"0.72,0.0,0.28,0.28"`` for a top-right cam). Empty/``auto`` → auto-detect.
    Mirrors :func:`CHAT_REGION` for when auto-detection is unreliable."""
    return os.environ.get("FACECAM_REGION", "").strip()

# MediaPipe Tasks FaceDetector model asset (BlazeFace short-range). Auto-fetched
# once into models/ on first use. The legacy mp.solutions API needs no asset.
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)


def face_model_path() -> str:
    # Empty (set-but-blank) must fall back to the default, else MediaPipe gets
    # "" and fails with 'Unable to open file at .'.
    return os.environ.get("FACE_MODEL_PATH", "").strip() or str(
        MODELS_DIR / "blaze_face_short_range.tflite"
    )

# ---------------------------------------------------------------------------
# Captions
# ---------------------------------------------------------------------------
# Caption looks are defined as templates in pipeline.captions (CaptionStyle +
# TEMPLATES). CAPTION_TEMPLATE selects one; the CAPTION_* vars below are optional
# global overrides applied on top of it.
def caption_template() -> str:
    """Selected caption template name (see pipeline.captions.TEMPLATES)."""
    return os.environ.get("CAPTION_TEMPLATE", "normal").strip().lower()


# env var -> CaptionStyle field. These are *optional global overrides* applied on
# top of whichever template is chosen; only those actually present in the
# environment take effect (so a fresh .env that leaves them blank uses the
# template's own values).
_CAPTION_OVERRIDE_ENV = {
    "CAPTION_FONT": "font",
    "CAPTION_FONT_SIZE": "font_size",
    "CAPTION_ACCENT_COLOR": "highlight_color",
    "CAPTION_TEXT_COLOR": "primary_color",
    "CAPTION_OUTLINE_COLOR": "outline_color",
    "CAPTION_OUTLINE": "outline",
    "CAPTION_SHADOW": "shadow",
    "CAPTION_MARGIN_V": "margin_v",
    "CAPTION_POSITION": "position",
    "CAPTION_ANIMATION": "animation",
    "CAPTION_UPPERCASE": "uppercase",
    "CAPTION_BOLD": "bold",
    "CAPTION_MAX_WORDS_PER_LINE": "max_words_per_line",
    "CAPTION_MIN_WORDS_PER_LINE": "min_words_per_line",
    "CAPTION_PALETTE": "highlight_palette",
}


def caption_env_overrides() -> dict:
    out: dict = {}
    for env_name, field_name in _CAPTION_OVERRIDE_ENV.items():
        v = os.environ.get(env_name)
        if v is not None and v.strip() != "":
            out[field_name] = v
    return out

# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------
CPU_CRF = int(os.environ.get("CPU_CRF", "20"))
CPU_PRESET = os.environ.get("CPU_PRESET", "medium")
GPU_TARGET_BITRATE = os.environ.get("GPU_TARGET_BITRATE", "8M")


def video_encoder_settings() -> dict:
    """Return the ffmpeg output kwargs for the active compute mode.

    Read at call time so a runtime mode switch in the UI is respected.
    """
    if is_gpu():
        return {
            "vcodec": "h264_amf",
            "quality": "quality",      # AMF: quality | balanced | speed
            "rc": "vbr_peak",          # rate control suited to a bitrate target
            "video_bitrate": GPU_TARGET_BITRATE,
            "pix_fmt": "yuv420p",
        }
    return {
        "vcodec": "libx264",
        "preset": CPU_PRESET,
        "crf": CPU_CRF,
        "pix_fmt": "yuv420p",
    }


# Path to the ffmpeg binary (ffmpeg-python shells out to this).
FFMPEG_BIN = os.environ.get("FFMPEG_BIN", "ffmpeg")
FFPROBE_BIN = os.environ.get("FFPROBE_BIN", "ffprobe")


def summary() -> str:
    """Human-readable snapshot of the active configuration (for logs/UI)."""
    return (
        f"content_mode={get_content_mode()} layout={get_layout()} | "
        f"compute_mode={get_compute_mode()} | "
        f"lm_studio={lm_studio_url()} model={lm_studio_model() or '(auto)'} | "
        f"transcribe={'whisper.cpp' if is_gpu() else 'faster-whisper'} | "
        f"encoder={'h264_amf' if is_gpu() else 'libx264'}"
    )
