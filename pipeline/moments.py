"""Gaming clip selection — signal-based moment detection.

Where the podcast scorer (:mod:`pipeline.score`) reads the *transcript text* and
asks an LLM what's interesting, gaming moments rarely live in the words: they're
the loud reaction, the thing yelled in the heat of it, and chat blowing up. So we
detect moments from **non-textual signals** and only use the LLM to *title* the
winners.

Signals fused here (weights in :mod:`config`):
- **loudness** — audio energy spikes (hype, screams, in-game booms). Strongest,
  cheapest signal. From :func:`pipeline.audio.analyze_loudness`.
- **speech excitement** — exclamations, laughter, swearing, fast word-rate bursts
  in the transcript. Covers "funny banter".
- **chat reactions** — optional, Phase 2 (``CHAT_OCR_ENABLED``); fed in by the
  caller as a precomputed track.

The output clip dicts have the **same shape** as :func:`pipeline.score.score`
(``start, end, title, score, reason, duration``), so the review UI and export
path are completely unchanged.
"""
from __future__ import annotations

import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Optional

import config
from utils import LogFn, null_log, read_json, write_json, mmss, Cancelled

from . import audio as audio_mod
from . import captions as captions_mod
from . import score as score_mod


# ---------------------------------------------------------------------------
# Speech-excitement lexicons
# ---------------------------------------------------------------------------
_LAUGH = {"haha", "hahaha", "hahahaha", "lol", "lmao", "lmfao", "rofl", "lolol"}
_EXCITE = {
    "wow", "whoa", "woah", "insane", "crazy", "clutch", "letsgo", "noway",
    "omg", "gg", "ggs", "ez", "sheesh", "bro", "dude", "bruh", "yo", "huge",
    "massive", "brutal", "nasty", "sick", "unreal", "unbelievable", "pog",
    "poggers", "actually", "holy", "wtf", "lets", "go", "what", "no", "yes",
    "oh", "ahh", "aaah", "ree", "rage", "scared", "jumpscare",
}
_PROFANITY = {"shit", "fuck", "fucking", "damn", "hell", "ass", "crap", "bastard"}
_PUNCT = ".,!?;:\"'`-…"


def _word_excitement(token: str) -> float:
    """Heuristic 0..~2 excitement weight for a single transcript token."""
    w = 0.0
    w += token.count("!") * 0.6
    bare = token.strip(_PUNCT)
    low = bare.lower()
    if len(bare) >= 3 and bare.isupper() and bare.isalpha():
        w += 0.5  # SHOUTING
    if low in _LAUGH:
        w += 1.1
    if low in _EXCITE:
        w += 0.7
    if low in _PROFANITY:
        w += 0.7
    return w


# ---------------------------------------------------------------------------
# Signal curves on a shared time grid
# ---------------------------------------------------------------------------
def _smooth(arr, win_bins: int):
    import numpy as np
    if win_bins <= 1:
        return np.asarray(arr, dtype="float64")
    kernel = np.ones(int(win_bins)) / float(win_bins)
    return np.convolve(np.asarray(arr, dtype="float64"), kernel, mode="same")


# Percentile that anchors "a strong excursion" for every signal. Measured on
# synthetic tracks: at the 95th, 5% of every signal's bins saturate at 1.0, so
# ordinary chatter ties with real peaks and ~155 background bins per 20 minutes
# cross the selection floor as spurious candidates. At the 99th that drops to
# zero while the genuine moments keep their ordering.
SPIKE_ANCHOR_PCT = 99.0


def _relative_spike(arr, hi_pct: float = SPIKE_ANCHOR_PCT):
    """Express a signal as how far it rises **above its own typical level** (0..1).

    This is what makes the ``SIGNAL_WEIGHT_*`` knobs mean what they say. The raw
    signals live on wildly different baselines: ``analyze_loudness`` min-max scales
    dB across the whole video, so ordinary speech already sits mid-scale the entire
    time, whereas the speech signals sit near zero and only spike. Fusing those raw
    curves lets loudness dominate at *any* weight — it contributes its large
    baseline everywhere, drowning quiet moments that are interesting for other
    reasons. Subtracting each signal's own median first puts them on equal footing:
    'typical' maps to 0 and a ``hi_pct`` excursion maps to 1, for every signal.
    """
    import numpy as np
    a = np.asarray(arr, dtype="float64")
    if a.size == 0:
        return a
    base = float(np.median(a))
    span = float(np.percentile(a, hi_pct)) - base
    if span < 1e-9:
        return np.zeros_like(a)
    return np.clip((a - base) / span, 0.0, 1.0)


def _speech_curves(words: list[dict], grid, hop: float):
    """Two per-bin speech signals, lightly smoothed so a beat spans a few seconds.

    Returned separately (rather than pre-blended) so each can be weighted on its
    own: **excitement** is the reaction lexicon — exclamations, laughter, swearing,
    SHOUTING — while **density** is simply how much is being said, which is the
    signal a quiet but engaged explanation shows up on.
    """
    import numpy as np
    n = len(grid)
    kw = np.zeros(n)
    rate = np.zeros(n)
    for w in words:
        try:
            mid = 0.5 * (float(w["start"]) + float(w["end"]))
        except (KeyError, TypeError, ValueError):
            continue
        bi = int(mid / hop)
        if 0 <= bi < n:
            kw[bi] += _word_excitement(str(w.get("word", "")))
            rate[bi] += 1.0
    win = max(1, int(round(2.5 / hop)))  # ~2.5s smoothing
    return _smooth(kw, win), _smooth(rate, win)


# ---------------------------------------------------------------------------
# Peak picking
# ---------------------------------------------------------------------------
def _pick_peaks(fused, grid, min_sep: float, floor: float, limit: int) -> list[float]:
    """Greedy: highest fused bins first, enforcing a min time separation."""
    import numpy as np
    order = np.argsort(fused)[::-1]
    picked: list[float] = []
    for i in order:
        v = float(fused[i])
        if v < floor:
            break
        t = float(grid[i])
        if all(abs(t - pt) >= min_sep for pt in picked):
            picked.append(t)
        if len(picked) >= limit:
            break
    return picked


# ---------------------------------------------------------------------------
# Clip-edge alignment — cut on a speech lull, not mid-sentence
# ---------------------------------------------------------------------------
def _phrase_boundaries(words: list[dict], gap_min: float) -> tuple[list[float], list[float]]:
    """Word times that border a silence ``>= gap_min``.

    Returns ``(phrase_starts, phrase_ends)``: a phrase starts at the first word
    or any word preceded by such a pause, and ends at the last word or any word
    followed by one. Aligning clip edges to these avoids slicing a sentence in
    half (the "random cut" look).
    """
    times: list[tuple[float, float]] = []
    for w in words:
        try:
            times.append((float(w["start"]), float(w["end"])))
        except (KeyError, TypeError, ValueError):
            continue
    starts: list[float] = []
    ends: list[float] = []
    for i, (s, e) in enumerate(times):
        prev_e = times[i - 1][1] if i > 0 else None
        nxt_s = times[i + 1][0] if i + 1 < len(times) else None
        if prev_e is None or (s - prev_e) >= gap_min:
            starts.append(s)
        if nxt_s is None or (nxt_s - e) >= gap_min:
            ends.append(e)
    return starts, ends


def _align_start(t_desired: float, phrase_starts: list[float], search: float) -> float:
    """Snap a start time to a phrase start within ``search`` s, biasing earlier
    (begin the phrase that's already playing → more lead-in, cleaner entry).

    ``phrase_starts`` is ascending (built in transcript order), so the window is
    found by binary search rather than by scanning every boundary in the video.
    """
    lo = bisect_left(phrase_starts, t_desired - search)
    hi = bisect_right(phrase_starts, t_desired + search)
    if lo >= hi:
        return t_desired
    # Last boundary at or before the target, else the earliest one in range.
    i = bisect_right(phrase_starts, t_desired, lo, hi)
    return phrase_starts[i - 1] if i > lo else phrase_starts[lo]


def _align_end(t_desired: float, phrase_ends: list[float], search: float) -> float:
    """Snap an end time to a phrase end within ``search`` s, biasing later (let
    the current phrase finish → capture the payoff). ``phrase_ends`` is ascending."""
    lo = bisect_left(phrase_ends, t_desired - search)
    hi = bisect_right(phrase_ends, t_desired + search)
    if lo >= hi:
        return t_desired
    # First boundary at or after the target, else the latest one in range.
    i = bisect_left(phrase_ends, t_desired, lo, hi)
    return phrase_ends[i] if i < hi else phrase_ends[hi - 1]


# ---------------------------------------------------------------------------
# LLM titling (best-effort; signals still rank)
# ---------------------------------------------------------------------------
def _clip_text(words: list[dict], start: float, end: float, index=None) -> str:
    local = captions_mod.words_in_range(words, start, end, index)
    return " ".join(str(w.get("word", "")) for w in local).strip()


def _parse_obj(text: str) -> dict:
    cleaned = score_mod._strip_fences(text or "")
    candidate = score_mod._balanced_slice(cleaned, "{", "}") or cleaned
    for attempt in (candidate, score_mod._light_repair(candidate)):
        try:
            obj = json.loads(attempt)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict):
            return obj
    return {}


def _title_clips(clips, words, model, log: LogFn, cancel_event=None) -> None:
    """Fill title/reason (and nudge score) per clip via LM Studio. Best-effort:
    any failure falls back to a generic, timestamp-based title."""
    try:
        system_prompt = config.GAMING_TITLING_PROMPT_PATH.read_text(encoding="utf-8")
        client = score_mod._client(timeout=120.0, model=model)
    except Exception as e:
        log(f"  titling unavailable ({e}); using generic titles")
        client = None
        system_prompt = ""

    # One index shared by every clip's excerpt, rather than a full transcript
    # scan per clip.
    w_index = captions_mod.build_word_index(words)
    try:
        for c in clips:
            if cancel_event is not None and cancel_event.is_set():
                raise Cancelled("Stopped by user")
            text = _clip_text(words, c["start"], c["end"], w_index)
            title, reason, llm_score = "", "", None
            if client is not None:
                try:
                    resp = client.chat.completions.create(
                        model=score_mod._api_model(model),
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": f"Clip transcript:\n{text or '(no speech)'}"},
                        ],
                        temperature=0.6,
                        max_tokens=200,
                    )
                    obj = _parse_obj(resp.choices[0].message.content or "")
                    title = str(obj.get("title", "")).strip()[:120]
                    reason = str(obj.get("reason", "")).strip()
                    if obj.get("score") is not None:
                        llm_score = max(0, min(100, int(round(float(obj["score"])))))
                except Exception as e:
                    log(f"  titling failed for {mmss(c['start'])}: {e}")
            if not title:
                title = f"Big moment at {mmss(c['start'])}"
            if not reason:
                reason = "High audio energy / reaction spike."
            c["title"] = title
            c["reason"] = reason
            if llm_score is not None:
                # The signals still lead, but the LLM is the only content-aware
                # part of gaming selection — it is what can tell a moment that is
                # merely loud from one that is actually worth watching.
                w = config.GAMING_LLM_SCORE_WEIGHT
                c["score"] = int(round((1.0 - w) * c["score"] + w * llm_score))
    finally:
        if client is not None:  # release the httpx pool, don't wait for GC
            try:
                client.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def _moments_cache_path(fingerprint: str) -> Path:
    return config.CACHE_DIR / f"{fingerprint}.moments.json"


def _cache_signature(model: str) -> str:
    raw = "|".join(str(x) for x in (
        # v4: signals are fused as excursions above their own baseline, and the
        # weight defaults changed — cached v3 moments are not comparable.
        "moments-v4", model, config.CANDIDATE_POOL_EXTRA,
        config.MOMENT_MIN_SECONDS, config.MOMENT_MAX_SECONDS,
        config.MOMENT_PRE_SECONDS, config.MOMENT_POST_SECONDS, config.MOMENT_GAP_SECONDS,
        config.MOMENT_BOUNDARY_SEARCH, config.TOP_N_CLIPS,
        config.SIGNAL_WEIGHT_LOUDNESS, config.SIGNAL_WEIGHT_EXCITEMENT,
        config.SIGNAL_WEIGHT_SPEECH, config.SIGNAL_WEIGHT_CHAT,
        config.CHAT_OCR_ENABLED, config.AUDIO_WINDOW_SEC,
        config.AUDIO_HOP_SEC, config.MOMENT_HOP_SEC, config.GAMING_TITLES,
        config.GAMING_LLM_SCORE_WEIGHT,
    ))
    if config.GAMING_TITLES and config.GAMING_TITLING_PROMPT_PATH.exists():
        raw += config.GAMING_TITLING_PROMPT_PATH.read_text(encoding="utf-8")
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------
def find_moments(
    transcript: dict,
    fingerprint: str,
    source_path: str,
    log: LogFn = null_log,
    *,
    force: bool = False,
    models: Optional[list[str]] = None,
    cancel_event=None,
    chat_track=None,
) -> list[dict]:
    """Detect engaging gaming moments from fused audio/speech[/chat] signals.

    Returns a ranked list of clip dicts shaped exactly like
    :func:`pipeline.score.score` output.
    """
    import numpy as np

    model = score_mod.resolve_model(models) if config.GAMING_TITLES else "(none)"
    sig = _cache_signature(model)
    cache = _moments_cache_path(fingerprint)
    if not force:
        cached = read_json(cache)
        if isinstance(cached, dict) and cached.get("signature") == sig and cached.get("clips") is not None:
            log(f"Moments cache hit: {cache.name} ({len(cached['clips'])} clips)")
            return cached["clips"]

    words = transcript.get("words", []) or []

    # --- loudness ---
    log("Analyzing audio loudness…")
    # Shared with the review UI's per-clip energy strip via the same cached track.
    loud = audio_mod.load_track(source_path, fingerprint, log, force=force)
    if loud is None:
        raise RuntimeError("Could not analyze audio loudness (is ffmpeg available?)")

    duration = float(transcript.get("duration") or 0.0) or loud.duration
    if duration <= 0:
        log("Could not determine duration; no moments.")
        return []

    hop = float(config.MOMENT_HOP_SEC)
    grid = np.arange(0.0, duration, hop)
    if grid.size == 0:
        return []

    # Resample loudness onto the grid (loud is regularly sampled → np.interp).
    if loud.times:
        loud_grid = np.interp(grid, np.asarray(loud.times), np.asarray(loud.loudness))
    else:
        loud_grid = np.zeros_like(grid)

    # --- speech: reaction lexicon + how much is being said ---
    kw_grid, rate_grid = _speech_curves(words, grid, hop)

    # --- chat (optional, Phase 2) ---
    use_chat = bool(chat_track is not None and config.CHAT_OCR_ENABLED
                    and getattr(chat_track, "times", None))
    if use_chat:
        chat_grid = np.interp(grid, np.asarray(chat_track.times), np.asarray(chat_track.values))
    else:
        chat_grid = np.zeros_like(grid)

    # --- fuse ---
    # Every signal is first converted to its excursion above its own baseline
    # (see _relative_spike), then weighted. Fusing the raw curves instead would let
    # loudness dominate at any weight, because it carries a large constant baseline
    # through all ordinary speech — which is exactly how quiet-but-interesting
    # moments got missed. Dividing by the total weight keeps the fused curve on a
    # 0..1 scale whatever the weights are set to.
    terms = [
        ("loudness", config.SIGNAL_WEIGHT_LOUDNESS, _relative_spike(loud_grid)),
        ("excitement", config.SIGNAL_WEIGHT_EXCITEMENT, _relative_spike(kw_grid)),
        ("speech", config.SIGNAL_WEIGHT_SPEECH, _relative_spike(rate_grid)),
    ]
    if use_chat:
        terms.append(("chat", config.SIGNAL_WEIGHT_CHAT, _relative_spike(chat_grid)))
    active = [(n_, w, c) for n_, w, c in terms if w > 0]
    if not active:
        log("All signal weights are zero; no moments found.")
        write_json(cache, {"signature": sig, "model": model, "clips": []})
        return []
    total_w = sum(w for _, w, _ in active)
    fused = sum(w * c for _, w, c in active) / total_w

    peak = float(np.percentile(fused, 99)) if fused.size else 0.0
    if peak < 1e-6:
        log("No usable signal energy; no moments found.")
        write_json(cache, {"signature": sig, "model": model, "clips": []})
        return []
    fused_norm = np.clip(fused / peak, 0.0, 1.0)

    mix = ", ".join(f"{n_}×{w:g} ({w / total_w:.0%})" for n_, w, _ in active)
    log(f"Fused signal over {duration:.0f}s — {mix}")

    # --- pick peaks → expand → snap/clamp → dedupe ---
    floor = max(0.35, float(fused_norm.mean() + 0.5 * fused_norm.std()))
    pool_size = config.TOP_N_CLIPS + max(0, config.CANDIDATE_POOL_EXTRA)
    peak_times = _pick_peaks(fused_norm, grid, config.MIN_CLIP_SECONDS, floor,
                             pool_size * 3)
    if not peak_times:  # nothing crossed the floor: fall back to the global best
        peak_times = [float(grid[int(np.argmax(fused_norm))])]

    # Sorted: score.snap_and_clamp binary-searches these.
    word_starts = sorted(float(w["start"]) for w in words)
    word_ends = sorted(float(w["end"]) for w in words)
    phrase_starts, phrase_ends = _phrase_boundaries(words, config.MOMENT_GAP_SECONDS)
    pre = config.MOMENT_PRE_SECONDS    # generous lead-in (build-up before the peak)
    post = config.MOMENT_POST_SECONDS  # tail after the peak (the payoff)
    min_s = config.MOMENT_MIN_SECONDS
    max_s = config.MOMENT_MAX_SECONDS
    search = config.MOMENT_BOUNDARY_SEARCH

    cands: list[score_mod.ClipCandidate] = []
    for t in peak_times:
        s0 = max(0.0, t - pre)
        e0 = min(duration, t + post)
        # Align edges to a speech lull so clips begin/end on a pause, not mid-word.
        s = max(0.0, _align_start(s0, phrase_starts, search))
        e = min(duration, _align_end(e0, phrase_ends, search))
        bounds = score_mod.snap_and_clamp(
            s, e, word_starts, word_ends, duration,
            snap_tol=0.3, min_seconds=min_s, max_seconds=max_s)
        if bounds is None:  # near video edges: keep the full generous window
            bounds = score_mod.snap_and_clamp(
                s0, e0, word_starts, word_ends, duration,
                snap_tol=0.0, min_seconds=min_s, max_seconds=max_s)
        if bounds is None:
            continue
        bi = int(min(len(grid) - 1, t / hop))
        score = int(round(100.0 * float(fused_norm[bi])))
        cands.append(score_mod.ClipCandidate(bounds[0], bounds[1], "", score, ""))

    merged = score_mod.merge_candidates(cands)
    merged.sort(key=lambda c: c.score, reverse=True)
    # Top-N picks plus runner-up alternates for the review UI (shown unticked).
    top = merged[:pool_size]
    clips = [c.as_dict() for c in top]
    for i, c in enumerate(clips):
        c["selected"] = i < config.TOP_N_CLIPS
    n_sel = sum(1 for c in clips if c["selected"])
    log(f"Found {n_sel} moment(s) (+{len(clips) - n_sel} alternate(s)) "
        f"from {len(cands)} candidate(s).")

    # --- titles ---
    if clips and config.GAMING_TITLES:
        log("Titling moments via LM Studio…")
        _title_clips(clips, words, model, log, cancel_event=cancel_event)
    else:
        for c in clips:
            if not c.get("title"):
                c["title"] = f"Big moment at {mmss(c['start'])}"
            if not c.get("reason"):
                c["reason"] = "High audio energy / reaction spike."

    write_json(cache, {"signature": sig, "model": model, "clips": clips})
    return clips
