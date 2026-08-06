"""Stage 3 — score the transcript with a local LM Studio model.

Talks to LM Studio's OpenAI-compatible endpoint, chunks long transcripts, asks
the model to return strict JSON clip candidates, repairs/retries malformed JSON,
then merges and dedupes overlapping candidates across chunks into the final
top-N ranked list. Results are cached keyed by (video fingerprint, model, prompt).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from bisect import bisect_left
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import config
from utils import LogFn, null_log, read_json, write_json, mmss, Cancelled

from . import captions as captions_mod  # words_in_range, for re-rank excerpts


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class ClipCandidate:
    start: float
    end: float
    title: str
    score: int
    reason: str

    @property
    def duration(self) -> float:
        return self.end - self.start

    def as_dict(self) -> dict:
        d = asdict(self)
        d["duration"] = round(self.duration, 2)
        return d


# ---------------------------------------------------------------------------
# LM Studio client
# ---------------------------------------------------------------------------
def _client(timeout: float = 600.0, model: Optional[str] = None):
    """OpenAI-compatible client aimed at whichever provider ``model`` names.

    Every supported provider speaks the same API, so switching between LM Studio,
    Ollama and a cloud service is only a base_url and a key. ``model`` may be a
    bare id (LM Studio, the historical form) or ``provider:id``.
    """
    try:
        from openai import OpenAI
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("openai SDK not installed. `pip install openai`") from e
    pid, _ = config.split_model(model if model is not None else config.lm_studio_model())
    provider = config.PROVIDERS.get(pid) or config.PROVIDERS[config.DEFAULT_PROVIDER]
    if not provider.local and not provider.api_key:
        raise RuntimeError(
            f"{provider.label} needs an API key: set {provider.api_key_env} in your "
            f".env (or pick a local model instead).")
    return OpenAI(
        base_url=config.provider_base_url(pid),
        api_key=provider.api_key,
        timeout=timeout,
        max_retries=0,  # we handle retries ourselves
    )


def list_models(provider_id: str = config.DEFAULT_PROVIDER) -> list[str]:
    """Model ids advertised by one provider's /v1/models, or raise."""
    provider = config.PROVIDERS.get(provider_id) or config.PROVIDERS[config.DEFAULT_PROVIDER]
    try:
        resp = _client(timeout=15.0, model=f"{provider_id}:").models.list()
        return [m.id for m in resp.data]
    except Exception as e:
        where = config.provider_base_url(provider_id)
        hint = ("Is the Local Server running and a model loaded?" if provider.local
                else f"Is {provider.api_key_env} set and valid?")
        raise RuntimeError(
            f"Cannot reach {provider.label} at {where}. {hint}\n  ({e})") from e


def available_models(log: LogFn = null_log) -> list[dict]:
    """Every model the user could pick right now, for the UI menu.

    One entry per model: ``{value, label, provider, local, recommended, available}``.
    Configured providers are probed live, so the list is whatever is genuinely
    loadable rather than a hardcoded guess. Providers with no key are still
    represented by their curated suggestions, marked unavailable, so it is obvious
    what setting a key would unlock. Never raises — a provider that is down simply
    contributes nothing.
    """
    out: list[dict] = []
    for pid, p in config.PROVIDERS.items():
        live: list[str] = []
        if p.configured:
            try:
                live = list_models(pid)
            except Exception as e:
                log(f"  {p.label}: unavailable ({str(e).splitlines()[0]})")
        rec = set(p.recommended)
        # Recommended first, then the rest alphabetically — a long cloud catalogue
        # is unusable otherwise.
        for mid in sorted(live, key=lambda m: (m not in rec, m.lower())):
            out.append({"value": f"{pid}:{mid}", "label": mid, "provider": p.label,
                        "local": p.local, "recommended": mid in rec, "available": True})
        if not live:
            for mid in p.recommended:
                out.append({"value": f"{pid}:{mid}", "label": mid, "provider": p.label,
                            "local": p.local, "recommended": True, "available": False})
    return out


def ensure_server(log: LogFn = null_log) -> list[str]:
    """Check the selected model's provider is reachable before a scoring run."""
    pid, _ = config.split_model(config.lm_studio_model())
    provider = config.PROVIDERS.get(pid) or config.PROVIDERS[config.DEFAULT_PROVIDER]
    models = list_models(pid)
    if not models:
        raise RuntimeError(
            f"{provider.label} is reachable at {config.provider_base_url(pid)} but "
            f"reports no models." + (" Load one in the Local Server tab."
                                     if provider.local else ""))
    shown = ", ".join(models[:6]) + (" …" if len(models) > 6 else "")
    log(f"{provider.label} OK — {len(models)} model(s): {shown}")
    if not provider.local:
        log(f"  ⚠ {provider.label} is a cloud service: transcript text for this "
            f"video will be sent to it.")
    return models


def resolve_model(models: Optional[list[str]] = None) -> str:
    """Pick the model to use: the configured one when set, else the first available.

    Returns the full ``provider:id`` form. A configured id the provider doesn't
    advertise is still honoured — it may have been loaded since we listed, and the
    request itself will report the real error.
    """
    configured = config.lm_studio_model()
    if configured:
        pid, mid = config.split_model(configured)
        return f"{pid}:{mid}"
    if models is None:
        models = list_models()
    return f"{config.DEFAULT_PROVIDER}:{models[0]}"


# ---------------------------------------------------------------------------
# Transcript -> timestamped lines -> token-sized chunks
# ---------------------------------------------------------------------------
def build_lines(words: list[dict], max_words: int = 20, max_secs: float = 8.0) -> list[dict]:
    """Group words into sentence-ish lines carrying start/end timestamps."""
    lines: list[dict] = []
    buf: list[dict] = []
    for w in words:
        buf.append(w)
        ends_sentence = w["word"][-1:] in ".!?"
        long_enough = len(buf) >= max_words or (buf[-1]["end"] - buf[0]["start"]) >= max_secs
        if ends_sentence or long_enough:
            lines.append({
                "start": round(float(buf[0]["start"]), 2),
                "end": round(float(buf[-1]["end"]), 2),
                "text": " ".join(b["word"] for b in buf).strip(),
            })
            buf = []
    if buf:
        lines.append({
            "start": round(float(buf[0]["start"]), 2),
            "end": round(float(buf[-1]["end"]), 2),
            "text": " ".join(b["word"] for b in buf).strip(),
        })
    return lines


def _line_str(line: dict) -> str:
    return f"[start={line['start']:.2f} end={line['end']:.2f}] {line['text']}"


def chunk_lines(
    lines: list[dict],
    budget_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> list[list[dict]]:
    """Split lines into chunks of ~``budget_tokens`` with ``overlap_tokens`` overlap.

    Token counts are estimated from characters (CHARS_PER_TOKEN). Splitting never
    cuts inside a line, so every timestamp the model sees is intact. Defaults fall
    back to the configured CHUNK_TOKENS / CHUNK_OVERLAP_TOKENS.
    """
    if budget_tokens is None:
        budget_tokens = config.CHUNK_TOKENS
    if overlap_tokens is None:
        overlap_tokens = config.CHUNK_OVERLAP_TOKENS
    budget = max(1, int(budget_tokens)) * config.CHARS_PER_TOKEN
    overlap = max(0, int(overlap_tokens)) * config.CHARS_PER_TOKEN
    rendered = [(_line_str(l), l) for l in lines]
    sizes = [len(s) + 1 for s, _ in rendered]
    total = sum(sizes)
    if total <= budget:
        return [lines]

    chunks: list[list[dict]] = []
    i = 0
    n = len(rendered)
    while i < n:
        cur: list[dict] = []
        cur_size = 0
        j = i
        while j < n and (cur_size + sizes[j] <= budget or not cur):
            cur.append(rendered[j][1])
            cur_size += sizes[j]
            j += 1
        chunks.append(cur)
        if j >= n:
            break
        # step back to create overlap for the next chunk
        back = 0
        k = j - 1
        while k > i and back < overlap:
            back += sizes[k]
            k -= 1
        i = max(k + 1, i + 1)
    return chunks


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
def load_system_prompt() -> str:
    raw = config.SCORING_PROMPT_PATH.read_text(encoding="utf-8")
    return (
        raw.replace("<<TOP_N_CLIPS>>", str(config.TOP_N_CLIPS))
        .replace("<<MIN_SECONDS>>", str(int(config.MIN_CLIP_SECONDS)))
        .replace("<<MAX_SECONDS>>", str(int(config.MAX_CLIP_SECONDS)))
    )


# ---------------------------------------------------------------------------
# JSON extraction + repair
# ---------------------------------------------------------------------------
def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    return text


def _balanced_slice(text: str, open_ch: str, close_ch: str) -> Optional[str]:
    start = text.find(open_ch)
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == open_ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
    return None


def extract_json_array(text: str) -> Optional[list]:
    """Best-effort parse of a JSON array of clip dicts from a model response."""
    if not text:
        return None
    cleaned = _strip_fences(text)

    candidates: list[str] = []
    arr = _balanced_slice(cleaned, "[", "]")
    if arr:
        candidates.append(arr)
    obj = _balanced_slice(cleaned, "{", "}")
    if obj:
        candidates.append(obj)
    candidates.append(cleaned)

    for cand in candidates:
        for attempt in (cand, _light_repair(cand)):
            try:
                parsed = json.loads(attempt)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict):
                for key in ("clips", "candidates", "results", "moments", "data"):
                    if isinstance(parsed.get(key), list):
                        return parsed[key]
                # a single clip object
                if "start" in parsed and "end" in parsed:
                    return [parsed]
    return None


def _light_repair(text: str) -> str:
    # Smart quotes -> straight, remove trailing commas before ] or }
    text = (text.replace("“", '"').replace("”", '"')
            .replace("‘", "'").replace("’", "'"))
    text = re.sub(r",(\s*[\]}])", r"\1", text)
    return text


# ---------------------------------------------------------------------------
# Scoring one chunk (with JSON-repair retries)
# ---------------------------------------------------------------------------
_REPAIR_INSTRUCTION = (
    "That was not valid JSON. Reply with ONLY a JSON array of objects "
    "with keys start, end, title, score, reason. No prose, no code fences."
)


def _api_model(spec: str) -> str:
    """Strip the provider prefix — the wire protocol wants the bare model id."""
    return config.split_model(spec)[1]


def _complete_json(client, model: str, system_prompt: str, user_text: str,
                   log: LogFn, *, repair_instruction: str, max_tokens: int,
                   temperature: float, cancel_event=None, label: str = "chunk"):
    """One LM Studio round-trip that must yield a JSON array, with repair retries.

    Each retry re-sends the ORIGINAL request plus a single repair turn carrying the
    latest bad output — appending every failed attempt instead would grow the prompt
    past the context window by the third try, turning a JSON hiccup into a 400.
    """
    base = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    messages = base
    last_err = ""
    for attempt in range(1, config.LM_MAX_RETRIES + 1):
        # Retries can take minutes each; keep the Stop button responsive between them.
        if cancel_event is not None and cancel_event.is_set():
            raise Cancelled("Stopped by user")
        try:
            resp = client.chat.completions.create(
                model=_api_model(model),
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as e:
            last_err = str(e)
            log(f"    LM request failed (attempt {attempt}): {e}")
            continue

        content = resp.choices[0].message.content or ""
        parsed = extract_json_array(content)
        if parsed is not None:
            return parsed

        last_err = "model returned non-JSON output"
        log(f"    invalid JSON (attempt {attempt}); requesting a clean array…")
        messages = base + [
            {"role": "assistant", "content": content[:4000]},
            {"role": "user", "content": repair_instruction},
        ]
    log(f"    giving up on this {label} after {config.LM_MAX_RETRIES} attempts ({last_err})")
    return None


def _score_chunk(client, model: str, system_prompt: str, chunk: list[dict],
                 log: LogFn, cancel_event=None) -> list[dict]:
    user_text = "Transcript lines:\n" + "\n".join(_line_str(l) for l in chunk)
    parsed = _complete_json(
        client, model, system_prompt, user_text, log,
        repair_instruction=_REPAIR_INSTRUCTION,
        max_tokens=config.LM_COMPLETION_RESERVE,
        temperature=config.LM_TEMPERATURE,
        cancel_event=cancel_event,
    )
    return parsed if parsed is not None else []


# ---------------------------------------------------------------------------
# Normalisation: validate, clamp length, snap to word boundaries
# ---------------------------------------------------------------------------
# Max distance (s) a boundary may be moved to snap to a word edge. Beyond this we
# keep the requested time — important for gaming, where a loud moment is often
# followed by silence (no nearby word to snap to); snapping unconditionally would
# yank the cut back to the last spoken word and collapse the clip.
SNAP_TOLERANCE = float(os.environ.get("SNAP_TOLERANCE", "1.5"))


def nearest_sorted(value: float, options: list[float]) -> float:
    """Closest entry of a **sorted** list. O(log n) — the word-boundary lists this
    runs against have one entry per word, i.e. tens of thousands for a long VOD,
    and every candidate boundary snaps against them."""
    if not options:
        return value
    i = bisect_left(options, value)
    if i == 0:
        return options[0]
    if i >= len(options):
        return options[-1]
    before, after = options[i - 1], options[i]
    return after if (after - value) < (value - before) else before


def _snap(value: float, options: list[float], tol: float) -> float:
    if not options:
        return value
    nearest = nearest_sorted(value, options)
    return nearest if abs(nearest - value) <= tol else value


def snap_and_clamp(
    start: float,
    end: float,
    word_starts: list[float],
    word_ends: list[float],
    vid_end: float,
    snap_tol: float = SNAP_TOLERANCE,
    min_seconds: float | None = None,
    max_seconds: float | None = None,
) -> Optional[tuple[float, float]]:
    """Snap ``[start, end]`` to nearby word boundaries and clamp to the clip-length
    window.

    ``word_starts``/``word_ends`` must be sorted ascending (they are, coming from a
    transcript) — the snap does a binary search over them.

    Snapping is tolerance-bounded (``snap_tol``): a boundary jumps to a word edge
    only when one is close, otherwise the requested time is kept. Returns
    ``(start, end)`` rounded to 2dp, or ``None`` if the span can't be made valid.
    Shared by the podcast scorer (:func:`_normalize`) and the gaming moment-finder
    (``pipeline.moments``) so both produce identically-bounded clips. ``min_seconds``
    /``max_seconds`` override the global clip-length window (gaming clips run
    longer); both default to the ``config.MIN/MAX_CLIP_SECONDS`` constants.
    """
    min_s = config.MIN_CLIP_SECONDS if min_seconds is None else float(min_seconds)
    max_s = config.MAX_CLIP_SECONDS if max_seconds is None else float(max_seconds)
    if end <= start:
        return None
    start = _snap(start, word_starts, snap_tol)
    end = _snap(end, word_ends, snap_tol)
    start = max(0.0, start)
    end = min(vid_end, end) if vid_end else end
    if end <= start:
        return None

    # Enforce the clip-length window.
    dur = end - start
    if dur > max_s:
        end = _snap(start + max_s, word_ends, snap_tol)
        end = min(vid_end, end) if vid_end else end
    elif dur < min_s:
        target = start + min_s
        if vid_end:
            target = min(target, vid_end)
        end = _snap(target, word_ends, snap_tol)
    if end - start < min_s * 0.6:
        return None  # too short even after extension (near end of video)
    return round(start, 2), round(end, 2)


def _normalize(raw: list[dict], words: list[dict], duration: float, log: LogFn) -> list[ClipCandidate]:
    # Sorted once here so every snap below is a binary search (see nearest_sorted).
    word_starts = sorted(float(w["start"]) for w in words)
    word_ends = sorted(float(w["end"]) for w in words)
    vid_end = duration or (word_ends[-1] if word_ends else 0.0)

    out: list[ClipCandidate] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            start = float(item.get("start"))
            end = float(item.get("end"))
        except (TypeError, ValueError):
            continue

        bounds = snap_and_clamp(start, end, word_starts, word_ends, vid_end)
        if bounds is None:
            continue
        start, end = bounds

        try:
            score = int(round(float(item.get("score", 0))))
        except (TypeError, ValueError):
            score = 0
        score = max(0, min(100, score))
        title = str(item.get("title", "")).strip()[:120] or "Untitled clip"
        reason = str(item.get("reason", "")).strip()

        out.append(ClipCandidate(start, end, title, score, reason))
    return out


# ---------------------------------------------------------------------------
# Merge / dedupe overlapping candidates from different chunks
# ---------------------------------------------------------------------------
def _overlap_ratio(a: ClipCandidate, b: ClipCandidate) -> float:
    inter = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    union = max(a.end, b.end) - min(a.start, b.start)
    return inter / union if union > 0 else 0.0


def _containment_ratio(a: ClipCandidate, b: ClipCandidate) -> float:
    """Overlap as a fraction of the SHORTER clip. A 30s clip nested inside a 70s
    one has a low IoU (~0.43) but is still the same moment — this catches it."""
    inter = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    shorter = min(a.duration, b.duration)
    return inter / shorter if shorter > 0 else 0.0


def merge_candidates(
    cands: list[ClipCandidate],
    iou_thresh: float = 0.4,
    containment_thresh: float = 0.75,
) -> list[ClipCandidate]:
    # Highest score first so the survivor of an overlap is the better clip.
    ordered = sorted(cands, key=lambda c: c.score, reverse=True)
    kept: list[ClipCandidate] = []
    for c in ordered:
        if any(_overlap_ratio(c, k) > iou_thresh
               or _containment_ratio(c, k) > containment_thresh for k in kept):
            continue
        kept.append(c)
    return kept


# ---------------------------------------------------------------------------
# Global re-rank — make scores comparable across chunks
# ---------------------------------------------------------------------------
def _excerpt(words: list[dict], start: float, end: float, max_chars: int,
             index: Optional[list[float]] = None) -> str:
    """Flatten the speech inside a window to a single-line excerpt."""
    local = captions_mod.words_in_range(words, start, end, index)
    text = " ".join(str(w.get("word", "")) for w in local).strip()
    text = re.sub(r"\s+", " ", text)
    return _clip_text_to(text, max_chars)


def _clip_text_to(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + " …"


def _rerank_prompt_body(cands: list[ClipCandidate], excerpts: list[str],
                        excerpt_chars: int) -> str:
    """Render the candidate list. Excerpts are extracted **once** by the caller and
    merely truncated here — the fit-trimming loop below re-renders this body
    several times, and re-slicing the transcript each pass costs ~85 ms per pass on
    a 3 h VOD for text that never changes."""
    parts = []
    for i, (c, ex) in enumerate(zip(cands, excerpts)):
        parts.append(
            f'#{i} [{mmss(c.start)}, {c.duration:.0f}s] "{c.title}"\n'
            f"    excerpt: {_clip_text_to(ex, excerpt_chars) or '(no speech)'}"
        )
    return "Candidates:\n" + "\n".join(parts)


def rerank_candidates(client, model: str, cands: list[ClipCandidate],
                      words: list[dict], log: LogFn,
                      cancel_event=None) -> list[ClipCandidate]:
    """Re-score the merged shortlist against itself in a single LM Studio call.

    Chunked scoring only calibrates a score against its own chunk, so comparing
    scores across a long video is close to meaningless — this pass puts every
    surviving candidate in one prompt and asks for one consistent scale. Any
    failure (server down, unparseable answer, partial coverage) leaves the original
    scores untouched: re-ranking is an improvement, never a dependency.
    """
    if not cands:
        return cands
    try:
        system_prompt = config.RERANK_PROMPT_PATH.read_text(encoding="utf-8")
    except OSError as e:
        log(f"  re-rank skipped (prompt unreadable: {e})")
        return cands
    system_prompt = system_prompt.replace("<<TOP_N_CLIPS>>", str(config.TOP_N_CLIPS))

    # Keep the prompt inside the model's context: trim the excerpts, then (if it
    # still doesn't fit) the number of candidates considered.
    budget_chars = max(
        400,
        (config.LM_CONTEXT_TOKENS - config.LM_COMPLETION_RESERVE - 256)
        * config.CHARS_PER_TOKEN - len(system_prompt),
    )
    subject = cands[: max(1, config.RERANK_MAX_CANDIDATES)]
    excerpt_chars = max(80, config.RERANK_EXCERPT_CHARS)
    # Slice the transcript once, at full length; the loops below only shorten
    # strings. One shared word index keeps each slice a binary search.
    w_index = captions_mod.build_word_index(words)
    excerpts = [_excerpt(words, c.start, c.end, excerpt_chars, w_index)
                for c in subject]
    body = _rerank_prompt_body(subject, excerpts, excerpt_chars)
    while len(body) > budget_chars and excerpt_chars > 80:
        excerpt_chars = max(80, excerpt_chars // 2)
        body = _rerank_prompt_body(subject, excerpts, excerpt_chars)
    while len(body) > budget_chars and len(subject) > 2:
        subject = subject[: len(subject) * 3 // 4]
        excerpts = excerpts[: len(subject)]
        body = _rerank_prompt_body(subject, excerpts, excerpt_chars)

    log(f"Re-ranking {len(subject)} candidate(s) head-to-head (one request)…")
    # Telling the model exactly how many objects to return is what makes the
    # all-or-nothing check below survivable: a short answer is discarded entirely.
    system_prompt = system_prompt.replace("<<N_CANDIDATES>>", str(len(subject)))
    # One object per candidate is small; scale the answer budget with the field.
    max_tokens = min(config.LM_COMPLETION_RESERVE, 64 + 24 * len(subject))
    parsed = _complete_json(
        client, model, system_prompt, body, log,
        repair_instruction=(
            f"That was not valid JSON. Reply with ONLY a JSON array of exactly "
            f"{len(subject)} objects with keys i and score — one per candidate, "
            f"i from 0 to {len(subject) - 1}. No prose, no code fences."),
        max_tokens=max_tokens,
        temperature=min(config.LM_TEMPERATURE, 0.2),  # ranking wants consistency
        cancel_event=cancel_event,
        label="re-rank",
    )
    if not parsed:
        log("  re-rank produced nothing usable; keeping the original scores.")
        return cands

    new_scores: dict[int, int] = {}
    for item in parsed:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item["i"])
            val = int(round(float(item["score"])))
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= idx < len(subject):
            new_scores[idx] = max(0, min(100, val))

    # A partial answer would rank re-scored clips against un-rescored ones on two
    # different scales — worse than not re-ranking at all.
    if len(new_scores) < len(subject):
        log(f"  re-rank covered only {len(new_scores)}/{len(subject)} candidates; "
            f"keeping the original scores.")
        return cands

    moved = sum(1 for i, c in enumerate(subject) if new_scores[i] != c.score)
    for i, c in enumerate(subject):
        c.score = new_scores[i]
    log(f"  re-ranked: {moved} of {len(subject)} score(s) changed.")
    # Candidates beyond RERANK_MAX_CANDIDATES keep their original (lower) scores and
    # stay behind the re-ranked field, which is where they already were.
    return subject + cands[len(subject):]


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------
def _scores_cache_path(fingerprint: str) -> Path:
    return config.CACHE_DIR / f"{fingerprint}.scores.json"


def _cache_signature(model: str) -> str:
    raw = (f"{model}|{config.MIN_CLIP_SECONDS}|{config.MAX_CLIP_SECONDS}|"
           f"{config.TOP_N_CLIPS}|{config.CANDIDATE_POOL_EXTRA}|"
           f"rerank={config.RERANK_ENABLED}:{config.RERANK_MAX_CANDIDATES}:"
           f"{config.RERANK_EXCERPT_CHARS}|")
    raw += config.SCORING_PROMPT_PATH.read_text(encoding="utf-8")
    if config.RERANK_ENABLED and config.RERANK_PROMPT_PATH.exists():
        raw += config.RERANK_PROMPT_PATH.read_text(encoding="utf-8")
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------
def score(
    transcript: dict,
    fingerprint: str,
    log: LogFn = null_log,
    *,
    force: bool = False,
    models: Optional[list[str]] = None,
    cancel_event=None,
    progress=None,
) -> list[dict]:
    """Score the transcript into clip candidates. ``progress(frac)`` advances per
    LM chunk — a long video is many requests and the caller's bar would otherwise
    sit still for the whole stage."""
    model = resolve_model(models)
    sig = _cache_signature(model)
    cache = _scores_cache_path(fingerprint)

    def _p(frac: float) -> None:
        if progress:
            progress(frac)

    if not force:
        cached = read_json(cache)
        if isinstance(cached, dict) and cached.get("signature") == sig and cached.get("clips"):
            log(f"Scoring cache hit: {cache.name} ({len(cached['clips'])} clips)")
            _p(1.0)
            return cached["clips"]

    words = transcript.get("words", [])
    duration = float(transcript.get("duration", 0.0))
    if not words:
        raise RuntimeError("Transcript has no words to score.")

    lines = build_lines(words)

    # Size each chunk so the prompt (system + transcript) fits in the model's
    # context window with room reserved for the JSON answer. Using the same
    # (slightly over-estimating) char→token heuristic keeps us safely under.
    system_prompt = load_system_prompt()
    sys_tokens = len(system_prompt) // config.CHARS_PER_TOKEN + 64  # +user wrapper
    input_budget = (config.LM_CONTEXT_TOKENS - config.LM_COMPLETION_RESERVE
                    - sys_tokens - 256)  # safety margin
    input_budget = max(400, min(config.CHUNK_TOKENS, input_budget))
    overlap = min(config.CHUNK_OVERLAP_TOKENS, input_budget // 4)
    chunks = chunk_lines(lines, input_budget, overlap)
    log(f"Scoring with model '{model}': {len(lines)} lines in {len(chunks)} chunk(s) "
        f"(ctx≈{config.LM_CONTEXT_TOKENS} tok, ≈{input_budget} tok/chunk)")

    client = _client(model=model)

    all_raw: list[dict] = []
    # Chunk requests are the bulk of the stage; leave the last tenth for the
    # optional re-rank request that follows them.
    span = 0.9 if (config.RERANK_ENABLED and len(chunks) > 1) else 1.0
    try:
        for idx, chunk in enumerate(chunks, 1):
            if cancel_event is not None and cancel_event.is_set():
                raise Cancelled("Stopped by user")
            log(f"  chunk {idx}/{len(chunks)} ({len(chunk)} lines) → LM Studio")
            raw = _score_chunk(client, model, system_prompt, chunk, log,
                               cancel_event=cancel_event)
            log(f"    chunk {idx}: {len(raw)} candidate(s)")
            all_raw.extend(raw)
            _p(span * idx / len(chunks))

        candidates = _normalize(all_raw, words, duration, log)
        merged = merge_candidates(candidates)
        merged.sort(key=lambda c: c.score, reverse=True)

        # Only worth it once there are several chunks' worth of scores to reconcile
        # — with a single chunk the model already ranked them against each other.
        if config.RERANK_ENABLED and len(chunks) > 1 and len(merged) > 1:
            merged = rerank_candidates(client, model, merged, words, log,
                                       cancel_event=cancel_event)
            merged.sort(key=lambda c: c.score, reverse=True)
    finally:
        # Release the httpx connection pool; the desktop-app process is
        # long-lived, so per-run clients must not pile up until GC.
        try:
            client.close()
        except Exception:
            pass
    # Keep a pool larger than top-N: the runners-up are offered in the review UI
    # as unticked "alternates" the user can swap in.
    pool = merged[: config.TOP_N_CLIPS + max(0, config.CANDIDATE_POOL_EXTRA)]
    clips = [c.as_dict() for c in pool]
    for i, c in enumerate(clips):
        c["selected"] = i < config.TOP_N_CLIPS

    n_sel = sum(1 for c in clips if c["selected"])
    log(f"Selected {n_sel} clip(s) (+{len(clips) - n_sel} alternate(s)) "
        f"from {len(candidates)} candidate(s).")
    write_json(cache, {"signature": sig, "model": model, "clips": clips})
    _p(1.0)
    return clips
