# SPDX-License-Identifier: Apache-2.0
"""Reference-token likelihood. No transcription, search or generated text in selection."""
from __future__ import annotations

from itertools import accumulate
from pathlib import Path
import math
import re
import statistics
import warnings

import numpy as np
from scipy.signal import resample_poly

MEL = 3000
REFERENCE = 3520
SINGLE_LIMIT = 3600
TOKEN_LIMIT = 440     # exclusive, leaving space for Whisper's control symbols
RADIUS = 4


class AlignmentUnavailable(RuntimeError):
    """No trustworthy forced score is available for this take."""


def load_whisper(directory: str | Path, device: str = "cpu"):
    """Load a local snapshot only. Device choice is independent of CUDA visibility."""
    if device not in ("cpu", "cuda"):
        raise ValueError("Whisper device must be cpu or cuda")
    if not (Path(directory) / "model.bin").is_file():
        raise AlignmentUnavailable("Whisper snapshot does not contain model.bin")
    from faster_whisper import WhisperModel
    import ctranslate2 as ct

    ct.set_random_seed(51503)
    model = WhisperModel(str(directory), device=device, compute_type="int8" if device == "cpu" else "float16",
                         cpu_threads=6, num_workers=1, local_files_only=True)
    if model.model.device != device or (device == "cpu" and not model.model.compute_type.startswith("int8")):
        raise AlignmentUnavailable(f"Unexpected backend {model.model.device}/{model.model.compute_type}")
    return model


def clean_lines(lyrics: str) -> list[str]:
    text = re.sub(r"\[[^\]]*\]", "", lyrics or "")
    return [" ".join(s.split()) for s in text.splitlines() if s.strip()]


def waveform(pcm: np.ndarray, shift_ms: int = 0) -> np.ndarray:
    """48 kHz stereo -> 16 kHz mono. Optional duration-preserving shift for CER only."""
    pcm = np.asarray(pcm, dtype=np.float32)
    if pcm.ndim != 2 or pcm.shape[1] != 2 or not np.isfinite(pcm).all():
        raise ValueError("Expected finite stereo [samples, 2] at 48 kHz")
    count = shift_ms * 48
    if count > 0:
        pcm = np.pad(pcm[:-count], ((count, 0), (0, 0)))
    elif count < 0:
        pcm = np.pad(pcm[-count:], ((0, -count), (0, 0)))
    return resample_poly(pcm.mean(1), 1, 3).astype("float32")


def chunk_bounds(frames: int) -> list[int]:
    if frames <= 0:
        raise ValueError("An audio track must span at least one 10 ms frame")
    segments = 1 if frames <= SINGLE_LIMIT else math.ceil(frames / REFERENCE)
    return [frames * j // segments for j in range(segments + 1)]


def prepare_mel(mels: np.ndarray, *, segmented: bool) -> tuple[np.ndarray, int]:
    n = mels.shape[-1]
    if n < 1 or (segmented and n > REFERENCE) or (not segmented and n > SINGLE_LIMIT):
        raise ValueError("Invalid segment length")
    if n <= MEL and not segmented:
        return np.ascontiguousarray(np.pad(mels, ((0, 0), (0, MEL - n)))), n
    # Match Stage 0-Ext's operation order and float32 interpolation coefficients.
    pos = np.linspace(0, n - 1, MEL)
    j = np.floor(pos).astype("int32")
    a = (pos - j).astype("float32")
    out = mels[:, j] * (1 - a) + mels[:, np.minimum(j + 1, n - 1)] * a
    return np.ascontiguousarray(out), MEL


def _safe_split(tk, ids, left, right, target):
    """Cut only where decoding each side preserves the full Unicode string."""
    text = tk.decode(ids[left:right])
    char = None
    for i in sorted(range(left + 1, right), key=lambda i: abs(i - target)):
        a, b = tk.decode(ids[left:i]), tk.decode(ids[i:right])
        if a + b != text or not a.strip() or not b.strip():
            continue
        if char is None:
            char = i
        if b[0].isspace() or a[-1].isspace():
            return i
        if abs(i - target) > 24:
            break
    if char is None:
        raise AlignmentUnavailable("No lossless token boundary for this lyric")
    return char


def token_lines(tk, lines: list[str], segments: int):
    """Check exact token equivalence before considering line boundaries."""
    target = " " + " ".join(lines)
    ids = tk.encode(target)
    if not lines or not ids or tk.decode(ids) != target:
        raise AlignmentUnavailable("Lyrics empty or tokenizer round-trip failed")
    groups = [tk.encode(" " + s) for s in lines]
    if sum(groups, []) != ids:
        raise AlignmentUnavailable("Line tokenization does not reproduce full-text IDs")
    cuts = list(accumulate(map(len, groups), initial=0))
    # Oversized lines and sparse lyrics need additional, reversible boundaries.
    while len(cuts) - 1 < segments or max(b - a for a, b in zip(cuts, cuts[1:])) >= TOKEN_LIMIT:
        a, b = max(zip(cuts, cuts[1:]), key=lambda item: item[1] - item[0])
        cuts.append(_safe_split(tk, ids, a, b, (a + b) // 2))
        cuts.sort()
    return ids, cuts


def boundary_grid(cuts: list[int], segments: int) -> list[list[int]]:
    """Proportional token boundary nearest each ideal split, plus/minus four lines."""
    n = len(cuts) - 1
    grid = [[0]]
    for i in range(1, segments):
        center = min(range(n + 1), key=lambda k: abs(cuts[k] * segments - i * cuts[-1]))
        grid.append(list(range(max(i, center - RADIUS), min(n - segments + i, center + RADIUS) + 1)))
    return grid + [[n]]


def _edges(cuts, segments):
    grid = boundary_grid(cuts, segments)
    # Prune only states which cannot finish, independently of the audio or scores.
    viable = {grid[-1][0]}
    edges = []
    for left in reversed(grid[:-1]):
        pairs = [(a, b) for a in left for b in sorted(viable)
                 if 0 < cuts[b] - cuts[a] < TOKEN_LIMIT]
        viable = {a for a, _ in pairs}
        edges.append(pairs)
    return list(reversed(edges)) if 0 in viable else []


def monotone(cuts: list[int], segments: int, score):
    """Exact dynamic program. score(chunk, first_token, end_token) returns a SUM."""
    if segments < 1 or len(cuts) < 2 or cuts[0] != 0 or any(a >= b for a, b in zip(cuts, cuts[1:])):
        raise ValueError("Invalid token boundaries")
    edges = _edges(cuts, segments)
    if not edges:
        raise AlignmentUnavailable("No feasible assignment within Whisper's context")
    states = {0: (0., [])}
    calls = 0
    for i, pairs in enumerate(edges):
        nxt = {}
        for a, b in pairs:
            if a not in states:
                continue
            value = float(score(i, cuts[a], cuts[b]))
            calls += 1
            if not math.isfinite(value) or value > 0:
                raise AlignmentUnavailable("Invalid token log probability")
            total = states[a][0] + value
            if b not in nxt or total > nxt[b][0]:
                span = dict(chunk=i, lines=[a, b], token_span=[cuts[a], cuts[b]], tokens=cuts[b] - cuts[a],
                            sum_logp=value, mean_logp=value / (cuts[b] - cuts[a]))
                nxt[b] = total, states[a][1] + [span]
        states = nxt
    _, spans = states[len(cuts) - 1]
    return dict(mean_logp=math.fsum(s["sum_logp"] for s in spans) / cuts[-1], tokens=cuts[-1],
                chunks=spans, align_calls=calls, boundaries=[0] + [s["lines"][1] for s in spans])


def _plan(tk, lines, bounds):
    segments = len(bounds) - 1
    ids, cuts = token_lines(tk, lines, segments)
    if len(ids) > segments * (TOKEN_LIMIT - 1):
        # This requires more alignment requests even for a single, very dense line.
        # Subdivide the logical token spans, reusing the existing encoder outputs.
        scale = math.ceil(len(ids) / (segments * (TOKEN_LIMIT - 1)))
    else:
        scale = 1
    while True:
        parts = scale * segments
        if _edges(cuts, parts):
            return ids, cuts, scale
        # Infeasible with the original lines: add reversible near-proportional cuts.
        for j in range(1, parts):
            goal = len(ids) * j // parts
            if goal in cuts:
                continue
            a = max(k for k in cuts if k < goal)
            b = min(k for k in cuts if k > goal)
            cuts.append(_safe_split(tk, ids, a, b, goal))
            cuts.sort()
        if _edges(cuts, parts):
            return ids, cuts, scale
        scale += 1
        if scale * segments > len(ids):
            raise AlignmentUnavailable("Cannot form lossless contiguous lyric spans")


def align_track(model, pcm, lyrics: str, language: str | None = None, *, tick=None) -> dict:
    """Encode each equal-duration chunk once and align contiguous reference spans."""
    from faster_whisper.tokenizer import Tokenizer

    lines = clean_lines(lyrics)
    if not lines or language == "zxx":
        raise AlignmentUnavailable("Instrumental or no sung lines")
    bounds = chunk_bounds(len(pcm) // 480)
    segments = len(bounds) - 1
    encoded = []
    for a, b in zip(bounds, bounds[1:]):
        if tick:
            tick()
        y = waveform(pcm[a * 480:b * 480 if b < bounds[-1] else None])
        mels = model.feature_extractor(y, padding=0)
        if mels.shape[-1] != b - a:
            raise AlignmentUnavailable("Audio and mel length disagree")
        features, n = prepare_mel(mels, segmented=segments > 1)
        encoded.append((model.encode(features), n))
    if not language or language.strip().lower() in ("auto", "und", "unknown"):
        language = model.model.detect_language(encoded[0][0])[0][0][0][2:-2]
    tk = Tokenizer(model.hf_tokenizer, True, task="transcribe", language=language.lower())
    ids, cuts, scale = _plan(tk, lines, bounds)

    native_mean = None

    def score(index, a, b):
        nonlocal native_mean
        if tick:
            tick()
        if not 0 < b - a < TOKEN_LIMIT:
            raise AlignmentUnavailable("Invalid token count")
        enc, frames = encoded[index // scale]
        result = model.model.align(enc, tk.sot_sequence, [ids[a:b]], frames)[0]
        p = list(map(float, result.text_token_probs))
        if len(p) != b - a or not all(math.isfinite(v) and 0 <= v <= 1 for v in p):
            raise AlignmentUnavailable("Whisper returned invalid reference probabilities")
        logp = [math.log(max(1e-30, v)) for v in p]
        if segments * scale == 1:
            # statistics.mean sums exact float ratios before dividing, as in Stage 0-Ext.
            native_mean = statistics.mean(logp)
        return math.fsum(logp)

    result = monotone(cuts, segments * scale, score)
    if native_mean is not None:
        result["mean_logp"] = result["chunks"][0]["mean_logp"] = native_mean
    for row in result["chunks"]:
        j = row["chunk"] // scale
        row.update(audio_chunk=j, source_frames=bounds[j + 1] - bounds[j], frames=encoded[j][1])
    result.update(language=language, audio_bounds=bounds, encodes=segments, subspans_per_chunk=scale,
                  mode="segmented" if segments > 1 else ("linear" if bounds[-1] > MEL else "native"),
                  original_lines=len(lines), aligned_units=len(cuts) - 1, token_ids=ids)
    return result


def whisper_lyric_logp(model, pcm, lyrics, language=None) -> float | None:
    """Single-score convenience API. None explicitly requests the PQ-only fallback."""
    try:
        return align_track(model, pcm, lyrics, language)["mean_logp"]
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError, IndexError) as exc:
        warnings.warn(f"Whisper alignment unavailable ({exc}). Using PQ only.", RuntimeWarning, stacklevel=2)
        return None
