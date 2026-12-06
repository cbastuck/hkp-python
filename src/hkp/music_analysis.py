"""The musical reading of a recording, from features to a grid, chords and sections.

Pure numpy over features someone else computed — beat times, chroma, timbre —
so every decision here can be tested without a model or a sound file. The
``audio-analyze`` service computes the features and calls these.

The time unit is the one BeatBloc uses: **one beat is a sixteenth note**, a 4/4
bar is 16 beats, and ``bpm`` counts quarter notes. A grid is therefore fixed by
an integer tempo and one phase — where Beat 1 of bar 0 falls in the recording.
"""

from __future__ import annotations

import math
from typing import Any

BEATS_PER_BAR = 16
MIN_BPM = 40
MAX_BPM = 240

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# A first bar line within one sixteenth of the start of the audio is taken as
# the start, and the sliver before it — the noise ahead of an attack, or a first
# hit a few ms early — is dropped; further in, what precedes it is a pickup and
# the grid begins one bar earlier, in silence. The lines stay on the attacks
# either way: transcribed parts are laid on the same grid as the audio.
_START_TOLERANCE_BEATS = 1.0


def seconds_per_beat(bpm: int) -> float:
    """BeatBloc's ``secondsPerBeat``: one sixteenth note."""
    return 60.0 / (bpm * 4)


def clip_frames(beats: int, bpm: int, sample_rate: int) -> int:
    """The exact length an ``audio`` clip must have to play at 1.0×.

    BeatBloc stretches an audio item like tape to fill its period, so a clip one
    sample off this length plays out of tune by that much.
    """
    return int(round(beats * seconds_per_beat(bpm) * sample_rate))


# ── Tempo and grid ────────────────────────────────────────────────────────────


def robust_period(times_sec: Any) -> float:
    """The period of a train of events: the slope of a line through them.

    Each event is numbered from the one before it — one step, or two where one
    was missed — rather than from the first, because trackers report on a
    frame grid (Beat This!: 20 ms) and a median interval biased by a frame
    would mis-number everything after a few dozen events. Events far off the
    line (a beat tracked in the silence before the music) are dropped and the
    line fitted again.
    """
    import numpy as np

    t = np.sort(np.asarray(times_sec, dtype=np.float64))
    if t.size < 2:
        return 0.0
    d = np.diff(t)
    step = float(np.median(d))
    if step <= 0:
        return 0.0
    index = np.concatenate([[0.0], np.cumsum(np.maximum(1.0, np.round(d / step)))])
    keep = np.ones(t.size, dtype=bool)
    slope = step
    for _ in range(3):
        if keep.sum() < 2:
            break
        slope, intercept = np.polyfit(index[keep], t[keep], 1)
        resid = np.abs(t - (slope * index + intercept))
        keep = resid <= max(0.05, 3 * float(np.median(resid[keep])))
    return float(slope)


def estimate_bpm(beats_sec: Any, downbeats_sec: Any = None) -> float:
    """Quarter-note tempo. Bars when there are enough of them — a bar spans
    four beats, so a frame of tracker jitter weighs a quarter as much — and
    beats otherwise."""
    import numpy as np

    downbeats = np.asarray(downbeats_sec if downbeats_sec is not None else [], dtype=np.float64)
    if downbeats.size >= 4:
        period = robust_period(downbeats)
        if period > 0:
            return 240.0 / period
    period = robust_period(beats_sec)
    return 60.0 / period if period > 0 else 0.0


def refine_phase(
    grid_start: float,
    bar_sec: float,
    total_bars: int,
    onset_times: Any,
    onset_strength: Any,
    window_sec: float = 0.06,
) -> float:
    """How far to move the bar lines so they sit on the attacks they mark.

    A tracker's downbeat is a frame, not an attack; slicing there cuts the
    front off a kick or lands a phrase late. For each bar line the strongest
    onset within ``window_sec`` is taken, and the lines move by the median
    offset of the bars with clear attacks — every bar votes, none decides.
    """
    import numpy as np

    times = np.asarray(onset_times, dtype=np.float64)
    strength = np.asarray(onset_strength, dtype=np.float64)
    if times.size == 0 or total_bars <= 0:
        return 0.0
    offsets, weights = [], []
    for i in range(total_bars):
        line = grid_start + i * bar_sec
        sel = np.flatnonzero(np.abs(times - line) <= window_sec)
        if sel.size == 0:
            continue
        best = sel[int(np.argmax(strength[sel]))]
        offsets.append(times[best] - line)
        weights.append(strength[best])
    if not offsets:
        return 0.0
    offsets_a, weights_a = np.asarray(offsets), np.asarray(weights)
    clear = weights_a >= np.median(weights_a)
    return float(np.median(offsets_a[clear]))


def choose_bpm(detected: float, override: int = 0, multiplier: float = 1.0) -> int:
    if override:
        bpm = int(override)
    else:
        bpm = int(round(detected * (multiplier or 1.0)))
    return max(MIN_BPM, min(MAX_BPM, bpm))


def fit_phase(downbeats_sec: Any, bar_sec: float) -> float:
    """Where in ``[0, bar)`` the bar lines fall, agreeing best with every
    detected downbeat at once — a circular mean, so one late downbeat moves the
    grid by its share rather than to itself."""
    import numpy as np

    d = np.asarray(downbeats_sec, dtype=np.float64)
    if d.size == 0 or bar_sec <= 0:
        return 0.0
    angles = 2 * np.pi * (d % bar_sec) / bar_sec
    mean = math.atan2(float(np.sin(angles).mean()), float(np.cos(angles).mean()))
    return (mean / (2 * np.pi) % 1.0) * bar_sec


def build_grid(
    beats_sec: Any,
    downbeats_sec: Any,
    duration_sec: float,
    *,
    bpm_override: int = 0,
    bpm_multiplier: float = 1.0,
    beat1_offset_beats: int = 0,
    confidence: float | None = None,
    onsets: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """The constant integer-tempo grid a BeatBloc piece is laid on.

    ``gridStartSec`` is where beat 0 of the piece is in the recording — at most
    zero: a recording that begins on a pickup gets silence before it rather
    than losing it. Every slice the pipeline cuts is measured from there.
    ``onsets`` — (times, strengths) — moves the lines onto the attacks.
    """
    import numpy as np

    detected = estimate_bpm(beats_sec, downbeats_sec)
    bpm = choose_bpm(detected, bpm_override, bpm_multiplier)
    bar = BEATS_PER_BAR * seconds_per_beat(bpm)

    downbeats = np.asarray(downbeats_sec, dtype=np.float64)
    if downbeats.size == 0:
        downbeats = np.asarray(beats_sec, dtype=np.float64)[:1]
    phase = fit_phase(downbeats, bar)
    refined_ms = 0.0
    if onsets is not None:
        shift = refine_phase(
            phase % bar,
            bar,
            int(duration_sec / bar) + 1,
            onsets[0],
            onsets[1],
        )
        phase += shift
        refined_ms = shift * 1000
    phase = (phase + beat1_offset_beats * seconds_per_beat(bpm)) % bar
    tolerance = _START_TOLERANCE_BEATS * seconds_per_beat(bpm)
    grid_start = phase if phase <= tolerance else phase - bar

    total_bars = max(1, int(math.ceil((duration_sec - grid_start) / bar - 1e-6)))
    lines = grid_start + bar * np.arange(total_bars)

    # How far the detected downbeats sit from the lines laid over them: a
    # recording that drifts (live, not to a click) shows here first.
    if downbeats.size:
        rel = (downbeats - grid_start) / bar
        err = np.abs(rel - np.round(rel)) * bar
        error_ms = float(np.median(err) * 1000)
        max_error_ms = float(err.max() * 1000)
    else:
        error_ms = max_error_ms = 0.0

    grid: dict[str, Any] = {
        "bpm": bpm,
        "detectedBpm": round(detected, 2),
        "meter": {"beats": 4, "unit": 4},
        "gridStartSec": round(float(grid_start), 6),
        # The first bar line inside the recording.
        "firstDownbeatSec": round(float(grid_start if grid_start >= 0 else grid_start + bar), 6),
        "downbeatsSec": [round(float(t), 4) for t in lines],
        "totalBars": total_bars,
        "totalBeats": total_bars * BEATS_PER_BAR,
        "beat1OffsetBeats": beat1_offset_beats,
        "onsetShiftMs": round(refined_ms, 1),
        "gridErrorMs": round(error_ms, 1),
        "maxGridErrorMs": round(max_error_ms, 1),
        "timeWarped": False,
    }
    if confidence is not None:
        grid["confidence"] = round(float(confidence), 3)
    return grid


# ── Key and chords ────────────────────────────────────────────────────────────

# Krumhansl–Kessler key profiles.
_MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]


def estimate_key(chroma_total: Any) -> str:
    import numpy as np

    c = np.asarray(chroma_total, dtype=np.float64)
    if c.sum() <= 0:
        return ""
    best, label = -2.0, ""
    for tonic in range(12):
        for profile, mode in ((_MAJOR_PROFILE, "major"), (_MINOR_PROFILE, "minor")):
            r = float(np.corrcoef(c, np.roll(profile, tonic))[0, 1])
            if r > best:
                best, label = r, f"{NOTE_NAMES[tonic]} {mode}"
    return label


def _chord_templates() -> tuple[list[str], Any]:
    import numpy as np

    names, rows = [], []
    for root in range(12):
        for suffix, third in (("", 4), ("m", 3)):
            t = np.zeros(12)
            t[[root, (root + third) % 12, (root + 7) % 12]] = 1.0
            names.append(NOTE_NAMES[root] + suffix)
            rows.append(t / np.linalg.norm(t))
    return names, np.array(rows)


def chords_by_bar(bar_chroma: Any, change_penalty: float = 0.12, floor: float = 0.55) -> list[str]:
    """One triad per bar: template matching, smoothed by Viterbi so a passing
    tone does not flip a bar's chord. ``"N"`` where nothing matches well."""
    import numpy as np

    chroma = np.asarray(bar_chroma, dtype=np.float64)
    if chroma.ndim != 2 or chroma.shape[0] == 0:
        return []
    names, templates = _chord_templates()
    norms = np.linalg.norm(chroma, axis=1, keepdims=True)
    unit = np.divide(chroma, norms, out=np.zeros_like(chroma), where=norms > 0)
    scores = unit @ templates.T  # bars × chords
    scores = np.concatenate([scores, np.full((scores.shape[0], 1), floor)], axis=1)
    labels = names + ["N"]

    n, k = scores.shape
    best = scores[0].copy()
    back = np.zeros((n, k), dtype=int)
    for i in range(1, n):
        stay = best
        move = best.max() - change_penalty
        choose_move = move > stay
        back[i] = np.where(choose_move, int(best.argmax()), np.arange(k))
        best = np.maximum(stay, move) + scores[i]
    path = [int(best.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i][path[-1]]))
    path.reverse()
    return [labels[p] for p in path]


def summarise_chords(chords: list[str]) -> str:
    """``G×2 D×2 Am×2 F×2`` — the progression as runs."""
    runs: list[list[Any]] = []
    for c in chords:
        if runs and runs[-1][0] == c:
            runs[-1][1] += 1
        else:
            runs.append([c, 1])
    return " ".join(f"{c}×{n}" if n > 1 else c for c, n in runs)


# ── Sections ──────────────────────────────────────────────────────────────────


def _unit_rows(x: Any) -> Any:
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def section_boundaries(bar_features: Any, kernel_bars: int = 2, min_bars: int = 2) -> list[int]:
    """Bar indices where the music changes: peaks of a checkerboard novelty
    curve along the bar self-similarity matrix (Foote)."""
    import numpy as np

    feats = _unit_rows(bar_features)
    n = feats.shape[0]
    if n < 2 * min_bars:
        return [0, n]
    ssm = feats @ feats.T
    k = max(1, kernel_bars)
    sign = np.concatenate([-np.ones(k), np.ones(k)])
    kernel = np.outer(sign, sign)
    novelty = np.zeros(n)
    padded = np.pad(ssm, k, mode="edge")
    for i in range(n):
        window = padded[i : i + 2 * k, i : i + 2 * k]
        novelty[i] = -float((window * kernel).sum())
    novelty[0] = 0.0
    threshold = novelty.mean() + 0.5 * novelty.std()
    candidates = [
        i
        for i in range(1, n)
        if novelty[i] > threshold
        and novelty[i] >= novelty[max(0, i - 1)]
        and novelty[i] >= novelty[min(n - 1, i + 1)]
    ]
    bounds = [0]
    for i in sorted(candidates, key=lambda j: -novelty[j]):
        if all(abs(i - b) >= min_bars for b in bounds) and n - i >= min_bars:
            bounds.append(i)
    return sorted(bounds) + [n]


def label_sections(bar_features: Any, bounds: list[int], same: float = 0.4) -> list[dict[str, Any]]:
    """Name each span, and give spans that repeat one another a motif letter in
    common: spans of one length whose bars resemble each other bar by bar."""
    import numpy as np

    feats = _unit_rows(bar_features)
    ssm = feats @ feats.T
    spans = list(zip(bounds[:-1], bounds[1:]))

    def alike(i: int, j: int) -> bool:
        (a1, b1), (a2, b2) = spans[i], spans[j]
        if b1 - a1 != b2 - a2:
            return False
        return float(np.mean([ssm[a1 + k, a2 + k] for k in range(b1 - a1)])) >= same

    motifs: list[str] = []
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for i in range(len(spans)):
        found = next((motifs[j] for j in range(i) if alike(i, j)), None)
        motifs.append(found or letters[len(set(motifs)) % len(letters)])

    sections = []
    for i, ((a, b), motif) in enumerate(zip(spans, motifs)):
        recurs = motifs.count(motif) > 1
        if i == 0 and not recurs and len(spans) > 1:
            name = "Intro"
        elif i == len(spans) - 1 and not recurs and len(spans) > 2:
            name = "Outro"
        else:
            name = f"Section {motif}"
        sections.append({"name": name, "startBar": a, "endBar": b, "motifId": motif})
    # Repeated names read as one thing heard twice; number them so each box in
    # the piece has its own.
    totals: dict[str, int] = {}
    for s in sections:
        totals[s["name"]] = totals.get(s["name"], 0) + 1
    seen: dict[str, int] = {}
    for s in sections:
        base = s["name"]
        if totals[base] > 1:
            seen[base] = seen.get(base, 0) + 1
            s["name"] = f"{base} {seen[base]}"
    return sections


def split_repeats(
    bar_features: Any,
    bounds: list[int],
    periods: tuple[int, ...] = (8, 4),
    same: float = 0.4,
) -> list[int]:
    """Cut a long span into the motif it repeats.

    Music that loops an 8-bar progression shows no change for a novelty curve
    to find, and comes out as one long section. A repeat shows instead as bars
    that resemble the bar one period later. For each span, every offset into it
    is tried, and where the bars from that offset on resemble their counterpart
    a period later (mean similarity ``same`` or more over at least two whole
    periods), the span is cut there and at every period after — each repeat its
    own section, sharing a motif, which is what a loop and a linked box need.
    Whatever precedes the first repeat, or follows the last, stays a section.
    """
    import numpy as np

    feats = _unit_rows(bar_features)
    ssm = feats @ feats.T
    out = [bounds[0]]
    for a, b in zip(bounds[:-1], bounds[1:]):
        cuts: list[int] = []
        for p in periods:
            best_score, best_offset, best_whole = same, -1, 0
            for offset in range(p):
                start = a + offset
                whole = (b - start) // p
                if whole < 2:
                    break
                pairs = range(start, start + (whole - 1) * p)
                score = float(np.mean([ssm[i, i + p] for i in pairs]))
                if score > best_score:
                    best_score, best_offset, best_whole = score, offset, whole
            if best_offset >= 0:
                start = a + best_offset
                cuts = [start + k * p for k in range(best_whole + 1)]
                cuts = [c for c in cuts if a < c < b]
                break
        out.extend(cuts)
        out.append(b)
    return out


def suggest_loop(sections: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The span worth looping: the longest section after the first, or the
    only one. ``intro`` when something precedes it, so it plays once first."""
    if not sections:
        return None
    pool = sections[1:] or sections
    best = max(pool, key=lambda s: (s["endBar"] - s["startBar"], -s["startBar"]))
    start = best["startBar"] * BEATS_PER_BAR
    end = best["endBar"] * BEATS_PER_BAR
    loop: dict[str, Any] = {"start": start, "end": end}
    if start > 0:
        loop["intro"] = True
    return loop
