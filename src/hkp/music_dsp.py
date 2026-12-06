"""Signal helpers for the music services: filters, envelopes, pitch, and the
sampler instruments a transcribed part is played back with.

Offline and whole-signal — a job is a recording of a minute or so, already on
disk — so filters are done in the frequency domain and nothing streams. numpy
only, so the transcription logic built on these is testable without the
`music` extra.
"""

from __future__ import annotations

from typing import Any


def mono(audio: Any) -> Any:
    import numpy as np

    a = np.asarray(audio, dtype=np.float32)
    return a.mean(axis=1) if a.ndim == 2 else a


def band(signal: Any, sample_rate: int, low: float, high: float) -> Any:
    """``signal`` with only ``low``–``high`` Hz left, by a tapered mask on its
    spectrum (a 20% cosine skirt each side, so nothing rings)."""
    import numpy as np

    x = np.asarray(signal, dtype=np.float64)
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(x.size, 1.0 / sample_rate)
    mask = np.zeros_like(freqs)
    lo_edge, hi_edge = low * 0.8, high * 1.2
    mask[(freqs >= low) & (freqs <= high)] = 1.0
    rise = (freqs >= lo_edge) & (freqs < low)
    if low > 0 and rise.any():
        mask[rise] = 0.5 - 0.5 * np.cos(np.pi * (freqs[rise] - lo_edge) / (low - lo_edge))
    fall = (freqs > high) & (freqs <= hi_edge)
    if fall.any():
        mask[fall] = 0.5 + 0.5 * np.cos(np.pi * (freqs[fall] - high) / (hi_edge - high))
    return np.fft.irfft(spectrum * mask, n=x.size).astype(np.float32)


def envelope_db(signal: Any, sample_rate: int, hop_sec: float = 0.005, frame_sec: float = 0.01) -> tuple[Any, Any]:
    """Frame times and RMS level in dBFS."""
    import numpy as np

    x = np.asarray(signal, dtype=np.float64)
    hop = max(1, int(hop_sec * sample_rate))
    frame = max(hop, int(frame_sec * sample_rate))
    n = max(1, 1 + (x.size - frame) // hop) if x.size >= frame else 1
    padded = np.pad(x, (0, max(0, (n - 1) * hop + frame - x.size)))
    power = np.convolve(padded**2, np.ones(frame) / frame, mode="valid")[::hop][:n]
    times = np.arange(n) * hop / sample_rate + frame / (2 * sample_rate)
    return times, 10 * np.log10(np.maximum(power, 1e-12))


def attack_strength(level_db: Any) -> Any:
    """How sharply the level rises into each frame: dB gained since the last."""
    import numpy as np

    d = np.diff(np.asarray(level_db, dtype=np.float64), prepend=level_db[0])
    return np.maximum(d, 0.0)


def peaks(values: Any, threshold: float, min_gap: int = 1) -> Any:
    """Indices of local maxima at or above ``threshold``, at least ``min_gap``
    apart (the larger kept)."""
    import numpy as np

    v = np.asarray(values, dtype=np.float64)
    if v.size < 3:
        return np.array([], dtype=int)
    cand = np.flatnonzero((v[1:-1] >= v[:-2]) & (v[1:-1] > v[2:]) & (v[1:-1] >= threshold)) + 1
    kept: list[int] = []
    for i in sorted(cand, key=lambda j: -v[j]):
        if all(abs(i - k) >= min_gap for k in kept):
            kept.append(int(i))
    return np.array(sorted(kept), dtype=int)


def yin(frame: Any, sample_rate: int, fmin: float, fmax: float) -> tuple[float, float]:
    """(f0 in Hz, aperiodicity 0..1) of one frame — de Cheveigné & Kawahara's
    YIN, with its absolute threshold. 0 Hz where nothing is periodic."""
    import numpy as np

    x = np.asarray(frame, dtype=np.float64)
    x = x - x.mean()
    tau_min = max(2, int(sample_rate / fmax))
    tau_max = min(x.size // 2, int(sample_rate / fmin) + 1)
    if tau_max <= tau_min + 2:
        return 0.0, 1.0
    w = x.size - tau_max
    d = np.array([np.sum((x[:w] - x[t : t + w]) ** 2) for t in range(tau_max)])
    cmnd = np.ones_like(d)
    running = np.cumsum(d[1:])
    cmnd[1:] = d[1:] * np.arange(1, tau_max) / np.where(running > 0, running, 1.0)
    below = np.flatnonzero(cmnd[tau_min:] < 0.15)
    if below.size:
        tau = tau_min + int(below[0])
        while tau + 1 < tau_max and cmnd[tau + 1] < cmnd[tau]:
            tau += 1
    else:
        tau = tau_min + int(np.argmin(cmnd[tau_min:]))
    aperiodicity = float(np.clip(cmnd[tau], 0.0, 1.0))
    if 1 <= tau < tau_max - 1:  # parabolic refinement
        a, b, c = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
    else:
        shift = 0.0
    return sample_rate / (tau + shift), aperiodicity


def midi_of(f0: float) -> int:
    import math

    return int(round(69 + 12 * math.log2(f0 / 440.0)))


def hz_of(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def cut(audio: Any, sample_rate: int, start_sec: float, frames: int) -> Any:
    """``frames`` frames of ``audio`` from ``start_sec``; silence wherever that
    reaches before the start or past the end."""
    import numpy as np

    out = np.zeros((frames, audio.shape[1]), dtype=np.float32)
    start = int(round(start_sec * sample_rate))
    src_a, src_b = max(0, start), min(audio.shape[0], start + frames)
    if src_b > src_a:
        out[src_a - start : src_b - start] = audio[src_a:src_b]
    return out


def fade(clip: Any, sample_rate: int, attack_sec: float, release_sec: float) -> Any:
    import numpy as np

    out = np.array(clip, dtype=np.float32, copy=True)
    a = min(int(attack_sec * sample_rate), out.shape[0] // 2)
    r = min(int(release_sec * sample_rate), out.shape[0] // 2)
    shape = (-1, 1) if out.ndim == 2 else (-1,)
    if a > 0:
        out[:a] *= np.linspace(0, 1, a, dtype=np.float32).reshape(shape)
    if r > 0:
        out[-r:] *= np.linspace(1, 0, r, dtype=np.float32).reshape(shape)
    return out


# ── Sampler instruments ──────────────────────────────────────────────────────
#
# A `notes` lane plays one sample pitched per note, and pitching up shortens
# it: a note held longer than the pitched sample lasts goes silent early.
# Every instrument here is long enough for the notes it is made for.


def sample_seconds(notes: list[dict[str, Any]], root: int, seconds_per_beat: float, floor: float = 2.0) -> float:
    """How long a sample at ``root`` must be for every note to last its length
    (BeatBloc warns below 85% of it)."""
    need = floor
    for n in notes:
        rate = 2 ** ((n["pitch"] - root) / 12)
        need = max(need, n["beats"] * seconds_per_beat * rate / 0.85 + 0.1)
    return min(need, 20.0)


def instrument(kind: str, midi: int, sample_rate: int, seconds: float) -> Any:
    """A stereo sample of one held note: ``bass`` (a filtered saw over a sine),
    ``sub`` (a sine with a touch of second harmonic), ``pad`` (detuned saws,
    slow attack), ``pluck`` (bright, decaying)."""
    import numpy as np

    n = int(seconds * sample_rate)
    t = np.arange(n) / sample_rate
    f = hz_of(midi)

    def saw(freq: float, harmonics: int) -> Any:
        out = np.zeros(n)
        for k in range(1, harmonics + 1):
            if k * freq > sample_rate / 2.2:
                break
            out += np.sin(2 * np.pi * k * freq * t) / k
        return out

    if kind == "sub":
        x = np.sin(2 * np.pi * f * t) + 0.15 * np.sin(4 * np.pi * f * t)
        env = np.minimum(1.0, t / 0.005)
    elif kind == "pad":
        x = saw(f, 12) + saw(f * 1.005, 12) + saw(f * 0.995, 12)
        env = np.minimum(1.0, t / 0.25)
    elif kind == "pluck":
        x = saw(f, 16) * np.exp(-t * 2.5) + 0.5 * np.sin(2 * np.pi * f * t) * np.exp(-t * 1.2)
        env = np.minimum(1.0, t / 0.003)
    else:  # bass
        x = 0.7 * np.sin(2 * np.pi * f * t) + 0.35 * saw(f, 8)
        env = np.minimum(1.0, t / 0.004)
    x = x * env
    x = x / max(1e-9, float(np.max(np.abs(x)))) * 0.7
    x = fade(x.astype(np.float32), sample_rate, 0.0, 0.05)
    return np.stack([x, x], axis=1)
