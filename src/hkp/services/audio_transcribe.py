from __future__ import annotations

# Service Documentation
# Service ID: audio-transcribe
# Service Name: Audio Transcribe
# Runtime: hkp-python
# Modes: drums-steps | mono-bass | poly-notes | vocal-phrases | audio-clip
# Key Config: stem, mode, quantize (16th|8th), confidenceThreshold, chordSnap,
#             instrument (auto|bass|sub|pad|pluck), reverb (0..1), name
# IO: in=JobManifest | {jobId} | {} (the last job) -> out=LaneSpec, or a list of
#     LaneSpecs (drums-steps: one per drum; poly-notes: chords and lead)
# Arrays: a list when one stem becomes several lanes
# Binary: n/a — audio stays in the runtime's music store
# MixedData: not supported
#
# Turns one stem of a job into a part a sequencer can edit: drum hits on a
# sixteenth-note grid with one-shots cut from the stem, a bass line or chords
# and melody as notes with an instrument to play them, or vocal phrases cut on
# whole bars. What it answers is a LaneSpec — the part in the piece's beats —
# and BeatBloc Pack turns LaneSpecs into lanes.
#
# **Every transcription says how sure it is.** A part that a grid of notes
# would misrepresent — a dense breakbeat, a distorted chord wall — scores low,
# and below `confidenceThreshold` the stem is passed on as audio instead, cut
# on the bars, with a warning that says so. `audio-clip` does that on purpose.
#
# One per Tracks branch is the arrangement it is made for: drums, bass, other
# and vocals transcribed side by side and reduced into one piece. A result is
# kept with the job, so running the board again with nothing changed —
# another loop, another name — does not transcribe again.
#
# poly-notes uses Spotify's Basic Pitch, which installs only on Python 3.11
# (see hkp-python's README, "Music services"); the other modes need numpy.

import hashlib
import json
import os
import tempfile
import time
from typing import Any

from .. import music_analysis as ma
from .. import music_dsp as dsp
from ..music_store import JobStore, JobStoreError, encode_wav_float32, scope_of
from ..types import JsonRecord, NotifyCallback, RuntimeHost, ServiceConfiguration, ServiceRegistryEntry
from .audio_analyze import _asks_again, default_store, load_manifest

AUDIO_TRANSCRIBE_DESCRIPTOR = ServiceRegistryEntry(
    service_id="audio-transcribe",
    service_name="Audio Transcribe",
)

MODES = ("drums-steps", "mono-bass", "poly-notes", "vocal-phrases", "audio-clip")
_DEFAULT_MODE = {"drums": "drums-steps", "bass": "mono-bass", "vocals": "vocal-phrases"}
_INSTRUMENTS = ("auto", "bass", "sub", "pad", "pluck")
_COLORS = {"drums": "#3d8fd9", "bass": "#8a6be0", "chords": "#3dae8c", "lead": "#e8a33d", "vocals": "#e0559b", "other": "#e8a33d"}
POLY_HINT = "poly-notes needs Basic Pitch — run hkp-python from its Python 3.11 music environment (README, \"Music services\")"

# The drums, as bands of the drum stem: where each one's attack shows best.
_DRUM_BANDS = {"kick": (30.0, 150.0), "snare": (180.0, 4000.0), "hat": (7000.0, 16000.0)}
_ONESHOT_MAX_SEC = {"kick": 0.45, "snare": 0.35, "hat": 0.15}


class Grid:
    """The job's grid, as the arithmetic transcription needs."""

    def __init__(self, manifest: dict[str, Any]) -> None:
        g = manifest["grid"]
        self.bpm = int(g["bpm"])
        self.spb = ma.seconds_per_beat(self.bpm)
        self.start = float(g["gridStartSec"])
        self.total_beats = int(g["totalBeats"])

    def time(self, beat: float) -> float:
        return self.start + beat * self.spb

    def beat(self, seconds: float) -> float:
        return (seconds - self.start) / self.spb


# ── Drums ────────────────────────────────────────────────────────────────────


def drum_hits(audio: Any, sr: int, grid: Grid) -> dict[str, dict[str, Any]]:
    """Per drum: the grid beats it strikes (with velocity), how much of its
    attack energy sits on the grid, and the moment it is struck most alone."""
    import numpy as np

    x = dsp.mono(audio)
    levels: dict[str, Any] = {}
    times = None
    for name, (lo, hi) in _DRUM_BANDS.items():
        times, level = dsp.envelope_db(dsp.band(x, sr, lo, hi), sr)
        levels[name] = level

    out: dict[str, dict[str, Any]] = {}
    for name, level in levels.items():
        strength = dsp.attack_strength(level) * (level > level.max() - 40)
        positive = strength[strength > 0]
        if positive.size == 0:
            out[name] = {"hits": [], "onGrid": 0.0, "best": None}
            continue
        # An attack is a rise of 6 dB or half the strong ones', whichever is
        # more, to a level within 18 dB of the drum's loudest: what bleeds in
        # from the other drums, and ghost notes under them, stays out.
        threshold = max(6.0, 0.5 * float(np.percentile(positive, 95)))
        top = float(level.max())
        all_peaks = [
            p for p in dsp.peaks(strength, threshold, min_gap=10)  # one drum, 50 ms apart
            if float(level[p : p + 6].max()) >= top - 18
        ]
        hits: list[dict[str, Any]] = []
        on_grid = 0
        best, best_isolation = None, -1e9
        tolerance = max(0.02, 0.2 * grid.spb)
        for p in all_peaks:
            t = float(times[p])
            b = grid.beat(t)
            slot = int(round(b))
            if abs(b - slot) * grid.spb > tolerance or not (0 <= slot < grid.total_beats):
                continue
            on_grid += 1
            peak_level = float(level[p : p + 6].max())
            velocity = float(np.clip(10 ** ((peak_level - top) / 40), 0.3, 1.0))
            if hits and hits[-1]["beat"] == slot:
                hits[-1]["velocity"] = max(hits[-1]["velocity"], round(velocity, 2))
                continue
            hits.append({"beat": slot, "velocity": round(velocity, 2), "time": t})
            others = max(float(levels[o][p : p + 6].max()) for o in levels if o != name)
            isolation = peak_level - others
            if isolation > best_isolation:
                best, best_isolation = t, isolation
        # Corrected for chance: attacks at random times land within the
        # tolerance of some sixteenth this often, and score 0; a drum played
        # on the grid scores 1.
        chance = min(0.9, 2 * tolerance / grid.spb)
        fraction = on_grid / max(1, len(all_peaks))
        out[name] = {
            "hits": hits,
            "onGrid": round(max(0.0, (fraction - chance) / (1 - chance)), 3),
            "best": best,
        }
    return out


def cut_oneshot(audio: Any, sr: int, start_sec: float, max_sec: float, next_sec: float | None) -> Any:
    """One hit: a few ms before its attack until the next hit or ``max_sec``,
    with a 3 ms attack and 20 ms release."""
    import numpy as np

    begin = max(0, int((start_sec - 0.005) * sr))
    end_sec = start_sec + max_sec if next_sec is None else min(start_sec + max_sec, next_sec - 0.005)
    end = max(begin + int(0.06 * sr), int(end_sec * sr))
    clip = np.asarray(audio[begin:end], dtype=np.float32)
    return dsp.fade(clip, sr, 0.003, 0.02)


# ── Bass ─────────────────────────────────────────────────────────────────────


def bass_notes(audio: Any, sr: int, grid: Grid, step: int = 1) -> tuple[list[dict[str, Any]], float]:
    """A monophonic line as notes on the grid, and how sure of it the pitch
    tracker was. One pitch per ``step`` beats (1 = sixteenths, 2 = eighths);
    a new note where the pitch changes or the stem strikes again."""
    import numpy as np

    rate = 8000
    x = dsp.band(dsp.mono(audio), sr, 25.0, 400.0)
    x = x[:: sr // rate] if sr % rate == 0 else x[:: max(1, int(round(sr / rate)))]
    times, level = dsp.envelope_db(x, rate)
    strength = dsp.attack_strength(level)
    floor = float(level.max()) - 30

    slots = []
    for b in range(0, grid.total_beats, step):
        a, e = grid.time(b), grid.time(b + step)
        lo, hi = int(max(0, a) * rate), int(max(0, e) * rate)
        frame = x[lo:hi] if hi - lo >= 300 else None
        sel = (times >= a) & (times < e)
        loud = sel.any() and float(level[sel].mean()) > floor
        if frame is None or not loud:
            slots.append(None)
            continue
        f0, aperiodicity = dsp.yin(frame, rate, 30.0, 400.0)
        if f0 <= 0 or aperiodicity > 0.35:
            slots.append(None)
            continue
        early = (times >= a - 0.01) & (times < a + min(0.04, 0.5 * (e - a)))
        attack = float(strength[early].max()) if early.any() else 0.0
        slots.append({"beat": b, "pitch": dsp.midi_of(f0), "aperiodicity": aperiodicity, "attack": attack})

    # Octave slips: a pitch a whole octave from both neighbours is the neighbours'.
    for i in range(1, len(slots) - 1):
        s, p, n = slots[i - 1], slots[i], slots[i + 1]
        if s and p and n and s["pitch"] == n["pitch"] and abs(p["pitch"] - s["pitch"]) == 12:
            p["pitch"] = s["pitch"]

    notes: list[dict[str, Any]] = []
    voiced = [s for s in slots if s]
    attack_floor = 3.0
    for s in slots:
        if s is None:
            continue
        last = notes[-1] if notes else None
        continues = (
            last is not None
            and last["pitch"] == s["pitch"]
            and last["beat"] + last["beats"] == s["beat"]
            and s["attack"] < attack_floor
        )
        if continues:
            last["beats"] += step
        else:
            notes.append({"beat": s["beat"], "pitch": s["pitch"], "beats": step})
    if step == 1:
        notes = [n for n in notes if n["beats"] > 1 or _strong(slots, n["beat"])]
    confidence = 0.0
    if voiced:
        confidence = float(np.mean([1 - v["aperiodicity"] for v in voiced]))
        active = sum(1 for s in slots if s is not None)
        confidence *= min(1.0, active / max(1, len(slots) * 0.2))
    return notes, round(confidence, 3)


def _strong(slots: list[Any], beat: int) -> bool:
    s = next((x for x in slots if x and x["beat"] == beat), None)
    return bool(s and s["aperiodicity"] < 0.1)


# ── Polyphonic notes ─────────────────────────────────────────────────────────


def quantise_events(events: list[tuple], grid: Grid, step: int = 1) -> list[dict[str, Any]]:
    """Basic Pitch's (start, end, pitch, amplitude, …) on the grid."""
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for ev in events:
        start, end, pitch, amp = float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3])
        beat = int(round(grid.beat(start) / step)) * step
        beats = max(step, int(round((end - start) / grid.spb / step)) * step)
        if not (0 <= beat < grid.total_beats):
            continue
        beats = min(beats, grid.total_beats - beat)
        key = (beat, pitch)
        if key not in out or out[key]["amplitude"] < amp:
            out[key] = {"beat": beat, "pitch": pitch, "beats": beats, "amplitude": round(amp, 3)}
    return sorted(out.values(), key=lambda n: (n["beat"], n["pitch"]))


_CHORD_TONES = {"": (0, 4, 7), "m": (0, 3, 7)}


def chord_pitch_classes(chord: str) -> set[int]:
    if not chord or chord == "N":
        return set(range(12))
    quality = "m" if chord.endswith("m") else ""
    root = ma.NOTE_NAMES.index(chord[: len(chord) - len(quality)])
    return {(root + i) % 12 for i in _CHORD_TONES[quality]}


def clean_notes(notes: list[dict[str, Any]], chords_by_bar: list[str], snap: bool) -> list[dict[str, Any]]:
    """Drop what a polyphonic tracker hears that was never played: an octave
    or a twelfth over a louder note struck with it (an overtone), and — with
    ``snap`` — quiet notes outside the bar's chord."""
    import numpy as np

    if not notes:
        return []
    amps = np.array([n["amplitude"] for n in notes])
    quiet = float(np.median(amps)) * 0.6
    by_beat: dict[int, list[dict[str, Any]]] = {}
    for n in notes:
        by_beat.setdefault(n["beat"], []).append(n)
    kept = []
    for n in notes:
        overtone = any(
            m is not n and n["pitch"] - m["pitch"] in (12, 19, 24) and n["amplitude"] < 0.6 * m["amplitude"]
            for m in by_beat[n["beat"]]
        )
        if overtone:
            continue
        if snap and chords_by_bar:
            bar = min(n["beat"] // ma.BEATS_PER_BAR, len(chords_by_bar) - 1)
            if n["pitch"] % 12 not in chord_pitch_classes(chords_by_bar[bar]) and n["amplitude"] < quiet:
                continue
        kept.append(n)
    return kept


def chroma_agreement(stem_bar_chroma: Any, notes: list[dict[str, Any]], bars: int) -> float:
    """How well the notes account for what the stem sounds like, bar by bar:
    the mean cosine between the stem's chroma and the notes' (weighted by
    length and loudness), over bars where the stem is playing."""
    import numpy as np

    stem = np.asarray(stem_bar_chroma, dtype=np.float64)
    played = np.zeros((bars, 12))
    for n in notes:
        for b in range(n["beat"], n["beat"] + n["beats"]):
            bar = b // ma.BEATS_PER_BAR
            if bar < bars:
                played[bar, n["pitch"] % 12] += n.get("amplitude", 1.0)
    scores = []
    energy = stem.sum(axis=1)
    for i in range(min(bars, stem.shape[0])):
        if energy[i] <= 0.2 * energy.max():
            continue
        a, b = stem[i], played[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        scores.append(float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0)
    return round(float(np.mean(scores)), 3) if scores else 0.0


# ── Vocals ───────────────────────────────────────────────────────────────────


def phrase_bars(audio: Any, sr: int, grid: Grid, tail_sec: float = 0.15) -> list[tuple[int, int]]:
    """Where the voice is, as whole bars: active stretches (gaps under half a
    bar joined), each ending ``tail_sec`` later so a word's tail is kept, and
    widened to the bars around them."""
    import math

    import numpy as np

    times, level = dsp.envelope_db(dsp.mono(audio), sr, hop_sec=0.02, frame_sec=0.04)
    active = (level > level.max() - 35) & (level > -50)
    regions: list[list[float]] = []
    bar_sec = ma.BEATS_PER_BAR * grid.spb
    for t, on in zip(times, active):
        if not on:
            continue
        if regions and t - regions[-1][1] < bar_sec / 2:
            regions[-1][1] = float(t)
        else:
            regions.append([float(t), float(t)])
    bars: list[tuple[int, int]] = []
    total_bars = grid.total_beats // ma.BEATS_PER_BAR
    for a, e in regions:
        first = max(0, int(math.floor(grid.beat(a - 0.02) / ma.BEATS_PER_BAR)))
        last = min(total_bars, int(math.ceil(grid.beat(e + tail_sec) / ma.BEATS_PER_BAR)))
        if last <= first:
            continue
        if bars and first <= bars[-1][1]:
            bars[-1] = (bars[-1][0], max(bars[-1][1], last))
        else:
            bars.append((first, last))
    return bars


class AudioTranscribeService:
    service_id = AUDIO_TRANSCRIBE_DESCRIPTOR.service_id
    service_name = AUDIO_TRANSCRIBE_DESCRIPTOR.service_name
    version: str | None = None
    capabilities: list[str] | None = None

    def __init__(
        self,
        config: ServiceConfiguration,
        _create_service: Any = None,
        store: JobStore | None = None,
    ) -> None:
        self.uuid = config.uuid
        self._store = store or default_store()
        self._host: RuntimeHost | None = None
        self._stem = "other"
        self._mode = ""
        self._quantize = "16th"
        self._threshold = 0.45
        self._chord_snap = True
        self._instrument = "auto"
        self._reverb = 0.0
        self._name = ""
        self._status = "idle"
        self._last_job = ""
        self._report: JsonRecord = {}
        if config.state:
            self.configure(config.state)

    def configure(self, config: JsonRecord) -> JsonRecord:
        if isinstance(config.get("stem"), str) and config["stem"]:
            self._stem = config["stem"]
        if config.get("mode") in MODES or config.get("mode") == "":
            self._mode = config["mode"]
        if config.get("quantize") in ("16th", "8th"):
            self._quantize = config["quantize"]
        t = config.get("confidenceThreshold")
        if isinstance(t, (int, float)) and not isinstance(t, bool):
            self._threshold = max(0.0, min(1.0, float(t)))
        if isinstance(config.get("chordSnap"), bool):
            self._chord_snap = config["chordSnap"]
        if config.get("instrument") in _INSTRUMENTS:
            self._instrument = config["instrument"]
        r = config.get("reverb")
        if isinstance(r, (int, float)) and not isinstance(r, bool):
            self._reverb = max(0.0, min(1.0, float(r)))
        if isinstance(config.get("name"), str):
            self._name = config["name"]
        return self.get_state()

    def get_state(self) -> JsonRecord:
        return {
            "stem": self._stem,
            "mode": self._mode or self._default_mode(),
            "quantize": self._quantize,
            "confidenceThreshold": self._threshold,
            "chordSnap": self._chord_snap,
            "instrument": self._instrument,
            "reverb": self._reverb,
            "name": self._name,
            "status": self._status,
            "availableModes": list(MODES),
            **self._report,
        }

    def set_host(self, host: RuntimeHost) -> None:
        self._host = host

    def destroy(self) -> None:
        pass

    def _default_mode(self) -> str:
        return _DEFAULT_MODE.get(self._stem, "poly-notes")

    # ── process ───────────────────────────────────────────────────────────────

    def process(self, input: Any, notify: NotifyCallback) -> Any:
        try:
            scope = scope_of(self._host.current_context() if self._host else None)
            manifest = load_manifest(self._store, scope, input)
            if manifest is None and self._last_job and _asks_again(input):
                manifest = load_manifest(self._store, scope, {"jobId": self._last_job})
        except JobStoreError as exc:
            return self._error(notify, str(exc))
        if manifest is None:
            return None
        self._last_job = manifest["jobId"]
        if self._stem not in (manifest.get("stems") or {}):
            return self._error(notify, f"the job has no '{self._stem}' stem — run stem-separate first")

        mode = self._mode or self._default_mode()
        cache_key = self._cache_key(manifest, mode)
        started = time.monotonic()
        cached = self._store.load_json(scope, manifest["jobId"], cache_key)
        if cached is not None:
            specs = cached
        else:
            self._status = "transcribing"
            notify({"status": "transcribing", "detail": f"{self._stem}: {mode}"})
            try:
                specs = self._transcribe(scope, manifest, mode)
            except ImportError:
                if mode == "poly-notes":
                    notify({"status": "transcribing", "detail": POLY_HINT})
                    specs = [self._audio_clip(manifest, [POLY_HINT])]
                else:
                    return self._error(notify, "the music services are not installed — uv sync --extra music")
            except JobStoreError as exc:
                return self._error(notify, str(exc))
            except Exception as exc:
                return self._error(notify, f"transcription of {self._stem} failed: {exc}")
            self._store.save_json(scope, manifest["jobId"], cache_key, specs)

        self._report = {
            "jobId": manifest["jobId"],
            "lanes": [
                {
                    "lane": s["name"],
                    "mode": s["representation"],
                    "confidence": s.get("confidence", 1.0),
                    "events": _event_count(s),
                    "warnings": "; ".join(s.get("warnings", [])),
                }
                for s in specs
            ],
            "elapsedSec": round(time.monotonic() - started, 2),
            "error": "",
        }
        self._status = "idle"
        notify({"status": "idle", **self._report})
        return specs[0] if len(specs) == 1 else specs

    def _cache_key(self, manifest: dict[str, Any], mode: str) -> str:
        grid = manifest["grid"]
        material = json.dumps(
            [
                manifest.get("stemModel"),
                self._stem,
                mode,
                self._quantize,
                self._threshold,
                self._chord_snap,
                self._instrument,
                self._reverb,
                self._name,
                grid["bpm"],
                grid["gridStartSec"],
                grid["totalBeats"],
                manifest.get("harmony", {}).get("chordsByBar"),
            ]
        )
        return f"lanes/{hashlib.sha256(material.encode()).hexdigest()[:20]}.json"

    def _transcribe(self, scope: str, manifest: dict[str, Any], mode: str) -> list[dict[str, Any]]:
        if mode == "audio-clip":
            return [self._audio_clip(manifest, [])]
        audio, sr = self._store.load_audio(scope, manifest["jobId"], manifest["stems"][self._stem])
        grid = Grid(manifest)
        if mode == "drums-steps":
            return self._drums(scope, manifest, audio, sr, grid)
        if mode == "mono-bass":
            return self._bass(scope, manifest, audio, sr, grid)
        if mode == "poly-notes":
            return self._poly(scope, manifest, audio, sr, grid)
        return [self._vocals(scope, manifest, audio, sr, grid)]

    # ── Modes ─────────────────────────────────────────────────────────────────

    def _lane_name(self, fallback: str) -> str:
        return self._name or fallback

    def _audio_clip(self, manifest: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
        return {
            "role": self._stem,
            "name": self._lane_name(self._stem.capitalize()),
            "color": _COLORS.get(self._stem, "#9aa0a6"),
            "representation": "audio",
            "confidence": 1.0,
            "source": manifest["stems"][self._stem],
            "reverbAmount": self._reverb,
            "warnings": warnings,
        }

    def _fallback(self, manifest: dict[str, Any], what: str, confidence: float) -> list[dict[str, Any]]:
        return [
            self._audio_clip(
                manifest,
                [f"{what} kept as audio: transcription confidence {confidence:.2f} is under {self._threshold:.2f}"],
            )
        ]

    def _drums(self, scope: str, manifest: dict[str, Any], audio: Any, sr: int, grid: Grid) -> list[dict[str, Any]]:
        found = drum_hits(audio, sr, grid)
        counts = {k: len(v["hits"]) for k, v in found.items()}
        total = sum(counts.values())
        confidence = (
            sum(found[k]["onGrid"] * counts[k] for k in found) / total if total else 0.0
        )
        if confidence < self._threshold or total < 4:
            return self._fallback(manifest, "Drums", confidence)

        times = sorted(h["time"] for v in found.values() for h in v["hits"])
        specs = []
        for name in ("kick", "snare", "hat"):
            info = found[name]
            if not info["hits"] or info["best"] is None:
                continue
            later = [t for t in times if t > info["best"] + 0.02]
            clip = cut_oneshot(audio, sr, info["best"], _ONESHOT_MAX_SEC[name], later[0] if later else None)
            key = f"oneshots/{name}.wav"
            self._store.save_audio(scope, manifest["jobId"], key, clip, sr)
            specs.append(
                {
                    "role": "drums",
                    "name": name.capitalize(),
                    "color": _COLORS["drums"],
                    "representation": "steps",
                    "confidence": round(info["onGrid"], 3),
                    "sound": {"soundId": f"drum-{name}", "audioKey": key, "tags": ["drums", name, "one-shot"]},
                    "events": {"hits": [{"beat": h["beat"], "velocity": h["velocity"]} for h in info["hits"]]},
                    "warnings": [],
                }
            )
        return specs or self._fallback(manifest, "Drums", 0.0)

    def _bass(self, scope: str, manifest: dict[str, Any], audio: Any, sr: int, grid: Grid) -> list[dict[str, Any]]:
        import numpy as np

        step = 2 if self._quantize == "8th" else 1
        notes, confidence = bass_notes(audio, sr, grid, step)
        if confidence < self._threshold or len(notes) < 2:
            return self._fallback(manifest, "Bass", confidence)
        root = int(np.median([n["pitch"] for n in notes]))
        kind = "bass" if self._instrument == "auto" else self._instrument
        return [self._notes_spec(scope, manifest, grid, "bass", self._lane_name("Bass"), notes, root, kind, confidence, sr)]

    def _poly(self, scope: str, manifest: dict[str, Any], audio: Any, sr: int, grid: Grid) -> list[dict[str, Any]]:
        import numpy as np

        events = self._basic_pitch(audio, sr)
        step = 2 if self._quantize == "8th" else 1
        notes = quantise_events(events, grid, step)
        notes = clean_notes(notes, manifest.get("harmony", {}).get("chordsByBar", []), self._chord_snap)
        bars = grid.total_beats // ma.BEATS_PER_BAR
        confidence = chroma_agreement(self._bar_chroma(audio, sr, grid), notes, bars)
        if confidence < self._threshold or len(notes) < 4:
            return self._fallback(manifest, self._stem.capitalize(), confidence)

        held = [n for n in notes if n["beats"] >= 8]
        short = [n for n in notes if n["beats"] < 8]
        if len(held) < 4 or len(short) < 4:
            held, short = ([], notes) if len(short) >= len(held) else (notes, [])
        specs = []
        for role, part, default_kind in (("chords", held, "pad"), ("lead", short, "pluck")):
            if not part:
                continue
            root = int(np.median([n["pitch"] for n in part]))
            kind = default_kind if self._instrument == "auto" else self._instrument
            name = role.capitalize() if held and short else self._lane_name(role.capitalize())
            specs.append(self._notes_spec(scope, manifest, grid, role, name, part, root, kind, confidence, sr))
        return specs

    def _vocals(self, scope: str, manifest: dict[str, Any], audio: Any, sr: int, grid: Grid) -> dict[str, Any]:
        clips = []
        for i, (first, last) in enumerate(phrase_bars(audio, sr, grid)):
            beats = (last - first) * ma.BEATS_PER_BAR
            start = grid.time(first * ma.BEATS_PER_BAR)
            frames = ma.clip_frames(beats, grid.bpm, sr)
            clip = dsp.fade(dsp.cut(audio, sr, start, frames), sr, 0.008, 0.008)
            key = f"phrases/{self._stem}-{i + 1}.wav"
            self._store.save_audio(scope, manifest["jobId"], key, clip, sr)
            clips.append({"startBeat": first * ma.BEATS_PER_BAR, "beats": beats, "audioKey": key})
        return {
            "role": self._stem,
            "name": self._lane_name(self._stem.capitalize()),
            "color": _COLORS.get(self._stem, "#9aa0a6"),
            "representation": "audio",
            "confidence": 1.0,
            "events": {"clips": clips},
            "reverbAmount": self._reverb,
            "warnings": [] if clips else [f"no {self._stem} found"],
        }

    def _notes_spec(
        self,
        scope: str,
        manifest: dict[str, Any],
        grid: Grid,
        role: str,
        name: str,
        notes: list[dict[str, Any]],
        root: int,
        kind: str,
        confidence: float,
        sr: int,
    ) -> dict[str, Any]:
        seconds = dsp.sample_seconds(notes, root, grid.spb)
        key = f"oneshots/{role}-{kind}-{root}.wav"
        self._store.save_audio(scope, manifest["jobId"], key, dsp.instrument(kind, root, sr, seconds), sr)
        return {
            "role": role,
            "name": name,
            "color": _COLORS.get(role, "#9aa0a6"),
            "representation": "notes",
            "confidence": confidence,
            "sound": {"soundId": f"{role}-{kind}", "audioKey": key, "root": root, "tags": [role, kind, "synth"]},
            "events": {"notes": [{"beat": n["beat"], "pitch": n["pitch"], "beats": n["beats"]} for n in notes]},
            "reverbAmount": self._reverb,
            "warnings": [],
        }

    # ── Model-backed helpers (the music extra) ───────────────────────────────

    def _basic_pitch(self, audio: Any, sr: int) -> list[tuple]:
        """Basic Pitch's note events for the stem. Its ONNX model, where
        onnxruntime is installed: the CoreML default is macOS-only."""
        from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
        from basic_pitch.inference import predict

        try:
            import onnxruntime  # noqa: F401

            model = build_icassp_2022_model_path(FilenameSuffix.onnx)
        except ImportError:
            from basic_pitch import ICASSP_2022_MODEL_PATH as model

        handle, path = tempfile.mkstemp(prefix="hkp-music-", suffix=".wav")
        try:
            with os.fdopen(handle, "wb") as f:
                f.write(encode_wav_float32(dsp.mono(audio), sr))
            _, _, events = predict(path, model, onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=80)
        finally:
            os.unlink(path)
        return list(events)

    def _bar_chroma(self, audio: Any, sr: int, grid: Grid) -> Any:
        import librosa
        import numpy as np

        y = dsp.mono(audio)
        hop = 1024
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop)
        t = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=hop)
        bars = grid.total_beats // ma.BEATS_PER_BAR
        idx = np.floor((t - grid.start) / (ma.BEATS_PER_BAR * grid.spb)).astype(int)
        rms = librosa.feature.rms(y=y, hop_length=hop)[0][: chroma.shape[1]]
        out = np.zeros((bars, 12))
        for i in range(bars):
            sel = idx == i
            if sel.any():
                out[i] = (chroma[:, sel] * rms[sel]).sum(axis=1)
        return out

    def _error(self, notify: NotifyCallback, message: str) -> None:
        """Said, and the branch stops; Tracks keeps the hole in its place."""
        self._status = "error"
        self._report = {**self._report, "error": message}
        notify({"status": "error", "error": message})
        return None


def _event_count(spec: dict[str, Any]) -> int:
    events = spec.get("events") or {}
    return len(events.get("hits", [])) + len(events.get("notes", [])) + len(events.get("clips", []))
