from __future__ import annotations

# Service Documentation
# Service ID: audio-analyze
# Service Name: Audio Analyze
# Runtime: hkp-python
# Modes: none
# Key Config: bpmOverride (0 = detect, else 40..240), bpmMultiplier (0.5|1|2),
#             beat1OffsetBeats (shift Beat 1 by N sixteenths), trimLeadingSilence,
#             beatTracker (auto|beat-this|librosa)
# IO: in=BinaryData (a .wav/.flac/.mp3/.m4a recording) | {jobId} | {} (the last job)
#     -> out=JobManifest { jobId, sampleRate, channels, durationSec, sourceAudio,
#        grid, harmony, structure, stems? }
# Arrays: n/a
# Binary: consumes the recording's bytes
# MixedData: not supported
#
# The first stage of the music pipeline: a recording becomes a *job* — its
# audio decoded to 48 kHz stereo and kept in the runtime's music store (see
# hkp/music_store.py) — and the job is read musically: tempo and the bar grid,
# key and a chord per bar, and sections with a loop worth repeating.
#
# **The grid is what everything downstream is cut on.** BeatBloc plays at an
# integer tempo with one beat per sixteenth note, so the detected tempo is
# rounded and the bar lines are fitted to every detected downbeat at once
# (hkp/music_analysis.py). Half- or double-time detection is fixed with
# `bpmMultiplier`, a Beat 1 that landed on beat 3 with `beat1OffsetBeats`.
#
# **Re-analysing is cheap.** Given a `{jobId}` — or nothing, meaning the job it
# analysed last — it reads the stored source again rather than asking for the
# upload, and keeps the stems an earlier stem-separate already made for the job.
#
# What it found is also kept as the job's manifest.json, so a stage given only
# `{jobId}` (a Hold replaying the job) reads the same document.
#
# The ML dependencies are an optional extra:  uv sync --extra music
# Beat This! downloads its checkpoint on first use; without it, librosa's beat
# tracker is used and the run says so.

import io
import shutil
import subprocess
import tempfile
import time
from typing import Any

from .. import music_analysis as ma
from ..data import BinaryData
from ..music_store import JobStore, JobStoreError, as_int, job_id_for, scope_of
from ..types import JsonRecord, NotifyCallback, RuntimeHost, ServiceConfiguration, ServiceRegistryEntry

AUDIO_ANALYZE_DESCRIPTOR = ServiceRegistryEntry(
    service_id="audio-analyze",
    service_name="Audio Analyze",
)

INSTALL_HINT = "the music services are not installed — run in hkp-python: uv sync --extra music"

SAMPLE_RATE = 48000
SOURCE_KEY = "source.wav"
MANIFEST_KEY = "manifest.json"
_ANALYSIS_RATE = 22050
_HOP = 512
_TRACKERS = ("auto", "beat-this", "librosa")
_MULTIPLIERS = (0.5, 1.0, 2.0)

#: One store per server process; the services share it as they share a disk.
_DEFAULT_STORE: JobStore | None = None


def default_store() -> JobStore:
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        _DEFAULT_STORE = JobStore()
    return _DEFAULT_STORE


def load_manifest(store: JobStore, scope: str, value: Any) -> dict[str, Any] | None:
    """The job a value is about, from whatever shape it arrives in: a manifest,
    a `{jobId}` reference (a Hold replaying), or a Tracks reducer's
    `{input, results}`. The stored manifest wins where one exists — it is the
    newest reading of the job."""
    if isinstance(value, dict) and "results" in value and "input" in value:
        value = value["input"]
    if isinstance(value, dict) and isinstance(value.get("manifest"), dict):
        value = value["manifest"]
    if not isinstance(value, dict) or not isinstance(value.get("jobId"), str):
        return None
    stored = store.load_json(scope, value["jobId"], MANIFEST_KEY)
    if isinstance(stored, dict):
        return stored
    return value if "grid" in value else None


def _asks_again(value: Any) -> bool:
    """A facade asking a service to run again on its last job: no input, or an
    object naming no job ({})."""
    return value is None or (isinstance(value, dict) and "jobId" not in value and "input" not in value and "error" not in value)


def harmonic_mix(store: JobStore, scope: str, manifest: dict[str, Any]) -> Any:
    """Every stem that carries harmony, summed: all but drums and vocals."""
    stems = manifest.get("stems") or {}
    total = None
    for name, key in stems.items():
        if name in ("drums", "vocals"):
            continue
        if not store.exists(scope, manifest["jobId"], key):
            return None
        audio, _sr = store.load_audio(scope, manifest["jobId"], key)
        total = audio if total is None else total + audio
    return total


def read_harmony(audio: Any, sr: int, grid: dict[str, Any]) -> dict[str, Any]:
    """Key and a chord per bar of ``audio`` on ``grid``. Read best from the
    harmonic stems — bass and the rest, without drums and voice — and from the
    whole mix only until they exist. A bar whose chroma is too flat to name a
    chord (drums only) is "N"."""
    import librosa
    import numpy as np
    import soxr

    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    if sr != _ANALYSIS_RATE:
        mono = soxr.resample(mono, sr, _ANALYSIS_RATE)
    chroma = librosa.feature.chroma_cqt(y=mono.astype(np.float32), sr=_ANALYSIS_RATE, hop_length=_HOP)
    t = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=_ANALYSIS_RATE, hop_length=_HOP)
    bar = ma.BEATS_PER_BAR * ma.seconds_per_beat(grid["bpm"])
    idx = np.floor((t - grid["gridStartSec"]) / bar).astype(int)
    bars = int(grid["totalBars"])
    bar_chroma = np.zeros((bars, 12))
    for i in range(bars):
        sel = idx == i
        if sel.any():
            bar_chroma[i] = chroma[:, sel].mean(axis=1)
    chords = ma.chords_by_bar(bar_chroma)
    # Flat chroma names no chord: the largest pitch class barely above the mean.
    for i, row in enumerate(bar_chroma):
        if row.sum() <= 0 or row.max() < 1.6 * row.mean():
            chords[i] = "N"
    return {"key": ma.estimate_key(chroma.sum(axis=1)), "chordsByBar": chords}


def decode_audio(data: bytes) -> tuple[Any, int]:
    """Frames × channels float32 from a recording's bytes: libsndfile for what
    it reads (wav, flac, ogg, mp3), ffmpeg for the rest (m4a/aac)."""
    import numpy as np
    import soundfile as sf

    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        return audio, int(sr)
    except Exception:
        pass
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("could not decode the recording (and ffmpeg is not installed to try harder)")
    # A file, not a pipe: MP4/M4A keep their index at the end and ffmpeg has to
    # seek to it. The file is the runtime's own temporary, gone when decoded.
    with tempfile.NamedTemporaryFile(prefix="hkp-music-", suffix=".bin") as source:
        source.write(data)
        source.flush()
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", source.name, "-f", "f32le", "-ac", "2", "-ar", str(SAMPLE_RATE), "pipe:1"],
            capture_output=True,
            timeout=300,
        )
    if proc.returncode != 0 or not proc.stdout:
        raise ValueError(f"could not decode the recording: {proc.stderr.decode(errors='replace').strip()[:200]}")
    audio = np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, 2).astype(np.float32)
    return audio, SAMPLE_RATE


def to_stereo_48k(audio: Any, sr: int) -> Any:
    import numpy as np

    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    if sr != SAMPLE_RATE:
        import soxr

        audio = soxr.resample(audio, sr, SAMPLE_RATE)
    return np.ascontiguousarray(audio, dtype=np.float32)


def trim_leading_silence(audio: Any, threshold_db: float = -50.0) -> tuple[Any, float]:
    import numpy as np

    window = SAMPLE_RATE // 100  # 10 ms
    level = 10 ** (threshold_db / 20)
    peak = np.abs(audio).max(axis=1)
    loud = np.flatnonzero(peak > level)
    if loud.size == 0:
        return audio, 0.0
    start = max(0, int(loud[0]) - window)
    return audio[start:], start / SAMPLE_RATE


class AudioAnalyzeService:
    service_id = AUDIO_ANALYZE_DESCRIPTOR.service_id
    service_name = AUDIO_ANALYZE_DESCRIPTOR.service_name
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
        self._bpm_override = 0
        self._bpm_multiplier = 1.0
        self._beat1_offset = 0
        self._trim = True
        self._tracker = "auto"
        self._status = "idle"
        self._job_id = ""
        self._summary: JsonRecord = {}
        self._tracker_model: Any = None
        if config.state:
            self.configure(config.state)

    # ── Service protocol ──────────────────────────────────────────────────────

    def configure(self, config: JsonRecord) -> JsonRecord:
        o = as_int(config.get("bpmOverride"))
        if o is not None:
            self._bpm_override = 0 if o <= 0 else max(ma.MIN_BPM, min(ma.MAX_BPM, o))
        mult = config.get("bpmMultiplier")
        if isinstance(mult, str):
            try:
                mult = float(mult)
            except ValueError:
                mult = None
        if isinstance(mult, (int, float)) and not isinstance(mult, bool) and float(mult) in _MULTIPLIERS:
            self._bpm_multiplier = float(mult)
        offset = as_int(config.get("beat1OffsetBeats"))
        if offset is not None:
            self._beat1_offset = offset
        if isinstance(config.get("trimLeadingSilence"), bool):
            self._trim = config["trimLeadingSilence"]
        if config.get("beatTracker") in _TRACKERS:
            self._tracker = config["beatTracker"]
        return self.get_state()

    def get_state(self) -> JsonRecord:
        return {
            "bpmOverride": self._bpm_override,
            "bpmMultiplier": self._bpm_multiplier,
            "beat1OffsetBeats": self._beat1_offset,
            "trimLeadingSilence": self._trim,
            "beatTracker": self._tracker,
            "status": self._status,
            "jobId": self._job_id,
            **self._summary,
        }

    def set_host(self, host: RuntimeHost) -> None:
        self._host = host

    def destroy(self) -> None:
        self._tracker_model = None

    def process(self, input: Any, notify: NotifyCallback) -> Any:
        try:
            scope = scope_of(self._host.current_context() if self._host else None)
        except JobStoreError as exc:
            return self._error(notify, str(exc))

        try:
            import numpy  # noqa: F401
            import soundfile  # noqa: F401
            import librosa  # noqa: F401
        except ImportError:
            return self._error(notify, INSTALL_HINT)

        started = time.monotonic()
        try:
            job_id, audio, previous, extra = self._ingest(input, scope, notify)
        except (JobStoreError, ValueError) as exc:
            return self._error(notify, str(exc))
        if job_id is None:
            return None

        self._job_id = job_id
        self._set_status(notify, "analyzing")
        try:
            manifest = self._analyze(job_id, audio, previous, extra, notify)
        except Exception as exc:  # a model or a feature failing is the board's to see
            return self._error(notify, f"analysis failed: {exc}")

        self._store.save_json(scope, job_id, MANIFEST_KEY, manifest)
        self._summary = self._summarise(manifest, time.monotonic() - started)
        self._status = "idle"
        notify({"status": "idle", "jobId": job_id, **self._summary})
        return manifest

    # ── Stages ────────────────────────────────────────────────────────────────

    def _ingest(
        self, input: Any, scope: str, notify: NotifyCallback
    ) -> tuple[str | None, Any, dict[str, Any] | None, dict[str, Any]]:
        """The job to analyse and its audio: a new recording, or one kept."""
        raw: bytes | None = None
        if isinstance(input, BinaryData):
            raw = input.data
        elif isinstance(input, (bytes, bytearray, memoryview)):
            raw = bytes(input)

        if raw is not None:
            if not raw:
                raise ValueError("the recording is empty")
            job_id = job_id_for(raw)
            self._store.open_job(scope, job_id)
            previous = self._store.load_json(scope, job_id, MANIFEST_KEY)
            if self._store.exists(scope, job_id, SOURCE_KEY):
                audio, _sr = self._store.load_audio(scope, job_id, SOURCE_KEY)
                trimmed = (previous or {}).get("trimmedSec", 0.0)
            else:
                self._set_status(notify, "decoding")
                audio, sr = decode_audio(raw)
                audio = to_stereo_48k(audio, sr)
                trimmed = 0.0
                if self._trim:
                    audio, trimmed = trim_leading_silence(audio)
                self._store.save_audio(scope, job_id, SOURCE_KEY, audio, SAMPLE_RATE)
            return job_id, audio, previous, {"trimmedSec": round(trimmed, 4)}

        reference = input if isinstance(input, dict) else {}
        job_id = reference.get("jobId") or self._job_id
        if not job_id:
            # Nothing dropped yet and nothing named: not an error, just nothing to do.
            return None, None, None, {}
        self._store.open_job(scope, job_id)
        previous = self._store.load_json(scope, job_id, MANIFEST_KEY)
        audio, _sr = self._store.load_audio(scope, job_id, SOURCE_KEY)
        return job_id, audio, previous, {"trimmedSec": (previous or {}).get("trimmedSec", 0.0)}

    def _analyze(
        self,
        job_id: str,
        audio: Any,
        previous: dict[str, Any] | None,
        extra: dict[str, Any],
        notify: NotifyCallback,
    ) -> dict[str, Any]:
        import librosa
        import numpy as np
        import soxr

        duration = audio.shape[0] / SAMPLE_RATE
        mono = soxr.resample(audio.mean(axis=1), SAMPLE_RATE, _ANALYSIS_RATE).astype(np.float32)

        self._set_status(notify, "tracking-beats")
        beats, downbeats, tracker, warnings = self._track(mono, notify)
        ibi = np.diff(beats) if len(beats) > 1 else np.array([1.0])
        confidence = float(np.clip(1.0 - np.std(ibi) / max(np.mean(ibi), 1e-6), 0.0, 1.0))
        # Attacks, to move the bar lines onto: the steepest rise of a 1.5 ms
        # energy envelope. A spectral-flux onset curve peaks some 20 ms after
        # the attack begins — late enough to shave the front off a kick.
        fine_hop = 32
        level = librosa.feature.rms(y=mono, frame_length=256, hop_length=fine_hop, center=True)[0]
        level_db = 20 * np.log10(np.maximum(level, 1e-6))
        envelope = np.maximum(0.0, np.diff(level_db, prepend=level_db[0]))
        onset_times = librosa.frames_to_time(np.arange(envelope.size), sr=_ANALYSIS_RATE, hop_length=fine_hop)
        grid = ma.build_grid(
            beats,
            downbeats,
            duration,
            bpm_override=self._bpm_override,
            bpm_multiplier=self._bpm_multiplier,
            beat1_offset_beats=self._beat1_offset,
            confidence=confidence,
            onsets=(onset_times, envelope),
        )
        grid["tracker"] = tracker
        if grid["maxGridErrorMs"] > 60:
            warnings.append(
                f"the recording drifts from a constant {grid['bpm']} BPM by up to "
                f"{grid['maxGridErrorMs']:.0f} ms — later bars may sit off the grid"
            )

        self._set_status(notify, "reading-harmony")
        chroma = librosa.feature.chroma_cqt(y=mono, sr=_ANALYSIS_RATE, hop_length=_HOP)
        mfcc = librosa.feature.mfcc(y=mono, sr=_ANALYSIS_RATE, hop_length=_HOP, n_mfcc=13)
        rms = librosa.feature.rms(y=mono, hop_length=_HOP)
        frame_times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=_ANALYSIS_RATE, hop_length=_HOP)

        bar = ma.BEATS_PER_BAR * ma.seconds_per_beat(grid["bpm"])
        starts = np.asarray(grid["downbeatsSec"])
        bar_index = np.floor((frame_times - grid["gridStartSec"]) / bar).astype(int)
        n_bars = len(starts)
        bar_chroma = np.zeros((n_bars, 12))
        bar_feats = np.zeros((n_bars, 12 + 12 + 1))
        for i in range(n_bars):
            sel = bar_index == i
            if not sel.any():
                continue
            bar_chroma[i] = chroma[:, sel].mean(axis=1)
            bar_feats[i, :12] = bar_chroma[i]
            bar_feats[i, 12:24] = mfcc[1:, sel].mean(axis=1)
            bar_feats[i, 24] = 20 * np.log10(max(float(rms[0, sel].mean()), 1e-6))
        # Each feature on its own scale before they are compared as one vector.
        std = bar_feats.std(axis=0)
        z = (bar_feats - bar_feats.mean(axis=0)) / np.where(std > 0, std, 1.0)

        harmony = {"key": ma.estimate_key(chroma.sum(axis=1)), "chordsByBar": ma.chords_by_bar(bar_chroma), "source": "mix"}
        if previous and previous.get("stems"):
            # Stems already made for the job: harmony from them, as stem-separate reads it.
            harmonic = self._harmonic_mix(previous)
            if harmonic is not None:
                harmony = {**read_harmony(harmonic, SAMPLE_RATE, grid), "source": "stems"}

        self._set_status(notify, "finding-sections")
        bounds = ma.split_repeats(z, ma.section_boundaries(z))
        sections = ma.label_sections(z, bounds)
        loop = ma.suggest_loop(sections)

        manifest: dict[str, Any] = {
            "jobId": job_id,
            "title": (previous or {}).get("title", ""),
            "sampleRate": SAMPLE_RATE,
            "channels": 2,
            "durationSec": round(duration, 3),
            "sourceAudio": SOURCE_KEY,
            **extra,
            "grid": grid,
            "harmony": harmony,
            "structure": {"sections": sections, "suggestedLoop": loop},
            "warnings": warnings,
        }
        # Stems do not depend on the grid: a re-analysis keeps what was separated.
        for kept in ("stems", "stemStats", "stemModel"):
            if previous and kept in previous:
                manifest[kept] = previous[kept]
        return manifest

    def _harmonic_mix(self, manifest: dict[str, Any]) -> Any:
        scope = scope_of(self._host.current_context() if self._host else None)
        return harmonic_mix(self._store, scope, manifest)

    def _track(self, mono: Any, notify: NotifyCallback) -> tuple[Any, Any, str, list[str]]:
        import numpy as np

        warnings: list[str] = []
        if self._tracker in ("auto", "beat-this"):
            try:
                if self._tracker_model is None:
                    from beat_this.inference import Audio2Beats

                    self._set_status(notify, "loading", detail="loading the Beat This! model")
                    self._tracker_model = Audio2Beats(checkpoint_path="final0", device="cpu")
                    self._set_status(notify, "tracking-beats")
                beats, downbeats = self._tracker_model(mono, _ANALYSIS_RATE)
                beats = np.asarray(beats, dtype=np.float64)
                downbeats = np.asarray(downbeats, dtype=np.float64)
                if len(beats) >= 4:
                    return beats, downbeats, "beat-this", warnings
                warnings.append("Beat This! found too few beats; fell back to librosa")
            except Exception as exc:
                if self._tracker == "beat-this":
                    raise
                warnings.append(f"Beat This! unavailable ({exc}); fell back to librosa")

        import librosa

        _tempo, frames = librosa.beat.beat_track(y=mono, sr=_ANALYSIS_RATE, hop_length=_HOP, units="frames")
        beats = librosa.frames_to_time(frames, sr=_ANALYSIS_RATE, hop_length=_HOP)
        # librosa has no downbeats: take every fourth beat, starting where the
        # onsets are strongest, and let beat1OffsetBeats correct the rest.
        onset = librosa.onset.onset_strength(y=mono, sr=_ANALYSIS_RATE, hop_length=_HOP)
        strength = [float(onset[frames[k::4]].sum()) if len(frames[k::4]) else 0.0 for k in range(4)]
        downbeats = beats[int(np.argmax(strength)) :: 4]
        return np.asarray(beats), np.asarray(downbeats), "librosa", warnings

    # ── Reporting ─────────────────────────────────────────────────────────────

    @staticmethod
    def _summarise(manifest: dict[str, Any], elapsed: float) -> JsonRecord:
        grid = manifest["grid"]
        loop = manifest["structure"]["suggestedLoop"] or {}
        chords = manifest["harmony"]["chordsByBar"]
        sections = manifest["structure"]["sections"]
        rows = [
            {
                "section": s["name"],
                "bars": f"{s['startBar'] + 1}–{s['endBar']}",
                "chords": ma.summarise_chords(chords[s["startBar"] : s["endBar"]]),
                "motif": s["motifId"],
            }
            for s in sections
        ]
        loop_text = (
            f"bars {loop['start'] // ma.BEATS_PER_BAR + 1}–{loop['end'] // ma.BEATS_PER_BAR}"
            + (" after intro" if loop.get("intro") else "")
            if loop
            else ""
        )
        return {
            "bpm": grid["bpm"],
            "detectedBpm": grid["detectedBpm"],
            "key": manifest["harmony"]["key"],
            "totalBars": grid["totalBars"],
            "durationSec": manifest["durationSec"],
            "chordsSummary": ma.summarise_chords(chords),
            "suggestedLoop": loop,
            "loopText": loop_text,
            "sections": rows,
            "warnings": manifest.get("warnings", []),
            "elapsedSec": round(elapsed, 2),
            "error": "",
        }

    def _set_status(self, notify: NotifyCallback, status: str, detail: str | None = None) -> None:
        self._status = status
        payload: JsonRecord = {"status": status}
        if detail is not None:
            payload["detail"] = detail
        notify(payload)

    def _error(self, notify: NotifyCallback, message: str) -> None:
        """Said, and the pipeline stops: passing anything on would let a Hold
        further down replay the job before this one."""
        self._status = "error"
        self._summary = {**self._summary, "error": message}
        notify({"status": "error", "error": message})
        return None
