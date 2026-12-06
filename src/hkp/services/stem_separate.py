from __future__ import annotations

# Service Documentation
# Service ID: stem-separate
# Service Name: Stem Separate
# Runtime: hkp-python
# Modes: none
# Key Config: model (htdemucs|htdemucs_ft|htdemucs_6s), device (auto|mps|cpu)
# IO: in=JobManifest | {jobId} -> out=JobManifest with `stems` (name -> job key),
#     `stemStats` (level and balance per stem) and `stemModel`
# Arrays: n/a
# Binary: n/a — the audio stays in the runtime's music store
# MixedData: not supported
#
# Splits a job's recording into stems with Demucs v4 — drums, bass, other and
# vocals (htdemucs_6s adds guitar and piano) — and keeps them in the job beside
# the source (hkp/music_store.py), so what passes on is the manifest naming
# them, not the audio.
#
# **Separation is the slow step, and it runs once per job and model.** Stems
# already on disk for the job are reused, so a re-analysis with another tempo,
# a second drop of the same recording, or a Hold replaying the job costs
# nothing here. Changing `model` separates again.
#
# The device is Apple's GPU (mps) where there is one, else the CPU; a model
# that fails on mps is run again on the CPU and the run says so.
#
# The ML dependencies are an optional extra:  uv sync --extra music
# Demucs downloads its weights on first use (htdemucs_ft: ~300 MB).

import time
from typing import Any

from ..music_store import JobStore, JobStoreError, scope_of
from ..types import JsonRecord, NotifyCallback, RuntimeHost, ServiceConfiguration, ServiceRegistryEntry
from .. import music_analysis as ma
from .audio_analyze import _asks_again, INSTALL_HINT, MANIFEST_KEY, SAMPLE_RATE, default_store, harmonic_mix, load_manifest, read_harmony

STEM_SEPARATE_DESCRIPTOR = ServiceRegistryEntry(
    service_id="stem-separate",
    service_name="Stem Separate",
)

_MODELS = ("htdemucs", "htdemucs_ft", "htdemucs_6s")
_DEVICES = ("auto", "mps", "cpu")


def stem_key(model: str, stem: str) -> str:
    return f"stems/{model}/{stem}.wav"


def pick_device(preference: str) -> str:
    import torch

    if preference == "cpu":
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def stem_stats(audio: Any) -> dict[str, float]:
    """Level (RMS dBFS) and balance (-1 left .. 1 right) of a stereo stem."""
    import numpy as np

    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    left = float(np.sum(np.square(audio[:, 0], dtype=np.float64)))
    right = float(np.sum(np.square(audio[:, -1], dtype=np.float64)))
    total = left + right
    return {
        "rmsDb": round(float(20 * np.log10(max(rms, 1e-9))), 1),
        "pan": round((right - left) / total, 3) if total > 0 else 0.0,
    }


class StemSeparateService:
    service_id = STEM_SEPARATE_DESCRIPTOR.service_id
    service_name = STEM_SEPARATE_DESCRIPTOR.service_name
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
        self._model_name = "htdemucs_ft"
        self._device = "auto"
        self._status = "idle"
        self._model: Any = None
        self._loaded: str = ""
        self._report: JsonRecord = {}
        #: The job this ran on last, for a facade asking it to run again with
        #: nothing to say ({}): another model, another loop.
        self._last_job = ""
        if config.state:
            self.configure(config.state)

    def configure(self, config: JsonRecord) -> JsonRecord:
        if config.get("model") in _MODELS:
            self._model_name = config["model"]
        if config.get("device") in _DEVICES:
            self._device = config["device"]
        return self.get_state()

    def get_state(self) -> JsonRecord:
        return {
            "model": self._model_name,
            "device": self._device,
            "status": self._status,
            "availableModels": list(_MODELS),
            **self._report,
        }

    def set_host(self, host: RuntimeHost) -> None:
        self._host = host

    def destroy(self) -> None:
        self._model = None
        self._loaded = ""

    def process(self, input: Any, notify: NotifyCallback) -> Any:
        try:
            scope = scope_of(self._host.current_context() if self._host else None)
            manifest = load_manifest(self._store, scope, input)
            if manifest is None and self._last_job and _asks_again(input):
                manifest = load_manifest(self._store, scope, {"jobId": self._last_job})
        except JobStoreError as exc:
            return self._error(notify, str(exc))
        if manifest is None:
            # Not a job: an upstream error, or nothing analysed yet. Stop here.
            return None

        job_id = manifest["jobId"]
        self._last_job = job_id
        model = self._model_name
        names = self._stem_names()
        started = time.monotonic()

        cached = manifest.get("stemModel") == model and all(
            self._store.exists(scope, job_id, stem_key(model, n)) for n in names
        )
        if not cached:
            try:
                import numpy  # noqa: F401
                import torch  # noqa: F401
                import demucs  # noqa: F401
            except ImportError:
                return self._error(notify, INSTALL_HINT)
            try:
                stats, device = self._separate(scope, job_id, manifest, notify)
            except JobStoreError as exc:
                return self._error(notify, str(exc))
            except Exception as exc:
                return self._error(notify, f"separation failed: {exc}")
            manifest["stemStats"] = stats
        else:
            device = "cache"

        manifest["stemModel"] = model
        manifest["stems"] = {n: stem_key(model, n) for n in names}
        harmony = manifest.get("harmony") or {}
        if harmony.get("source") != "stems" or harmony.get("model") != model:
            # The chords as the harmonic stems have them, without drums and voice.
            try:
                mix = harmonic_mix(self._store, scope, manifest)
                if mix is not None:
                    manifest["harmony"] = {**read_harmony(mix, SAMPLE_RATE, manifest["grid"]), "source": "stems", "model": model}
            except ImportError:
                pass
        self._store.save_json(scope, job_id, MANIFEST_KEY, manifest)

        stats = manifest.get("stemStats", {})
        self._report = {
            "jobId": job_id,
            "lastDevice": device,
            "elapsedSec": round(time.monotonic() - started, 2),
            "stems": [{"stem": n, **stats.get(n, {})} for n in names],
            "key": manifest.get("harmony", {}).get("key", ""),
            "chordsSummary": ma.summarise_chords(manifest.get("harmony", {}).get("chordsByBar", [])),
            "error": "",
        }
        self._status = "idle"
        notify({"status": "idle", **self._report})
        return manifest

    # ── Internals ─────────────────────────────────────────────────────────────

    def _stem_names(self) -> list[str]:
        if self._model_name == "htdemucs_6s":
            return ["drums", "bass", "other", "vocals", "guitar", "piano"]
        return ["drums", "bass", "other", "vocals"]

    def _ensure_model(self, notify: NotifyCallback) -> Any:
        if self._model is not None and self._loaded == self._model_name:
            return self._model
        from demucs.pretrained import get_model

        self._set_status(notify, "loading", detail=f"loading Demucs '{self._model_name}' (downloads on first use)")
        self._model = get_model(self._model_name)
        self._model.eval()
        self._loaded = self._model_name
        return self._model

    def _separate(
        self, scope: str, job_id: str, manifest: dict[str, Any], notify: NotifyCallback
    ) -> tuple[dict[str, Any], str]:
        import numpy as np
        import soxr
        import torch
        from demucs.apply import apply_model

        model = self._ensure_model(notify)
        audio, sr = self._store.load_audio(scope, job_id, manifest.get("sourceAudio", "source.wav"))
        frames = audio.shape[0]
        model_rate = int(model.samplerate)
        mix = soxr.resample(audio, sr, model_rate) if sr != model_rate else audio
        wav = torch.from_numpy(np.ascontiguousarray(mix.T, dtype=np.float32))
        ref = wav.mean(0)
        mean, std = float(ref.mean()), float(ref.std()) or 1.0
        wav = (wav - mean) / std

        device = pick_device(self._device)
        self._set_status(notify, "separating", detail=f"{self._model_name} on {device}")
        try:
            with torch.no_grad():
                sources = apply_model(model, wav[None], device=device, shifts=1, split=True, overlap=0.25, progress=False)[0]
        except Exception:
            if device == "cpu":
                raise
            notify({"status": "separating", "detail": f"{device} failed; separating on the CPU"})
            device = "cpu"
            with torch.no_grad():
                sources = apply_model(model, wav[None], device="cpu", shifts=1, split=True, overlap=0.25, progress=False)[0]
        sources = (sources * std + mean).cpu().numpy()

        stats: dict[str, Any] = {}
        for index, name in enumerate(model.sources):
            stem = np.ascontiguousarray(sources[index].T, dtype=np.float32)
            if model_rate != SAMPLE_RATE:
                stem = soxr.resample(stem, model_rate, SAMPLE_RATE)
            # Exactly the source's length, so a slice of a stem and a slice of
            # the source at one grid position are the same moment.
            if stem.shape[0] < frames:
                stem = np.pad(stem, ((0, frames - stem.shape[0]), (0, 0)))
            stem = stem[:frames]
            self._store.save_audio(scope, job_id, stem_key(self._model_name, name), stem, SAMPLE_RATE)
            stats[name] = stem_stats(stem)
        return stats, device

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
        self._report = {**self._report, "error": message}
        notify({"status": "error", "error": message})
        return None
