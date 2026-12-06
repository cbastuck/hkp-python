from __future__ import annotations

# Service Documentation
# Service ID: beatbloc-pack
# Service Name: BeatBloc Pack
# Runtime: hkp-python
# Modes: none
# Key Config: pieceName, loopMode (auto|off|region|intro), loopStartBar, loopEndBar
#             (-1 = the suggested loop), sampleFormat (float32|pcm16),
#             silenceDb (a clip quieter than this is left out)
# IO: in=JobManifest | {jobId} | {input: JobManifest, results: [LaneSpec, …]}
#     -> out=BinaryData (a BeatBloc v2 .beatbloc ZIP)
# Arrays: `results` is one LaneSpec (or null) per track, in track order
# Binary: produces the .beatbloc bytes
# MixedData: not supported
#
# Writes a job as a BeatBloc piece: `piece.json` plus `sounds/*.wav` in a ZIP,
# the v2 format of BeatBloc's FORMAT.md, loadable in BeatBloc web, desktop and
# iOS.
#
# **The piece follows the job's sections.** The root box `song` plays one box
# per section in order; each section box has one lane per part — a stem, or
# what a Tracks branch made of one — holding that part for that section.
#
# **Every audio clip is cut to play at 1.0×.** BeatBloc stretches an audio item
# like tape to fill its beats, so a clip is cut at the grid's exact sample
# positions to exactly `round(beats × secondsPerBeat × sampleRate)` frames and
# its sound records `sourceBpm` — a clip a few samples long or short plays out
# of tune. Clips get 1.5 ms fades so a loop point does not click.
#
# **Re-packing is cheap.** Nothing here separates or analyses: given only a
# `{jobId}` — a Hold replaying the job — it reads the job's manifest and stems
# from the music store, so changing the loop or the piece name and packing
# again takes a moment.
#
# Format invariants kept by construction: each non-root box is used once,
# unlinked; lanes with mix settings are named; sound files match
# `sounds/<id>.wav`; steps are written in v2's sparse form.

import io
import json
import re
import zipfile
from typing import Any

from .. import music_analysis as ma
from ..music_dsp import cut
from ..data import BinaryData
from ..music_store import JobStore, JobStoreError, as_int, encode_wav_float32, scope_of
from ..types import JsonRecord, NotifyCallback, RuntimeHost, ServiceConfiguration, ServiceRegistryEntry
from .audio_analyze import _asks_again, default_store, load_manifest

BEATBLOC_PACK_DESCRIPTOR = ServiceRegistryEntry(
    service_id="beatbloc-pack",
    service_name="BeatBloc Pack",
)

_LOOP_MODES = ("auto", "off", "region", "intro")
_SAMPLE_FORMATS = ("float32", "pcm16")
_BOX_COLORS = ["blue", "green", "purple", "yellow", "teal", "pink", "indigo", "red"]
# Sound colours as BeatBloc's own demo pieces give them, one per role.
_ROLE_COLORS = {
    "drums": "#3d8fd9",
    "bass": "#8a6be0",
    "other": "#e8a33d",
    "lead": "#e8a33d",
    "chords": "#3dae8c",
    "vocals": "#e0559b",
    "guitar": "#d9603b",
    "piano": "#e8a33d",
}
_FADE_SEC = 0.0015


def slug(text: str, fallback: str = "part") -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", text.strip().lower()).strip("-")
    return s or fallback


def encode_wav_pcm16(audio: Any, sample_rate: int) -> bytes:
    import struct

    import numpy as np

    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, None]
    channels = data.shape[1]
    ints = np.clip(np.round(data * 32767.0), -32768, 32767).astype("<i2")
    payload = ints.tobytes()
    rate = int(round(sample_rate))
    header = b"RIFF" + struct.pack("<I", 36 + len(payload)) + b"WAVE"
    header += b"fmt " + struct.pack("<IHHIIHH", 16, 1, channels, rate, rate * channels * 2, channels * 2, 16)
    header += b"data" + struct.pack("<I", len(payload))
    return header + payload


def fade(clip: Any, sample_rate: int, seconds: float = _FADE_SEC) -> Any:
    import numpy as np

    n = min(int(seconds * sample_rate), clip.shape[0] // 2)
    if n > 0:
        ramp = np.sin(np.linspace(0, np.pi / 2, n, dtype=np.float32)) ** 2
        clip[:n] *= ramp[:, None]
        clip[-n:] *= ramp[::-1, None]
    return clip


def level_db(clip: Any) -> float:
    import numpy as np

    rms = float(np.sqrt(np.mean(np.square(clip, dtype=np.float64)))) if clip.size else 0.0
    return 20 * float(np.log10(max(rms, 1e-9)))


def rest(beats: int) -> dict[str, Any]:
    """Silence for ``beats`` in a lane of clips: an empty step row lasts its
    length and plays nothing."""
    return {"kind": "steps", "device": {"kind": "sampler", "soundId": "kick"}, "steps": {"length": int(beats)}}


def sparse_steps(hits: list[dict[str, Any]], start_beat: int, length: int) -> dict[str, Any]:
    """v2's sparse steps: `on` where every hit is at full velocity, `at` with
    each hit's velocity otherwise."""
    rel = sorted({h["beat"] - start_beat: h.get("velocity", 1.0) for h in hits}.items())
    if all(v >= 0.95 for _, v in rel):
        return {"length": length, "on": [b for b, _ in rel]}
    return {"length": length, "at": {str(b): ({} if v >= 0.95 else {"velocity": round(v, 2)}) for b, v in rel}}


def flatten_results(results: list[Any]) -> list[dict[str, Any]]:
    """A Tracks reducer's answers as lane specs: a track may answer one, a
    list (one stem, several lanes), or nothing (a hole Tracks keeps)."""
    specs: list[dict[str, Any]] = []
    for r in results:
        if isinstance(r, dict) and r.get("representation"):
            specs.append(r)
        elif isinstance(r, list):
            specs.extend(x for x in r if isinstance(x, dict) and x.get("representation"))
    return specs


def stem_lane_specs(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Phase 1's parts: every stem as one continuous audio lane."""
    specs = []
    for stem, key in (manifest.get("stems") or {}).items():
        specs.append(
            {
                "role": stem,
                "name": stem.capitalize(),
                "color": _ROLE_COLORS.get(stem, "#9aa0a6"),
                "representation": "audio",
                "confidence": 1.0,
                "source": key,
                "warnings": [],
            }
        )
    return specs


class BeatblocPackService:
    service_id = BEATBLOC_PACK_DESCRIPTOR.service_id
    service_name = BEATBLOC_PACK_DESCRIPTOR.service_name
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
        self._piece_name = ""
        self._loop_mode = "auto"
        self._loop_start_bar = -1
        self._loop_end_bar = -1
        self._sample_format = "float32"
        self._silence_db = -55.0
        self._status = "idle"
        self._report: JsonRecord = {}
        #: The job this ran on last, for a facade asking it to run again with
        #: nothing to say ({}): another model, another loop.
        self._last_job = ""
        if config.state:
            self.configure(config.state)

    def configure(self, config: JsonRecord) -> JsonRecord:
        if isinstance(config.get("pieceName"), str):
            self._piece_name = config["pieceName"].strip()
        if config.get("loopMode") in _LOOP_MODES:
            self._loop_mode = config["loopMode"]
        for key, attr in (("loopStartBar", "_loop_start_bar"), ("loopEndBar", "_loop_end_bar")):
            value = as_int(config.get(key))
            if value is not None:
                setattr(self, attr, max(-1, value))
        if config.get("sampleFormat") in _SAMPLE_FORMATS:
            self._sample_format = config["sampleFormat"]
        silence = config.get("silenceDb")
        if isinstance(silence, (int, float)) and not isinstance(silence, bool):
            self._silence_db = float(silence)
        return self.get_state()

    def get_state(self) -> JsonRecord:
        return {
            "pieceName": self._piece_name,
            "loopMode": self._loop_mode,
            "loopStartBar": self._loop_start_bar,
            "loopEndBar": self._loop_end_bar,
            "sampleFormat": self._sample_format,
            "silenceDb": self._silence_db,
            "status": self._status,
            **self._report,
        }

    def set_host(self, host: RuntimeHost) -> None:
        self._host = host

    def destroy(self) -> None:
        pass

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
        if not manifest.get("stems") and not (isinstance(input, dict) and input.get("results")):
            return self._error(notify, "the job has no stems yet — run stem-separate before beatbloc-pack")

        self._last_job = manifest["jobId"]
        results = input.get("results") if isinstance(input, dict) and "results" in input else None
        specs = flatten_results(results) if isinstance(results, list) else stem_lane_specs(manifest)
        if not specs:
            return self._error(notify, "no lanes to pack — every track came back empty")

        self._status = "packing"
        notify({"status": "packing"})
        try:
            import numpy  # noqa: F401

            piece, files, report = self.build(scope, manifest, specs)
        except (JobStoreError, ValueError) as exc:
            return self._error(notify, str(exc))
        data = self.zip(piece, files)

        bars = piece["library"]["boxes"]["song"]
        self._report = {
            "jobId": manifest["jobId"],
            "pieceName": piece["library"]["boxes"]["song"]["name"],
            "bpm": piece["bpm"],
            "bars": manifest["grid"]["totalBars"],
            "boxesCount": len(piece["library"]["boxes"]) - 1,
            "loop": piece.get("loop"),
            "lanesReport": report["lanes"],
            "zipBytes": len(data),
            "zipSize": f"{len(data) / 1_000_000:.1f} MB",
            "filename": f"{slug(bars['name'], 'piece')}.beatbloc",
            "warnings": report["warnings"],
            "error": "",
        }
        self._status = "idle"
        notify({"status": "idle", **self._report})
        return BinaryData(data)

    # ── Building the piece ────────────────────────────────────────────────────

    def build(
        self, scope: str, manifest: dict[str, Any], specs: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, bytes], dict[str, Any]]:
        """The piece's JSON and its sound files, from a job and its parts."""
        grid = manifest["grid"]
        bpm = int(grid["bpm"])
        spb = ma.seconds_per_beat(bpm)
        grid_start = float(grid["gridStartSec"])
        total_bars = int(grid["totalBars"])
        sections = manifest["structure"]["sections"] or [
            {"name": "Song", "startBar": 0, "endBar": total_bars, "motifId": "A"}
        ]

        sounds: dict[str, Any] = {}
        files: dict[str, bytes] = {}
        boxes: dict[str, Any] = {}
        warnings: list[str] = list(manifest.get("warnings", []))
        lane_rows: dict[str, dict[str, Any]] = {}
        audio_cache: dict[str, tuple[Any, int]] = {}

        def audio_of(key: str) -> tuple[Any, int]:
            if key not in audio_cache:
                audio_cache[key] = self._store.load_audio(scope, manifest["jobId"], key)
            return audio_cache[key]

        motif_colors: dict[str, str] = {}
        song_items = []
        used_ids: set[str] = {"song"}
        for index, section in enumerate(sections):
            box_id = slug(section["name"], f"section-{index + 1}")
            while box_id in used_ids:
                box_id = f"{box_id}-{index + 1}"
            used_ids.add(box_id)
            start_beat = section["startBar"] * ma.BEATS_PER_BAR
            beats = (section["endBar"] - section["startBar"]) * ma.BEATS_PER_BAR
            motif = section.get("motifId", "A")
            color = motif_colors.setdefault(motif, _BOX_COLORS[len(motif_colors) % len(_BOX_COLORS)])

            lanes = []
            for spec in specs:
                row = lane_rows.setdefault(
                    spec["name"],
                    {
                        "lane": spec["name"],
                        "mode": spec.get("representation", "audio"),
                        "confidence": spec.get("confidence", 1.0),
                        "items": 0,
                        "warnings": "; ".join(spec.get("warnings", [])),
                    },
                )
                lane = self._section_lane(
                    spec, box_id, start_beat, beats, bpm, spb, grid_start, audio_of, sounds, files
                )
                if lane is not None:
                    lanes.append(lane)
                    row["items"] += len(lane["items"])
            boxes[box_id] = {"id": box_id, "name": section["name"], "color": color, "beats": beats, "lanes": lanes}
            song_items.append({"kind": "box", "boxId": box_id})

        name = self._piece_name or manifest.get("title") or "Reconstruction"
        boxes["song"] = {"id": "song", "name": name, "lanes": [{"name": "", "items": song_items}]}
        piece: dict[str, Any] = {
            "format": "graph",
            "version": 2,
            "bpm": bpm,
            "library": {"rootId": "song", "meter": {"beats": 4, "unit": 4}, "boxes": boxes},
            "sounds": sounds,
        }
        loop = self._loop(manifest, total_bars)
        if loop:
            piece["loop"] = loop
        for row in lane_rows.values():
            if row["items"] == 0:
                warnings.append(f"{row['lane']} is silent throughout and was left out")
        return piece, files, {"lanes": list(lane_rows.values()), "warnings": warnings}

    def _section_lane(
        self,
        spec: dict[str, Any],
        box_id: str,
        start_beat: int,
        beats: int,
        bpm: int,
        spb: float,
        grid_start: float,
        audio_of: Any,
        sounds: dict[str, Any],
        files: dict[str, bytes],
    ) -> dict[str, Any] | None:
        """One part's lane in one section box, or None where it has nothing."""
        representation = spec.get("representation", "audio")
        end_beat = start_beat + beats
        events = spec.get("events") or {}
        if representation == "audio" and spec.get("source"):
            items = self._stem_items(spec, box_id, start_beat, beats, bpm, spb, grid_start, audio_of, sounds, files)
        elif representation == "audio":
            items = self._clip_items(spec, box_id, start_beat, end_beat, bpm, spb, audio_of, sounds, files)
        elif representation == "steps":
            hits = [h for h in events.get("hits", []) if start_beat <= h["beat"] < end_beat]
            if not hits:
                return None
            sound_id = self._register(spec, audio_of, sounds, files)
            items = [{"kind": "steps", "device": {"kind": "sampler", "soundId": sound_id}, "steps": sparse_steps(hits, start_beat, beats)}]
        elif representation == "notes":
            notes = [
                {"beat": n["beat"] - start_beat, "pitch": int(n["pitch"]), "beats": min(n["beats"], end_beat - n["beat"])}
                for n in events.get("notes", [])
                if start_beat <= n["beat"] < end_beat
            ]
            if not notes:
                return None
            sound_id = self._register(spec, audio_of, sounds, files)
            root = int(spec["sound"]["root"])
            items = [
                {
                    "kind": "notes",
                    "instrument": {"kind": "sampler", "soundId": sound_id, "root": root},
                    "beats": beats,
                    "notes": notes,
                }
            ]
        else:
            raise ValueError(f"{spec.get('name', 'a lane')}: unknown representation {representation!r}")
        if not items:
            return None

        lane: dict[str, Any] = {"name": spec.get("name") or spec.get("role", "Part"), "items": items}
        if spec.get("volumeDb"):
            lane["volume"] = max(-60.0, min(6.0, float(spec["volumeDb"])))
        reverb = float(spec.get("reverbAmount") or 0.0)
        if reverb > 0:
            lane["effects"] = [
                {
                    "effect": "reverb",
                    "glide": False,
                    "steps": {"length": beats, "at": {"0": {"amount": round(min(1.0, reverb), 3), "size": 0.6, "tone": 0.55}}},
                }
            ]
        return lane

    def _stem_items(self, spec, box_id, start_beat, beats, bpm, spb, grid_start, audio_of, sounds, files) -> list[dict[str, Any]]:
        """A stem for one section: one clip, cut on the grid."""
        audio, sr = audio_of(spec["source"])
        clip = cut(audio, sr, grid_start + start_beat * spb, ma.clip_frames(beats, bpm, sr))
        if level_db(clip) < self._silence_db:
            return []
        sound_id = f"{box_id}-{slug(spec.get('name') or spec['role'])}"
        self._write_clip(sound_id, spec, fade(clip, sr), sr, bpm, sounds, files)
        return [{"kind": "audio", "soundId": sound_id, "beats": beats}]

    def _clip_items(self, spec, box_id, start_beat, end_beat, bpm, spb, audio_of, sounds, files) -> list[dict[str, Any]]:
        """Clips placed in time — phrases — for one section: each clip, or the
        part of it inside the section, with rests between."""
        items: list[dict[str, Any]] = []
        cursor = start_beat
        name = slug(spec.get("name") or spec["role"])
        for index, clip in enumerate(sorted(spec["events"].get("clips", []), key=lambda c: c["startBeat"])):
            a = max(clip["startBeat"], start_beat)
            e = min(clip["startBeat"] + clip["beats"], end_beat)
            if e <= a:
                continue
            if a > cursor:
                items.append(rest(a - cursor))
            audio, sr = audio_of(clip["audioKey"])
            if a == clip["startBeat"] and e == clip["startBeat"] + clip["beats"]:
                sound_id = f"{name}-{index + 1}"
                part = audio
            else:
                sound_id = f"{box_id}-{name}-{index + 1}"
                part = cut(audio, sr, (a - clip["startBeat"]) * spb, ma.clip_frames(e - a, bpm, sr))
                part = fade(part, sr)
            self._write_clip(sound_id, spec, part, sr, bpm, sounds, files)
            items.append({"kind": "audio", "soundId": sound_id, "beats": e - a})
            cursor = e
        return items

    def _write_clip(self, sound_id: str, spec: dict[str, Any], clip: Any, sr: int, bpm: int, sounds: dict[str, Any], files: dict[str, bytes]) -> None:
        encode = encode_wav_pcm16 if self._sample_format == "pcm16" else encode_wav_float32
        files[f"sounds/{sound_id}.wav"] = encode(clip, sr)
        sounds[sound_id] = {
            "name": f"{spec.get('name') or spec['role']} · {sound_id}",
            "color": spec.get("color", _ROLE_COLORS.get(spec["role"], "#9aa0a6")),
            "file": f"sounds/{sound_id}.wav",
            "sourceBpm": bpm,
            "tags": [spec["role"], "stem"],
        }

    def _register(self, spec: dict[str, Any], audio_of: Any, sounds: dict[str, Any], files: dict[str, bytes]) -> str:
        """The sound a steps or notes lane plays — a one-shot or an instrument
        sample, played at its own speed — written once however many boxes use it."""
        sound = spec["sound"]
        sound_id = slug(sound["soundId"], "sound")
        if sound_id not in sounds:
            audio, sr = audio_of(sound["audioKey"])
            encode = encode_wav_pcm16 if self._sample_format == "pcm16" else encode_wav_float32
            files[f"sounds/{sound_id}.wav"] = encode(audio, sr)
            entry: dict[str, Any] = {
                "name": spec.get("name") or sound_id,
                "color": spec.get("color", _ROLE_COLORS.get(spec["role"], "#9aa0a6")),
                "file": f"sounds/{sound_id}.wav",
                "tags": list(sound.get("tags", [spec["role"]])),
            }
            if "root" in sound:
                entry["root"] = int(sound["root"])
            sounds[sound_id] = entry
        return sound_id

    def _loop(self, manifest: dict[str, Any], total_bars: int) -> dict[str, Any] | None:
        suggested = manifest["structure"].get("suggestedLoop") or {}
        total = total_bars * ma.BEATS_PER_BAR
        start = self._loop_start_bar * ma.BEATS_PER_BAR if self._loop_start_bar >= 0 else suggested.get("start")
        end = self._loop_end_bar * ma.BEATS_PER_BAR if self._loop_end_bar >= 0 else suggested.get("end")
        if start is None or end is None:
            return None
        start, end = max(0, int(start)), min(total, int(end))
        if end <= start:
            return None
        loop: dict[str, Any] = {"start": start, "end": end}
        mode = self._loop_mode
        if mode == "auto":
            mode = "intro" if start > 0 else "region"
        if mode == "intro" and start > 0:
            loop["intro"] = True
        elif mode == "off":
            loop["off"] = True
        return loop

    @staticmethod
    def zip(piece: dict[str, Any], files: dict[str, bytes]) -> bytes:
        """STORE, as BeatBloc writes it: WAV does not compress, and storing is
        instant. A fixed timestamp keeps the bytes the same for the same piece."""
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as z:
            info = zipfile.ZipInfo("piece.json", date_time=(1980, 1, 1, 0, 0, 0))
            z.writestr(info, json.dumps(piece, indent=2))
            for path in sorted(files):
                z.writestr(zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0)), files[path])
        return buffer.getvalue()

    def _error(self, notify: NotifyCallback, message: str) -> None:
        """Said, and the pipeline stops: passing anything on would let a Hold
        further down replay the job before this one."""
        self._status = "error"
        self._report = {**self._report, "error": message}
        notify({"status": "error", "error": message})
        return None
