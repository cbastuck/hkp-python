"""The music services: the job store, the musical reading, and the packer.

Everything here runs in the base install — numpy, no models: the store and
the analysis are pure, the packer is given a job made of synthetic stems, and
stem-separate is exercised on its cache. The real pipeline over a recording is
the last test, which runs only where the `music` extra is installed and the
recording it is measured against is present (it is a commercial track and is
never part of this repository): set HKP_MUSIC_FIXTURE, or keep BeatBloc's
checkout beside this one.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

from hkp import music_analysis as ma
from hkp.data import BinaryData
from hkp.music_store import (
    JobStore,
    JobStoreError,
    decode_wav,
    encode_wav_float32,
    job_id_for,
    scope_of,
)
from hkp.services.audio_analyze import MANIFEST_KEY, AudioAnalyzeService
from hkp.services.beatbloc_pack import BeatblocPackService, encode_wav_pcm16
from hkp.services.stem_separate import StemSeparateService, stem_key
from hkp.types import PersonRunActor, ProcessContext, ServiceConfiguration, SourceRunActor

SR = 48000
BPM = 163


def cfg(service_id: str, state: dict | None = None) -> ServiceConfiguration:
    return ServiceConfiguration(service_id=service_id, uuid=service_id, state=state)


class FakeHost:
    def __init__(self, context: ProcessContext | None = None) -> None:
        self.context = context

    def current_context(self):
        return self.context


def person(sub: str) -> ProcessContext:
    return ProcessContext(run_id="r", actor=PersonRunActor(kind="person", sub=sub, expires_at=0))


# ── The store ────────────────────────────────────────────────────────────────


def test_scope_is_the_person_or_local_and_refuses_unattended_runs():
    assert scope_of(person("alice")) == "person:alice"
    assert scope_of(ProcessContext(run_id="r", actor=SourceRunActor(kind="local"))) == "local"
    assert scope_of(None) == "local"
    with pytest.raises(JobStoreError):
        scope_of(ProcessContext(run_id="r", actor=SourceRunActor(kind="mount")))


@pytest.mark.parametrize("key", ["../x.wav", "/etc/x.wav", "a/../../x.wav", "a\\b.wav", "x.txt", "x", ""])
def test_store_refuses_keys_that_could_leave_the_job(tmp_path, key):
    store = JobStore(tmp_path)
    with pytest.raises(JobStoreError):
        store.path("local", "0" * 16, key)


@pytest.mark.parametrize("job", ["../../etc", "ABCDEF0123456789", "0" * 15, 7])
def test_store_refuses_job_ids_of_the_wrong_shape(tmp_path, job):
    with pytest.raises(JobStoreError):
        JobStore(tmp_path).job_dir("local", job)


def test_two_people_with_one_recording_do_not_share_a_job(tmp_path):
    store = JobStore(tmp_path)
    jid = job_id_for(b"same bytes")
    store.open_job("person:a", jid)
    store.save_json("person:a", jid, MANIFEST_KEY, {"jobId": jid})
    assert store.load_json("person:b", jid, MANIFEST_KEY) is None
    assert store.job_dir("person:a", jid) != store.job_dir("person:b", jid)


def test_store_evicts_the_least_recently_used_jobs_of_a_scope(tmp_path):
    store = JobStore(tmp_path, max_jobs_per_scope=2)
    ids = [job_id_for(bytes([i])) for i in range(3)]
    for i, jid in enumerate(ids):
        store.open_job("local", jid)
        os.utime(store.job_dir("local", jid) / ".last-used", (1000 + i, 1000 + i))
    store.open_job("local", ids[2])
    assert not store.has_job("local", ids[0])
    assert store.has_job("local", ids[1]) and store.has_job("local", ids[2])


def test_store_keeps_under_its_byte_budget(tmp_path):
    store = JobStore(tmp_path, max_bytes=SR * 2 * 4 + 10_000)
    a, b = job_id_for(b"a"), job_id_for(b"b")
    store.open_job("local", a)
    store.save_audio("local", a, "source.wav", np.zeros((SR, 2)), SR)
    os.utime(store.job_dir("local", a) / ".last-used", (1000, 1000))
    store.open_job("local", b)
    store.save_audio("local", b, "source.wav", np.zeros((SR, 2)), SR)
    store.open_job("local", b)
    assert not store.has_job("local", a)
    assert store.exists("local", b, "source.wav")


def test_float_wav_is_beatblocs_layout_and_round_trips():
    audio = np.stack([np.linspace(-1.5, 1.5, 100), np.zeros(100)], axis=1).astype(np.float32)
    raw = encode_wav_float32(audio, SR)
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
    assert int.from_bytes(raw[20:22], "little") == 3  # IEEE float
    assert len(raw) == 44 + 100 * 2 * 4
    back, rate = decode_wav(raw)
    assert rate == SR and np.array_equal(back, audio)  # unclipped past ±1


def test_pcm16_wav_decodes_close_to_its_source():
    audio = (np.sin(np.linspace(0, 20, 500))[:, None] * [0.5, -0.5]).astype(np.float32)
    back, _ = decode_wav(encode_wav_pcm16(audio, SR))
    assert np.max(np.abs(back - audio)) < 1e-4


# ── The musical reading ──────────────────────────────────────────────────────


def tracked_beats(bpm: float, start: float, count: int, frame: float = 0.02, spurious: float | None = None):
    """Beats as a tracker reports them: on a frame grid, maybe with one stray."""
    beats = np.round((start + np.arange(count) * 60.0 / bpm) / frame) * frame
    if spurious is not None:
        beats = np.concatenate([[spurious], beats])
    return beats


def test_tempo_survives_frame_quantised_beats_and_a_stray_one():
    beats = tracked_beats(BPM, 3.9, 100, spurious=2.74)
    downbeats = beats[1::4]
    assert round(ma.estimate_bpm(beats, downbeats)) == BPM
    # Beats alone, the frame bias pulls the median interval ~2% short; the
    # numbering from neighbours still finds the tempo.
    assert round(ma.estimate_bpm(beats)) == BPM


def test_grid_is_integer_tempo_with_exact_bar_lines():
    beats = tracked_beats(BPM, 0.5, 64)
    grid = ma.build_grid(beats, beats[::4], 25.0)
    bar = 240 / BPM
    assert grid["bpm"] == BPM
    assert grid["gridStartSec"] < 0  # 0.5 s pickup kept: the grid starts a bar early
    lines = np.asarray(grid["downbeatsSec"])
    assert np.allclose(np.diff(lines), bar, atol=1e-3)
    assert grid["totalBeats"] == grid["totalBars"] * 16


def test_grid_overrides_halve_double_and_shift_beat_one():
    beats = tracked_beats(81.5, 0.0, 40)
    # Half time sits on a rounding edge; doubling before rounding is exact.
    assert ma.build_grid(beats, beats[::4], 30.0)["bpm"] in (81, 82)
    assert ma.build_grid(beats, beats[::4], 30.0, bpm_multiplier=2.0)["bpm"] == 163
    assert ma.build_grid(beats, beats[::4], 30.0, bpm_override=120)["bpm"] == 120
    base = ma.build_grid(tracked_beats(BPM, 0.0, 64), tracked_beats(BPM, 0.0, 64)[::4], 20.0)
    shifted = ma.build_grid(
        tracked_beats(BPM, 0.0, 64), tracked_beats(BPM, 0.0, 64)[::4], 20.0, beat1_offset_beats=8
    )
    half_bar = 8 * ma.seconds_per_beat(BPM)
    delta = (shifted["gridStartSec"] - base["gridStartSec"]) % (240 / BPM)
    assert abs(delta - half_bar) < 0.03


def test_phase_moves_onto_the_attacks():
    bar = 240 / BPM
    times = np.arange(0, 20, 0.001)
    strength = np.zeros_like(times)
    for k in range(12):
        strength[int(round((k * bar + 0.012) * 1000))] = 1.0  # every attack 12 ms after the line
    assert abs(ma.refine_phase(0.0, bar, 12, times, strength) - 0.012) < 0.002


def test_clip_frames_is_the_tape_stretch_identity():
    # 128 beats at 163 BPM is 11.7791 s; at 48 kHz exactly this many frames.
    assert ma.clip_frames(128, 163, SR) == round(128 * 60 / (163 * 4) * SR) == 565399


def chroma_of(*names: str) -> np.ndarray:
    v = np.zeros(12)
    for n in names:
        v[ma.NOTE_NAMES.index(n)] = 1.0
    return v


def test_chords_follow_the_bars_and_ignore_a_passing_tone():
    g, d, am, f = chroma_of("G", "B", "D"), chroma_of("D", "F#", "A"), chroma_of("A", "C", "E"), chroma_of("F", "A", "C")
    passing = g + 0.4 * chroma_of("E")
    bars = [g, passing, d, d, am, am, f, f]
    assert ma.chords_by_bar(np.array(bars)) == ["G", "G", "D", "D", "Am", "Am", "F", "F"]
    assert ma.summarise_chords(["G", "G", "D", "Am"]) == "G×2 D Am"


def test_key_of_a_g_major_progression():
    total = sum(chroma_of(*c) for c in [("G", "B", "D"), ("C", "E", "G"), ("D", "F#", "A"), ("G", "B", "D")])
    assert ma.estimate_key(total) == "G major"


def motif_bars(pattern: str, rng: np.random.Generator) -> np.ndarray:
    """One feature row per bar; each letter is a distinct 8-bar motif."""
    library = {c: rng.normal(size=(8, 10)) for c in set(pattern)}
    return np.concatenate([library[c] + rng.normal(scale=0.05, size=(8, 10)) for c in pattern])


def test_a_looped_progression_is_cut_into_its_repeats():
    rng = np.random.default_rng(1)
    intro = rng.normal(size=(5, 10))
    feats = np.concatenate([intro, motif_bars("HH", rng), rng.normal(size=(1, 10))])
    # A span the novelty curve could not split: 5..22.
    bounds = ma.split_repeats(feats, [0, 5, 22])
    assert bounds == [0, 5, 13, 21, 22]
    sections = ma.label_sections(feats, bounds)
    assert sections[1]["motifId"] == sections[2]["motifId"] != sections[0]["motifId"]
    assert [s["name"] for s in sections][1:3] == [f"Section {sections[1]['motifId']} 1", f"Section {sections[1]['motifId']} 2"]
    assert ma.suggest_loop(sections) == {"start": 5 * 16, "end": 13 * 16, "intro": True}


# ── The packer, on a synthetic job ───────────────────────────────────────────


def make_job(store: JobStore, scope: str = "local", bars: int = 6, grid_start: float = 0.0) -> str:
    jid = job_id_for(b"synthetic job")
    store.open_job(scope, jid)
    seconds = bars * 240 / BPM + 1.0
    t = np.arange(int(seconds * SR)) / SR
    stems = {
        "drums": np.sign(np.sin(2 * np.pi * (BPM / 60) * t)) * 0.3,
        "bass": np.sin(2 * np.pi * 55 * t) * 0.4,
        "other": np.sin(2 * np.pi * 440 * t) * 0.2,
        "vocals": np.zeros_like(t),  # silent: left out of the piece
    }
    keys = {}
    for name, mono in stems.items():
        keys[name] = stem_key("htdemucs_ft", name)
        store.save_audio(scope, jid, keys[name], np.stack([mono, mono], axis=1), SR)
    manifest = {
        "jobId": jid,
        "title": "Synthetic",
        "sampleRate": SR,
        "channels": 2,
        "durationSec": seconds,
        "sourceAudio": "source.wav",
        "grid": {"bpm": BPM, "gridStartSec": grid_start, "totalBars": bars, "totalBeats": bars * 16},
        "harmony": {"key": "", "chordsByBar": []},
        "structure": {
            "sections": [
                {"name": "Intro", "startBar": 0, "endBar": 2, "motifId": "A"},
                {"name": "Section B 1", "startBar": 2, "endBar": 4, "motifId": "B"},
                {"name": "Section B 2", "startBar": 4, "endBar": 6, "motifId": "B"},
            ],
            "suggestedLoop": {"start": 32, "end": 64, "intro": True},
        },
        "stems": keys,
        "stemModel": "htdemucs_ft",
        "stemStats": {},
    }
    store.save_json(scope, jid, MANIFEST_KEY, manifest)
    return jid


def unpack(data: bytes) -> tuple[dict, dict[str, bytes]]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        piece = json.loads(z.read("piece.json"))
        files = {n: z.read(n) for n in z.namelist() if n != "piece.json"}
    return piece, files


def test_pack_writes_a_v2_piece_with_one_box_per_section(tmp_path):
    store = JobStore(tmp_path)
    jid = make_job(store)
    out = BeatblocPackService(cfg("beatbloc-pack"), store=store).process({"jobId": jid}, lambda _: None)
    assert isinstance(out, BinaryData)
    piece, files = unpack(out.data)

    assert piece["format"] == "graph" and piece["version"] == 2 and piece["bpm"] == BPM
    boxes = piece["library"]["boxes"]
    song = boxes[piece["library"]["rootId"]]
    used = [i["boxId"] for lane in song["lanes"] for i in lane["items"]]
    assert used == ["intro", "section-b-1", "section-b-2"]
    # Linked-box invariant: every box used once, unlinked.
    assert all("linked" not in i for lane in song["lanes"] for i in lane["items"])
    assert piece["loop"] == {"start": 32, "end": 64, "intro": True}

    for box_id in used:
        box = boxes[box_id]
        assert box["color"] in {"blue", "green", "purple", "yellow", "teal", "pink", "indigo", "red", "white"}
        names = [lane["name"] for lane in box["lanes"]]
        assert names == ["Drums", "Bass", "Other"]  # silent vocals left out
        for lane in box["lanes"]:
            (item,) = lane["items"]
            sound = piece["sounds"][item["soundId"]]
            assert re.match(r"^sounds/[A-Za-z0-9._-]+\.wav$", sound["file"])
            assert sound["sourceBpm"] == BPM
            audio, rate = decode_wav(files[sound["file"]])
            # Tape-stretch rule: exactly the clip's length at the piece's tempo.
            assert audio.shape[0] == ma.clip_frames(item["beats"], BPM, rate)


def test_clips_are_cut_at_the_grid_and_pad_a_pickup_with_silence(tmp_path):
    store = JobStore(tmp_path)
    jid = make_job(store, grid_start=-0.25)
    service = BeatblocPackService(cfg("beatbloc-pack", {"silenceDb": -200}), store=store)
    piece, files = unpack(service.process({"jobId": jid}, lambda _: None).data)
    intro_bass = decode_wav(files["sounds/intro-bass.wav"])[0][:, 0]
    assert np.all(intro_bass[: int(0.24 * SR)] == 0)  # before the recording: silence
    source, _ = store.load_audio("local", jid, stem_key("htdemucs_ft", "bass"))
    start = int(round((2 * 240 / BPM - 0.25) * SR))
    b1 = decode_wav(files["sounds/section-b-1-bass.wav"])[0][:, 0]
    mid = slice(1000, 2000)  # away from the fades
    assert np.allclose(b1[mid], source[start + 1000 : start + 2000, 0], atol=1e-6)


@pytest.mark.parametrize(
    "state, loop",
    [
        ({"loopMode": "off"}, {"start": 32, "end": 64, "off": True}),
        ({"loopMode": "region"}, {"start": 32, "end": 64}),
        ({"loopMode": "intro", "loopStartBar": 4, "loopEndBar": 6}, {"start": 64, "end": 96, "intro": True}),
        ({"loopStartBar": 0, "loopEndBar": 2}, {"start": 0, "end": 32}),
        ({"loopStartBar": 3, "loopEndBar": 99}, {"start": 48, "end": 96, "intro": True}),
    ],
)
def test_loop_modes(tmp_path, state, loop):
    store = JobStore(tmp_path)
    jid = make_job(store)
    piece, _ = unpack(BeatblocPackService(cfg("beatbloc-pack", state), store=store).process({"jobId": jid}, lambda _: None).data)
    assert piece["loop"] == loop


def test_pack_names_the_piece_and_reports_what_it_made(tmp_path):
    store = JobStore(tmp_path)
    jid = make_job(store)
    service = BeatblocPackService(cfg("beatbloc-pack", {"pieceName": "My Remix"}), store=store)
    seen = []
    piece, _ = unpack(service.process({"jobId": jid}, seen.append).data)
    assert piece["library"]["boxes"]["song"]["name"] == "My Remix"
    state = service.get_state()
    assert state["filename"] == "my-remix.beatbloc"
    assert state["boxesCount"] == 3
    assert [r["lane"] for r in state["lanesReport"]] == ["Drums", "Bass", "Other", "Vocals"]
    assert any("Vocals is silent" in w for w in state["warnings"])
    assert seen[-1]["status"] == "idle"


def test_pack_is_deterministic_and_replays_from_a_job_id(tmp_path):
    store = JobStore(tmp_path)
    jid = make_job(store)
    service = BeatblocPackService(cfg("beatbloc-pack"), store=store)
    manifest = store.load_json("local", jid, MANIFEST_KEY)
    assert service.process(manifest, lambda _: None).data == service.process({"jobId": jid}, lambda _: None).data


def test_pack_reads_the_job_of_the_person_running_it(tmp_path):
    store = JobStore(tmp_path)
    jid = make_job(store, scope="person:alice")
    service = BeatblocPackService(cfg("beatbloc-pack"), store=store)
    service.set_host(FakeHost(person("bob")))
    assert service.process({"jobId": jid}, lambda _: None) is None  # bob has no such job
    service.set_host(FakeHost(person("alice")))
    assert isinstance(service.process({"jobId": jid}, lambda _: None), BinaryData)


def test_pack_without_stems_says_what_is_missing(tmp_path):
    store = JobStore(tmp_path)
    jid = make_job(store)
    manifest = store.load_json("local", jid, MANIFEST_KEY)
    del manifest["stems"]
    store.save_json("local", jid, MANIFEST_KEY, manifest)
    service = BeatblocPackService(cfg("beatbloc-pack"), store=store)
    seen = []
    # Stops rather than passing an error on: a Hold further down would replay
    # the job before this one.
    assert service.process({"jobId": jid}, seen.append) is None
    assert "stem-separate" in service.get_state()["error"]
    assert seen[-1]["status"] == "error"


def test_pack_and_separate_run_again_on_their_last_job(tmp_path):
    store = JobStore(tmp_path)
    jid = make_job(store)
    pack = BeatblocPackService(cfg("beatbloc-pack"), store=store)
    assert pack.process({}, lambda _: None) is None  # no job yet
    pack.process({"jobId": jid}, lambda _: None)
    pack.configure({"loopMode": "off"})
    piece, _ = unpack(pack.process({}, lambda _: None).data)
    assert piece["loop"]["off"] is True
    separate = StemSeparateService(cfg("stem-separate"), store=store)
    separate.process({"jobId": jid}, lambda _: None)
    assert separate.process({}, lambda _: None)["jobId"] == jid


def test_pack_stops_on_anything_that_is_not_a_job(tmp_path):
    service = BeatblocPackService(cfg("beatbloc-pack"), store=JobStore(tmp_path))
    assert service.process({"error": "upstream failed"}, lambda _: None) is None
    assert service.process(None, lambda _: None) is None


# ── stem-separate and audio-analyze without the models ───────────────────────


def test_stem_separate_reuses_stems_it_already_made(tmp_path):
    store = JobStore(tmp_path)
    jid = make_job(store)
    service = StemSeparateService(cfg("stem-separate"), store=store)
    seen = []
    out = service.process({"jobId": jid}, seen.append)  # no torch needed on a hit
    assert out["stems"]["drums"] == "stems/htdemucs_ft/drums.wav"
    assert service.get_state()["lastDevice"] == "cache"
    assert seen[-1]["status"] == "idle"


def test_analyze_with_nothing_dropped_does_nothing(tmp_path):
    service = AudioAnalyzeService(cfg("audio-analyze"), store=JobStore(tmp_path))
    out = service.process({}, lambda _: None)
    assert out is None or "error" in out  # without the music extra it says how to install it


def test_analyze_configure_clamps_what_it_is_given(tmp_path):
    service = AudioAnalyzeService(cfg("audio-analyze"), store=JobStore(tmp_path))
    state = service.configure({"bpmOverride": 999, "bpmMultiplier": 3, "beat1OffsetBeats": -4})
    assert state["bpmOverride"] == 240
    assert state["bpmMultiplier"] == 1.0
    assert state["beat1OffsetBeats"] == -4
    assert service.configure({"bpmOverride": 0})["bpmOverride"] == 0
    # What a facade text field sends.
    assert service.configure({"bpmOverride": "163", "beat1OffsetBeats": "8", "bpmMultiplier": "2"}) | {} == {
        **service.get_state(),
        "bpmOverride": 163,
        "beat1OffsetBeats": 8,
        "bpmMultiplier": 2.0,
    }
    assert service.configure({"bpmOverride": "fast"})["bpmOverride"] == 163
    pack = BeatblocPackService(cfg("beatbloc-pack"), store=JobStore(tmp_path))
    assert pack.configure({"loopStartBar": "4", "loopEndBar": ""})["loopStartBar"] == 4


# ── The real thing ───────────────────────────────────────────────────────────


def _fixture() -> Path | None:
    named = os.environ.get("HKP_MUSIC_FIXTURE")
    candidates = [Path(named)] if named else []
    candidates.append(Path.home() / "soundswipe" / "samples" / "FeelingSoReal-moby.wav")
    return next((p for p in candidates if p.is_file()), None)


def _music_installed() -> bool:
    try:
        import demucs  # noqa: F401
        import librosa  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not _music_installed() or _fixture() is None, reason="needs the music extra and the recording")
def test_pipeline_on_a_real_recording(tmp_path):
    store = JobStore(tmp_path)
    recording = BinaryData(_fixture().read_bytes())
    manifest = AudioAnalyzeService(cfg("audio-analyze"), store=store).process(recording, lambda _: None)
    assert manifest["grid"]["bpm"] == 163
    assert manifest["grid"]["gridErrorMs"] < 25
    manifest = StemSeparateService(cfg("stem-separate", {"model": "htdemucs"}), store=store).process(manifest, lambda _: None)
    assert manifest["harmony"]["source"] == "stems"
    results = [
        AudioTranscribeService(cfg(stem, {"stem": stem}), store=store).process(manifest, lambda _: None)
        for stem in ("drums", "bass", "other", "vocals")
    ]
    assert all(r is not None for r in results)
    out = BeatblocPackService(cfg("beatbloc-pack"), store=store).process(
        {"input": manifest, "results": results}, lambda _: None
    )
    piece, files = unpack(out.data)
    assert piece["bpm"] == 163 and files
    kinds = {i["kind"] for box in piece["library"]["boxes"].values() for lane in box["lanes"] for i in lane["items"]}
    assert {"notes", "audio"} <= kinds

    cli = Path.home() / "soundswipe" / "graph" / "scripts" / "beatbloc.mjs"
    if cli.is_file() and shutil.which("node"):
        target = tmp_path / "out.beatbloc"
        target.write_bytes(out.data)
        result = subprocess.run(["node", str(cli), "validate", "--strict", str(target)], capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr


# ── Transcription (Phase 2), on synthetic stems ──────────────────────────────

from hkp import music_dsp as dsp  # noqa: E402
from hkp.services.audio_transcribe import (  # noqa: E402
    POLY_HINT,
    AudioTranscribeService,
    Grid,
    bass_notes,
    chord_pitch_classes,
    clean_notes,
    drum_hits,
    phrase_bars,
    quantise_events,
)
from hkp.services.beatbloc_pack import flatten_results, sparse_steps  # noqa: E402

SPB = ma.seconds_per_beat(BPM)


def synthetic_grid(bars: int = 4) -> Grid:
    return Grid({"grid": {"bpm": BPM, "gridStartSec": 0.0, "totalBeats": bars * 16}})


def drum_stem(bars: int = 4) -> np.ndarray:
    """A kick on every quarter, a snare on 4 and 12, a hat on every eighth."""
    rng = np.random.default_rng(3)
    n = int((bars * 16 * SPB + 0.5) * SR)
    x = np.zeros(n)
    t = np.arange(int(0.12 * SR)) / SR
    kick = np.sin(2 * np.pi * 60 * t) * np.exp(-t * 30)
    snare = dsp.band(rng.normal(size=t.size), SR, 400, 3000) * np.exp(-t * 40) * 3
    hat = dsp.band(rng.normal(size=t.size), SR, 8000, 15000) * np.exp(-t * 90) * 3
    for bar in range(bars):
        for beat in range(16):
            at = int((bar * 16 + beat) * SPB * SR)
            if beat % 4 == 0:
                x[at : at + t.size] += kick
            if beat in (4, 12):
                x[at : at + t.size] += snare
            if beat % 2 == 0:
                x[at : at + t.size] += hat
    return np.stack([x, x], axis=1).astype(np.float32) * 0.5


def test_drums_land_on_their_sixteenths():
    found = drum_hits(drum_stem(), SR, synthetic_grid())
    kick = {h["beat"] % 16 for h in found["kick"]["hits"]}
    snare = {h["beat"] % 16 for h in found["snare"]["hits"]}
    hat = {h["beat"] % 16 for h in found["hat"]["hits"]}
    assert kick == {0, 4, 8, 12}
    assert snare == {4, 12}
    assert hat <= set(range(0, 16, 2)) and len(hat) >= 6
    assert found["kick"]["onGrid"] == 1.0 and found["kick"]["best"] is not None


def bass_stem(pitches: list[tuple[int, int]]) -> np.ndarray:
    """One sine note after another: (MIDI pitch, beats)."""
    parts = []
    for pitch, beats in pitches:
        t = np.arange(int(beats * SPB * SR)) / SR
        parts.append(np.sin(2 * np.pi * dsp.hz_of(pitch) * t) * 0.5)
    x = np.concatenate(parts + [np.zeros(SR // 2)])
    return np.stack([x, x], axis=1).astype(np.float32)


def test_a_bass_line_becomes_notes_at_its_pitches():
    notes, confidence = bass_notes(bass_stem([(31, 8), (38, 8), (36, 16)]), SR, synthetic_grid(2))
    assert [(n["pitch"], n["beat"]) for n in notes] == [(31, 0), (38, 8), (36, 16)]
    assert [n["beats"] for n in notes] == [8, 8, 16]
    assert confidence > 0.8


def test_polyphonic_events_are_quantised_and_overtones_dropped():
    grid = synthetic_grid()
    events = [
        (0.01, 8 * SPB, 55, 0.9, None),  # G3, two quarters
        (0.012, 8 * SPB, 67, 0.4, None),  # its octave, quieter: an overtone
        (4 * SPB + 0.005, 5 * SPB, 61, 0.1, None),  # C#, quiet, not in G: a ghost
        (4 * SPB, 5 * SPB, 59, 0.8, None),  # B, in G
    ]
    notes = quantise_events(events, grid)
    assert [(n["beat"], n["pitch"], n["beats"]) for n in notes] == [(0, 55, 8), (0, 67, 8), (4, 59, 1), (4, 61, 1)]
    kept = clean_notes(notes, ["G"] * 4, snap=True)
    assert [n["pitch"] for n in kept] == [55, 59]
    assert chord_pitch_classes("Am") == {9, 0, 4} and len(chord_pitch_classes("N")) == 12


def test_vocal_phrases_widen_to_whole_bars_and_keep_their_tails():
    bar = 16 * SPB
    x = np.zeros(int(6 * bar * SR))
    a, e = int(1.3 * bar * SR), int(2.95 * bar * SR)  # a phrase ending just before bar 3
    x[a:e] = np.sin(np.arange(e - a) / SR * 2 * np.pi * 220) * 0.3
    assert phrase_bars(np.stack([x, x], axis=1), SR, synthetic_grid(6)) == [(1, 4)]  # tail runs into bar 3


def drum_job(store: JobStore) -> str:
    jid = make_job(store, bars=4)
    store.save_audio("local", jid, stem_key("htdemucs_ft", "drums"), drum_stem(), SR)
    return jid


def test_transcribe_drums_answers_a_lane_per_drum_with_its_one_shot(tmp_path):
    store = JobStore(tmp_path)
    jid = drum_job(store)
    service = AudioTranscribeService(cfg("t", {"stem": "drums"}), store=store)
    specs = service.process({"jobId": jid}, lambda _: None)
    assert [s["name"] for s in specs] == ["Kick", "Snare", "Hat"]
    for s in specs:
        assert s["representation"] == "steps"
        assert store.exists("local", jid, s["sound"]["audioKey"])
        assert s["sound"]["soundId"].startswith("drum-")  # never a built-in sound's id
    assert service.get_state()["mode"] == "drums-steps"


def test_transcribe_keeps_its_answer_with_the_job(tmp_path, monkeypatch):
    store = JobStore(tmp_path)
    jid = drum_job(store)
    service = AudioTranscribeService(cfg("t", {"stem": "drums"}), store=store)
    first = service.process({"jobId": jid}, lambda _: None)
    monkeypatch.setattr(service, "_transcribe", lambda *a: pytest.fail("transcribed twice"))
    assert service.process({}, lambda _: None) == first  # {}: the last job, from the cache


def test_transcribe_falls_back_to_audio_below_its_confidence(tmp_path):
    store = JobStore(tmp_path)
    jid = make_job(store, bars=4)
    noise = np.random.default_rng(5).normal(scale=0.2, size=(int(4 * 16 * SPB * SR), 2)).astype(np.float32)
    store.save_audio("local", jid, stem_key("htdemucs_ft", "drums"), noise, SR)  # no grid explains it
    service = AudioTranscribeService(cfg("t", {"stem": "drums"}), store=store)
    spec = service.process({"jobId": jid}, lambda _: None)
    assert spec["representation"] == "audio" and spec["source"].endswith("drums.wav")
    assert "kept as audio" in spec["warnings"][0]
    clip = AudioTranscribeService(cfg("t", {"stem": "bass", "mode": "audio-clip"}), store=store)
    assert clip.process({"jobId": jid}, lambda _: None)["source"].endswith("bass.wav")


def test_poly_notes_without_basic_pitch_passes_the_stem_on_as_audio(tmp_path):
    pytest.importorskip("numpy")
    try:
        import basic_pitch  # noqa: F401

        pytest.skip("Basic Pitch is installed here")
    except ImportError:
        pass
    store = JobStore(tmp_path)
    jid = make_job(store)
    service = AudioTranscribeService(cfg("t", {"stem": "other"}), store=store)
    spec = service.process({"jobId": jid}, lambda _: None)
    assert spec["representation"] == "audio" and spec["warnings"] == [POLY_HINT]


def test_transcribe_says_when_the_stem_is_missing(tmp_path):
    store = JobStore(tmp_path)
    jid = make_job(store)
    service = AudioTranscribeService(cfg("t", {"stem": "piano"}), store=store)
    assert service.process({"jobId": jid}, lambda _: None) is None
    assert "no 'piano' stem" in service.get_state()["error"]


def test_sparse_steps_says_velocity_only_where_it_is_not_full():
    assert sparse_steps([{"beat": 16, "velocity": 1.0}, {"beat": 20, "velocity": 0.97}], 16, 16) == {"length": 16, "on": [0, 4]}
    assert sparse_steps([{"beat": 3, "velocity": 0.5}, {"beat": 1, "velocity": 1.0}], 0, 8) == {
        "length": 8,
        "at": {"1": {}, "3": {"velocity": 0.5}},
    }
    assert flatten_results([None, {"representation": "audio"}, [{"representation": "steps"}, None]]) == [
        {"representation": "audio"},
        {"representation": "steps"},
    ]


def test_pack_lays_steps_notes_and_phrases_into_the_sections(tmp_path):
    store = JobStore(tmp_path)
    jid = make_job(store)
    store.save_audio("local", jid, "oneshots/kick.wav", np.zeros((2000, 2)), SR)
    store.save_audio("local", jid, "oneshots/bass.wav", np.ones((SR * 2, 2)) * 0.1, SR)
    phrase = np.ones((ma.clip_frames(48, BPM, SR), 2), dtype=np.float32) * 0.2
    store.save_audio("local", jid, "phrases/vocals-1.wav", phrase, SR)
    specs = [
        {"role": "drums", "name": "Kick", "representation": "steps",
         "sound": {"soundId": "drum-kick", "audioKey": "oneshots/kick.wav"},
         "events": {"hits": [{"beat": 0, "velocity": 1.0}, {"beat": 40, "velocity": 0.5}]}},
        {"role": "bass", "name": "Bass", "representation": "notes", "reverbAmount": 0.2,
         "sound": {"soundId": "bass-bass", "audioKey": "oneshots/bass.wav", "root": 31},
         "events": {"notes": [{"beat": 28, "pitch": 31, "beats": 8}]}},
        {"role": "vocals", "name": "Vocals", "representation": "audio",
         "events": {"clips": [{"startBeat": 24, "beats": 48, "audioKey": "phrases/vocals-1.wav"}]}},
    ]
    out = BeatblocPackService(cfg("beatbloc-pack"), store=store).process(
        {"input": {"jobId": jid}, "results": [specs[0], [specs[1], None], specs[2]]}, lambda _: None
    )
    piece, files = unpack(out.data)
    boxes = piece["library"]["boxes"]
    intro, b1, b2 = boxes["intro"], boxes["section-b-1"], boxes["section-b-2"]

    kick = next(l for l in intro["lanes"] if l["name"] == "Kick")["items"][0]
    assert kick["steps"] == {"length": 32, "on": [0]}
    assert next(l for l in b1["lanes"] if l["name"] == "Kick")["items"][0]["steps"] == {"length": 32, "at": {"8": {"velocity": 0.5}}}

    bass = next(l for l in intro["lanes"] if l["name"] == "Bass")
    (notes,) = bass["items"]
    assert notes["instrument"] == {"kind": "sampler", "soundId": "bass-bass", "root": 31}
    assert notes["notes"] == [{"beat": 28, "pitch": 31, "beats": 4}]  # cut at the section's end
    assert bass["effects"][0]["effect"] == "reverb" and bass["effects"][0]["steps"]["length"] == 32
    assert piece["sounds"]["bass-bass"]["root"] == 31 and "sourceBpm" not in piece["sounds"]["drum-kick"]

    # The phrase runs 24..72: a rest then its first 8 beats in the intro, 32 in
    # section B 1, its last 8 in section B 2.
    voc = [next(l for l in box["lanes"] if l["name"] == "Vocals")["items"] for box in (intro, b1, b2)]
    assert voc[0][0] == {"kind": "steps", "device": {"kind": "sampler", "soundId": "kick"}, "steps": {"length": 24}}
    assert [i["beats"] for i in voc[0][1:] + voc[1] + voc[2]] == [8, 32, 8]
    for items in voc:
        for item in items:
            if item["kind"] == "audio":
                audio, rate = decode_wav(files[piece["sounds"][item["soundId"]]["file"]])
                assert audio.shape[0] == ma.clip_frames(item["beats"], BPM, rate)
