"""Where the music services keep the audio a job is made of.

A recording becomes a job: the decoded source, the stems separated from it, the
one-shots and phrases cut out of those. That is tens of megabytes per job, and
the services that need it sit one after another in a pipeline — pushing it
through every hop as data would serialise the same stems at each one. So the
audio stays here, on the runtime's own disk, and what travels between services
is a manifest naming it by key (see ``audio_analyze.JobManifest``).

**A job is named by its content.** The id is the first 16 hex digits of the
SHA-256 of the bytes that were dropped in, so dropping the same recording again
finds the same job — and its stems, which is what makes a second run cheap.

**A job belongs to whoever started the run.** Two people dropping the same file
must not share a folder: one could otherwise replay the other's stems by
knowing nothing more than the recording. The scope is the run's verified
person (``PersonRunActor.sub``), ``local`` on a server running without
authentication, and refused for a run nobody started — a timer tick or a mount
request on a shared server has no person to keep the audio for.

**Nothing a board says becomes a path.** Job ids are checked against their
shape, keys against an allow-list of characters and suffixes, and the scope is
hashed before it names a folder. The folder itself is the runtime's, under the
system temp directory unless ``HKP_MUSIC_DIR`` names another.

**Old jobs are evicted.** Each scope keeps its most recently used jobs, and the
whole store stays under a byte budget, least recently used first.

The WAV reading and writing here is deliberately plain — 32-bit IEEE float, the
layout BeatBloc writes (``graph/src/wav.ts``) — and needs only numpy, so the
store works without the ``music`` extra and its tests run in the base install.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from .types import PersonRunActor, ProcessContext

_JOB_ID = re.compile(r"^[0-9a-f]{16}$")
# A key is a relative path of plain segments ending in one of the suffixes the
# store writes. No "..", no leading slash, no backslash — nothing to escape by.
_KEY = re.compile(r"^[A-Za-z0-9_-]+(/[A-Za-z0-9_.-]+)*\.(wav|json)$")

DEFAULT_MAX_JOBS_PER_SCOPE = 10
DEFAULT_MAX_BYTES = 1 << 30  # 1 GiB across every scope

_TOUCH = ".last-used"


class JobStoreError(Exception):
    """A job, key or scope the store refuses — said in words a board can show."""


def scope_of(context: ProcessContext | None) -> str:
    """The scope a run's audio is kept under; see the module docstring."""
    actor = context.actor if context is not None else None
    if isinstance(actor, PersonRunActor):
        return f"person:{actor.sub}"
    if actor is None or getattr(actor, "kind", None) == "local":
        return "local"
    raise JobStoreError(
        "music jobs are kept for the person who started the run, and this run "
        f"was started by no one ({getattr(actor, 'kind', 'unknown')})"
    )


def as_int(value: object) -> int | None:
    """A whole number from configuration — a facade text field sends "163"."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value.strip()))
        except ValueError:
            return None
    return None


def job_id_for(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


class JobStore:
    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        max_jobs_per_scope: int = DEFAULT_MAX_JOBS_PER_SCOPE,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> None:
        if root is None:
            root = os.environ.get("HKP_MUSIC_DIR") or Path(tempfile.gettempdir()) / "hkp-music"
        self.root = Path(root)
        self.max_jobs_per_scope = max_jobs_per_scope
        self.max_bytes = max_bytes
        self._lock = threading.Lock()

    # ── Addressing ────────────────────────────────────────────────────────────

    def _scope_dir(self, scope: str) -> Path:
        if not isinstance(scope, str) or not scope:
            raise JobStoreError("a music job needs a scope")
        return self.root / hashlib.sha256(scope.encode("utf-8")).hexdigest()[:24]

    def job_dir(self, scope: str, job_id: str) -> Path:
        if not isinstance(job_id, str) or not _JOB_ID.match(job_id):
            raise JobStoreError(f"not a job id: {job_id!r}")
        return self._scope_dir(scope) / job_id

    def path(self, scope: str, job_id: str, key: str) -> Path:
        if not isinstance(key, str) or not _KEY.match(key) or ".." in key.split("/"):
            raise JobStoreError(f"not a job key: {key!r}")
        return self.job_dir(scope, job_id) / key

    def has_job(self, scope: str, job_id: str) -> bool:
        return self.job_dir(scope, job_id).is_dir()

    def exists(self, scope: str, job_id: str, key: str) -> bool:
        return self.path(scope, job_id, key).is_file()

    # ── Reading and writing ───────────────────────────────────────────────────

    def open_job(self, scope: str, job_id: str) -> Path:
        """Creates the job's folder if needed, marks it used, and evicts others."""
        folder = self.job_dir(scope, job_id)
        with self._lock:
            folder.mkdir(parents=True, exist_ok=True)
            self._touch(folder)
            self._evict(keep=folder)
        return folder

    def save_audio(self, scope: str, job_id: str, key: str, audio: Any, sample_rate: int) -> Path:
        """``audio`` is frames × channels (or one channel as a 1-D array)."""
        target = self.path(scope, job_id, key)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        tmp.write_bytes(encode_wav_float32(audio, sample_rate))
        tmp.replace(target)
        self._touch(self.job_dir(scope, job_id))
        return target

    def load_audio(self, scope: str, job_id: str, key: str) -> tuple[Any, int]:
        target = self.path(scope, job_id, key)
        if not target.is_file():
            raise JobStoreError(
                f"job {job_id} has no {key} — it may have been evicted; drop the recording again"
            )
        self._touch(self.job_dir(scope, job_id))
        return decode_wav(target.read_bytes())

    def save_json(self, scope: str, job_id: str, key: str, value: Any) -> Path:
        target = self.path(scope, job_id, key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value), encoding="utf-8")
        return target

    def load_json(self, scope: str, job_id: str, key: str) -> Any:
        target = self.path(scope, job_id, key)
        if not target.is_file():
            return None
        return json.loads(target.read_text(encoding="utf-8"))

    # ── Eviction ──────────────────────────────────────────────────────────────

    @staticmethod
    def _touch(folder: Path) -> None:
        if folder.is_dir():
            (folder / _TOUCH).write_text(str(time.time()), encoding="utf-8")

    @staticmethod
    def _last_used(folder: Path) -> float:
        marker = folder / _TOUCH
        try:
            return marker.stat().st_mtime
        except OSError:
            return folder.stat().st_mtime if folder.exists() else 0.0

    @staticmethod
    def _size(folder: Path) -> int:
        return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())

    def _evict(self, keep: Path) -> None:
        if not self.root.is_dir():
            return
        jobs: list[Path] = []
        for scope_dir in self.root.iterdir():
            if not scope_dir.is_dir():
                continue
            scoped = sorted(
                (j for j in scope_dir.iterdir() if j.is_dir()),
                key=self._last_used,
                reverse=True,
            )
            for stale in scoped[self.max_jobs_per_scope:]:
                if stale != keep:
                    shutil.rmtree(stale, ignore_errors=True)
            jobs.extend(j for j in scoped[: self.max_jobs_per_scope])

        jobs = [j for j in jobs if j.exists()]
        jobs.sort(key=self._last_used)
        total = sum(self._size(j) for j in jobs)
        for job in jobs:
            if total <= self.max_bytes:
                break
            if job == keep:
                continue
            total -= self._size(job)
            shutil.rmtree(job, ignore_errors=True)


# ── WAV ───────────────────────────────────────────────────────────────────────


def encode_wav_float32(audio: Any, sample_rate: int) -> bytes:
    """32-bit IEEE float WAV (format tag 3), little-endian, interleaved —
    byte-for-byte the layout of BeatBloc's ``encodeWavChannels``."""
    import numpy as np

    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2:
        raise ValueError("audio must be frames × channels")
    frames, channels = data.shape
    channels = max(1, channels)
    payload = np.ascontiguousarray(data, dtype="<f4").tobytes()
    rate = int(round(sample_rate))
    header = b"RIFF" + struct.pack("<I", 36 + len(payload)) + b"WAVE"
    header += b"fmt " + struct.pack("<IHHIIHH", 16, 3, channels, rate, rate * channels * 4, channels * 4, 32)
    header += b"data" + struct.pack("<I", len(payload))
    return header + payload


def decode_wav(raw: bytes) -> tuple[Any, int]:
    """Frames × channels float32 from a 32-bit float or 16/24/32-bit PCM WAV."""
    import numpy as np

    if len(raw) < 44 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    fmt_tag = channels = rate = bits = 0
    pos = 12
    data_off = data_len = -1
    while pos + 8 <= len(raw):
        chunk, size = raw[pos : pos + 4], struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        body = pos + 8
        if chunk == b"fmt ":
            fmt_tag, channels, rate = struct.unpack("<HHI", raw[body : body + 8])
            bits = struct.unpack("<H", raw[body + 14 : body + 16])[0]
            if fmt_tag == 0xFFFE and size >= 40:
                fmt_tag = struct.unpack("<H", raw[body + 24 : body + 26])[0]
        elif chunk == b"data":
            data_off, data_len = body, min(size, len(raw) - body)
            break
        pos = body + size + (size & 1)
    if data_off < 0 or channels < 1:
        raise ValueError("WAV file has no audio data")
    body = raw[data_off : data_off + data_len]
    if fmt_tag == 3 and bits == 32:
        samples = np.frombuffer(body[: len(body) // 4 * 4], dtype="<f4").astype(np.float32)
    elif fmt_tag == 1 and bits == 16:
        samples = np.frombuffer(body[: len(body) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
    elif fmt_tag == 1 and bits == 32:
        samples = np.frombuffer(body[: len(body) // 4 * 4], dtype="<i4").astype(np.float32) / 2147483648.0
    elif fmt_tag == 1 and bits == 24:
        b = np.frombuffer(body[: len(body) // 3 * 3], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        ints = np.where(ints & 0x800000, ints - 0x1000000, ints)
        samples = ints.astype(np.float32) / 8388608.0
    else:
        raise ValueError(f"unsupported WAV encoding (format {fmt_tag}, {bits} bit)")
    frames = len(samples) // channels
    return samples[: frames * channels].reshape(frames, channels), int(rate)
