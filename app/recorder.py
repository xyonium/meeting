"""Crash-safe PCM recording sinks for meeting capture.

Why not just `wave.open(...)` and append?

`wave` writes a header whose sizes must be known up front, and it does not expose a
portable way to patch them afterwards from another handle. A 90-minute meeting is
~172 MB of 16 kHz int16 audio; if the process dies (power loss, OOM, deploy) the file
is left with a header claiming zero frames, and most tools then refuse to read it even
though every sample is on disk.

So the design here is deliberately boring and recoverable:

* open a ``.part`` file, reserve the 44-byte RIFF header, append raw PCM after it;
* on finalise, seek back and patch the header, fsync, rename to ``.wav``;
* on startup, scan for leftover ``.part`` files and repair them -- the header is fully
  derivable from the file length, so a crash costs at most the last few milliseconds.

PCM is stored as little-endian signed 16-bit mono, which is what the ASR pipeline and
the CAM++ speaker encoder both expect.
"""
from __future__ import annotations

import json
import logging
import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
CHANNELS = 1
SAMPLE_WIDTH = 2            # int16
HEADER_SIZE = 44
BYTES_PER_SECOND = SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH


def _wav_header(data_bytes: int, sample_rate: int = SAMPLE_RATE,
                channels: int = CHANNELS, width: int = SAMPLE_WIDTH) -> bytes:
    byte_rate = sample_rate * channels * width
    block_align = channels * width
    return b"".join((
        b"RIFF",
        struct.pack("<I", 36 + data_bytes),
        b"WAVEfmt ",
        struct.pack("<IHHIIHH", 16, 1, channels, sample_rate, byte_rate, block_align, width * 8),
        b"data",
        struct.pack("<I", data_bytes),
    ))


class PcmSink:
    """Append-only 16 kHz mono int16 recorder that survives a crash."""

    def __init__(self, path: Path, sample_rate: int = SAMPLE_RATE) -> None:
        self.path = Path(path)
        self.sample_rate = sample_rate
        self.part_path = self.path.with_suffix(self.path.suffix + ".part")
        self._fh = None
        self.bytes_written = 0
        self.started_at = time.time()

    def open(self) -> None:
        self.part_path.parent.mkdir(parents=True, exist_ok=True)
        # Truncate: a new recording always starts clean.
        self._fh = open(self.part_path, "wb", buffering=1024 * 256)
        self._fh.write(_wav_header(0, self.sample_rate))
        self._fh.flush()
        self.bytes_written = 0

    def append(self, pcm: bytes) -> int:
        if self._fh is None:
            raise RuntimeError("sink is not open")
        if not pcm:
            return 0
        # A stray odd byte would desynchronise every later sample.
        if len(pcm) % SAMPLE_WIDTH:
            pcm = pcm[: len(pcm) - (len(pcm) % SAMPLE_WIDTH)]
        self._fh.write(pcm)
        self.bytes_written += len(pcm)
        return len(pcm)

    @property
    def duration_sec(self) -> float:
        return self.bytes_written / float(BYTES_PER_SECOND)

    def flush(self) -> None:
        if self._fh is not None:
            self._fh.flush()

    def finalize(self, fsync: bool = True) -> Optional[Path]:
        """Patch the header in place, fsync, and rename into its final name."""
        if self._fh is None:
            return None
        try:
            self._fh.flush()
            self._fh.seek(0)
            self._fh.write(_wav_header(self.bytes_written, self.sample_rate))
            self._fh.flush()
            if fsync:
                os.fsync(self._fh.fileno())
        except Exception as exc:
            logger.error("finalize failed for %s: %s", self.part_path, exc)
            return None
        finally:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None
        try:
            self.part_path.replace(self.path)
        except Exception as exc:
            logger.error("rename failed for %s: %s", self.part_path, exc)
            return None
        return self.path

    def abort(self) -> None:
        """Give up without finishing (the .part is still recoverable)."""
        if self._fh is not None:
            try:
                self._fh.flush()
                self._fh.close()
            except Exception:
                pass
            self._fh = None


def recover_partial_files(root: str | Path) -> List[Path]:
    """Repair recordings left unfinished by a crash.

    Called at service start. Any ``*.wav.part`` whose payload is a whole number of
    samples is turned into a valid WAV; anything shorter is kept as-is because it
    still holds audio worth keeping and is trivial to inspect by hand.
    """
    root = Path(root)
    fixed: List[Path] = []
    if not root.exists():
        return fixed
    for part in root.rglob("*.wav.part"):
        try:
            size = part.stat().st_size
            data_bytes = max(0, size - HEADER_SIZE)
            data_bytes -= data_bytes % SAMPLE_WIDTH
            with open(part, "r+b") as fh:
                fh.seek(0)
                fh.write(_wav_header(data_bytes))
                fh.flush()
                os.fsync(fh.fileno())
            target = part.with_suffix("")
            part.replace(target)
            logger.warning("Recovered unfinished recording %s (%.1fs of audio)",
                           target, data_bytes / float(BYTES_PER_SECOND))
            fixed.append(target)
        except Exception as exc:
            logger.error("Could not recover %s: %s", part, exc)
    return fixed


@dataclass
class TrackInfo:
    name: str
    filename: str
    bytes_written: int = 0
    started_at: float = 0.0
    finished_at: float = 0.0
    sample_rate: int = SAMPLE_RATE
    device_label: str = ""
    finalised: bool = False

    @property
    def duration_sec(self) -> float:
        return self.bytes_written / float(BYTES_PER_SECOND)


@dataclass
class RecordingSession:
    """One meeting capture: N independent tracks plus a metadata sidecar."""

    id: str
    directory: Path
    created_at: float = field(default_factory=time.time)
    tracks: Dict[str, TrackInfo] = field(default_factory=dict)
    sinks: Dict[str, PcmSink] = field(default_factory=dict)
    meta: Dict = field(default_factory=dict)

    def track_path(self, track: str) -> Path:
        return self.directory / f"{track}.wav"

    def open_track(self, track: str, device_label: str = "") -> TrackInfo:
        if track in self.sinks:
            return self.tracks[track]
        self.directory.mkdir(parents=True, exist_ok=True)
        sink = PcmSink(self.track_path(track))
        sink.open()
        self.sinks[track] = sink
        info = TrackInfo(name=track, filename=f"{track}.wav",
                         started_at=time.time(), device_label=device_label)
        self.tracks[track] = info
        self.write_meta()
        return info

    def append(self, track: str, pcm: bytes) -> int:
        sink = self.sinks.get(track)
        if sink is None:
            raise KeyError(f"track {track!r} is not open")
        n = sink.append(pcm)
        self.tracks[track].bytes_written = sink.bytes_written
        return n

    def close_track(self, track: str) -> Optional[Path]:
        sink = self.sinks.pop(track, None)
        if sink is None:
            return None
        path = sink.finalize()
        if track in self.tracks:
            self.tracks[track].finished_at = time.time()
            self.tracks[track].finalised = path is not None
        self.write_meta()
        return path

    def close_all(self) -> Dict[str, Optional[Path]]:
        out = {t: self.close_track(t) for t in list(self.sinks)}
        self.write_meta()
        return out

    def write_meta(self) -> None:
        payload = {
            "id": self.id,
            "created_at": self.created_at,
            "tracks": {
                name: {
                    "filename": info.filename,
                    "duration_sec": round(info.duration_sec, 3),
                    "bytes": info.bytes_written,
                    "sample_rate": info.sample_rate,
                    "device_label": info.device_label,
                    "finalised": info.finalised,
                }
                for name, info in self.tracks.items()
            },
            **self.meta,
        }
        target = self.directory / "meta.json"
        tmp = target.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(target)
        except Exception as exc:
            logger.warning("could not write %s: %s", target, exc)

    @property
    def duration_sec(self) -> float:
        return max((t.duration_sec for t in self.tracks.values()), default=0.0)


# ---------------------------------------------------------------------------
# Dual-track sink: one WebSocket, two time-aligned WAV files
# ---------------------------------------------------------------------------
PACKET_MAGIC = 0xA55A
PKT_HEADER = 8                     # magic(2) seq(4) mask(1) reserved(1)
FRAME_SAMPLES_16K = 1600           # 100 ms at 16 kHz
TRACK_BYTES_PER_PKT = FRAME_SAMPLES_16K * SAMPLE_WIDTH   # 3200
PACKET_SIZE = PKT_HEADER + TRACK_BYTES_PER_PKT * 2        # 6408


class DualTrackSink:
    """Writes mic and system PCM into two WAV files using sequence-number offsets.

    Why not append: mic and system arrive in the *same* packet, but a reconnect can
    replay a window of packets. Writing at ``44 + seq * 3200`` makes replay idempotent
    -- the same bytes land on the same offsets -- and lets an out-of-order packet be
    buffered until the gap fills. Nothing is ever duplicated or shifted.

    The RIFF header is patched every few seconds rather than only at close, so even a
    hard power cut leaves a fully playable file (this is the crash safety that
    ``wave.open`` cannot provide, because it only fixes the size on close).
    """

    def __init__(self, directory: Path, sample_rate: int = SAMPLE_RATE,
                 header_every_sec: float = 5.0) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate
        self.header_every_sec = header_every_sec
        self._fds: Dict[str, int] = {}
        self._next_seq = 0                 # every packet we have contiguously written
        self._pending: Dict[int, tuple] = {}
        self._last_header = 0.0
        self.bytes_in = {"mic": 0, "system": 0}
        self.enabled = {"mic": False, "system": False}
        self._open_all()

    # ------------------------------------------------------------------ files
    def _path(self, track: str) -> Path:
        return self.directory / f"{track}.wav"

    def _open_all(self) -> None:
        for track in ("mic", "system"):
            path = self._path(track)
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
            if os.fstat(fd).st_size < HEADER_SIZE:
                os.pwrite(fd, _wav_header(0, self.sample_rate), 0)
            else:
                # Resume: derive how much contiguous audio is already on disk.
                data = os.fstat(fd).st_size - HEADER_SIZE
                if track == "mic":
                    self._next_seq = max(0, (data // TRACK_BYTES_PER_PKT))
            self._fds[track] = fd

    @property
    def acked_seq(self) -> int:
        """Highest contiguous sequence number already persisted (-1 if none)."""
        return self._next_seq - 1

    @property
    def duration_sec(self) -> float:
        return self._next_seq * FRAME_SAMPLES_16K / float(self.sample_rate)

    # ------------------------------------------------------------------ writes
    def write_packet(self, packet: bytes) -> int:
        """Persist one dual-track packet; returns the new acked_seq.

        Returns the current ack even for duplicated or out-of-order packets so the
        client always resyncs to the truth on disk.
        """
        if len(packet) < PACKET_SIZE:
            return self.acked_seq
        magic, seq, mask, _ = struct.unpack_from("<HIBB", packet, 0)
        if magic != PACKET_MAGIC:
            return self.acked_seq
        mic = packet[PKT_HEADER: PKT_HEADER + TRACK_BYTES_PER_PKT]
        sys_ = packet[PKT_HEADER + TRACK_BYTES_PER_PKT: PACKET_SIZE]

        if seq < self._next_seq:
            return self.acked_seq          # already on disk (replay)
        if seq > self._next_seq:
            # Buffer a bounded window; a huge gap means a lost burst, and holding
            # thousands of packets in RAM helps nobody.
            if len(self._pending) < 400:
                self._pending[seq] = (bytes(mic), bytes(sys_))
            return self.acked_seq

        self._write_one(seq, mic, sys_)
        self._next_seq = seq + 1
        # Drain any buffered packets that now fit.
        while self._next_seq in self._pending:
            m, s = self._pending.pop(self._next_seq)
            self._write_one(self._next_seq, m, s)
            self._next_seq += 1

        import time as _t
        if _t.time() - self._last_header >= self.header_every_sec:
            self.flush_header()
        return self.acked_seq

    def _write_one(self, seq: int, mic: bytes, sys_: bytes) -> None:
        offset = HEADER_SIZE + seq * TRACK_BYTES_PER_PKT
        for track, payload in (("mic", mic), ("system", sys_)):
            if not payload:
                continue
            # All-zero payload means "this source was not capturing"; do not create a
            # misleading silent track out of it.
            if not any(payload) and not self.enabled[track]:
                continue
            if any(payload):
                self.enabled[track] = True
            try:
                os.pwrite(self._fds[track], payload, offset)
                self.bytes_in[track] += len(payload)
            except OSError as exc:
                logger.error("pwrite %s failed at %d: %s", track, offset, exc)

    def flush_header(self) -> None:
        """Patch both headers to the exact contiguous length and fsync."""
        import time as _t
        data_bytes = self._next_seq * TRACK_BYTES_PER_PKT
        header = _wav_header(data_bytes, self.sample_rate)
        for track, fd in self._fds.items():
            if not self.enabled[track]:
                continue
            try:
                os.pwrite(fd, header, 0)
                os.fsync(fd)
            except OSError as exc:
                logger.error("header flush %s failed: %s", track, exc)
        self._last_header = _t.time()

    def close(self) -> Dict[str, Optional[Path]]:
        self.flush_header()
        out: Dict[str, Optional[Path]] = {}
        for track, fd in self._fds.items():
            try:
                os.close(fd)
            except OSError:
                pass
            out[track] = self._path(track) if self.enabled[track] else None
        self._fds = {}
        self.write_meta()
        return out

    def write_meta(self) -> None:
        payload = {
            "id": self.directory.name,
            "mode": "dual-track",
            "sample_rate": self.sample_rate,
            "packets_written": self._next_seq,
            "duration_sec": round(self.duration_sec, 3),
            "tracks": {
                track: {
                    "filename": f"{track}.wav",
                    "enabled": self.enabled[track],
                    "bytes": self.bytes_in[track],
                    "duration_sec": round(self.duration_sec if self.enabled[track] else 0.0, 3),
                }
                for track in ("mic", "system")
            },
        }
        target = self.directory / "meta.json"
        tmp = target.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(target)
        except Exception as exc:
            logger.warning("could not write %s: %s", target, exc)
