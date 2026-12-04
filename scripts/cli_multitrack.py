#!/usr/bin/env python3
"""Smoke test + CLI for the multi-microphone path.

Examples
--------
# real room, three synchronised mics
python3 /app/scripts/cli_multitrack.py out.md --tracks mic1.wav mic2.wav mic3.wav

# synthesise a 3-mic room from a single recording (plumbing test only)
python3 /app/scripts/cli_multitrack.py out.md --tracks meeting_16k.wav --seconds 120

With a single --tracks file the script builds three synthetic synchronised tracks
from it so the upload/ASR path can be exercised end-to-end. That is a plumbing
test: the spatial cue is artificial and the output speaker numbering is arbitrary.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, "/app")
from app.pipeline import MeetingPipeline  # noqa: E402

SR = 16000


def synthesise_tracks(mono: np.ndarray, n_mics: int = 3) -> list:
    """Split one recording into `n_mics` tracks with alternating gain emphasis."""
    rng = np.random.default_rng(3)
    gains = np.array([[1.0, 0.55, 0.45], [0.5, 1.0, 0.5], [0.45, 0.55, 1.0]])[:n_mics]
    # Emphasise a different mic every 20 s so the energy fingerprint varies over time
    tracks = []
    for k in range(n_mics):
        g = np.ones(len(mono), dtype=np.float32)
        block = 20 * SR
        for start in range(0, len(mono), block):
            slot = (start // block) % n_mics
            g[start : start + block] = gains[slot, k]
        tracks.append(mono * g + rng.normal(0, 2e-4, size=len(mono)).astype(np.float32))
    return tracks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_md")
    ap.add_argument("--tracks", nargs="+", required=True)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--engine", default="qwen3_asr")
    ap.add_argument("--max-speakers", type=int, default=6)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--synthetic-mics", type=int, default=3)
    args = ap.parse_args()

    paths = list(args.tracks)
    tmp_paths = []

    if len(paths) == 1:
        data, sr = sf.read(paths[0], dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != SR:
            raise SystemExit(f"expected {SR}Hz, got {sr}")
        if args.seconds:
            data = data[: int(args.seconds * SR)]
        import tempfile, os

        td = tempfile.mkdtemp(prefix="synth_")
        for k, tr in enumerate(synthesise_tracks(data, args.synthetic_mics)):
            p = os.path.join(td, f"synth_mic{k}.wav")
            sf.write(p, tr, SR)
            tmp_paths.append(p)
        paths = tmp_paths
        print(f"[synthetic] built {len(paths)} tracks from {args.tracks[0]} "
              f"({len(data)/SR:.0f}s) — plumbing test only, not an acoustic measure")

    pipeline = MeetingPipeline(
        device="cuda:0",
        qwen_model_path="/models/qwen3-asr-1.7b",
        lexicon_path="/data/lexicon.json",
        seed_lexicon_path="app/seed_lexicon.json",
    )
    res = pipeline.process_multitrack(
        track_paths=paths, asr_engine=args.engine, max_speakers=args.max_speakers
    )
    open(args.out_md, "w", encoding="utf-8").write(res["markdown"])
    if args.json_out:
        json.dump(res, open(args.json_out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[DONE] tracks={res['num_tracks']} speakers={res['num_speakers']} "
          f"speech={res['speech_sec']}s overlap={res['overlap_sec']}s "
          f"total={res['total_time_sec']}s")
    print(f"[saved] {args.out_md}")


if __name__ == "__main__":
    main()
