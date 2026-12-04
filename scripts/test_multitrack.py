#!/usr/bin/env python3
"""Closed-loop validation of the multi-microphone speaker localisation.

We cannot conjure spatial audio out of the existing single-mic recording, so this
test *synthesises* a 3-microphone room from the real meeting audio using the
v0.4 diarisation as ground truth for who speaks when:

* each of the real talkers is given a fixed position in a 3 x 4 m room,
* three microphones sit at known corners,
* each talker's audio is mixed into every microphone with an inverse-distance
  gain, plus per-frame gain jitter (head movement) and independent mic noise,
* every ~12th turn is shifted to start before the previous one ends, creating
  genuine overlapping speech,

then we check whether the energy-profile clustering recovers the true talkers and
whether the overlap detector finds the injected overlaps.

This validates the *algorithm and the plumbing*. It is NOT a real-acoustic
accuracy figure: with synthetic gains the spatial cue is cleaner than reality.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

sys.path.insert(0, "/app")
from app.multitrack import analyse_tracks, detect_overlap, frame_energy, speech_mask  # noqa: E402

SR = 16000
GRID_HZ = 100  # evaluation grid: cells per second -> 10 ms per cell
MIC_POS = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 3.5]])
SPK_POS_POOL = [
    np.array([0.8, 0.9]),
    np.array([3.2, 1.0]),
    np.array([2.0, 2.9]),
    np.array([0.6, 2.6]),
    np.array([3.4, 2.5]),
    np.array([2.0, 1.6]),
]


def gain_matrix(n_speakers: int, jitter: np.ndarray | None = None) -> np.ndarray:
    """(n_speakers, n_mics) inverse-distance gains."""
    G = np.zeros((n_speakers, len(MIC_POS)), dtype=np.float32)
    for s in range(n_speakers):
        pos = SPK_POS_POOL[s % len(SPK_POS_POOL)]
        for k, mp in enumerate(MIC_POS):
            G[s, k] = 1.0 / (0.6 + float(np.linalg.norm(pos - mp)))
    G /= G.max(axis=1, keepdims=True)
    if jitter is not None:
        G = G * jitter
    return G


def build_tracks(audio: np.ndarray, turns: List[dict], overlap_every: int = 12, seed: int = 7):
    rng = np.random.default_rng(seed)
    speakers = sorted({t["speaker_label"] for t in turns})
    idx = {s: i for i, s in enumerate(speakers)}
    G = gain_matrix(len(speakers))
    n_mics = len(MIC_POS)

    tracks = [np.zeros(len(audio), dtype=np.float32) for _ in range(n_mics)]
    truth = np.full(len(audio) // 160 + 1, -1, dtype=int)
    overlap_frames = np.zeros(len(truth), dtype=bool)

    shifted = 0
    prev_end = -1e9
    for n, t in enumerate(turns):
        s, e = float(t["start"]), float(t["end"])
        spk = idx[t["speaker_label"]]
        if n % overlap_every == 0 and n > 0 and e - s > 2.0:
            # start this turn early so it overlaps the previous one
            s = max(0.0, prev_end - 1.2)
            shifted += 1
            is_overlap = True
        else:
            is_overlap = False

        i0, i1 = int(s * SR), int(min(e, len(audio) / SR) * SR)
        if i1 <= i0:
            continue
        seg = audio[i0:i1]
        # per-frame gain jitter to mimic head movement
        g = G[spk].copy()
        jitter = 1.0 + rng.normal(0, 0.035, size=len(seg) // 1600 + 1).astype(np.float32)
        jitter = np.repeat(jitter, 1600)[: len(seg)]
        for k in range(n_mics):
            tracks[k][i0:i1] += seg * g[k] * jitter * 0.5

        a, b = i0 // 160, min(i1 // 160, len(truth))
        truth[a:b] = spk
        if is_overlap:
            la, lb = int(s * GRID_HZ), int(prev_end * GRID_HZ)
            if lb > la:
                overlap_frames[la:min(lb, len(overlap_frames))] = True
        prev_end = max(prev_end, e)

    for k in range(n_mics):
        tracks[k] += rng.normal(0, 3e-4, size=len(audio)).astype(np.float32)
    return tracks, truth, overlap_frames, speakers


def purity(truth: np.ndarray, pred: np.ndarray) -> Tuple[float, Dict[int, Counter]]:
    conf: Dict[int, Counter] = defaultdict(Counter)
    for t, p in zip(truth, pred):
        if t >= 0:
            conf[int(t)][int(p)] += 1
    total = sum(sum(c.values()) for c in conf.values())
    if total == 0:
        return 0.0, conf
    correct = sum(c.most_common(1)[0][1] for c in conf.values())
    return correct / total, conf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--turns", required=True, help="v0.4 transcript JSON")
    ap.add_argument("--seconds", type=float, default=1800.0)
    ap.add_argument("--out", default="/tmp/multitrack_report.json")
    args = ap.parse_args()

    audio, sr = sf.read(args.audio, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        raise SystemExit(f"expected {SR}Hz, got {sr}")
    audio = audio[: int(args.seconds * SR)]

    data = json.loads(open(args.turns, encoding="utf-8").read())
    turns = [t for t in data["turns"] if t["start"] < args.seconds]
    for t in turns:
        t["end"] = min(t["end"], args.seconds)

    tracks, truth, ov_truth, speakers = build_tracks(audio, turns)
    print(f"true speakers: {len(speakers)} -> {speakers}")
    print(f"audio: {len(audio)/SR:.0f}s   injected overlaps: {ov_truth.sum()*0.01:.1f}s")

    result = analyse_tracks(tracks, sr=SR, max_speakers=6)
    print(f"\nrecovered speakers: {result.num_speakers}")
    for seg in result.segments[:3]:
        print(f"  seg {seg.start:7.1f}-{seg.end:7.1f}s  {seg.speaker}  "
              f"best_mic={seg.best_channel} margin={seg.snr_margin:.2f} overlap={seg.overlap}")

    # per-frame prediction from segments
    pred = np.full(len(truth), -1, dtype=int)
    name_to_int = {s.speaker: int(s.speaker.split()[-1]) - 1 for s in result.segments}
    for seg in result.segments:
        a, b = int(seg.start * GRID_HZ), int(seg.end * GRID_HZ)
        pred[a:min(b, len(pred))] = name_to_int[seg.speaker]

    # Purity is measured on NON-overlap frames: during injected overlap two
    # talkers are physically mixed, so those frames belong to neither position and
    # should not be counted as a clustering error.
    ovg_full = np.zeros(len(truth), dtype=bool)
    n0 = min(len(ov_truth), len(truth))
    ovg_full[:n0] = ov_truth[:n0]
    clean = ~ovg_full
    mask = (truth >= 0) & (pred >= 0) & clean
    pur, conf = purity(truth[mask], pred[mask])
    pur_all, _ = purity(truth[(truth >= 0) & (pred >= 0)], pred[(truth >= 0) & (pred >= 0)])
    print(f"\nspeaker purity (non-overlap frames): {pur*100:.1f}%   "
          f"[incl. overlap frames: {pur_all*100:.1f}%]")
    for spk, c in sorted(conf.items()):
        print(f"  true speaker {spk}: " + ", ".join(f"pred{p}x{n}" for p, n in c.most_common(3)))

    # overlap detection: evaluate the sub-segment spans, not a whole-segment flag
    E = frame_energy(tracks, sr=SR)
    ov_pred = np.zeros(len(truth), dtype=bool)
    for seg in result.segments:
        for a_s, b_s in seg.overlap_spans:
            a = int(a_s * GRID_HZ)
            b = int(b_s * GRID_HZ)
            ov_pred[a:min(b, len(ov_pred))] = True
    n = min(len(ov_pred), len(ov_truth), len(truth))
    grid = ov_pred[:n]
    ovg = ov_truth[:n]
    tp = int(np.sum(grid & ovg))
    fp = int(np.sum(grid & ~ovg))
    fn = int(np.sum(~grid & ovg))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    print(f"\noverlap detection: precision={prec*100:.1f}%  recall={rec*100:.1f}%  "
          f"(tp={tp} fp={fp} fn={fn})")
    print(f"  overlap flagged in {result.overlap_sec:.1f}s over {len(result.overlap_intervals)} "
          f"intervals of {result.speech_sec:.1f}s speech")
    if result.overlap_intervals:
        print("  first intervals: " + ", ".join(f"{a:.1f}-{b:.1f}s"
                                                for a, b in result.overlap_intervals[:6]))

    best_ch_ok = 0
    for seg in result.segments:
        lo, hi = int(seg.start * GRID_HZ), min(int(seg.end * GRID_HZ), len(truth))
        vals = truth[lo:hi]
        vals = vals[vals >= 0]
        if len(vals) == 0:
            continue
        true_spk = Counter(vals.tolist()).most_common(1)[0][0]
        G = gain_matrix(len(speakers))
        if seg.best_channel == int(np.argmax(G[true_spk])):
            best_ch_ok += 1
    print(f"best-mic choice matches true nearest mic: {best_ch_ok}/{len(result.segments)} segments")

    json.dump(
        {
            "true_speakers": len(speakers),
            "recovered_speakers": result.num_speakers,
            "purity": round(pur, 4),
            "overlap_precision": round(prec, 4),
            "overlap_recall": round(rec, 4),
            "best_mic_match": f"{best_ch_ok}/{len(result.segments)}",
        },
        open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2,
    )
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
