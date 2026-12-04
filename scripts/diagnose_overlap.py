#!/usr/bin/env python3
"""Measure whether the dual-pitch features actually separate overlapping speech.

Rather than guessing a threshold, this dumps the distribution of the two scores
(first-peak height h1, second/first ratio h2/h1) for frames that really do contain
injected overlap versus all other frames, then reports the best achievable
separation. If the distributions overlap, no threshold can work and the honest
conclusion is that a trained OSD model is required.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, "/app")
sys.path.insert(0, "/app/scripts")
from app.multitrack import frame_energy  # noqa: E402
from test_multitrack import build_tracks  # noqa: E402

SR = 16000


def dual_pitch_features(tracks, sr=SR, frame_sec=0.05, win_sec=0.04,
                        fmin=70.0, fmax=400.0):
    n = min(len(t) for t in tracks)
    hop = int(frame_sec * sr)
    win = int(win_sec * sr)
    n_frames = max(0, 1 + (n - win) // hop)
    E = frame_energy(tracks, sr=sr, frame_sec=frame_sec)
    loudest = np.argmax(E[:n_frames], axis=1)

    lag_min, lag_max = max(2, int(sr / fmax)), min(win - 2, int(sr / fmin))
    h1_all = np.zeros(n_frames, dtype=np.float32)
    ratio_all = np.zeros(n_frames, dtype=np.float32)
    pr_all = np.zeros(n_frames, dtype=np.float32)

    for i in range(n_frames):
        t = tracks[int(loudest[i])]
        seg = t[i * hop : i * hop + win]
        if len(seg) < win:
            break
        seg = seg - seg.mean()
        spec = np.fft.rfft(seg, n=2 * win)
        ac = np.fft.irfft(spec * np.conj(spec))[:win]
        ac = ac / (ac[0] + 1e-9)
        r = ac[lag_min:lag_max]
        if len(r) < 8:
            continue
        a1 = int(np.argmax(r))
        h1 = float(r[a1])
        mask = np.ones_like(r, dtype=bool)
        lo, hi = max(0, a1 - 12), min(len(r), a1 + 13)
        mask[lo:hi] = False
        cand = np.where(mask, r, -np.inf)
        a2 = int(np.argmax(cand))
        h2 = float(cand[a2])
        h1_all[i] = h1
        ratio_all[i] = h2 / (h1 + 1e-9)
        pr_all[i] = (a2 + lag_min) / (a1 + lag_min)
    return h1_all, ratio_all, pr_all, n_frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--turns", required=True)
    ap.add_argument("--seconds", type=float, default=600.0)
    args = ap.parse_args()

    audio, sr = sf.read(args.audio, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio[: int(args.seconds * SR)]
    turns = [t for t in json.loads(open(args.turns, encoding="utf-8").read())["turns"]
             if t["start"] < args.seconds]
    for t in turns:
        t["end"] = min(t["end"], args.seconds)

    tracks, truth, ov_truth, speakers = build_tracks(audio, turns)
    h1, ratio, pr, n_frames = dual_pitch_features(tracks)

    # map 50ms frames to the 10ms truth grid
    ov = np.zeros(n_frames, dtype=bool)
    for i in range(n_frames):
        a = i * 5
        ov[i] = ov_truth[a : a + 5].any()

    h1, ratio, pr = h1[:n_frames], ratio[:n_frames], pr[:n_frames]
    print(f"frames: {n_frames}   injected-overlap frames: {int(ov.sum())}")
    print()
    for name, arr in (("h1", h1), ("ratio", ratio), ("period_ratio", pr)):
        a, b = arr[ov], arr[~ov]
        print(f"{name:>12}: overlap p50={np.median(a):.3f} p90={np.percentile(a,90):.3f}   "
              f"clean p50={np.median(b):.3f} p90={np.percentile(b,90):.3f}")

    # grid search for the best achievable F1
    best = (0.0, None)
    for h1_min in (0.25, 0.35, 0.45, 0.55, 0.65):
        for r_min in (0.55, 0.65, 0.75, 0.85, 0.95):
            for pr_min in (1.15, 1.25, 1.35):
                pred = (h1 >= h1_min) & (ratio >= r_min) & (pr >= pr_min)
                tp = int(np.sum(pred & ov))
                fp = int(np.sum(pred & ~ov))
                fn = int(np.sum(~pred & ov))
                if tp == 0:
                    continue
                prec = tp / (tp + fp)
                rec = tp / (tp + fn)
                f1 = 2 * prec * rec / (prec + rec)
                if f1 > best[0]:
                    best = (f1, (h1_min, r_min, pr_min, round(prec, 3), round(rec, 3)))
    print()
    if best[1]:
        h1m, rm, prm, prec, rec = best[1]
        print(f"best F1={best[0]:.3f} at h1>={h1m}, ratio>={rm}, period_ratio>={prm} "
              f"-> precision={prec} recall={rec}")
    else:
        print("no threshold produced any true positive -> features are not separable")


if __name__ == "__main__":
    main()
