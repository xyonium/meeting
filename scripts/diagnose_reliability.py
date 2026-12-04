#!/usr/bin/env python3
"""Does cross-engine disagreement identify the unreliable (overlapping) regions?

Uses the synthetic 3-mic room, where we know exactly which time spans contain two
simultaneous talkers, and asks two questions:

1. Are segments that overlap truth flagged more often than clean segments?
2. What precision/recall do we get if we treat "engines disagree" as the proxy for
   "this region is untrustworthy"?

If overlap-affected segments are NOT flagged more often than clean ones, then
engine disagreement is not a useful proxy here and we should say so rather than
ship a flag that means nothing.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, "/app")
sys.path.insert(0, "/app/scripts")
from app.asr_engines import ParaformerASREngine, Qwen3ASREngine  # noqa: E402
from app.multitrack import analyse_tracks, best_channel_audio  # noqa: E402
from app.reliability import score_segments, summarise  # noqa: E402
from test_multitrack import build_tracks  # noqa: E402

SR = 16000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--turns", required=True)
    ap.add_argument("--seconds", type=float, default=600.0)
    ap.add_argument("--out", default="/tmp/reliability_report.json")
    ap.add_argument("--overlap-every", type=int, default=12,
                    help="inject an overlap every N turns (smaller = denser)")
    args = ap.parse_args()

    audio, sr = sf.read(args.audio, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio[: int(args.seconds * SR)]

    turns = [t for t in json.loads(open(args.turns, encoding="utf-8").read())["turns"]
             if t["start"] < args.seconds]
    for t in turns:
        t["end"] = min(t["end"], args.seconds)

    tracks, truth, ov_truth, speakers = build_tracks(audio, turns, overlap_every=args.overlap_every)
    result = analyse_tracks(tracks, max_speakers=6)
    print(f"segments={len(result.segments)}  speech={result.speech_sec}s  "
          f"overlap_intervals={len(result.overlap_intervals)}")

    chunks = [(best_channel_audio(tracks, seg), SR) for seg in result.segments]

    print("running Qwen3-ASR ...")
    qwen = Qwen3ASREngine(model_path="/models/qwen3-asr-1.7b", device="cuda:0")
    q_texts = qwen.transcribe_chunks(chunks, language="Chinese")

    print("running Paraformer ...")
    para = ParaformerASREngine(device="cuda:0")
    p_texts = para.transcribe_chunks(chunks, language="Chinese")

    rels = score_segments(q_texts, p_texts)
    print("\n" + json.dumps(summarise(rels), ensure_ascii=False))

    # Ground-truth overlap share per segment (10 ms grid)
    rows = []
    for seg, r in zip(result.segments, rels):
        a, b = int(seg.start * 100), min(int(seg.end * 100), len(ov_truth))
        if b <= a:
            continue
        share = float(ov_truth[a:b].mean())
        rows.append((share, r.agreement, r.flagged, seg.start, seg.end))

    ov = [x for x in rows if x[0] >= 0.10]
    clean = [x for x in rows if x[0] < 0.10]
    print(f"\nsegments with >=10% overlapping speech: {len(ov)}   clean: {len(clean)}")
    if ov:
        print(f"  agreement  overlap-affected: median={np.median([x[1] for x in ov]):.3f}")
    if clean:
        print(f"  agreement  clean           : median={np.median([x[1] for x in clean]):.3f}")

    def rate(xs):
        return (sum(1 for x in xs if x[2]) / len(xs)) if xs else 0.0

    print(f"  flag rate  overlap-affected: {rate(ov)*100:.1f}%")
    print(f"  flag rate  clean           : {rate(clean)*100:.1f}%")

    # AUC-style separation of agreement score
    scores = [(x[1], 1 if x[0] >= 0.10 else 0) for x in rows]
    pos = [s for s, y in scores if y == 1]
    neg = [s for s, y in scores if y == 0]
    if pos and neg:
        wins = sum(1 for a in pos for b in neg if a < b) + 0.5 * sum(1 for a in pos for b in neg if a == b)
        auc = wins / (len(pos) * len(neg))
        print(f"  AUC(agreement as overlap predictor, lower=overlap) = {auc:.3f}")

    json.dump({"summary": summarise(rels),
               "overlap_segments": len(ov), "clean_segments": len(clean),
               "flag_rate_overlap": round(rate(ov), 4),
               "flag_rate_clean": round(rate(clean), 4)},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
