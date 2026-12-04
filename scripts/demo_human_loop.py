#!/usr/bin/env python3
"""Demonstrate the two human-in-the-loop loops on the real meeting transcript.

1. Point `Speaker N` at a Nextcloud email and rewrite the transcript with real names.
2. Correct one mis-heard term and see which *other* places look like the same mistake.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, "/app")
from app.identity import NextcloudResolver, SpeakerIdentityStore, apply_assignments  # noqa: E402
from app.termlearn import apply_correction, find_similar_errors, summarise  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcript", required=True, help="transcript JSON from the ASR service")
    ap.add_argument("--markdown", default=None, help="transcript markdown, for term propagation")
    args = ap.parse_args()

    data = json.loads(open(args.transcript, encoding="utf-8").read())
    turns = data.get("turns") or []
    labels = sorted({t.get("speaker") for t in turns if t.get("speaker")})
    print(f"turns={len(turns)}  speaker labels={labels}")

    # ---------------------------------------------------------------- identity
    with tempfile.TemporaryDirectory() as td:
        store = SpeakerIdentityStore(os.path.join(td, "speakers.json"),
                                     resolver=NextcloudResolver())
        print(f"\nNextcloud lookup enabled: {store.resolver.enabled}")
        demo = {"Speaker 1": ("peng@example.com", "彭院士"),
                "Speaker 2": ("huang.tao@example.com", None)}
        for label, (email, name) in demo.items():
            if label not in labels:
                continue
            res = store.assign("demo-meeting", label, email, name)
            print(f"  assign {label:>10} -> {res['display_name']} <{res['email']}> "
                  f"(resolved via {res['source']})")

        assignments = store.assignments("demo-meeting")
        relabelled, counts = apply_assignments(turns, assignments, store)
        print(f"\n  relabelled turns: {counts}")
        shown = 0
        for t in relabelled:
            if t.get("speaker_email") and shown < 4:
                print(f"    [{t['start']:6.1f}s] {t['speaker_label']}: {t['text'][:52]}")
                shown += 1

    # ------------------------------------------------------------------- terms
    if not args.markdown:
        return
    body = open(args.markdown, encoding="utf-8").read()
    idx = body.find("## 带说话人逐字稿")
    body = body[idx:] if idx >= 0 else body

    for wrong, correct in [("亚培", "雅培"), ("东八省", "东华大学"), ("挠动脉", "桡动脉")]:
        cands = find_similar_errors(body, wrong, correct)
        print("\n" + summarise(type("R", (), {"wrong": wrong, "correct": correct,
                                             "candidates": cands})()))
        fixed, n = apply_correction(body, wrong, correct,
                                    [c.text for c in cands if c.pinyin_match])
        print(f"  → 若接受同音候选，可修正 {n} 处（人工确认前不落库）")


if __name__ == "__main__":
    main()
