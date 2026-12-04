#!/usr/bin/env python3
"""Compare our Qwen3-ASR meeting transcript against Tencent Cloud ASR reference.

Metrics
-------
* CER  (Character Error Rate)  = (S + D + I) / len(reference)
* Symmetric similarity        = 1 - (S + D + I) / max(len(ref), len(hyp))
* Chunk-aligned per-section diagnostics (monotonic DP over paragraph chunks)

Normalization removes whitespace/punctuation and lowercases ASCII so that
"AI" == "ai" and "7.2 月 1 号" == "7.2月1号" do not count as errors.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import List, Sequence, Tuple

TENCENT_RE = re.compile(r"^(?P<speaker>[^()]*?)\((?P<ts>\d{2}:\d{2}:\d{2})\)\s*[:：]\s*(?P<text>.*)$")
OURS_RE = re.compile(r"^\*\*\[(?P<start>[\d:]+)\s*-\s*(?P<end>[\d:]+)\]\s*(?P<speaker>[^*]+?)\*\*\s*[:：]\s*(?P<text>.*)$")

KEEP_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff0-9a-zA-Z]")


def normalize(text: str) -> str:
    """Keep only CJK ideographs and ASCII alphanumerics, lowercased."""
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    return "".join(KEEP_RE.findall(text))


def bigrams(s: str) -> set:
    return {s[i : i + 2] for i in range(len(s) - 1)}


@dataclass
class Chunk:
    speaker: str
    ts: str
    raw: str
    norm: str


def parse_tencent(path: str) -> List[Chunk]:
    chunks: List[Chunk] = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        m = TENCENT_RE.match(line)
        if not m:
            continue
        text = m.group("text")
        norm = normalize(text)
        if not norm:
            continue
        chunks.append(Chunk(m.group("speaker").strip(), m.group("ts"), text, norm))
    return chunks


def parse_ours(path: str) -> List[Chunk]:
    chunks: List[Chunk] = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        m = OURS_RE.match(line)
        if not m:
            continue
        text = m.group("text")
        norm = normalize(text)
        if not norm:
            continue
        chunks.append(Chunk(m.group("speaker").strip(), m.group("start"), text, norm))
    return chunks


def levenshtein(a: str, b: str) -> int:
    """Two-row Levenshtein distance (pure Python, fine for a few hundred chars)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def align_chunks(
    ref: Sequence[Chunk], hyp: Sequence[Chunk], min_sim: float = 0.18
) -> List[Tuple[int, int, float]]:
    """Monotonic DP aligning reference chunks to hypothesis chunks by bigram Jaccard."""
    n, m = len(ref), len(hyp)
    ref_bg = [bigrams(c.norm) for c in ref]
    hyp_bg = [bigrams(c.norm) for c in hyp]

    sim = [[0.0] * m for _ in range(n)]
    for i in range(n):
        rb = ref_bg[i]
        for j in range(m):
            hb = hyp_bg[j]
            if not rb or not hb:
                continue
            inter = len(rb & hb)
            if inter:
                sim[i][j] = inter / len(rb | hb)

    NEG = -1e9
    dp = [[NEG] * (m + 1) for _ in range(n + 1)]
    back = [[""] * (m + 1) for _ in range(n + 1)]
    for j in range(m + 1):
        dp[0][j] = 0.0
    for i in range(1, n + 1):
        dp[i][0] = 0.0
        back[i][0] = "skip_ref"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best, op = dp[i - 1][j], "skip_ref"
            if dp[i][j - 1] > best:
                best, op = dp[i][j - 1], "skip_hyp"
            if sim[i - 1][j - 1] >= min_sim:
                cand = dp[i - 1][j - 1] + sim[i - 1][j - 1]
                if cand > best:
                    best, op = cand, "match"
            dp[i][j] = best
            back[i][j] = op

    pairs: List[Tuple[int, int, float]] = []
    i, j = n, m
    while i > 0 and j > 0:
        op = back[i][j]
        if op == "match":
            pairs.append((i - 1, j - 1, sim[i - 1][j - 1]))
            i -= 1
            j -= 1
        elif op == "skip_ref":
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tencent", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--show-worst", type=int, default=12)
    args = ap.parse_args()

    ref = parse_tencent(args.tencent)
    hyp = parse_ours(args.ours)

    ref_all = "".join(c.norm for c in ref)
    hyp_all = "".join(c.norm for c in hyp)

    print("=" * 78)
    print("TRANSCRIPT COMPARISON:  Tencent Cloud ASR  vs  Qwen3-ASR-1.7B (ours)")
    print("=" * 78)
    print(f"Tencent  : {len(ref):4d} paragraphs, {len(ref_all):6d} chars (normalized)")
    print(f"Ours     : {len(hyp):4d} segments , {len(hyp_all):6d} chars (normalized)")
    print(f"Length ratio (ours/tencent): {len(hyp_all) / max(1, len(ref_all)):.3f}")
    print()

    # ---- Speaker attribution stats -----------------------------------------
    def spk_stats(chunks: Sequence[Chunk]) -> dict:
        d: dict = {}
        for c in chunks:
            d[c.speaker] = d.get(c.speaker, 0) + len(c.norm)
        return d

    ts_spk = spk_stats(ref)
    os_spk = spk_stats(hyp)
    total_ref = sum(ts_spk.values()) or 1
    print("--- Speaker attribution ---")
    print(f"Tencent distinct speakers : {len(ts_spk)}")
    for name, chars in sorted(ts_spk.items(), key=lambda x: -x[1]):
        print(f"    {name:<12} {chars:6d} chars  ({chars / total_ref * 100:5.1f}%)")
    total_hyp = sum(os_spk.values()) or 1
    print(f"Ours distinct speakers    : {len(os_spk)}")
    for name, chars in sorted(os_spk.items(), key=lambda x: -x[1]):
        print(f"    {name:<12} {chars:6d} chars  ({chars / total_hyp * 100:5.1f}%)")
    print()

    # ---- Chunk alignment + CER --------------------------------------------
    pairs = align_chunks(ref, hyp)
    print(f"--- Chunk alignment: {len(pairs)} matched paragraph pairs "
          f"({len(pairs) / max(1, len(ref)) * 100:.1f}% of Tencent paragraphs) ---")
    print()

    rows = []
    tot_ref = tot_edit = 0
    for ri, hi, sim in pairs:
        r, h = ref[ri], hyp[hi]
        d = levenshtein(r.norm, h.norm)
        tot_ref += len(r.norm)
        tot_edit += d
        cer = d / max(1, len(r.norm))
        rows.append({
            "tencent_ts": r.ts,
            "tencent_speaker": r.speaker,
            "ours_ts": h.ts,
            "ours_speaker": h.speaker,
            "bigram_jaccard": round(sim, 4),
            "ref_chars": len(r.norm),
            "hyp_chars": len(h.norm),
            "edit_distance": d,
            "cer": round(cer, 4),
            "ref_text": r.raw,
            "hyp_text": h.raw,
        })

    cer_aligned = tot_edit / max(1, tot_ref)
    d_global = levenshtein(ref_all, hyp_all)
    cer_global = d_global / max(1, len(ref_all))
    sym_sim = 1 - d_global / max(len(ref_all), len(hyp_all))

    print("--- Accuracy on aligned text ---")
    print(f"Aligned reference chars        : {tot_ref}")
    print(f"Edits (S+D+I)                  : {tot_edit}")
    print(f"CER (aligned subset)           : {pct(cer_aligned)}")
    print(f"CER (whole transcript, global) : {pct(cer_global)}")
    print(f"Symmetric similarity           : {pct(sym_sim)}")
    print(f"Mean bigram Jaccard per para   : {sum(p[2] for p in pairs) / max(1, len(pairs)):.3f}")
    print()

    # ---- Best / worst paragraphs ------------------------------------------
    rows_sorted = sorted(rows, key=lambda r: r["cer"])
    print(f"--- Best {min(5, len(rows_sorted))} paragraphs (lowest CER) ---")
    for r in rows_sorted[:5]:
        print(f"  CER {pct(r['cer']):>6}  jac={r['bigram_jaccard']:.2f}  @{r['tencent_ts']}")
    print()
    print(f"--- Worst {args.show_worst} paragraphs (highest CER) ---")
    for r in rows_sorted[-args.show_worst:]:
        print(f"  CER {pct(r['cer']):>6}  jac={r['bigram_jaccard']:.2f}  @{r['tencent_ts']} "
              f"(ours {r['ours_ts']}, {r['ours_speaker']})")
        print(f"    TENCENT: {r['ref_text'][:150]}")
        print(f"    OURS   : {r['hyp_text'][:150]}")
        print()

    # ---- Distribution -----------------------------------------------------
    buckets = {"<10%": 0, "10-20%": 0, "20-30%": 0, "30-40%": 0, "40-60%": 0, ">=60%": 0}
    for r in rows:
        c = r["cer"]
        if c < 0.10:
            buckets["<10%"] += 1
        elif c < 0.20:
            buckets["10-20%"] += 1
        elif c < 0.30:
            buckets["20-30%"] += 1
        elif c < 0.40:
            buckets["30-40%"] += 1
        elif c < 0.60:
            buckets["40-60%"] += 1
        else:
            buckets[">=60%"] += 1
    print("--- CER distribution over paragraphs ---")
    for k, v in buckets.items():
        bar = "#" * int(v / max(1, len(rows)) * 40)
        print(f"  {k:>7} : {v:4d}  {bar}")
    print()

    if args.json_out:
        json.dump(
            {
                "summary": {
                    "tencent_paragraphs": len(ref),
                    "tencent_chars": len(ref_all),
                    "ours_segments": len(hyp),
                    "ours_chars": len(hyp_all),
                    "tencent_speakers": len(ts_spk),
                    "ours_speakers": len(os_spk),
                    "aligned_pairs": len(pairs),
                    "aligned_ref_chars": tot_ref,
                    "edit_distance_aligned": tot_edit,
                    "cer_aligned": round(cer_aligned, 4),
                    "cer_global": round(cer_global, 4),
                    "symmetric_similarity": round(sym_sim, 4),
                    "mean_bigram_jaccard": round(sum(p[2] for p in pairs) / max(1, len(pairs)), 4),
                    "cer_distribution": buckets,
                    "tencent_speaker_chars": ts_spk,
                    "ours_speaker_chars": os_spk,
                },
                "paragraphs": rows,
            },
            open(args.json_out, "w", encoding="utf-8"),
            ensure_ascii=False,
            indent=2,
        )
        print(f"[saved] {args.json_out}")


if __name__ == "__main__":
    main()
