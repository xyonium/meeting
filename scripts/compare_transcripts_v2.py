#!/usr/bin/env python3
"""Anchor-based (patience-diff style) comparison of two ASR transcripts.

Why not plain Levenshtein on the whole text?
    A single global edit-distance conflates genuine ASR differences with the
    reference's own omissions, and gives no localisation.  Here we first split
    both transcripts into content-anchored blocks using unique k-gram shingles,
    then measure local similarity per block.  The global number is still
    reported, computed with a banded DP so it stays fast.

Outputs
    * speaker-attribution stats for both sides
    * global CER / symmetric similarity, coverage
    * per-block local similarity distribution (where the two disagree)
    * domain-term spot check table
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

TENCENT_RE = re.compile(r"^(?P<speaker>[^()]*?)\((?P<ts>\d{2}:\d{2}:\d{2})\)\s*[:：]\s*(?P<text>.*)$")
OURS_RE = re.compile(
    r"^\*\*\[(?P<start>[\d:]+)\s*-\s*(?P<end>[\d:]+)\]\s*(?P<speaker>[^*]+?)\*\*\s*[:：]\s*(?P<text>.*)$"
)
KEEP_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff0-9a-zA-Z]")


def normalize(text: str) -> str:
    """Keep only CJK ideographs and ASCII alphanumerics, lowercased (NFKC)."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(KEEP_RE.findall(text.lower()))


@dataclass
class Chunk:
    speaker: str
    ts: str
    raw: str
    norm: str


def parse_tencent(path: str) -> Tuple[List[Chunk], str]:
    chunks: List[Chunk] = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        m = TENCENT_RE.match(line)
        if not m:
            continue
        n = normalize(m.group("text"))
        if n:
            chunks.append(Chunk(m.group("speaker").strip(), m.group("ts"), m.group("text"), n))
    return chunks, "".join(c.norm for c in chunks)


def parse_ours(path: str) -> Tuple[List[Chunk], str]:
    chunks: List[Chunk] = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        m = OURS_RE.match(line)
        if not m:
            continue
        n = normalize(m.group("text"))
        if n:
            chunks.append(Chunk(m.group("speaker").strip(), m.group("start"), m.group("text"), n))
    return chunks, "".join(c.norm for c in chunks)


# ---------------------------------------------------------------------------
# Anchor alignment
# ---------------------------------------------------------------------------
def _unique_shingles(seq: str, lo: int, hi: int, k: int) -> Dict[str, int]:
    """Map k-shingle -> position, keeping only shingles that occur once in [lo, hi)."""
    seen: Dict[str, int] = {}
    dup: set = set()
    for i in range(lo, hi - k + 1):
        g = seq[i : i + k]
        if g in seen:
            dup.add(g)
        else:
            seen[g] = i
    for g in dup:
        seen.pop(g, None)
    return seen


def _lis_monotonic(pairs: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Longest strictly-increasing (by second element) subsequence of sorted pairs."""
    if not pairs:
        return []
    tails: List[int] = []
    tails_idx: List[int] = []
    prev = [-1] * len(pairs)
    for i, (_, b) in enumerate(pairs):
        lo, hi = 0, len(tails)
        while lo < hi:
            mid = (lo + hi) // 2
            if tails[mid] < b:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(tails):
            tails.append(b)
            tails_idx.append(i)
        else:
            tails[lo] = b
            tails_idx[lo] = i
        prev[i] = tails_idx[lo - 1] if lo > 0 else -1
    out: List[Tuple[int, int]] = []
    cur = tails_idx[-1]
    while cur != -1:
        out.append(pairs[cur])
        cur = prev[cur]
    out.reverse()
    return out


def find_anchors(ref: str, hyp: str, rs: int, re_: int, hs: int, he: int, k: int) -> List[Tuple[int, int]]:
    ref_sh = _unique_shingles(ref, rs, re_, k)
    if not ref_sh:
        return []
    hyp_sh = _unique_shingles(hyp, hs, he, k)
    if not hyp_sh:
        return []
    common = [g for g in ref_sh if g in hyp_sh]
    if not common:
        return []
    pairs = sorted((ref_sh[g], hyp_sh[g]) for g in common)
    anchors = _lis_monotonic(pairs)
    # Drop anchors whose spacing would create overlapping blocks
    filtered: List[Tuple[int, int]] = []
    last_r, last_h = rs - k, hs - k
    for r, h in anchors:
        if r < last_r + k or h < last_h + k:
            continue
        filtered.append((r, h))
        last_r, last_h = r, h
    return filtered


def anchor_blocks(ref: str, hyp: str, k0: int = 12, min_block: int = 24) -> List[Tuple[int, int, int, int]]:
    """Recursively split into content-aligned blocks; returns [(rs, re, hs, he)]."""
    blocks: List[Tuple[int, int, int, int]] = []
    stack: List[Tuple[int, int, int, int, int]] = [(0, len(ref), 0, len(hyp), k0)]
    while stack:
        rs, re_, hs, he, k = stack.pop()
        if re_ - rs < min_block or he - hs < min_block:
            blocks.append((rs, re_, hs, he))
            continue
        anchors = find_anchors(ref, hyp, rs, re_, hs, he, k) if k >= 4 else []
        if not anchors:
            if k > 4:
                stack.append((rs, re_, hs, he, max(4, k - 3)))
            else:
                blocks.append((rs, re_, hs, he))
            continue
        prev_r, prev_h = rs, hs
        for r, h in anchors:
            if r > prev_r or h > prev_h:
                blocks.append((prev_r, r, prev_h, h))
            prev_r, prev_h = r + k, h + k
        if re_ > prev_r or he > prev_h:
            blocks.append((prev_r, re_, prev_h, he))
    return blocks


# ---------------------------------------------------------------------------
# Banded Levenshtein for the global number
# ---------------------------------------------------------------------------
def banded_levenshtein(a: str, b: str, width: int = 400) -> Tuple[int, bool]:
    """Edit distance restricted to |i-j| <= width. Returns (dist, exact)."""
    n, m = len(a), len(b)
    if abs(n - m) > width:
        return max(n, m), False
    INF = float("inf")
    prev = [INF] * (m + 1)
    for j in range(0, min(m, width) + 1):
        prev[j] = j
    exact = True
    for i in range(1, n + 1):
        cur = [INF] * (m + 1)
        lo = max(0, i - width)
        hi = min(m, i + width)
        if lo > 0:
            cur[lo - 1] = INF
        if lo == 0:
            cur[0] = i
        ca = a[i - 1]
        best_row = INF
        for j in range(max(1, lo), hi + 1):
            v = prev[j - 1] + (ca != b[j - 1])
            if prev[j] + 1 < v:
                v = prev[j] + 1
            if cur[j - 1] + 1 < v:
                v = cur[j - 1] + 1
            cur[j] = v
            if v < best_row:
                best_row = v
        if best_row >= INF:
            exact = False
            # fall back: re-seed the band
            for j in range(max(0, lo), hi + 1):
                if cur[j] == INF:
                    cur[j] = min(
                        (prev[j] + 1) if j <= m else INF,
                        (prev[j - 1] + 1) if j >= 1 else INF,
                    )
        prev = cur
    d = prev[m]
    return (int(d) if d < INF else max(n, m)), exact


def local_similarity(a: str, b: str, cap: int = 900) -> Tuple[float, int]:
    """Bounded char-level similarity for one block (2*len edit distance cap)."""
    if not a and not b:
        return 1.0, 0
    if len(a) > cap or len(b) > cap:
        # coarse fallback: bigram Jaccard
        ba = {a[i : i + 2] for i in range(len(a) - 1)}
        bb = {b[i : i + 2] for i in range(len(b) - 1)}
        if not ba or not bb:
            return 0.0, max(len(a), len(b))
        j = len(ba & bb) / len(ba | bb)
        return j, int((1 - j) * max(len(a), len(b)))
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ca = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != b[j - 1]))
        prev = cur
    d = prev[m]
    return 1.0 - d / max(n, m), d


# ---------------------------------------------------------------------------
# Domain term spot check
# ---------------------------------------------------------------------------
DOMAIN_TERMS = [
    ("雅培", ["不雅", "雅河", "亚培", "雅博", "亚微", "亚博"]),
    ("桡动脉", ["脑动脉", "老动脉", "挠动脉"]),
    ("中心静脉", []),
    ("冠状动脉", []),
    ("迷走神经", []),
    ("类风湿", []),
    ("自身免疫", []),
    ("贝塔细胞", []),
    ("聚乳酸", []),
    ("可降解支架", []),
    ("溶胀", []),
    ("灵敏度", []),
    ("碳纳米纤维", []),
    ("校准曲线", []),
    ("非线性", []),
    ("铁打的营盘", []),
    ("首席科学家", []),
    ("973", []),
    ("健康寿命", []),
    ("地平线", []),
    ("彭院士", []),
    ("彭老师", []),
    ("血糖", []),
    ("聚酰亚胺", []),
]


def term_report(ours: str, tencent: str) -> List[dict]:
    rows = []
    for term, wrong_variants in DOMAIN_TERMS:
        t_ok = tencent.count(normalize(term))
        o_ok = ours.count(normalize(term))
        t_wrong = sum(tencent.count(normalize(v)) for v in wrong_variants)
        o_wrong = sum(ours.count(normalize(v)) for v in wrong_variants)
        rows.append(
            {
                "term": term,
                "tencent_hits": t_ok,
                "tencent_wrong": t_wrong,
                "ours_hits": o_ok,
                "ours_wrong": o_wrong,
            }
        )
    return rows


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tencent", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--top-blocks", type=int, default=10)
    args = ap.parse_args()

    ref_c, ref = parse_tencent(args.tencent)
    hyp_c, hyp = parse_ours(args.ours)

    print("=" * 80)
    print(" Transcript comparison : Tencent Cloud ASR  (reference)  vs  Qwen3-ASR-1.7B (ours)")
    print("=" * 80)

    # ---------- size ----------
    print(f"Tencent : {len(ref_c):4d} paragraphs, {len(ref):6d} normalized chars")
    print(f"Ours    : {len(hyp_c):4d} segments  , {len(hyp):6d} normalized chars")
    print(f"Length ratio (ours / tencent) : {len(hyp) / max(1, len(ref)):.3f}")
    print()

    # ---------- speakers ----------
    def spk(chunks: Sequence[Chunk]) -> Dict[str, int]:
        d: Dict[str, int] = {}
        for c in chunks:
            d[c.speaker] = d.get(c.speaker, 0) + len(c.norm)
        return d

    ts_spk, os_spk = spk(ref_c), spk(hyp_c)
    print("--- Speaker attribution ---")
    print(f"Tencent distinct labels : {len(ts_spk)}   -> " + ", ".join(
        f"{k} {v / max(1, len(ref)) * 100:.0f}%" for k, v in sorted(ts_spk.items(), key=lambda x: -x[1])
    ))
    print(f"Ours    distinct labels : {len(os_spk)}")
    for name, chars in sorted(os_spk.items(), key=lambda x: -x[1]):
        print(f"    {name:<12} {chars:6d} chars  {chars / max(1, len(hyp)) * 100:5.1f}%")
    print()

    # ---------- anchor blocks ----------
    blocks = anchor_blocks(ref, hyp)
    sims: List[Tuple[float, int, int]] = []  # (sim, ref_len, edits)
    covered_ref = 0
    total_edits = 0
    for rs, re_, hs, he in blocks:
        a, b = ref[rs:re_], hyp[hs:he]
        s, d = local_similarity(a, b)
        sims.append((s, len(a), d))
        covered_ref += len(a)
        total_edits += d

    sims.sort(key=lambda x: x[0])
    weighted = sum(s * ln for s, ln, _ in sims) / max(1, sum(ln for _, ln, _ in sims))
    print(f"--- Content-anchored blocks : {len(blocks)} ---")
    print(f"Reference chars covered by blocks : {covered_ref} / {len(ref)} ({covered_ref / max(1, len(ref)) * 100:.1f}%)")
    print(f"Length-weighted block similarity  : {pct(weighted)}")
    print(f"Edits inside aligned blocks       : {total_edits}")
    print()

    # ---------- global ----------
    d_global, exact = banded_levenshtein(ref, hyp, width=600)
    cer = d_global / max(1, len(ref))
    sym = 1 - d_global / max(len(ref), len(hyp))
    print("--- Global (banded Levenshtein, ref=Tencent) ---")
    print(f"Edit distance          : {d_global}  {'(exact)' if exact else '(banded, approximate)'}")
    print(f"CER  = edits/ref_chars : {pct(cer)}")
    print(f"Symmetric similarity   : {pct(sym)}")
    print()

    # ---------- distribution ----------
    buckets = [("<30%", 0.30), ("30-50%", 0.50), ("50-70%", 0.70), ("70-85%", 0.85), (">=85%", 1.01)]
    counts = {b[0]: 0 for b in buckets}
    weight = {b[0]: 0 for b in buckets}
    for s, ln, _ in sims:
        for label, bound in buckets:
            if s < bound:
                counts[label] += 1
                weight[label] += ln
                break
    print("--- Local similarity distribution (by block) ---")
    for label in counts:
        c = counts[label]
        bar = "#" * int(c / max(1, len(sims)) * 40)
        print(f"  sim {label:>7} : {c:4d} blocks  {weight[label]:6d} ref-chars  {bar}")
    print()

    # ---------- best / worst (length-filtered) ----------
    substantive = [t for t in sims if t[1] >= 30]
    print(f"--- {args.top_blocks} most divergent blocks with >=30 ref-chars ---")
    for s, ln, d in substantive[: args.top_blocks]:
        print(f"  sim {pct(s):>6}  ref_chars={ln:4d}  edits={d:4d}")
    print()

    # ---------- content gaps: one side produced speech the other dropped ----------
    ref_only: List[Tuple[int, int, int, int]] = []
    ours_only: List[Tuple[int, int, int, int]] = []
    for rs, re_, hs, he in blocks:
        rl, hl = re_ - rs, he - hs
        if rl >= 40 and hl <= rl * 0.15:
            ref_only.append((rs, re_, hs, he))
        elif hl >= 40 and rl <= hl * 0.15:
            ours_only.append((rs, re_, hs, he))

    print("--- Content gaps (segments only one side transcribed) ---")
    print(f"Tencent-only speech that we missed  : {len(ref_only):3d} blocks, "
          f"{sum(b[1] - b[0] for b in ref_only)} chars")
    print(f"Our speech that Tencent missed      : {len(ours_only):3d} blocks, "
          f"{sum(b[3] - b[2] for b in ours_only)} chars")
    print()
    if ours_only:
        print("  Sample of speech Tencent dropped (our text):")
        for rs, re_, hs, he in ours_only[:5]:
            print(f"    [{hs}-{he}] {hyp[hs:he][:110]}")
        print()
    if ref_only:
        print("  Sample of speech we dropped (Tencent text):")
        for rs, re_, hs, he in ref_only[:5]:
            print(f"    [{rs}-{re_}] {ref[rs:re_][:110]}")
        print()

    # ---------- domain terms ----------
    rows = term_report(hyp, ref)
    print("--- Domain / proper-noun spot check (occurrences) ---")
    print(f"  {'term':<12} {'Tencent_OK':>10} {'Tencent_BAD':>11} {'Ours_OK':>8} {'Ours_BAD':>9}")
    t_ok = t_bad = o_ok = o_bad = 0
    for r in rows:
        if r["tencent_hits"] or r["tencent_wrong"] or r["ours_hits"] or r["ours_wrong"]:
            print(
                f"  {r['term']:<12} {r['tencent_hits']:>10} {r['tencent_wrong']:>11} "
                f"{r['ours_hits']:>8} {r['ours_wrong']:>9}"
            )
        t_ok += r["tencent_hits"]
        t_bad += r["tencent_wrong"]
        o_ok += r["ours_hits"]
        o_bad += r["ours_wrong"]
    print(f"  {'TOTAL':<12} {t_ok:>10} {t_bad:>11} {o_ok:>8} {o_bad:>9}")
    print()

    if args.json_out:
        json.dump(
            {
                "summary": {
                    "tencent_paragraphs": len(ref_c),
                    "tencent_chars": len(ref),
                    "ours_segments": len(hyp_c),
                    "ours_chars": len(hyp),
                    "length_ratio": round(len(hyp) / max(1, len(ref)), 4),
                    "tencent_speakers": len(ts_spk),
                    "ours_speakers": len(os_spk),
                    "blocks": len(blocks),
                    "covered_ref_chars": covered_ref,
                    "length_weighted_block_similarity": round(weighted, 4),
                    "edit_distance_global": d_global,
                    "cer_global": round(cer, 4),
                    "symmetric_similarity": round(sym, 4),
                    "banded_exact": exact,
                    "similarity_distribution": {k: counts[k] for k in counts},
                    "tencent_speaker_chars": ts_spk,
                    "ours_speaker_chars": os_spk,
                    "domain_terms": rows,
                }
            },
            open(args.json_out, "w", encoding="utf-8"),
            ensure_ascii=False,
            indent=2,
        )
        print(f"[saved] {args.json_out}")


if __name__ == "__main__":
    main()
