"""Segment-level reliability from cross-engine disagreement.

Why this instead of perfect overlap detection
---------------------------------------------
The product question is not "is this frame overlapping?" but "can I trust this
transcript region?".  Overlap is only one cause of untrustworthy text -- far-field
reverberation, crosstalk, a dropped syllable and simple decode hallucination all
produce the same outcome.

Two independent ASR systems make different mistakes.  Where Qwen3-ASR and
FunASR/Paraformer agree closely, the text is almost certainly right; where they
disagree strongly, the region is unreliable *regardless of the cause*.  This needs
no new model weights (Paraformer is already in the image), and it is directly
measurable, unlike an overlap detector whose recall we could not establish.

Reported per segment:
    agreement   -- character-level similarity between the two engines, 0..1
    flagged     -- agreement below threshold, or one engine returned nothing
    reason      -- "engine-disagreement"
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

DEFAULT_AGREEMENT_THRESHOLD = 0.55


@dataclass
class Reliability:
    agreement: float
    flagged: bool
    primary: str
    secondary: str


def _norm(s: str) -> str:
    return "".join(ch for ch in s if ch.isalnum())


def char_similarity(a: str, b: str) -> float:
    """1 - normalised edit distance over characters (0..1)."""
    a, b = _norm(a), _norm(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if len(a) > 400 or len(b) > 400:
        ga = {a[i : i + 3] for i in range(max(0, len(a) - 2))}
        gb = {b[i : i + 3] for i in range(max(0, len(b) - 2))}
        if not ga or not gb:
            return 0.0
        return len(ga & gb) / len(ga | gb)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return 1.0 - prev[-1] / max(len(a), len(b))


def score_segments(
    primary_texts: Sequence[str],
    secondary_texts: Sequence[str],
    threshold: float = DEFAULT_AGREEMENT_THRESHOLD,
) -> List[Reliability]:
    out: List[Reliability] = []
    for p, s in zip(primary_texts, secondary_texts):
        sim = char_similarity(p, s)
        flagged = (sim < threshold) or (not _norm(p)) or (not _norm(s))
        out.append(Reliability(agreement=round(sim, 4), flagged=flagged,
                               primary=p, secondary=s))
    return out


def summarise(reliabilities: Sequence[Reliability]) -> Dict:
    if not reliabilities:
        return {"segments": 0, "flagged": 0, "mean_agreement": 0.0}
    agrees = [r.agreement for r in reliabilities]
    return {
        "segments": len(reliabilities),
        "flagged": sum(1 for r in reliabilities if r.flagged),
        "mean_agreement": round(float(np.mean(agrees)), 4),
        "median_agreement": round(float(np.median(agrees)), 4),
        "p10_agreement": round(float(np.percentile(agrees, 10)), 4),
    }
