"""Learn from one correction and find its siblings in the transcript.

A single manual fix ("亚培" should be "雅培") is worth much more if the system then
finds the *other* places the same word was mis-heard. Two mistakes are common in
Chinese ASR:

* **同音/近音误写** — the decoder picks a different character with the same or a
  similar pronunciation (亚培 / 雅培, 桡动脉 / 挠动脉). Pitch-level comparison finds
  these reliably and needs no model.
* **形近或漏笔误写** — one character substituted for a visually or editorially
  similar one. A small edit distance on the characters catches most of them.

Everything produced here is a *candidate* with its context, never an automatic
rewrite: homophones are a genuine risk (亚培 could legitimately appear in a
different meeting), so the caller decides.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

_CJK = re.compile(r"[\u4e00-\u9fff]")

#: Hesitation particles and deictics. When the *only* difference between a candidate
#: and the target is one of these, the window is ordinary speech ("呃动脉", "这个动脉"),
#: not a mis-heard term.
_FILLERS = set("呃啊嗯哦额这那个就是了在有和与跟把被给对于")
DEFAULT_THRESHOLD = 0.72


def _lazy_pinyin(text: str) -> List[str]:
    """Per-character pinyin without tones; non-Chinese characters pass through."""
    try:
        from pypinyin import Style, lazy_pinyin
    except Exception:  # pragma: no cover
        return list(text)
    return lazy_pinyin(text, style=Style.NORMAL, errors=lambda x: list(x))


@dataclass
class Candidate:
    text: str
    count: int
    pinyin_match: bool
    char_distance: int
    contexts: List[str] = field(default_factory=list)


@dataclass
class PropagationResult:
    wrong: str
    correct: str
    candidates: List[Candidate]
    applied_text: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "wrong": self.wrong,
            "correct": self.correct,
            "candidates": [
                {"text": c.text, "count": c.count, "pinyin_match": c.pinyin_match,
                 "char_distance": c.char_distance, "contexts": c.contexts}
                for c in self.candidates
            ],
            "applied": self.applied_text is not None,
        }


def _char_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


def _token_spans(text: str) -> List[Tuple[int, int]]:
    """Word boundaries, so a candidate can never straddle two words.

    Sliding over raw characters produced pure noise: "才培" (人才|培养), "对动脉"
    (对|动脉), "状动脉" (冠状|动脉). Those are artefacts of cutting inside words, not
    mis-heard terms. Segmenting first and only allowing windows that start and end on
    a token boundary removes them entirely.
    """
    try:
        import jieba
        tokens = list(jieba.tokenize(text))
        return [(t[1], t[1] + len(t[0])) for t in tokens]
    except Exception:  # pragma: no cover - jieba ships with FunASR
        return [(i, i + 1) for i in range(len(text))]


def _syllable_distance(a: str, b: str) -> int:
    """Number of differing syllables (tone-insensitive)."""
    pa, pb = _lazy_pinyin(a), _lazy_pinyin(b)
    if len(pa) != len(pb):
        return max(len(pa), len(pb))
    return sum(1 for x, y in zip(pa, pb) if x != y)


def find_similar_errors(
    text: str,
    wrong: str,
    correct: str,
    max_contexts: int = 3,
    context_chars: int = 12,
) -> List[Candidate]:
    """Find token-aligned occurrences that look like the same mis-hearing.

    Two accepted patterns, both requiring exact word boundaries:
    * **同音** -- identical pinyin, different characters (亚培 / 雅培);
    * **近音换一字** -- exactly one syllable differs *and* exactly one character
      differs (挠动脉 / 桡动脉).

    Anything else is left to the human, because a loose character-distance rule
    invents "errors" out of ordinary word boundaries.
    """
    wrong, correct = wrong.strip(), correct.strip()
    width = len(wrong)
    if width < 2 or not _CJK.search(wrong):
        return []          # single characters are too ambiguous to propagate

    pinyin_wrong = _lazy_pinyin(wrong)
    spans = _token_spans(text)
    found: Dict[str, Candidate] = {}

    for i in range(len(spans)):
        for j in range(i + 1, len(spans) + 1):
            a, b = spans[i][0], spans[j - 1][1]
            length = b - a
            if length > width:
                break
            if length != width:
                continue
            window = text[a:b]
            if window == wrong or window == correct:
                break
            if not all(_CJK.match(ch) for ch in window):
                break

            differing = {window[k] for k in range(width) if window[k] != wrong[k]}
            if differing and differing <= _FILLERS:
                break

            py = _lazy_pinyin(window)
            homophone = py == pinyin_wrong
            one_syllable = homophone or (
                _syllable_distance(window, wrong) == 1
                and _char_distance(window, wrong) == 1
            )
            if not one_syllable:
                break

            ctx_start = max(0, a - context_chars)
            ctx_end = min(len(text), b + context_chars)
            snippet = text[ctx_start:ctx_end].replace("\n", " ")
            cand = found.get(window)
            if cand is None:
                cand = Candidate(text=window, count=0, pinyin_match=homophone,
                                 char_distance=_char_distance(window, wrong),
                                 contexts=[snippet])
                found[window] = cand
            cand.count += 1
            if len(cand.contexts) < max_contexts and snippet not in cand.contexts:
                cand.contexts.append(snippet)
            break

    exact = text.count(wrong)
    if exact:
        cand = found.get(wrong)
        if cand is None:
            found[wrong] = Candidate(text=wrong, count=exact, pinyin_match=True,
                                     char_distance=0,
                                     contexts=[])
        else:
            cand.count = exact

    return sorted(found.values(), key=lambda c: (not c.pinyin_match, c.char_distance, -c.count))


def apply_correction(text: str, wrong: str, correct: str,
                     extra_variants: Optional[Sequence[str]] = None) -> Tuple[str, int]:
    """Replace `wrong` and explicitly approved extra variants with `correct`."""
    total = 0
    out = text
    for variant in [wrong, *(extra_variants or [])]:
        if not variant or variant == correct or len(variant) < 2:
            continue
        n = out.count(variant)
        if n:
            out = out.replace(variant, correct)
            total += n
    return out, total


def summarise(result: PropagationResult) -> str:
    if not result.candidates:
        return f"没有发现「{result.wrong}」的其他疑似写法。"
    lines = [f"「{result.wrong}」→「{result.correct}」，发现 {len(result.candidates)} 种疑似写法："]
    for c in result.candidates:
        kind = "同音" if c.pinyin_match else f"字形差{c.char_distance}"
        lines.append(f"  - {c.text}（{kind}，{c.count} 处）：{c.contexts[0] if c.contexts else ''}")
    return "\n".join(lines)
