"""Deterministic post-ASR lexicon normalisation (domain terms & person names).

Design goals
------------
* **Zero hallucination risk** — only literal, curated substitutions; never invents text.
* **Accumulates from user corrections** — the Nextcloud app turns "this word is wrong,
  it should be X" into a new variant entry, which then applies to every future run.
* **Fails safe** — refuses substitutions that could damage legitimate text
  (single characters, variants that are substrings of the canonical term,
  variants that collide with an everyday word).

Store format (JSON)
-------------------
{
  "version": 1,
  "entries": {
    "雅培": {
       "canonical": "雅培",
       "variants": ["亚培", "亚微", "亚博", "雅河"],
       "category": "brand",
       "note": "",
       "created_at": "...",
       "updated_at": "...",
       "hits": 0
    }
  },
  "blocklist": ["我们", "这个", ...]   # never substitute these strings
}
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MIN_VARIANT_LEN = 2          # never substitute a single character
DEFAULT_BLOCKLIST = [
    # high-frequency everyday words that must never be rewritten by accident
    "我们", "你们", "他们", "这个", "那个", "什么", "怎么", "就是", "因为",
    "所以", "但是", "然后", "现在", "可以", "没有", "一个", "这样", "那样",
    "时候", "问题", "东西", "事情", "地方", "感觉", "觉得", "应该", "需要",
    "一下", "一些", "这些", "那些", "自己", "大家", "老师", "学生", "公司",
]


# Chinese SI prefixes: a variant that *ends* with one of these is very likely part of
# a measurement word (亚微米 / 亚微秒 / 亚微克 ...) rather than a mis-heard brand name.
SI_PREFIX_TAIL = "微纳毫千百分之数"
SI_UNIT_HEAD = "米秒克升安伏瓦欧赫帕焦卡摩尔牛特巴贝"
# Protected 2-char combinations: if the characters immediately around the variant form
# one of these, the variant is inside a different legitimate word.
PROTECTED_AFTER = {
    "米", "秒", "克", "升", "安", "伏", "瓦", "欧", "赫", "帕", "焦", "卡",
    "摩", "尔", "牛", "特", "巴", "贝", "级", "度", "量", "型",
}
PROTECTED_BEFORE = {"亚", "超", "纳", "微", "毫"}


@dataclass
class Substitution:
    variant: str
    canonical: str
    count: int


class LexiconStore:
    """Persistent canonical-term / mis-transcription map with safe application."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: Dict[str, dict] = {}
        self._blocklist: List[str] = list(DEFAULT_BLOCKLIST)
        self._load()

    # ------------------------------------------------------------------ io
    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._entries = data.get("entries", {})
            extra = data.get("blocklist", [])
            self._blocklist = list(dict.fromkeys(DEFAULT_BLOCKLIST + list(extra)))
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Failed to load lexicon %s: %s", self.path, exc)
            self._entries = {}

    def _save(self) -> None:
        payload = {
            "version": 1,
            "entries": self._entries,
            "blocklist": [b for b in self._blocklist if b not in DEFAULT_BLOCKLIST],
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    # ------------------------------------------------------------- mutation
    def upsert(
        self,
        canonical: str,
        variants: List[str],
        category: str = "term",
        note: str = "",
        guards: Optional[List[str]] = None,
        scope: str = "global",
    ) -> dict:
        canonical = canonical.strip()
        if not canonical:
            raise ValueError("canonical must not be empty")

        now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        entry = self._entries.get(canonical, {
            "canonical": canonical,
            "variants": [],
            "category": category,
            "note": note,
            "created_at": now,
            "hits": 0,
        })

        rejected: List[str] = []
        clean: List[str] = []
        for v in variants:
            v = v.strip()
            if not v:
                continue
            reason = self._reject_reason(v, canonical)
            if reason:
                rejected.append(f"{v}({reason})")
                continue
            clean.append(v)

        merged = list(dict.fromkeys(entry.get("variants", []) + clean))
        entry["variants"] = merged
        existing_guards = entry.get("guards", [])
        if guards:
            existing_guards = list(dict.fromkeys(existing_guards + [g.strip() for g in guards if g.strip()]))
        entry["guards"] = existing_guards
        entry["scope"] = scope or entry.get("scope", "global")
        entry["category"] = category or entry.get("category", "term")
        if note:
            entry["note"] = note
        entry["updated_at"] = now
        self._entries[canonical] = entry
        self._save()
        return {"entry": entry, "rejected": rejected}

    def add_correction(self, wrong: str, correct: str, category: str = "term") -> dict:
        """Record one user correction: `wrong` was produced, it should be `correct`."""
        return self.upsert(correct, [wrong], category=category)

    def delete(self, canonical: str) -> bool:
        if canonical in self._entries:
            del self._entries[canonical]
            self._save()
            return True
        return False

    def list_entries(self) -> List[dict]:
        return sorted(self._entries.values(), key=lambda e: e["canonical"])

    # ------------------------------------------------------------ guardrails
    def _reject_reason(self, variant: str, canonical: str) -> Optional[str]:
        if variant == canonical:
            return "identical-to-canonical"
        if len(variant) < MIN_VARIANT_LEN:
            return "too-short"
        if variant in self._blocklist:
            return "blocklisted"
        # A variant that is a substring of the canonical term would corrupt it,
        # e.g. variant "中心" for canonical "中心静脉".
        if variant in canonical:
            return "substring-of-canonical"
        # ...and so would a canonical that is a substring of the variant,
        # e.g. variant "亚培股份" for canonical "亚培" is ambiguous.
        if canonical in variant:
            return "canonical-inside-variant"
        return None

    # ------------------------------------------------------------ application
    def _pairs(self) -> List[Tuple[str, str, List[str]]]:
        """(variant, canonical, guards), longest variant first for deterministic behaviour."""
        pairs: List[Tuple[str, str, List[str]]] = []
        for entry in self._entries.values():
            canonical = entry["canonical"]
            guards = entry.get("guards", []) or []
            for v in entry.get("variants", []):
                if self._reject_reason(v, canonical) is None:
                    pairs.append((v, canonical, guards))
        pairs.sort(key=lambda p: (-len(p[0]), p[0]))
        return pairs

    def _blocked_by_context(self, text: str, j: int, variant: str, guards: List[str]) -> bool:
        """True when this occurrence is inside a different legitimate word.

        Two independent guards:
        * explicit per-entry `guards` (e.g. 亚微米 for variant 亚微);
        * a general SI-prefix / unit rule, because 微/纳/毫 routinely introduce
          measurement words that a brand-name variant must not touch.
        """
        L = len(variant)
        for g in guards:
            if not g:
                continue
            start = j + L - len(g)
            for pos in (start, j):
                if pos >= 0 and text[pos : pos + len(g)] == g:
                    return True
            if g in text[max(0, j - len(g) + 1) : j + L + len(g) - 1]:
                return True

        # General rule: variant ending in a SI-prefix char followed by a unit char.
        if variant and variant[-1] in SI_PREFIX_TAIL:
            nxt = text[j + L] if j + L < len(text) else ""
            if nxt and (nxt in SI_UNIT_HEAD or nxt in PROTECTED_AFTER):
                return True
        # Variant *starting* with a measurement-prefix char (亚微/超微 ...) that is
        # immediately preceded by another such prefix is part of a longer compound.
        if variant and variant[0] in PROTECTED_BEFORE:
            prev = text[j - 1] if j > 0 else ""
            if prev and prev in PROTECTED_BEFORE:
                return True
        return False

    def apply(self, text: str) -> Tuple[str, List[Substitution]]:
        """Apply every safe substitution once, returning the rewritten text and a change log."""
        if not text:
            return text, []

        pairs = self._pairs()
        if not pairs:
            return text, []

        hits: Dict[Tuple[str, str], int] = {}
        blocked = 0
        out = text
        for variant, canonical, guards in pairs:
            if variant not in out:
                continue
            # Do not rewrite occurrences that are already part of the canonical term.
            count = 0
            pieces: List[str] = []
            i = 0
            while True:
                j = out.find(variant, i)
                if j < 0:
                    pieces.append(out[i:])
                    break
                # Skip if this occurrence sits inside an existing canonical term.
                overlaps_canonical = False
                c_len = len(canonical)
                for start in range(max(0, j - c_len + 1), j + 1):
                    if out[start : start + c_len] == canonical:
                        overlaps_canonical = True
                        break
                if not overlaps_canonical and self._blocked_by_context(out, j, variant, guards):
                    overlaps_canonical = True  # treat as "do not touch"
                    blocked += 1
                pieces.append(out[i:j])
                if overlaps_canonical:
                    pieces.append(variant)
                else:
                    pieces.append(canonical)
                    count += 1
                i = j + len(variant)
            out = "".join(pieces)
            if count:
                hits[(variant, canonical)] = count

        if blocked:
            logger.debug("Lexicon skipped %d context-blocked occurrence(s).", blocked)
        subs = [
            Substitution(variant=v, canonical=c, count=n)
            for (v, c), n in sorted(hits.items(), key=lambda kv: -kv[1])
        ]
        if subs:
            for entry in self._entries.values():
                for s in subs:
                    if s.canonical == entry["canonical"]:
                        entry["hits"] = int(entry.get("hits", 0)) + s.count
            self._save()
        return out, subs

    def apply_to_turns(self, turns: List[dict]) -> Tuple[List[dict], List[Substitution]]:
        """Apply to every turn's `text`, aggregating the change log."""
        agg: Dict[Tuple[str, str], int] = {}
        for t in turns:
            new_text, subs = self.apply(t.get("text", ""))
            t["text"] = new_text
            for s in subs:
                agg[(s.variant, s.canonical)] = agg.get((s.variant, s.canonical), 0) + s.count
        return turns, [
            Substitution(v, c, n) for (v, c), n in sorted(agg.items(), key=lambda kv: -kv[1])
        ]

    # ---------------------------------------------------------------- seeding
    def seed_if_empty(self, seed: List[dict]) -> None:
        if self._entries:
            return
        for item in seed:
            self.upsert(
                item["canonical"],
                item.get("variants", []),
                category=item.get("category", "term"),
                note=item.get("note", ""),
                guards=item.get("guards", []),
                scope=item.get("scope", "global"),
            )
        logger.info("Seeded lexicon with %d canonical terms.", len(seed))
