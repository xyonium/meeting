"""Meeting-minutes generation from a diarised transcript.

Design notes
------------
* **No external API by default.** Meeting content here is company strategy; the
  generator speaks OpenAI-compatible HTTP so it can point at the local LocalAI /
  vLLM instance, and never phones out unless explicitly configured.
* **Map-reduce, because local context is small.** The local 27B runs with a 16k
  context window while a 91-minute meeting is ~22k Chinese characters. The
  transcript is therefore split into overlapping chunks, each chunk produces a
  structured "partial notes" object, and a final pass merges them. This also keeps
  each call cheap enough to run on a shared GPU.
* **Reasoning models waste the whole budget.** Qwen3.x emits a long `reasoning`
  field before `content`; on a 4,200-character chunk the 4B spent the entire
  2,048-token budget thinking and returned empty JSON (finish=length). We now
  send `chat_template_kwargs={"enable_thinking": false}` (verified on both
  deployed models): the same chunk maps in ~5 s instead of minutes, and the
  empty-content retry is only a safety net.
* **Grounded, not creative.** Every prompt forbids inventing content, requires
  `待确认` when the transcript is unclear, and asks action items to quote the
  sentence they were derived from, so a human can verify each one.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

MINUTES_SCHEMA = {
    "overview": "一句话概括本次会议（≤60字）",
    "topics": [{"title": "议题名", "points": ["讨论要点，每条一句话"]}],
    "decisions": ["已达成的明确决议，逐条列出"],
    "action_items": [
        {"owner": "责任人（原文没有就写 待确认）", "task": "待办事项", "due": "时限（没有就写 未定）",
         "evidence": "支撑该待办的原文片段，≤30字"}
    ],
    "risks": ["风险、阻塞或未决问题"],
    "open_questions": ["尚未答复的问题"],
}

CHUNK_CHARS = 4200
CHUNK_OVERLAP = 300

SYSTEM_PROMPT = (
    "你是资深会议记录员，负责把带时间戳和说话人标注的会议逐字稿整理成结构化笔记。\n"
    "严格要求：\n"
    "1. 只依据逐字稿内容，绝对不要编造、不要补充常识、不要替发言人推理。\n"
    "2. 听不清或未明确表态的，写「待确认」，不要猜。\n"
    "3. 待办事项必须能在原文找到出处，并在 evidence 里给出原文片段。\n"
    "4. 只输出 JSON，不要 Markdown 代码块，不要任何解释文字。\n"
    "5. 中文输出。\n"
)


def render_schema() -> str:
    return json.dumps(MINUTES_SCHEMA, ensure_ascii=False, indent=2)


def _load_openai():
    try:
        import httpx  # noqa: F401
    except Exception:  # pragma: no cover
        pass


#: Big, slow, high-quality model -- used only for the (few) merge calls.
BIG_MODEL = "qwen3.8-27b-turbo-fable-cold-fusion-735-882-heretic-uncensored-neo-coder-max-mtp"
#: Small, fast model -- used for the (many) per-chunk extraction calls.
SMALL_MODEL = "qwen3.5-4b-artemis"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


def _with_v1(url: str) -> str:
    """Normalise an OpenAI-compatible base URL to end with ``/v1``."""
    base = url.strip().rstrip("/")
    if not base:
        return base
    return base if base.endswith("/v1") else base + "/v1"


def _default_base_url() -> str:
    """Resolve the OpenAI-compatible endpoint.

    In a container `127.0.0.1` is the container itself, not the host running
    LocalAI. When `MINUTES_LLM_BASE_URL` is not set we reuse `LOCALAI_BASE_URL`
    (already configured for ASR) instead of silently falling back to loopback.
    """
    explicit = os.environ.get("MINUTES_LLM_BASE_URL", "").strip()
    if explicit:
        return _with_v1(explicit)
    localai = os.environ.get("LOCALAI_BASE_URL", "").strip()
    if localai:
        return _with_v1(localai)
    return "http://127.0.0.1:8080/v1"


@dataclass
class LlmConfig:
    base_url: str = field(default_factory=_default_base_url)
    #: Model for per-chunk extraction. Measured on a 4,200-char chunk after
    #: disabling thinking: 4B ~5 s, 27B ~30-60 s, so the small model does the
    #: many extraction calls and only the merge/finalise pass uses the big one.
    map_model: str = os.environ.get("MINUTES_LLM_MAP_MODEL", SMALL_MODEL)
    #: Model for the merge/reduce passes.
    reduce_model: str = os.environ.get("MINUTES_LLM_REDUCE_MODEL", BIG_MODEL)
    api_key: str = os.environ.get("MINUTES_LLM_API_KEY", "")
    timeout: float = float(os.environ.get("MINUTES_LLM_TIMEOUT", "600"))
    max_tokens_map: int = int(os.environ.get("MINUTES_LLM_MAX_TOKENS_MAP", "2048"))
    max_tokens_reduce: int = int(os.environ.get("MINUTES_LLM_MAX_TOKENS_REDUCE", "4096"))
    #: Parallel extraction requests. The local llama.cpp server runs with
    #: LLAMACPP_PARALLEL=4, so 3 workers is safe and cuts wall time ~3x.
    parallel: int = int(os.environ.get("MINUTES_LLM_PARALLEL", "3"))
    #: Partials merged per reduce call; keeps each request inside the 16k context.
    reduce_group: int = int(os.environ.get("MINUTES_LLM_REDUCE_GROUP", "3"))
    #: Qwen3.x is a reasoning model: it emits a long `reasoning` field before
    #: `content`. For structured extraction that is pure cost -- measured on a
    #: 4,200-char chunk, the 4B burned the whole 2,048-token budget and returned
    #: empty JSON (finish=length). The flag is forwarded to llama.cpp's Jinja
    #: template as chat_template_kwargs; both deployed models honour it and the
    #: same chunk then maps in ~5 s.
    disable_thinking: bool = field(
        default_factory=lambda: _env_bool("MINUTES_LLM_DISABLE_THINKING", False)
    )
    temperature: float = 0.1


class MinutesGenerator:
    """Map-reduce minutes generator over an OpenAI-compatible endpoint."""

    def __init__(self, cfg: Optional[LlmConfig] = None) -> None:
        self.cfg = cfg or LlmConfig()
        self.calls = 0
        self.last_errors: List[str] = []
        #: Set to False after a server rejects chat_template_kwargs, so we do not
        #: retry the unsupported field on every chunk of a long meeting.
        self._supports_chat_template_kwargs = True

    # ------------------------------------------------------------------ LLM IO
    def _chat(self, system: str, user: str, model: Optional[str] = None,
              max_tokens: Optional[int] = None) -> str:
        import urllib.error
        import urllib.request

        budget = max_tokens or self.cfg.max_tokens_map
        use_model = model or self.cfg.map_model
        for attempt in (1, 2):
            payload = {
                "model": use_model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": self.cfg.temperature,
                "max_tokens": budget,
                "stream": False,
            }
            if self.cfg.disable_thinking and self._supports_chat_template_kwargs:
                # llama.cpp forwards this into the model's Jinja chat template.
                # Without it, Qwen3.x spends the whole token budget on
                # `reasoning` and `content` comes back empty.
                payload["chat_template_kwargs"] = {"enable_thinking": False}

            # A strict OpenAI-compatible server may reject the non-standard
            # chat_template_kwargs field with 400/422. Strip it and retry once;
            # otherwise a LocalAI/Ollama -> cloud switch would break every chunk.
            while True:
                req = urllib.request.Request(
                    self.cfg.base_url.rstrip("/") + "/chat/completions",
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        **({"Authorization": f"Bearer {self.cfg.api_key}"} if self.cfg.api_key else {}),
                    },
                )
                self.calls += 1
                try:
                    with urllib.request.urlopen(req, timeout=self.cfg.timeout) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    break
                except urllib.error.HTTPError as exc:
                    if (
                        "chat_template_kwargs" in payload
                        and self._supports_chat_template_kwargs
                        and exc.code in (400, 422)
                    ):
                        detail = exc.read().decode("utf-8", "ignore")[:200]
                        logger.warning(
                            "Server rejected chat_template_kwargs (HTTP %s: %s); "
                            "retrying without it", exc.code, detail,
                        )
                        self._supports_chat_template_kwargs = False
                        payload.pop("chat_template_kwargs", None)
                        continue
                    self.last_errors.append(f"call failed: {exc}")
                    raise
                except Exception as exc:
                    self.last_errors.append(f"call failed: {exc}")
                    raise

            choice = (data.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content") or ""
            if content.strip():
                return content
            # Reasoning model burned the budget on thinking: retry with more room.
            if attempt == 1:
                logger.warning("Empty content (finish=%s); retrying with a larger token budget.",
                               choice.get("finish_reason"))
                budget = max(budget * 2, 4096)
                continue
            self.last_errors.append("empty content after retry")
            return ""
        return ""

    # ------------------------------------------------------------------ parsing
    @staticmethod
    def _extract_json(text: str) -> Optional[Dict[str, Any]]:
        if not text:
            return None
        t = text.strip()
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
        start = t.find("{")
        end = t.rfind("}")
        if start < 0 or end <= start:
            return None
        for candidate in (t[start : end + 1],):
            try:
                return json.loads(candidate)
            except Exception:
                pass
        # last resort: trim trailing commas
        try:
            return json.loads(re.sub(r",\s*([}\]])", r"\1", t[start : end + 1]))
        except Exception:
            return None

    # ------------------------------------------------------------------ chunking
    @staticmethod
    def chunk_transcript(transcript: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> List[str]:
        """Split on line boundaries so a turn is never cut in half."""
        lines = [ln for ln in transcript.splitlines() if ln.strip()]
        chunks: List[str] = []
        cur: List[str] = []
        cur_len = 0
        for ln in lines:
            if cur_len + len(ln) > size and cur:
                chunks.append("\n".join(cur))
                tail: List[str] = []
                tail_len = 0
                for prev in reversed(cur):
                    if tail_len + len(prev) > overlap:
                        break
                    tail.insert(0, prev)
                    tail_len += len(prev)
                cur = tail
                cur_len = tail_len
            cur.append(ln)
            cur_len += len(ln)
        if cur:
            chunks.append("\n".join(cur))
        return chunks

    # ------------------------------------------------------------------ steps
    def _map_chunk(self, chunk: str, idx: int, total: int,
                   model: Optional[str] = None) -> Dict[str, Any]:
        user = (
            f"下面是会议逐字稿的第 {idx}/{total} 段（可能与其他段重叠，重叠部分请勿重复计入）。\n"
            f"请据此段整理笔记，严格按以下 JSON 结构输出：\n{render_schema()}\n\n"
            f"逐字稿：\n{chunk}"
        )
        raw = self._chat(SYSTEM_PROMPT, user, model=model or self.cfg.map_model,
                         max_tokens=self.cfg.max_tokens_map)
        parsed = self._extract_json(raw)
        if parsed is None:
            self.last_errors.append(f"chunk {idx}: unparsable output")
            return {}
        return parsed

    def _finalise(self, consolidated: Dict[str, Any], meta: str,
                 person_hints: Sequence[str]) -> Dict[str, Any]:
        """One small call that writes the overview and tightens wording.

        Input is the already-consolidated, size-capped notes, so the request and the
        reply both stay small -- which is what makes this step reliable on a 16k
        context.  Anything the model drops is restored from `consolidated`, so a
        failure here degrades to "no overview" rather than losing the meeting.
        """
        names = "、".join(person_hints) if person_hints else "（未知）"
        payload = {k: v for k, v in consolidated.items() if not k.startswith("_")}
        user = (
            f"{meta}"
            f"会议中人们被这样称呼：{names}\n"
            "下面是已经合并去重的会议笔记。请完成两件事：\n"
            "1. 写一句不超过 60 字的会议概览（overview）。\n"
            "2. 在不增删事实的前提下，润色议题要点、决议与待办表述。\n"
            "3. 只有当原文依据（evidence）里明确出现某个称呼时，才把它填进待办的 owner，"
            "否则保持「待确认」，绝对不要猜。\n"
            f"严格按以下 JSON 结构输出：\n{render_schema()}\n\n"
            f"已合并笔记：\n{json.dumps(payload, ensure_ascii=False)}"
        )
        try:
            raw = self._chat(
                SYSTEM_PROMPT.replace("5. 中文输出。", "5. 中文输出；不得增删事实。"),
                user,
                model=self.cfg.reduce_model,
                max_tokens=self.cfg.max_tokens_reduce,
            )
            parsed = self._extract_json(raw)
        except Exception as exc:
            self.last_errors.append(f"finalise: {exc}")
            parsed = None

        if not parsed:
            self.last_errors.append("finalise: unparsable output, keeping consolidated notes")
            return consolidated

        out = dict(consolidated)
        if parsed.get("overview"):
            out["overview"] = str(parsed["overview"]).strip()
        # Only accept model-side structural changes that keep content; never let a
        # bad reply empty the minutes.
        for key in ("topics", "decisions", "action_items", "risks", "open_questions"):
            val = parsed.get(key)
            if isinstance(val, list) and len(val) >= max(1, len(consolidated.get(key) or []) // 2):
                out[key] = val
        return out

    # ------------------------------------------------------------------ fallback
    @staticmethod
    def _fallback_merge(parts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        out = {"overview": "", "topics": [], "decisions": [],
               "action_items": [], "risks": [], "open_questions": []}
        for p in parts:
            for k in ("decisions", "risks", "open_questions"):
                for item in (p.get(k) or []):
                    if item and item not in out[k]:
                        out[k].append(item)
            for t in (p.get("topics") or []):
                out["topics"].append(t)
            for a in (p.get("action_items") or []):
                out["action_items"].append(a)
        return out

    # ------------------------------------------------------------------ public API
    def generate(
        self,
        transcript_markdown: str,
        title: str = "会议纪要",
        meta: Optional[Dict[str, Any]] = None,
        partials_path: Optional[str] = None,
        reuse_partials: bool = False,
    ) -> Dict[str, Any]:
        """Produce structured minutes plus a rendered Markdown document."""
        t0 = time.time()
        body = _strip_markdown_header(transcript_markdown)
        chunks = self.chunk_transcript(body)
        logger.info("Minutes: %d chunks over %d chars (map=%s reduce=%s parallel=%d)",
                    len(chunks), len(body), self.cfg.map_model, self.cfg.reduce_model,
                    self.cfg.parallel)

        # Short meetings do not need the fast extractor: with only one or two chunks
        # the extra quality of the big model costs a minute or two, well worth it.
        # (Measured failure of the 4B on a 3-minute clip: it turned 高分子 into 过敏病.)
        # Keep this local: mutating self.cfg would make a reused generator run the
        # *next* long meeting on the 27B for every chunk.
        extract_model = self.cfg.map_model
        if len(chunks) <= 2 and self.cfg.map_model != self.cfg.reduce_model:
            logger.info("  short transcript -> using the strong model for extraction too")
            extract_model = self.cfg.reduce_model

        cached: Optional[List[Dict[str, Any]]] = None
        if reuse_partials and partials_path and os.path.exists(partials_path):
            try:
                cached = json.load(open(partials_path, encoding="utf-8"))
                logger.info("  reusing %d cached partials", len(cached))
            except Exception as exc:
                logger.warning("  could not reuse partials: %s", exc)

        # Extraction runs in parallel: the local server is configured for 4
        # concurrent slots and each chunk is an independent request.
        parts: List[Dict[str, Any]] = [{} for _ in chunks]
        if cached and len(cached) == len(chunks):
            parts = cached
            logger.info("  skipped extraction (cached)")
            workers = 0
        else:
            workers = max(1, min(self.cfg.parallel, len(chunks)))
        done = 0
        if workers == 0:
            pass
        elif workers == 1:
            for i, ch in enumerate(chunks, 1):
                try:
                    parts[i - 1] = self._map_chunk(ch, i, len(chunks), model=extract_model)
                except Exception as exc:
                    self.last_errors.append(f"chunk {i}: {exc}")
                done += 1
                logger.info("  chunk %d/%d done", done, len(chunks))
        else:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(self._map_chunk, ch, i, len(chunks), extract_model): i
                    for i, ch in enumerate(chunks, 1)
                }
                for fut in as_completed(futures):
                    i = futures[fut]
                    try:
                        parts[i - 1] = fut.result()
                    except Exception as exc:
                        self.last_errors.append(f"chunk {i}: {exc}")
                    done += 1
                    logger.info("  chunk %d/%d done", done, len(chunks))

        # Fail loudly instead of returning an empty document. An empty extraction
        # almost always means the model endpoint is unreachable (wrong base URL from
        # inside a container, model not loaded), and silently handing back a blank
        # minutes file looks like success.
        if not any(p for p in parts):
            raise RuntimeError(
                "所有分段整理都失败了：无法从 %s 的模型 %s 取得可用结果。"
                "请检查 MINUTES_LLM_BASE_URL 是否可达（容器内 127.0.0.1 指向容器自身）、"
                "模型是否已加载。最近错误：%s"
                % (self.cfg.base_url, self.cfg.map_model, "; ".join(self.last_errors[-3:]) or "(none)")
            )

        if partials_path:
            try:
                os.makedirs(os.path.dirname(partials_path) or ".", exist_ok=True)
                json.dump(parts, open(partials_path, "w", encoding="utf-8"),
                          ensure_ascii=False, indent=2)
                logger.info("  partials cached at %s", partials_path)
            except Exception as exc:
                self.last_errors.append(f"partial cache: {exc}")

        meta_line = ""
        if meta:
            meta_line = "会议元信息：" + json.dumps(meta, ensure_ascii=False) + "\n"

        consolidated = consolidate_parts(parts)
        stats = consolidated.pop("_stats", {})
        logger.info("  consolidated: topics %d->%d, decisions %d->%d, actions %d->%d",
                    stats.get("input_topics", 0), len(consolidated["topics"]),
                    stats.get("input_decisions", 0), len(consolidated["decisions"]),
                    stats.get("input_actions", 0), len(consolidated["action_items"]))

        person_hints = extract_person_hints(body)
        logger.info("  person hints: %s", "、".join(person_hints) or "(none)")
        minutes = self._finalise(consolidated, meta_line, person_hints)
        minutes = sanitize_minutes(minutes)

        minutes.setdefault("overview", "")
        for k in ("topics", "decisions", "action_items", "risks", "open_questions"):
            minutes.setdefault(k, [])

        return {
            "minutes": minutes,
            "markdown": render_minutes_markdown(minutes, title=title, meta=meta),
            "chunks": len(chunks),
            "consolidation": stats,
            "person_hints": person_hints,
            "llm_calls": self.calls,
            "elapsed_sec": round(time.time() - t0, 1),
            "errors": self.last_errors,
        }


_SPEAKER_LABEL_RE = re.compile(r"(?:本地参会人|远端参会人|Speaker)\s*\d+\s*[:：]?\s*")
_TS_PREFIX_RE = re.compile(r"^\*{0,2}\[[\d:]+\s*-\s*[\d:]+\]\s*")


def sanitize_minutes(minutes: Dict[str, Any]) -> Dict[str, Any]:
    """Remove artefacts the model copies out of the transcript.

    Blind diarisation only knows `Speaker 1..N`, and the model happily writes that
    into the owner column, where it means nothing to a reader -- worse, it looks like
    an attribution. Anything that is only a diarisation label becomes 待确认, and
    speaker labels / timestamps are stripped from quoted evidence so the quote reads
    as speech rather than as transcript markup.
    """
    out = dict(minutes)
    actions = []
    for a in (minutes.get("action_items") or []):
        if not isinstance(a, dict):
            actions.append({"owner": "待确认", "task": str(a), "due": "未定", "evidence": ""})
            continue
        rec = dict(a)
        owner = str(rec.get("owner") or "").strip()
        if not owner or _SPEAKER_LABEL_RE.match(owner) or re.fullmatch(r"(?:Speaker|参会人)\s*\d+", owner):
            rec["owner"] = "待确认"
        ev = str(rec.get("evidence") or "")
        ev = _TS_PREFIX_RE.sub("", ev)
        ev = _SPEAKER_LABEL_RE.sub("", ev).strip()
        rec["evidence"] = ev
        actions.append(rec)
    out["action_items"] = actions
    for key in ("decisions", "risks", "open_questions"):
        cleaned = []
        for item in (minutes.get(key) or []):
            text = str(item)
            text = _TS_PREFIX_RE.sub("", text)
            text = _SPEAKER_LABEL_RE.sub("", text).strip()
            if text:
                cleaned.append(text)
        out[key] = cleaned
    topics = []
    for t in (minutes.get("topics") or []):
        if isinstance(t, dict):
            topics.append({
                "title": _SPEAKER_LABEL_RE.sub("", str(t.get("title", ""))).strip(),
                "points": [_SPEAKER_LABEL_RE.sub("", str(p)).strip()
                           for p in (t.get("points") or []) if str(p).strip()],
            })
    out["topics"] = topics
    return out


def _strip_markdown_header(md: str) -> str:
    """Drop the service's own header so the model sees only the dialogue."""
    marker = "## 带说话人逐字稿"
    idx = md.find(marker)
    return md[idx + len(marker):] if idx >= 0 else md


def render_minutes_markdown(minutes: Dict[str, Any], title: str = "会议纪要",
                            meta: Optional[Dict[str, Any]] = None) -> str:
    L: List[str] = [f"# {title}", ""]
    if meta:
        for k, v in meta.items():
            if v:
                L.append(f"- {k}：{v}")
        L.append("")
    if minutes.get("overview"):
        L += ["## 会议概览", "", str(minutes["overview"]).strip(), ""]

    topics = minutes.get("topics") or []
    if topics:
        L += ["## 议题与讨论要点", ""]
        for i, t in enumerate(topics, 1):
            if isinstance(t, dict):
                L.append(f"### {i}. {t.get('title', '未命名议题')}")
                for p in (t.get("points") or []):
                    L.append(f"- {p}")
            else:
                L.append(f"### {i}. {t}")
            L.append("")

    decisions = minutes.get("decisions") or []
    if decisions:
        L += ["## 决议", ""]
        L += [f"- {d}" for d in decisions]
        L.append("")

    actions = minutes.get("action_items") or []
    if actions:
        L += ["## 待办事项", "", "| # | 责任人 | 事项 | 时限 | 原文依据 |", "| ---: | :--- | :--- | :--- | :--- |"]
        for i, a in enumerate(actions, 1):
            if isinstance(a, dict):
                L.append(
                    f"| {i} | {a.get('owner', '待确认')} | {a.get('task', '')} | "
                    f"{a.get('due', '未定')} | {a.get('evidence', '')} |"
                )
            else:
                L.append(f"| {i} | 待确认 | {a} | 未定 | |")
        L.append("")

    risks = minutes.get("risks") or []
    if risks:
        L += ["## 风险与阻塞", ""] + [f"- {r}" for r in risks] + [""]

    questions = minutes.get("open_questions") or []
    if questions:
        L += ["## 未决问题", ""] + [f"- {q}" for q in questions] + [""]

    return "\n".join(L)

# ---------------------------------------------------------------------------
# Deterministic consolidation
# ---------------------------------------------------------------------------
def _norm_text(t: str) -> str:
    return re.sub(r"[\s，。、；：！？,.;:!?（）()\-—\"\u201c\u201d\u2018\u2019]", "", str(t or ""))


def _similarity(a: str, b: str) -> float:
    """Character-bigram Jaccard over punctuation-free text."""
    a, b = _norm_text(a), _norm_text(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ga = {a[i : i + 2] for i in range(max(0, len(a) - 1))}
    gb = {b[i : i + 2] for i in range(max(0, len(b) - 1))}
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def _dedupe_strings(items: Sequence[Any], threshold: float = 0.72) -> List[str]:
    """Keep the first of each cluster of near-identical strings."""
    out: List[str] = []
    for raw in items:
        if isinstance(raw, dict):
            text = raw.get("task") or raw.get("title") or json.dumps(raw, ensure_ascii=False)
        else:
            text = str(raw)
        text = text.strip()
        if len(_norm_text(text)) < 3:
            continue
        if any(_similarity(text, kept) >= threshold for kept in out):
            continue
        out.append(text)
    return out


def _dedupe_actions(items: Sequence[Any], threshold: float = 0.72) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for raw in items:
        if isinstance(raw, dict):
            task = str(raw.get("task") or raw.get("title") or "").strip()
            rec = {
                "owner": str(raw.get("owner") or "待确认").strip() or "待确认",
                "task": task,
                "due": str(raw.get("due") or "未定").strip() or "未定",
                "evidence": str(raw.get("evidence") or "").strip(),
            }
        else:
            rec = {"owner": "待确认", "task": str(raw).strip(), "due": "未定", "evidence": ""}
        if len(_norm_text(rec["task"])) < 3:
            continue
        if any(_similarity(rec["task"], x["task"]) >= threshold for x in out):
            continue
        out.append(rec)
    return out


def _merge_topics(topics: Sequence[Any], threshold: float = 0.50) -> List[Dict[str, Any]]:
    """Group topics whose titles are near-duplicates and merge their points."""
    merged: List[Dict[str, Any]] = []
    for raw in topics:
        if isinstance(raw, dict):
            title = str(raw.get("title") or "未命名议题").strip()
            points = [str(p).strip() for p in (raw.get("points") or []) if str(p).strip()]
        else:
            title, points = str(raw).strip(), []
        if not title:
            continue
        target = None
        for m in merged:
            if _similarity(title, m["title"]) >= threshold:
                target = m
                break
        if target is None:
            merged.append({"title": title, "points": _dedupe_strings(points, 0.80)})
        else:
            if len(title) > len(target["title"]) and len(title) <= len(target["title"]) + 8:
                pass
            target["points"] = _dedupe_strings(list(target["points"]) + points, 0.80)
    return merged


def consolidate_parts(parts: Sequence[Dict[str, Any]],
                      max_topics: int = 8, max_decisions: int = 12,
                      max_actions: int = 15, max_risks: int = 8,
                      max_questions: int = 8) -> Dict[str, Any]:
    """Merge per-chunk notes deterministically.

    LLM-based merging proved unreliable here: the local 27B truncated the merged
    JSON three times out of four on a real 91-minute meeting ("unparsable output",
    falling back to concatenation), leaving 29 unmerged topics. Deduplicating and
    grouping in Python is exact, instant, and cannot fail, so the model is reserved
    for writing the prose summary.
    """
    topics: List[Any] = []
    decisions: List[Any] = []
    actions: List[Any] = []
    risks: List[Any] = []
    questions: List[Any] = []
    overview_bits: List[str] = []

    for p in parts:
        if not isinstance(p, dict):
            continue
        topics.extend(p.get("topics") or [])
        decisions.extend(p.get("decisions") or [])
        actions.extend(p.get("action_items") or [])
        risks.extend(p.get("risks") or [])
        questions.extend(p.get("open_questions") or [])
        if p.get("overview"):
            overview_bits.append(str(p["overview"]).strip())

    merged_topics = _merge_topics(topics)
    merged_topics.sort(key=lambda t: len(t["points"]), reverse=True)

    return {
        "overview": max(overview_bits, key=len) if overview_bits else "",
        "topics": merged_topics[:max_topics],
        "decisions": _dedupe_strings(decisions, 0.72)[:max_decisions],
        "action_items": _dedupe_actions(actions)[:max_actions],
        "risks": _dedupe_strings(risks, 0.72)[:max_risks],
        "open_questions": _dedupe_strings(questions, 0.72)[:max_questions],
        "_stats": {
            "input_topics": len(topics),
            "input_decisions": len(decisions),
            "input_actions": len(actions),
        },
    }


HONORIFIC_RE = re.compile(r"[\u4e00-\u9fff]{1,2}(?:院士|老师|主任|经理|博士|教授|工|总)")

#: Characters that must never start a person reference; they are function words, so a
#: match like "一个工" (from 一个工作) is an artefact rather than a person.
_FUNCTION_CHARS = set(
    "一这那个些有做说去来在和与及或就还也都很难最更不要会能可我你他她它们的地得了着过"
    "上下里外前后来后多少几每各另别再又才只但而且如果因所虽则于是被把让给对从向到"
)


def extract_person_hints(transcript: str, top_n: int = 10) -> List[str]:
    """Collect how people are addressed in the transcript.

    Blind diarisation yields Speaker 1..N, so action items end up with no owner.
    The transcript itself names people ("肖总", "王老师", "彭院士"), so those forms
    are offered to the model as attribution candidates -- still grounded in text,
    never invented.
    """
    counts: Dict[str, int] = {}
    for m in HONORIFIC_RE.findall(transcript):
        prefix = m[:-2] if m.endswith(("院士",)) else (
            m[:-2] if m.endswith(("老师", "主任", "经理", "博士", "教授")) else m[:-1])
        if not prefix or prefix[0] in _FUNCTION_CHARS:
            continue
        if len(prefix) > 1 and (prefix[0] in _FUNCTION_CHARS or prefix[-1] in _FUNCTION_CHARS):
            continue
        counts[m] = counts.get(m, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    return [name for name, n in ranked if n >= 2][:top_n]
