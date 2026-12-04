#!/usr/bin/env python3
"""Generate structured meeting minutes from a diarised transcript.

Runs fully against a local OpenAI-compatible endpoint (LocalAI / vLLM) so the
company's meeting content never leaves the network.

Example:
    python3 /app/scripts/cli_minutes.py \
        --transcript /meeting/v04_full.md --out /out/minutes.md --json-out /out/minutes.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

sys.path.insert(0, "/app")
from app.minutes import LlmConfig, MinutesGenerator  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcript", required=True, help="markdown transcript from the ASR service")
    ap.add_argument("--out", required=True, help="minutes markdown output")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--title", default="会议纪要")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--map-model", default=None)
    ap.add_argument("--reduce-model", default=None)
    ap.add_argument("--parallel", type=int, default=None)
    ap.add_argument("--partials", default=None, help="cache/reuse per-chunk partial notes")
    ap.add_argument("--reuse-partials", action="store_true")
    ap.add_argument("--dump-chunks", action="store_true", help="only print chunking stats")
    args = ap.parse_args()

    md = open(args.transcript, encoding="utf-8").read()
    cfg = LlmConfig()
    if args.base_url:
        cfg.base_url = args.base_url
    if args.model:
        cfg.model = args.model
    if args.map_model:
        cfg.map_model = args.map_model
    if args.reduce_model:
        cfg.reduce_model = args.reduce_model
    if args.parallel:
        cfg.parallel = args.parallel

    gen = MinutesGenerator(cfg)
    if args.dump_chunks:
        body = md
        chunks = gen.chunk_transcript(body)
        print(f"chars={len(body)} chunks={len(chunks)} sizes={[len(c) for c in chunks]}")
        return

    res = gen.generate(md, title=args.title, meta={"来源逐字稿": args.transcript},
                       partials_path=args.partials, reuse_partials=args.reuse_partials)
    open(args.out, "w", encoding="utf-8").write(res["markdown"])
    if args.json_out:
        json.dump(res, open(args.json_out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    m = res["minutes"]
    print(f"[DONE] chunks={res['chunks']} llm_calls={res['llm_calls']} "
          f"elapsed={res['elapsed_sec']}s  topics={len(m.get('topics') or [])} "
          f"decisions={len(m.get('decisions') or [])} actions={len(m.get('action_items') or [])}")
    if res["errors"]:
        print(f"[WARN] {len(res['errors'])} issue(s): {res['errors'][:4]}")


if __name__ == "__main__":
    main()
