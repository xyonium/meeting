#!/usr/bin/env python3
"""CLI runner to benchmark diarization + ASR engines on a real meeting audio file."""
import argparse
import json
import logging
from pathlib import Path

from app.pipeline import MeetingPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to audio/video file")
    parser.add_argument("--output-dir", required=True, help="Directory to write results")
    parser.add_argument("--engines", default="qwen3_asr,paraformer", help="Comma-separated engines")
    parser.add_argument("--num-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=6)
    parser.add_argument("--start-sec", type=float, default=None)
    parser.add_argument("--duration-sec", type=float, default=None)
    parser.add_argument(
        "--context",
        default="",
        help="Hotword / biasing context (attendee names, company terms). Improves proper-noun recall.",
    )
    parser.add_argument("--qwen-model-path", default="/models/qwen3-asr-1.7b")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline = MeetingPipeline(
        device="cuda:0",
        qwen_model_path=args.qwen_model_path,
        lexicon_path="/data/lexicon.json",
        seed_lexicon_path="app/seed_lexicon.json",
    )

    for eng in [e.strip() for e in args.engines.split(",") if e.strip()]:
        res = pipeline.process_file(
            input_path=args.input,
            asr_engine=eng,
            language="Chinese",
            context=args.context,
            num_speakers=args.num_speakers,
            max_speakers=args.max_speakers,
            start_sec=args.start_sec,
            duration_sec=args.duration_sec,
        )
        if args.start_sec or args.duration_sec:
            suffix = f"_{int(args.start_sec or 0)}_{int(args.duration_sec or 0)}s"
        else:
            suffix = "_full"
        if args.context:
            suffix += "_hotword"
        (out_dir / f"transcript_{eng}{suffix}.md").write_text(res["markdown"], encoding="utf-8")
        (out_dir / f"transcript_{eng}{suffix}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"[DONE] engine={eng} audio={res['audio_duration_sec']}s "
            f"speakers={res['num_speakers']} diar={res['diarization_time_sec']}s "
            f"asr={res['asr_time_sec']}s total={res['total_time_sec']}s"
        )


if __name__ == "__main__":
    main()
