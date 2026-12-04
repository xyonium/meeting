"""End-to-end meeting transcription pipeline: ffmpeg -> diarization -> voiceprint -> ASR -> markdown."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import soundfile as sf

from app.asr_engines import LocalAIASREngine, ParaformerASREngine, Qwen3ASREngine
from app.cleanup import cleanup_turns
from app.multitrack import analyse_tracks, best_channel_audio
from app.reliability import score_segments, summarise as summarise_reliability
from app.diarizer import DiarizedSegment, MeetingDiarizer, SAMPLE_RATE
from app.lexicon import LexiconStore

logger = logging.getLogger(__name__)


@dataclass
class TranscriptTurn:
    start: float
    end: float
    speaker: str
    speaker_label: str
    match_score: Optional[float]
    channel: str
    text: str


def format_ts(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def extract_wav(
    src_path: str,
    dst_path: str,
    dual_channel: bool = False,
    start_sec: Optional[float] = None,
    duration_sec: Optional[float] = None,
) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if start_sec is not None:
        cmd += ["-ss", str(start_sec)]
    cmd += ["-i", src_path]
    if duration_sec is not None:
        cmd += ["-t", str(duration_sec)]
    channels = "2" if dual_channel else "1"
    cmd += ["-vn", "-ac", channels, "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", dst_path]
    subprocess.run(cmd, check=True)


class MeetingPipeline:
    def __init__(
        self,
        device: str = "cuda:0",
        qwen_model_path: str = "/models/qwen3-asr-1.7b",
        voiceprint_store_path: str = "/data/voiceprints.json",
        lexicon_path: str = "/data/lexicon.json",
        seed_lexicon_path: Optional[str] = None,
        asr_backend: Optional[str] = None,
        localai_url: Optional[str] = None,
        localai_model: Optional[str] = None,
    ) -> None:
        self.device = device
        self.diarizer = MeetingDiarizer(device=device, voiceprint_store_path=voiceprint_store_path)
        self._qwen_model_path = qwen_model_path

        # ASR_BACKEND=localai 时模型由 LocalAI 承载，本进程不再占显存；
        # 默认仍走本地引擎，切回来只需改环境变量。
        self.asr_backend = (asr_backend or os.environ.get("ASR_BACKEND", "local")).lower()
        self._qwen_engine_local = None
        self._localai_engine = None
        if self.asr_backend in ("localai", "remote"):
            self._localai_engine = LocalAIASREngine(
                base_url=localai_url or os.environ.get("LOCALAI_BASE_URL", "http://127.0.0.1:8080"),
                model=localai_model or os.environ.get("LOCALAI_ASR_MODEL", "qwen3-asr-batched"),
                concurrency=int(os.environ.get("LOCALAI_ASR_CONCURRENCY", "8")),
                api_key=os.environ.get("LOCALAI_API_KEY") or None,
            )
        self.paraformer_engine = ParaformerASREngine(device=device)

        # Domain lexicon: seeded once from a shipped seed file, then grown by user
        # corrections made in the Nextcloud app.
        self.lexicon_path = lexicon_path
        self.lexicon = LexiconStore(lexicon_path)
        if seed_lexicon_path and os.path.exists(seed_lexicon_path):
            try:
                seed = json.loads(open(seed_lexicon_path, encoding="utf-8").read())
                self.lexicon.seed_if_empty(seed.get("entries", seed))
            except Exception as exc:
                logger.warning("Could not seed lexicon from %s: %s", seed_lexicon_path, exc)

    def unload_models(self) -> dict:
        """Release every model we are holding, so another workload can use the card.

        Rebuilds the engines lazily on the next request, so this is a cache flush rather
        than a shutdown. Diarization models (CAM++/VAD) live inside FunASR and are dropped
        with them.
        """
        before = None
        try:
            import torch
            if torch.cuda.is_available():
                before = round(torch.cuda.memory_allocated() / 1e6, 1)
        except Exception:
            pass

        # qwen_engine 是延迟构造的属性，置空即释放；localai 模式下本来就没加载
        self._qwen_engine_local = None
        self.paraformer_engine = ParaformerASREngine(device=self.device)
        self.diarizer.unload_models()

        after = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                after = round(torch.cuda.memory_allocated() / 1e6, 1)
        except Exception:
            pass
        return {"freed_mb_estimate": (before - after) if (before is not None and after is not None) else None,
                "allocated_before_mb": before, "allocated_after_mb": after}

    def loaded_state(self) -> dict:
        return {
            "qwen3_asr_loaded": (
                self._qwen_engine_local is not None
                and self._qwen_engine_local._model is not None
            ),
            "asr_backend": self.asr_backend,
            "localai_model": getattr(self._localai_engine, "model", None),
            "device": self.device,
        }

    @property
    def qwen_engine(self):
        """本地 Qwen3-ASR 引擎，按需构造（localai 模式下不加载模型）。"""
        if self._qwen_engine_local is None:
            self._qwen_engine_local = Qwen3ASREngine(
                model_path=self._qwen_model_path, device=self.device
            )
        return self._qwen_engine_local

    def _get_engine(self, name: str):
        if name == "paraformer":
            return self.paraformer_engine
        if name == "localai":
            if self._localai_engine is None:
                self._localai_engine = LocalAIASREngine(
                    base_url=os.environ.get("LOCALAI_BASE_URL", "http://127.0.0.1:8080"),
                    model=os.environ.get("LOCALAI_ASR_MODEL", "qwen3-asr-batched"),
                    concurrency=int(os.environ.get("LOCALAI_ASR_CONCURRENCY", "8")),
                )
            return self._localai_engine
        if self.asr_backend in ("localai", "remote") and self._localai_engine is not None:
            return self._localai_engine
        return self.qwen_engine

    def process_file(
        self,
        input_path: str,
        asr_engine: str = "qwen3_asr",
        language: Optional[str] = "Chinese",
        context: str = "",
        num_speakers: Optional[int] = None,
        min_speakers: int = 1,
        max_speakers: int = 6,
        candidate_speakers: Optional[Sequence[str]] = None,
        voiceprint_threshold: float = 0.48,
        dual_channel: bool = False,
        start_sec: Optional[float] = None,
        duration_sec: Optional[float] = None,
        apply_cleanup: bool = True,
        apply_lexicon: bool = True,
        max_merged_turn_sec: float = 20.0,
    ) -> Dict:
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="meeting_") as tmpdir:
            wav_path = os.path.join(tmpdir, "audio.wav")
            extract_wav(
                input_path,
                wav_path,
                dual_channel=dual_channel,
                start_sec=start_sec,
                duration_sec=duration_sec,
            )

            wav_data, sr = sf.read(wav_path, dtype="float32")
            audio_duration = len(wav_data) / sr

            t_diar_start = time.time()
            all_segs: List[DiarizedSegment] = []
            channel_wavs: Dict[str, np.ndarray] = {}

            if dual_channel and wav_data.ndim == 2 and wav_data.shape[1] >= 2:
                left_path = os.path.join(tmpdir, "left_local.wav")
                right_path = os.path.join(tmpdir, "right_remote.wav")
                sf.write(left_path, wav_data[:, 0], sr)
                sf.write(right_path, wav_data[:, 1], sr)
                channel_wavs["local"] = wav_data[:, 0]
                channel_wavs["remote"] = wav_data[:, 1]

                segs_l, _ = self.diarizer.diarize(
                    left_path,
                    num_speakers=num_speakers,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    candidate_speakers=candidate_speakers,
                    voiceprint_threshold=voiceprint_threshold,
                    channel_label="local",
                    speaker_prefix="本地参会人",
                )
                segs_r, _ = self.diarizer.diarize(
                    right_path,
                    min_speakers=1,
                    max_speakers=max_speakers,
                    candidate_speakers=candidate_speakers,
                    voiceprint_threshold=voiceprint_threshold,
                    channel_label="remote",
                    speaker_prefix="远端参会人",
                )
                all_segs = sorted(segs_l + segs_r, key=lambda x: x.start)
            else:
                mono = wav_data.mean(axis=1) if wav_data.ndim > 1 else wav_data
                channel_wavs["mono"] = mono
                all_segs, _ = self.diarizer.diarize(
                    wav_path,
                    num_speakers=num_speakers,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    candidate_speakers=candidate_speakers,
                    voiceprint_threshold=voiceprint_threshold,
                    channel_label="mono",
                    speaker_prefix="Speaker",
                )

            diar_sec = time.time() - t_diar_start

            # Step 2: Slice 16kHz audio per diarized segment and run ASR
            t_asr_start = time.time()
            chunks = []
            valid_segs: List[DiarizedSegment] = []
            pad_samples = int(0.05 * SAMPLE_RATE)  # 50ms light padding to avoid cutting phonemes without duplicating words
            for seg in all_segs:
                w = channel_wavs[seg.channel]
                i0 = max(0, int(seg.start * SAMPLE_RATE) - pad_samples)
                i1 = min(len(w), int(seg.end * SAMPLE_RATE) + pad_samples)
                if i1 - i0 < int(0.2 * SAMPLE_RATE):
                    continue
                chunks.append((w[i0:i1], SAMPLE_RATE))
                valid_segs.append(seg)

            engine = self._get_engine(asr_engine)
            texts = engine.transcribe_chunks(chunks, language=language, context=context)
            asr_sec = time.time() - t_asr_start

        # Step 3: Build & merge consecutive turns from the same speaker
        raw_turns: List[TranscriptTurn] = []
        for seg, txt in zip(valid_segs, texts):
            if not txt:
                continue
            label = seg.matched_name or seg.speaker
            raw_turns.append(
                TranscriptTurn(
                    start=seg.start,
                    end=seg.end,
                    speaker=seg.speaker,
                    speaker_label=label,
                    match_score=seg.match_score,
                    channel=seg.channel,
                    text=txt,
                )
            )

        merged_turns: List[TranscriptTurn] = []
        for turn in raw_turns:
            if (
                merged_turns
                and merged_turns[-1].speaker_label == turn.speaker_label
                and merged_turns[-1].channel == turn.channel
                and (turn.start - merged_turns[-1].end) <= 2.0
                and (turn.end - merged_turns[-1].start) <= max_merged_turn_sec
            ):
                merged_turns[-1].end = turn.end
                merged_turns[-1].text = merged_turns[-1].text + " " + turn.text
            else:
                merged_turns.append(turn)

        # ---- Post-processing stage -------------------------------------
        # 1) collapse verbatim repetition / reject degenerate decodes
        # 2) apply the accumulated domain lexicon (deterministic, never invents text)
        turn_dicts = [asdict(t) for t in merged_turns]
        cleanup_stats: Dict = {}
        if apply_cleanup:
            turn_dicts, cleanup_stats = cleanup_turns(turn_dicts)

        # Keep the engine's raw output next to every turn: nothing the lexicon does is
        # destructive, and the Nextcloud app can render a before/after diff for review.
        for t in turn_dicts:
            t["text_raw"] = t["text"]

        lexicon_changes: List[Dict] = []
        if apply_lexicon:
            try:
                _lex = self.lexicon or LexiconStore(self.lexicon_path)
                turn_dicts, subs = _lex.apply_to_turns(turn_dicts)
                touched = {(s.variant, s.canonical) for s in subs}
                for t in turn_dicts:
                    if any(v in t["text_raw"] for v, _ in touched) and t["text"] != t["text_raw"]:
                        t["lexicon_edited"] = True
                        t["needs_review"] = t.get("needs_review") or "lexicon-substitution"
                lexicon_changes = [
                    {"variant": s.variant, "canonical": s.canonical, "count": s.count,
                     "status": "pending-review"}
                    for s in subs
                ]
            except Exception as exc:  # never fail a meeting over a lexicon glitch
                logger.warning("Lexicon normalisation skipped: %s", exc)

        # Speaker stats (on the post-processed turns, so counts match the output)
        speaker_stats: Dict[str, Dict] = {}
        for t in turn_dicts:
            st = speaker_stats.setdefault(
                t["speaker_label"],
                {"speaker_id": t["speaker"], "turns": 0, "duration_sec": 0.0, "chars": 0},
            )
            st["turns"] += 1
            st["duration_sec"] = round(st["duration_sec"] + (t["end"] - t["start"]), 2)
            st["chars"] += len(t["text"])

        md_lines = [
            f"# 会议逐字稿（引擎：{asr_engine}）",
            "",
            f"- 音频时长：{format_ts(audio_duration)}（{audio_duration:.1f}s）",
            f"- 识别说话人数：{len(speaker_stats)}",
            f"- 耗时：声纹归因 {diar_sec:.1f}s + ASR {asr_sec:.1f}s = 总计 {time.time() - t0:.1f}s",
            "",
            "## 发言统计",
            "",
        ]
        for label, st in sorted(speaker_stats.items(), key=lambda x: x[1]["duration_sec"], reverse=True):
            md_lines.append(
                f"- **{label}**：{st['turns']} 段，累计 {format_ts(st['duration_sec'])}（{st['chars']} 字）"
            )
        if cleanup_stats.get("segments_dropped") or cleanup_stats.get("spans_collapsed"):
            md_lines.append("")
            md_lines.append(
                f"- 后处理：丢弃退化片段 {cleanup_stats.get('segments_dropped', 0)} 个，"
                f"折叠重复 {cleanup_stats.get('spans_collapsed', 0)} 处"
            )
        if lexicon_changes:
            md_lines.append(
                "- 词表归一化：" + "、".join(
                    f"{c['variant']}→{c['canonical']}×{c['count']}" for c in lexicon_changes[:12]
                )
            )
        md_lines.extend(["", "## 带说话人逐字稿", ""])
        for t in turn_dicts:
            md_lines.append(
                f"**[{format_ts(t['start'])} - {format_ts(t['end'])}] {t['speaker_label']}**：{t['text']}"
            )
            md_lines.append("")

        return {
            "engine": asr_engine,
            "audio_duration_sec": round(audio_duration, 2),
            "diarization_time_sec": round(diar_sec, 2),
            "asr_time_sec": round(asr_sec, 2),
            "total_time_sec": round(time.time() - t0, 2),
            "num_speakers": len(speaker_stats),
            "speaker_stats": speaker_stats,
            "cleanup_stats": cleanup_stats,
            "lexicon_changes": lexicon_changes,
            "turns": turn_dicts,
            "markdown": "\n".join(md_lines),
        }

    # ------------------------------------------------------------------
    # Multi-microphone path
    # ------------------------------------------------------------------
    def process_multitrack(
        self,
        track_paths: Sequence[str],
        asr_engine: str = "qwen3_asr",
        language: Optional[str] = "Chinese",
        max_speakers: int = 6,
        candidate_speakers: Optional[Sequence[str]] = None,
        voiceprint_threshold: float = 0.48,
        apply_cleanup: bool = True,
        apply_lexicon: bool = True,
        cross_check: bool = True,
        cross_check_threshold: float = 0.55,
    ) -> Dict:
        """Transcribe a room recorded by N synchronised microphones.

        Each talker is located from the micro-normalised energy fingerprint, and
        their speech is transcribed from the microphone with the best SNR for that
        talker -- so spatial information improves ASR accuracy rather than merely
        labelling it.
        """
        t0 = time.time()
        tracks: List[np.ndarray] = []
        with tempfile.TemporaryDirectory(prefix="meeting_mt_") as tmpdir:
            for idx, path in enumerate(track_paths):
                wav_path = os.path.join(tmpdir, f"track{idx}.wav")
                extract_wav(path, wav_path, dual_channel=False)
                data, sr = sf.read(wav_path, dtype="float32")
                if data.ndim > 1:
                    data = data.mean(axis=1)
                tracks.append(np.asarray(data, dtype=np.float32))

            result = analyse_tracks(tracks, max_speakers=max_speakers)
            if not result.segments:
                raise ValueError("no speech detected on any microphone")

            t_diar = time.time() - t0

            # Per-talker voiceprint: average CAM++ over each cluster's cleanest spans
            speaker_centroid: Dict[str, np.ndarray] = {}
            by_spk: Dict[str, List] = {}
            for seg in result.segments:
                by_spk.setdefault(seg.speaker, []).append(seg)
            for spk, segs in by_spk.items():
                best = sorted(segs, key=lambda x: (x.end - x.start), reverse=True)[:3]
                embs = []
                for seg in best:
                    chunk = best_channel_audio(tracks, seg)
                    if len(chunk) > int(0.5 * SAMPLE_RATE):
                        embs.append(self.diarizer.extract_embedding(chunk))
                if embs:
                    c = np.mean(embs, axis=0)
                    speaker_centroid[spk] = c / (np.linalg.norm(c) + 1e-12)

            matches = self.diarizer.store.match(
                speaker_centroid, candidate_user_ids=candidate_speakers,
                threshold=voiceprint_threshold,
            )

            # ASR each segment from its best microphone
            chunks = [(best_channel_audio(tracks, seg), SAMPLE_RATE) for seg in result.segments]
            engine = self._get_engine(asr_engine)
            texts = engine.transcribe_chunks(chunks, language=language, context="")
            t_asr = time.time() - t0 - t_diar

            # Independent second engine as a reliability signal.  This does not try
            # to detect overlap (energy/periodicity cannot); it answers the product
            # question "can this segment be trusted", whatever the cause.
            reliabilities = None
            if cross_check:
                try:
                    alt = "paraformer" if asr_engine != "paraformer" else "qwen3_asr"
                    alt_texts = self._get_engine(alt).transcribe_chunks(
                        chunks, language=language, context="")
                    reliabilities = score_segments(texts, alt_texts, cross_check_threshold)
                except Exception as exc:
                    logger.warning("Cross-check skipped: %s", exc)

        turns: List[Dict] = []
        for idx, (seg, txt) in enumerate(zip(result.segments, texts)):
            if not txt:
                continue
            label = matches.get(seg.speaker, (None, None))[0] or seg.speaker
            rec: Dict = {
                "start": seg.start, "end": seg.end,
                "speaker": seg.speaker, "speaker_label": label,
                "match_score": matches.get(seg.speaker, (None, None))[1],
                "channel": f"mic{seg.best_channel}",
                "overlap": seg.overlap, "overlap_ratio": seg.overlap_ratio,
                "overlap_spans": seg.overlap_spans,
                "text": txt,
            }
            if reliabilities is not None and idx < len(reliabilities):
                r = reliabilities[idx]
                rec["agreement"] = r.agreement
                if r.flagged:
                    rec["needs_review"] = rec.get("needs_review") or "engine-disagreement"
                rec["alt_text"] = r.secondary
            turns.append(rec)

        cleanup_stats: Dict = {}
        if apply_cleanup:
            turns, cleanup_stats = cleanup_turns(turns)
        for t in turns:
            t["text_raw"] = t["text"]
        lexicon_changes: List[Dict] = []
        if apply_lexicon:
            try:
                turns, subs = self.lexicon.apply_to_turns(turns)
                lexicon_changes = [
                    {"variant": x.variant, "canonical": x.canonical, "count": x.count,
                     "status": "pending-review"} for x in subs
                ]
            except Exception as exc:
                logger.warning("Lexicon skipped: %s", exc)

        stats: Dict[str, Dict] = {}
        for t in turns:
            st = stats.setdefault(t["speaker_label"], {"turns": 0, "duration_sec": 0.0, "chars": 0})
            st["turns"] += 1
            st["duration_sec"] = round(st["duration_sec"] + (t["end"] - t["start"]), 2)
            st["chars"] += len(t["text"])

        md = ["# 会议逐字稿（多麦克风）", "",
              f"- 麦克风数：{len(track_paths)}",
              f"- 识别说话人数：{len(stats)}",
              f"- 语音时长：{format_ts(result.speech_sec)}　重叠语音：约 {result.overlap_sec:.0f}s",
              f"- 耗时：定位分人 {t_diar:.1f}s + ASR {t_asr:.1f}s = 总计 {time.time() - t0:.1f}s", "",
              "## 发言统计", ""]
        for label, st in sorted(stats.items(), key=lambda x: -x[1]["duration_sec"]):
            md.append(f"- **{label}**：{st['turns']} 段，累计 {format_ts(st['duration_sec'])}（{st['chars']} 字）")
        if cleanup_stats.get("segments_dropped"):
            md.append(f"- 后处理：丢弃退化片段 {cleanup_stats['segments_dropped']} 个，"
                      f"折叠重复 {cleanup_stats.get('spans_collapsed', 0)} 处")
        if lexicon_changes:
            md.append("- 词表归一化：" + "、".join(
                f"{c['variant']}→{c['canonical']}×{c['count']}" for c in lexicon_changes[:12]))
        md.extend(["", "## 带说话人逐字稿", ""])
        for t in turns:
            marks = []
            if t.get("overlap_spans"):
                marks.append("重叠 " + ", ".join(f"{a:.1f}-{b:.1f}s" for a, b in t["overlap_spans"][:3]))
            if t.get("needs_review") == "engine-disagreement":
                marks.append(f"双引擎分歧 {t.get('agreement', 0):.0%}")
            suffix = ("　⚠" + "; ".join(marks)) if marks else ""
            md.append(f"**[{format_ts(t['start'])} - {format_ts(t['end'])}] "
                      f"{t['speaker_label']}**（{t['channel']}）{suffix}：{t['text']}")
            md.append("")

        return {
            "mode": "multitrack",
            "num_tracks": len(track_paths),
            "num_speakers": len(stats),
            "speech_sec": result.speech_sec,
            "overlap_sec": result.overlap_sec,
            "diarization_time_sec": round(t_diar, 2),
            "asr_time_sec": round(t_asr, 2),
            "total_time_sec": round(time.time() - t0, 2),
            "speaker_stats": stats,
            "cleanup_stats": cleanup_stats,
            "lexicon_changes": lexicon_changes,
            "reliability": summarise_reliability(reliabilities) if reliabilities else {},
            "turns": turns,
            "markdown": "\n".join(md),
        }
