"""FastAPI service for KServe / Docker deployment: Meeting Diarization + ASR + Voiceprint Store."""
from __future__ import annotations

import hmac
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import (FastAPI, File, Form, HTTPException, UploadFile, WebSocket,
                     WebSocketDisconnect)
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.identity import (NextcloudResolver, SpeakerIdentityStore, apply_assignments)
from app.jobs import registry
from app.nextcloud import NextcloudArchiver, NextcloudError
from app.recorder import (BYTES_PER_SECOND, DualTrackSink, HEADER_SIZE, PACKET_SIZE,
                          recover_partial_files)
from app.pipeline import MeetingPipeline, extract_wav
from app.termlearn import apply_correction, find_similar_errors

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)

app = FastAPI(title="Meeting Diarization & Chinese ASR Service", version="0.1.0")


class ArchiveRequest(BaseModel):
    """Validated body for /v1/web/archive (FastAPI returns 422 on bad types)."""

    markdown: str
    title: str = "会议纪要"
    # New room-centric API: the Talk room is the source of truth.
    room: Optional[str] = None
    # Deprecated compatibility path; used only when `room` is omitted.
    department: Optional[str] = None
    transcript: Optional[str] = None
    meta: Optional[Dict[str, Any]] = None
    push_talk: bool = True


#: Optional shared token. When set, every /v1 endpoint except health needs
#: `Authorization: Bearer <token>` (or `X-API-Token`). The UI asks once and
#: keeps it in localStorage. Empty = no auth (current internal deployment).
API_TOKEN = os.environ.get("MEETING_API_TOKEN", "").strip()
_PUBLIC_PATHS = {"/health", "/v1/health", "/v1/auth-check"}


@app.middleware("http")
async def _token_auth(request, call_next):
    if API_TOKEN and request.url.path.startswith("/v1/") and request.url.path not in _PUBLIC_PATHS:
        supplied = (request.headers.get("x-api-token") or "").strip()
        if not supplied:
            auth = (request.headers.get("authorization") or "").strip()
            if auth.lower().startswith("bearer "):
                supplied = auth[7:].strip()
        if not hmac.compare_digest(supplied.encode("utf-8"), API_TOKEN.encode("utf-8")):
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
    return await call_next(request)


@app.get("/v1/auth-check")
def auth_check():
    """Unauthenticated: lets the UI decide whether to ask for a token."""
    return {"auth_required": bool(API_TOKEN)}


_pipeline: Optional[MeetingPipeline] = None
_identity_store: Optional[SpeakerIdentityStore] = None
_archiver: Optional[NextcloudArchiver] = None


def get_identity_store() -> SpeakerIdentityStore:
    """Speaker→person assignments; Nextcloud lookup enabled when credentials exist."""
    global _identity_store
    if _identity_store is None:
        _identity_store = SpeakerIdentityStore(
            os.environ.get("IDENTITY_STORE_PATH", "/data/speakers.json"),
            resolver=NextcloudResolver(),
        )
    return _identity_store


def get_pipeline() -> MeetingPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = MeetingPipeline(
            device=os.environ.get("ASR_DEVICE", "cuda:0"),
            qwen_model_path=os.environ.get("QWEN_ASR_MODEL_PATH", "/models/qwen3-asr-1.7b"),
            voiceprint_store_path=os.environ.get("VOICEPRINT_STORE_PATH", "/data/voiceprints.json"),
            lexicon_path=os.environ.get("LEXICON_PATH", "/data/lexicon.json"),
            seed_lexicon_path=os.environ.get(
                "SEED_LEXICON_PATH", os.path.join(os.path.dirname(__file__), "seed_lexicon.json")
            ),
        )
    return _pipeline


def get_archiver() -> NextcloudArchiver:
    """Nextcloud archiver; configuration is read lazily so the service still
    starts when Nextcloud is not configured."""
    global _archiver
    if _archiver is None:
        _archiver = NextcloudArchiver()
    return _archiver


@app.get("/health")
@app.get("/v1/health")
def health():
    return {"status": "ok"}


@app.get("/v1/archive/departments")
def archive_departments():
    """Departments that can be archived, plus whether Nextcloud is configured."""
    try:
        archiver = get_archiver()
        return {
            "enabled": archiver.enabled,
            "departments": archiver.departments() if archiver.enabled else [],
        }
    except NextcloudError as exc:
        # A bad departments.json must show up as "not configured", not a 500.
        logger.warning("Nextcloud archive config error: %s", exc)
        return {"enabled": False, "departments": [], "error": str(exc)}


@app.get("/v1/archive/rooms")
def archive_rooms():
    """Talk rooms the bot belongs to; each is an archive target."""
    try:
        archiver = get_archiver()
        return {
            "enabled": archiver.enabled,
            "rooms": archiver.rooms() if archiver.enabled else [],
        }
    except NextcloudError as exc:
        logger.warning("Nextcloud room discovery error: %s", exc)
        return {"enabled": False, "rooms": [], "error": str(exc)}


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {"id": "qwen3-asr-1.7b", "object": "model"},
            {"id": "paraformer-zh", "object": "model"},
        ],
    }


@app.post("/v1/meeting/transcribe")
async def meeting_transcribe(
    file: UploadFile = File(...),
    asr_engine: str = Form("qwen3_asr"),
    language: Optional[str] = Form("Chinese"),
    context: str = Form(""),
    num_speakers: Optional[int] = Form(None),
    min_speakers: int = Form(1),
    max_speakers: int = Form(6),
    candidate_speakers: Optional[str] = Form(None),
    voiceprint_threshold: float = Form(0.48),
    dual_channel: bool = Form(False),
    apply_cleanup: bool = Form(True),
    apply_lexicon: bool = Form(True),
):
    """Full meeting pipeline: VAD + CAM++ speaker diarization + voiceprint attribution + ASR."""
    candidates: Optional[List[str]] = None
    if candidate_speakers:
        candidates = [c.strip() for c in candidate_speakers.split(",") if c.strip()]

    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp.flush()
        result = get_pipeline().process_file(
            input_path=tmp.name,
            asr_engine=asr_engine,
            language=language,
            context=context,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            candidate_speakers=candidates,
            voiceprint_threshold=voiceprint_threshold,
            dual_channel=dual_channel,
            apply_cleanup=apply_cleanup,
            apply_lexicon=apply_lexicon,
        )
    return result


@app.post("/v1/audio/transcriptions")
async def openai_transcriptions(
    file: UploadFile = File(...),
    model: str = Form("qwen3-asr-1.7b"),
    language: Optional[str] = Form("Chinese"),
    prompt: str = Form(""),
):
    """OpenAI-compatible /v1/audio/transcriptions endpoint (with VAD chunking)."""
    engine = "paraformer" if "paraformer" in model.lower() else "qwen3_asr"
    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        result = get_pipeline().process_file(
            input_path=tmp.name,
            asr_engine=engine,
            language=language,
            context=prompt,
            num_speakers=1,
            min_speakers=1,
            max_speakers=1,
        )
    full_text = "\n".join(t["text"] for t in result["turns"])
    return {"text": full_text, "segments": result["turns"]}


@app.post("/v1/meeting/transcribe-multitrack")
async def meeting_transcribe_multitrack(
    files: List[UploadFile] = File(...),
    asr_engine: str = Form("qwen3_asr"),
    language: Optional[str] = Form("Chinese"),
    max_speakers: int = Form(6),
    candidate_speakers: Optional[str] = Form(None),
    voiceprint_threshold: float = Form(0.48),
    apply_cleanup: bool = Form(True),
    apply_lexicon: bool = Form(True),
    cross_check: bool = Form(True),
):
    """Transcribe a room captured by N synchronised microphones (one file per mic).

    Tell the model how many room microphones there are by uploading one audio file
    per microphone. Spatial cues from multiple mics give far more reliable speaker
    attribution than a single far-field mic, and each talker is transcribed from
    the microphone closest to them.
    """
    if len(files) < 2:
        raise HTTPException(
            status_code=400,
            detail="multi-track mode needs at least 2 microphone files; use /v1/meeting/transcribe for a single mic",
        )
    candidates: Optional[List[str]] = None
    if candidate_speakers:
        candidates = [c.strip() for c in candidate_speakers.split(",") if c.strip()]

    tmpdir = tempfile.mkdtemp(prefix="mt_upload_")
    paths: List[str] = []
    try:
        for idx, f in enumerate(files):
            suffix = os.path.splitext(f.filename or f"mic{idx}.wav")[1] or ".wav"
            path = os.path.join(tmpdir, f"mic{idx}{suffix}")
            with open(path, "wb") as out:
                out.write(await f.read())
            paths.append(path)
        return get_pipeline().process_multitrack(
            track_paths=paths,
            asr_engine=asr_engine,
            language=language,
            max_speakers=max_speakers,
            candidate_speakers=candidates,
            voiceprint_threshold=voiceprint_threshold,
            apply_cleanup=apply_cleanup,
            apply_lexicon=apply_lexicon,
            cross_check=cross_check,
        )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Live recording: one WebSocket carrying both tracks, sample-aligned
# ---------------------------------------------------------------------------
RECORDINGS_DIR = os.environ.get("RECORDINGS_DIR", "/data/recordings")
_sinks: Dict[str, "DualTrackSink"] = {}
_sinks_lock = threading.Lock()


def _safe_id(raw: str) -> str:
    """Recording ids come from the browser; never let one escape the data dir."""
    clean = re.sub(r"[^A-Za-z0-9_-]", "", raw or "")
    if not clean or len(clean) > 64:
        raise HTTPException(status_code=400, detail="invalid recording id")
    return clean


@app.on_event("startup")
def _recover_recordings() -> None:
    fixed = recover_partial_files(RECORDINGS_DIR)
    if fixed:
        logger.warning("Recovered %d unfinished recording(s) from a previous run", len(fixed))


def _get_sink(rec_id: str) -> "DualTrackSink":
    with _sinks_lock:
        sink = _sinks.get(rec_id)
        if sink is None:
            sink = DualTrackSink(Path(RECORDINGS_DIR) / rec_id)
            _sinks[rec_id] = sink
        return sink


@app.post("/v1/recordings")
def create_recording(payload: dict = None):
    """Create (or reopen) a capture session.

    Reusing the same id lets a browser that lost its connection resume writing at the
    sequence number already on disk instead of starting a second file.
    """
    payload = payload or {}
    rec_id = _safe_id(payload.get("id") or f"rec{int(time.time())}")
    sink = _get_sink(rec_id)
    try:
        free_bytes = shutil.disk_usage(RECORDINGS_DIR).free
    except Exception:
        free_bytes = None
    return {
        "id": rec_id,
        "acked_seq": sink.acked_seq,
        "resume_from_sec": round(sink.duration_sec, 3),
        "packet_size": PACKET_SIZE,
        "sample_rate": sink.sample_rate,
        "free_disk_bytes": free_bytes,
        # 16 kHz mono int16, two tracks: 64 kB/s total
        "free_disk_minutes": round(free_bytes / (64000 * 60), 1) if free_bytes else None,
    }


@app.websocket("/ws/record/{rec_id}/dual")
async def ws_record_dual(ws: WebSocket, rec_id: str, token: str = ""):
    """Receive dual-track packets: header(magic,seq,mask,reserved) + mic PCM + system PCM.

    One socket for both tracks is the whole point: the client builds both PCM streams
    inside a single AudioWorklet callback, so the two files are sample-aligned by
    construction. Two separate sockets would drift by seconds at the start (the screen
    share dialog is human-paced) and by ~1 s over 90 minutes (two crystals).
    """
    if API_TOKEN and not hmac.compare_digest(token, API_TOKEN):
        await ws.close(code=4401)
        return

    try:
        rec_id = _safe_id(rec_id)
    except HTTPException:
        await ws.close(code=4400)
        return

    await ws.accept()
    sink = _get_sink(rec_id)
    # Tell the client where to resume; it replays anything not yet persisted.
    await ws.send_text(json.dumps({"acked_seq": sink.acked_seq,
                                   "packet_size": PACKET_SIZE,
                                   "sample_rate": sink.sample_rate}))
    packets = 0
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data:
                ack = sink.write_packet(data)
                packets += 1
                if packets % 10 == 0:
                    await ws.send_text(json.dumps({"ack": ack}))
                continue
            text = msg.get("text")
            if not text:
                continue
            if text == "ping":
                await ws.send_text("pong")
            elif text.startswith("{"):
                try:
                    cmd = json.loads(text)
                except Exception:
                    continue
                if cmd.get("action") == "ack_request":
                    await ws.send_text(json.dumps({"ack": sink.acked_seq}))
                elif cmd.get("action") in ("flush_request", "finish"):
                    # Flush first, then answer: the client uses this reply as proof that
                    # the tail reached the disk, so it must be sent after the headers
                    # and fsync, never before.
                    sink.flush_header()
                    await ws.send_text(json.dumps({
                        "status": "flushed",
                        "ack": sink.acked_seq,
                        "duration_sec": round(sink.duration_sec, 3),
                        "tracks_enabled": {k: v for k, v in sink.enabled.items()},
                    }))
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("dual recording socket %s failed: %s", rec_id, exc)
    finally:
        # Deliberately do NOT close the sink: a reconnect must resume the same files.
        sink.flush_header()
        logger.info("recording %s socket closed after %d packets (%.1fs persisted)",
                    rec_id, packets, sink.duration_sec)
        try:
            await ws.close()
        except Exception:
            pass


@app.post("/v1/recordings/{rec_id}/stop")
def stop_recording(rec_id: str):
    rec_id = _safe_id(rec_id)
    with _sinks_lock:
        sink = _sinks.pop(rec_id, None)
    if sink is None:
        # Not in memory: finalise whatever is on disk so the file is usable.
        directory = Path(RECORDINGS_DIR) / rec_id
        if not (directory / "meta.json").exists() and not (directory / "mic.wav").exists():
            raise HTTPException(status_code=404, detail="recording not found")
        sink = DualTrackSink(directory)
    paths = sink.close()
    return {
        "id": rec_id,
        "duration_sec": round(sink.duration_sec, 2),
        "tracks": {k: (str(v) if v else None) for k, v in paths.items()},
    }


@app.get("/v1/recordings")
def list_recordings():
    out = []
    root = Path(RECORDINGS_DIR)
    if root.is_dir():
        for child in sorted(root.iterdir()):
            meta = child / "meta.json"
            if meta.is_file():
                try:
                    out.append(json.loads(meta.read_text(encoding="utf-8")))
                except Exception:
                    pass
    with _sinks_lock:
        active = {k: round(v.duration_sec, 1) for k, v in _sinks.items()}
    return {"recordings": out, "active": active}


@app.post("/v1/recordings/{rec_id}/transcribe")
def transcribe_recording(rec_id: str, payload: dict = None):
    """Run the ASR pipeline on a finished recording, as a job."""
    rec_id = _safe_id(rec_id)
    payload = payload or {}
    directory = Path(RECORDINGS_DIR) / rec_id
    if not directory.is_dir():
        raise HTTPException(status_code=404, detail="recording not found")

    # Finalise first: a recording stopped by a page reload may still be open in memory.
    with _sinks_lock:
        sink = _sinks.get(rec_id)
    if sink is not None:
        sink.flush_header()

    available = {t: (directory / f"{t}.wav") for t in ("mic", "system")}
    available = {t: f for t, f in available.items()
                 if f.is_file() and f.stat().st_size > HEADER_SIZE + BYTES_PER_SECOND}
    if not available:
        raise HTTPException(status_code=400, detail="no track has more than one second of audio")

    requested = payload.get("track") or "mic"
    track = requested if requested in available else max(
        available, key=lambda t: available[t].stat().st_size)

    job = registry.create("transcribe", meta={"recording_id": rec_id, "track": track})
    candidates = payload.get("candidate_speakers") or None
    max_speakers = int(payload.get("max_speakers") or 6)

    def _run(j):
        registry.set_stage(j, f"转写录音轨 {track}", 0.05)
        return get_pipeline().process_file(
            str(available[track]), asr_engine=payload.get("asr_engine") or "qwen3_asr",
            max_speakers=max_speakers, candidate_speakers=candidates,
            apply_cleanup=True, apply_lexicon=True,
        )

    registry.run(job, _run)
    return {"job_id": job.id, "track": track, "status": job.status}


# ---------------------------------------------------------------------------
# Web UI: long-running jobs + the pages themselves
# ---------------------------------------------------------------------------
WEB_DIR = os.path.join(os.path.dirname(__file__), "web")
UPLOAD_DIR = os.environ.get("UPLOAD_DIR", "/data/uploads")


@app.post("/v1/web/transcribe")
async def web_transcribe(
    file: UploadFile = File(...),
    asr_engine: str = Form("qwen3_asr"),
    max_speakers: int = Form(6),
    candidate_speakers: str = Form(""),
    cross_check: bool = Form(False),
):
    """Upload a recording and get a job id back immediately."""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    path = os.path.join(UPLOAD_DIR, f"{int(time.time())}_{os.urandom(4).hex()}{suffix}")
    with open(path, "wb") as f:
        while True:
            chunk = await file.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)

    candidates = [c.strip() for c in candidate_speakers.split(",") if c.strip()] or None
    job = registry.create("transcribe", meta={"filename": file.filename, "engine": asr_engine,
                                              "bytes": os.path.getsize(path),
                                              "audio_path": path})

    def _run(j):
        registry.set_stage(j, "语音识别 + 说话人分离（约每 10 分钟音频 1 分钟）", 0.05)
        res = get_pipeline().process_file(
            path, asr_engine=asr_engine, max_speakers=max_speakers,
            candidate_speakers=candidates, apply_cleanup=True, apply_lexicon=True,
        )
        registry.set_stage(j, "整理结果", 0.95)
        return res

    registry.run(job, _run)
    return {"job_id": job.id, "status": job.status}


@app.post("/v1/web/enroll-from-job")
def web_enroll_from_job(payload: dict):
    """Enrol voiceprints for the speakers assigned in the browser editor.

    Reuses the audio already uploaded for that transcription job, so the browser
    never has to send the recording twice.
    """
    job_id = payload.get("job_id") or ""
    meeting_id = payload.get("meeting_id") or job_id
    job = registry.get(job_id)
    if job is None or not isinstance(job.result, dict):
        raise HTTPException(status_code=404, detail="transcription job not found or unfinished")

    audio_path = (job.meta or {}).get("audio_path")
    if not audio_path or not os.path.exists(audio_path):
        raise HTTPException(status_code=410, detail="audio for this job is no longer available")

    turns = payload.get("turns") or job.result.get("turns") or []
    store = get_identity_store()
    assignments = {k: v for k, v in (payload.get("assignments") or {}).items() if v}
    if not assignments:
        raise HTTPException(status_code=400, detail="assignments is required")

    import numpy as _np
    import soundfile as _sf

    with tempfile.TemporaryDirectory(prefix="enroll_job_") as td:
        wav_path = os.path.join(td, "clean.wav")
        extract_wav(audio_path, wav_path, dual_channel=False)
        wav, sr = _sf.read(wav_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)

        diar = get_pipeline().diarizer
        results = []
        for label, email in assignments.items():
            person = store.resolve_person(email, (payload.get("display_names") or {}).get(label))
            mine = [t for t in turns if t.get("speaker") == label
                    and (t["end"] - t["start"]) >= 2.0]
            mine.sort(key=lambda t: t["end"] - t["start"], reverse=True)
            chosen = mine[: int(payload.get("max_turns", 4))]
            if not chosen:
                results.append({"speaker_label": label, "display_name": person.display_name,
                                "status": "skipped", "reason": "no turn long enough"})
                continue
            embs = []
            for t in chosen:
                i0, i1 = max(0, int(t["start"] * sr)), min(len(wav), int(t["end"] * sr))
                if i1 - i0 > int(0.5 * sr):
                    embs.append(diar.extract_embedding(wav[i0:i1]))
            if not embs:
                results.append({"speaker_label": label, "display_name": person.display_name,
                                "status": "skipped", "reason": "no usable audio"})
                continue
            diar.store.enroll(email, person.display_name, _np.mean(_np.vstack(embs), axis=0))
            store._assignments.setdefault(meeting_id, {})[label] = email
            results.append({
                "speaker_label": label, "display_name": person.display_name,
                "status": "enrolled", "turns_used": len(chosen),
                "seconds_used": round(sum(t["end"] - t["start"] for t in chosen), 1),
            })
        store._save()
    return {"meeting_id": meeting_id, "results": results}


@app.post("/v1/gpu/unload")
def gpu_unload():
    """Release the ASR models so another workload can use this card.

    Called by the GPU broker when it needs memory. The service stays up; the next
    transcription simply pays a cold start (a few seconds).
    """
    try:
        info = get_pipeline().unload_models()
        return {"status": "unloaded", **info}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"unload failed: {exc}")


@app.get("/v1/gpu/state")
def gpu_state():
    """Whether models are resident, so the broker can tell idle from busy."""
    try:
        state = get_pipeline().loaded_state()
    except Exception as exc:
        return {"error": str(exc)}
    try:
        import torch
        if torch.cuda.is_available():
            state["allocated_mb"] = round(torch.cuda.memory_allocated() / 1e6, 1)
            state["reserved_mb"] = round(torch.cuda.memory_reserved() / 1e6, 1)
    except Exception:
        pass
    return state


@app.get("/v1/web/llm-check")
def web_llm_check():
    """Is the minutes LLM reachable from inside this container?"""
    import urllib.request
    from app.minutes import LlmConfig

    cfg = LlmConfig()
    url = cfg.base_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ids = [m.get("id") for m in (data.get("data") or [])]
        return {
            "reachable": True,
            "base_url": cfg.base_url,
            "map_model_present": cfg.map_model in ids,
            "reduce_model_present": cfg.reduce_model in ids,
            "map_model": cfg.map_model,
            "reduce_model": cfg.reduce_model,
            "models": ids[:40],
        }
    except Exception as exc:
        return {
            "reachable": False,
            "base_url": cfg.base_url,
            "error": f"{type(exc).__name__}: {exc}",
            "hint": "容器内 127.0.0.1 指向容器自身；用 --network host 启动，或设置 MINUTES_LLM_BASE_URL 指向宿主机",
        }


@app.post("/v1/web/terms-propagate")
def web_terms_propagate(payload: dict):
    """JSON variant of /v1/terms/propagate for the browser editor."""
    wrong = (payload.get("wrong") or "").strip()
    correct = (payload.get("correct") or "").strip()
    text = payload.get("text") or ""
    if not wrong or not correct:
        raise HTTPException(status_code=400, detail="wrong and correct are required")
    from app.termlearn import find_similar_errors

    cands = find_similar_errors(text, wrong, correct)
    return {
        "wrong": wrong,
        "correct": correct,
        "candidates": [
            {"text": c.text, "count": c.count, "pinyin_match": c.pinyin_match,
             "char_distance": c.char_distance, "contexts": c.contexts}
            for c in cands
        ],
    }


@app.post("/v1/web/minutes")
def web_minutes(payload: dict):
    """Generate minutes from a transcript JSON, as a job."""
    from app.minutes import LlmConfig, MinutesGenerator

    transcript_markdown = payload.get("markdown") or ""
    if not transcript_markdown:
        raise HTTPException(status_code=400, detail="markdown transcript is required")
    title = payload.get("title") or "会议纪要"
    job = registry.create("minutes", meta={"title": title})

    def _run(j):
        registry.set_stage(j, "分段整理中（第一遍）", 0.1)
        gen = MinutesGenerator(LlmConfig())
        res = gen.generate(transcript_markdown, title=title,
                           partials_path=f"/data/minutes_{j.id}_partials.json")
        registry.set_stage(j, "完成", 1.0)
        return res

    registry.run(job, _run)
    return {"job_id": job.id, "status": job.status}


@app.post("/v1/web/archive")
def web_archive(payload: ArchiveRequest):
    """Archive the generated minutes (and optional transcript) to Nextcloud.

    Synchronous: the files are small and the Talk push is a single request. A
    failed archive returns 502 with the Nextcloud error, never a fake success.
    """
    markdown = (payload.markdown or "").strip()
    title = (payload.title or "会议纪要").strip()
    room = (payload.room or "").strip()
    department = (payload.department or "").strip()
    if not markdown:
        raise HTTPException(status_code=400, detail="markdown is required")
    if not room and not department:
        raise HTTPException(status_code=400, detail="room or department is required")

    try:
        archiver = get_archiver()
        if not archiver.enabled:
            raise HTTPException(status_code=503, detail="Nextcloud 未配置（NEXTCLOUD_* 环境变量）")

        if room:
            if room not in {r["token"] for r in archiver.rooms()}:
                raise HTTPException(status_code=400, detail=f"未知 Talk 房间：{room}")
            return archiver.archive_room(
                room_token=room,
                markdown=markdown,
                title=title,
                transcript=payload.transcript,
                meta=payload.meta,
                push_talk=payload.push_talk,
            )

        if department not in {d["name"] for d in archiver.departments()}:
            raise HTTPException(status_code=400, detail=f"未知部门：{department}")
        return archiver.archive(
            markdown=markdown,
            title=title,
            department=department,
            transcript=payload.transcript,
            meta=payload.meta,
            push_talk=payload.push_talk,
        )
    except HTTPException:
        raise
    except NextcloudError as exc:
        logger.warning("Nextcloud archive failed: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str, include_result: bool = True):
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job.to_dict(include_result=include_result)


@app.get("/v1/jobs")
def list_jobs(limit: int = 20):
    return {"jobs": [j.to_dict(include_result=False) for j in registry.list_recent(limit)]}


@app.post("/v1/web/apply-speakers")
def web_apply_speakers(payload: dict):
    """Rewrite a transcript's speaker labels in place, for the browser editor."""
    turns = payload.get("turns") or []
    assignments = payload.get("assignments") or {}
    store = get_identity_store()
    if not turns:
        raise HTTPException(status_code=400, detail="turns is required")
    if not assignments:
        return {"turns": turns, "relabelled": {}}

    names = {}
    for label, email in assignments.items():
        if not email:
            continue
        person = store.resolve_person(email, payload.get("display_names", {}).get(label))
        names[label] = person.display_name
    store._assignments.setdefault(payload.get("meeting_id", "ui"), {}).update(assignments)
    store._save()

    out, counts = [], {}
    for t in turns:
        rec = dict(t)
        label = rec.get("speaker")
        if label in names:
            rec["speaker_label"] = names[label]
            rec["speaker_email"] = assignments[label]
            counts[label] = counts.get(label, 0) + 1
        out.append(rec)
    return {"turns": out, "relabelled": counts, "names": names}


if os.path.isdir(WEB_DIR):
    app.mount("/ui", StaticFiles(directory=WEB_DIR, html=True), name="ui")

    @app.get("/")
    def root():
        return FileResponse(os.path.join(WEB_DIR, "index.html"))


# ---------------------------------------------------------------------------
# Speaker identity: point a cluster at a real Nextcloud account
# ---------------------------------------------------------------------------
@app.get("/v1/speakers")
def list_speakers():
    store = get_identity_store()
    return {
        "nextcloud_lookup_enabled": store.resolver.enabled,
        "people": store.list_people(),
    }


@app.post("/v1/speakers/assign")
def assign_speaker(
    meeting_id: str = Form(...),
    speaker_label: str = Form(...),
    email: str = Form(...),
    display_name: Optional[str] = Form(None),
):
    """Bind one diarised speaker label to a person, resolved from Nextcloud if possible."""
    try:
        return get_identity_store().assign(meeting_id, speaker_label, email, display_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/v1/speakers/assignments")
def get_assignments(meeting_id: str):
    store = get_identity_store()
    raw = store.assignments(meeting_id)
    return {
        "meeting_id": meeting_id,
        "assignments": [
            {"speaker_label": k, "email": v, "display_name": store.display_name_of(v)}
            for k, v in raw.items()
        ],
    }


@app.post("/v1/speakers/apply")
async def apply_speakers(
    meeting_id: str = Form(...),
    file: UploadFile = File(...),
):
    """Rewrite a transcript JSON produced by this service with the assigned names."""
    store = get_identity_store()
    assignments = store.assignments(meeting_id)
    if not assignments:
        raise HTTPException(status_code=404, detail="no assignments for this meeting_id")
    try:
        data = json.loads((await file.read()).decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=400, detail="expected the transcript JSON from this service")

    turns, counts = apply_assignments(data.get("turns") or [], assignments, store)
    data["turns"] = turns
    data["speaker_assignments"] = {
        k: {"email": v, "display_name": store.display_name_of(v)} for k, v in assignments.items()
    }
    data["relabelled_turns"] = counts
    return data


@app.post("/v1/speakers/enroll-from-meeting")
async def enroll_from_meeting(
    meeting_id: str = Form(...),
    audio: UploadFile = File(...),
    transcript: UploadFile = File(...),
    max_turns: int = Form(4),
    min_turn_sec: float = Form(2.0),
):
    """Turn a manual speaker assignment into a reusable voiceprint.

    This is what makes the system improve by itself: after a human points `Speaker 3`
    at an account once, that speaker's cleanest turns from *this* recording become the
    voiceprint for that person, so the next meeting labels them automatically. Only
    long, single-speaker turns are used -- short backchannels carry almost no speaker
    identity and would poison the profile.
    """
    store = get_identity_store()
    assignments = store.assignments(meeting_id)
    if not assignments:
        raise HTTPException(status_code=404, detail="no speaker assignments for this meeting_id")

    try:
        data = json.loads((await transcript.read()).decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=400, detail="transcript must be the JSON from this service")
    turns = data.get("turns") or []

    tmpdir = tempfile.mkdtemp(prefix="enroll_")
    try:
        suffix = os.path.splitext(audio.filename or "audio.wav")[1] or ".wav"
        raw_path = os.path.join(tmpdir, "raw" + suffix)
        wav_path = os.path.join(tmpdir, "clean.wav")
        with open(raw_path, "wb") as f:
            f.write(await audio.read())
        extract_wav(raw_path, wav_path, dual_channel=False)

        import numpy as _np
        import soundfile as _sf

        wav, sr = _sf.read(wav_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)

        diar = get_pipeline().diarizer
        results = []
        for label, email in assignments.items():
            mine = [t for t in turns if t.get("speaker") == label]
            mine = [t for t in mine if (t["end"] - t["start"]) >= min_turn_sec]
            mine.sort(key=lambda t: t["end"] - t["start"], reverse=True)
            chosen = mine[:max_turns]
            if not chosen:
                results.append({"speaker_label": label, "email": email,
                                "status": "skipped", "reason": "no turn long enough"})
                continue

            embs = []
            for t in chosen:
                i0 = max(0, int(t["start"] * sr))
                i1 = min(len(wav), int(t["end"] * sr))
                if i1 - i0 > int(0.5 * sr):
                    embs.append(diar.extract_embedding(wav[i0:i1]))
            if not embs:
                results.append({"speaker_label": label, "email": email,
                                "status": "skipped", "reason": "no usable audio"})
                continue

            centroid = _np.mean(_np.vstack(embs), axis=0)
            person = store.resolve_person(email)
            diar.store.enroll(email, person.display_name, centroid)
            results.append({
                "speaker_label": label, "email": email,
                "display_name": person.display_name, "status": "enrolled",
                "turns_used": len(chosen),
                "seconds_used": round(sum(t["end"] - t["start"] for t in chosen), 1),
            })
        return {"meeting_id": meeting_id, "results": results}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Term learning: one manual fix finds its siblings
# ---------------------------------------------------------------------------
@app.post("/v1/terms/propagate")
async def propagate_term(
    wrong: str = Form(...),
    correct: str = Form(...),
    file: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None),
    apply: bool = Form(False),
):
    """Given one correction, list other likely occurrences and optionally fix them.

    Candidates are ranked homophones first; nothing is rewritten unless `apply=true`,
    and only the exact variants you send are used for rewriting.
    """
    if file is not None:
        body = (await file.read()).decode("utf-8", errors="replace")
    elif text:
        body = text
    else:
        raise HTTPException(status_code=400, detail="provide either `file` or `text`")

    candidates = find_similar_errors(body, wrong, correct)
    result = {
        "wrong": wrong,
        "correct": correct,
        "candidates": [
            {"text": c.text, "count": c.count, "pinyin_match": c.pinyin_match,
             "char_distance": c.char_distance, "contexts": c.contexts}
            for c in candidates
        ],
    }
    if apply:
        extra = [c.text for c in candidates if c.pinyin_match]
        fixed, n = apply_correction(body, wrong, correct, extra)
        result["applied"] = True
        result["replaced"] = n
        result["corrected_text"] = fixed
        # remember it for every future run
        try:
            get_pipeline().lexicon.add_correction(wrong, correct)
            for v in extra:
                get_pipeline().lexicon.add_correction(v, correct)
        except Exception as exc:
            result["lexicon_warning"] = str(exc)
    return result


# ---------------------------------------------------------------------------
# Domain lexicon: grows from user corrections, applied on every future run
# ---------------------------------------------------------------------------
@app.get("/v1/lexicon")
def list_lexicon():
    return {"entries": get_pipeline().lexicon.list_entries()}


@app.post("/v1/lexicon/upsert")
def upsert_lexicon(
    canonical: str = Form(...),
    variants: str = Form(""),
    category: str = Form("term"),
    note: str = Form(""),
):
    vs = [v.strip() for v in variants.replace("、", ",").split(",") if v.strip()]
    try:
        return get_pipeline().lexicon.upsert(canonical, vs, category=category, note=note)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/v1/lexicon/correct")
def correct_lexicon(
    wrong: str = Form(...),
    correct: str = Form(...),
    category: str = Form("term"),
):
    """Record one user correction: `wrong` appeared, it should read `correct`."""
    if not wrong.strip() or not correct.strip():
        raise HTTPException(status_code=400, detail="both `wrong` and `correct` are required")
    if wrong.strip() == correct.strip():
        raise HTTPException(status_code=400, detail="`wrong` and `correct` are identical")
    return get_pipeline().lexicon.add_correction(wrong.strip(), correct.strip(), category=category)


@app.delete("/v1/lexicon/{canonical}")
def delete_lexicon(canonical: str):
    if not get_pipeline().lexicon.delete(canonical):
        raise HTTPException(status_code=404, detail="canonical term not found")
    return {"status": "deleted", "canonical": canonical}


@app.post("/v1/lexicon/preview")
def preview_lexicon(text: str = Form(...)):
    """Dry-run the lexicon against arbitrary text (useful for the app's 'apply to history')."""
    new_text, subs = get_pipeline().lexicon.apply(text)
    return {
        "input": text,
        "output": new_text,
        "changes": [{"variant": s.variant, "canonical": s.canonical, "count": s.count} for s in subs],
    }


@app.get("/v1/voiceprints")
def list_voiceprints():
    return {"users": get_pipeline().diarizer.store.list_users()}


@app.post("/v1/voiceprints/enroll")
async def enroll_voiceprint(
    user_id: str = Form(...),
    display_name: str = Form(...),
    file: UploadFile = File(...),
):
    suffix = os.path.splitext(file.filename or "voice.wav")[1] or ".wav"
    with tempfile.TemporaryDirectory(prefix="vp_") as tmpdir:
        raw_path = os.path.join(tmpdir, "raw" + suffix)
        wav_path = os.path.join(tmpdir, "clean_16k.wav")
        with open(raw_path, "wb") as f:
            f.write(await file.read())
        extract_wav(raw_path, wav_path, dual_channel=False)
        info = get_pipeline().diarizer.enroll_from_wav(user_id, display_name, wav_path)
    return {"status": "enrolled", **info}


@app.delete("/v1/voiceprints/{user_id}")
def delete_voiceprint(user_id: str):
    if not get_pipeline().diarizer.store.delete(user_id):
        raise HTTPException(status_code=404, detail="user_id not found")
    return {"status": "deleted", "user_id": user_id}
