#!/usr/bin/env python3
"""LocalAI gRPC backend for Qwen3-ASR, built on the official qwen-asr vLLM stack.

The batch engine lives in this process.  The live engine lives in a separate
``live_worker.py`` process because vLLM has no per-engine device selection and
the two engines usually need different GPUs.  Both are ``vllm.LLM`` instances;
requests are routed to them by endpoint, but loading is controlled by
``live_mode`` (preload / lazy / off), not by request arrival.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from concurrent import futures

import grpc

import backend_pb2
import backend_pb2_grpc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "common"))
from grpc_auth import get_auth_interceptors  # noqa: E402
from model_utils import resolve_model_reference  # noqa: E402

from audio_utils import (  # noqa: E402
    build_segment_tuples,
    join_pieces,
    normalize_language,
    read_mono_16k,
    split_at_silence,
)
from config import (  # noqa: E402
    BackendConfig,
    apply_gpu_choice,
    choose_gpu,
    choose_live_gpu,
    visible_gpu_index,
)

_ONE_DAY_IN_SECONDS = 60 * 60 * 24
MAX_WORKERS = int(os.environ.get("PYTHON_GRPC_MAX_WORKERS", "8"))
_LIVE_STOP_TIMEOUT = 4.0


def _segments_to_proto(merged_ts, granularity: str):
    out = []
    for idx, (start, end, text) in enumerate(build_segment_tuples(merged_ts, granularity)):
        out.append(
            backend_pb2.TranscriptSegment(
                id=idx,
                start=int(start * 1_000_000_000),
                end=int(end * 1_000_000_000),
                text=text,
            )
        )
    return out


class BackendServicer(backend_pb2_grpc.BackendServicer):
    def __init__(self):
        self.cfg: BackendConfig | None = None
        self.batch = None
        self.live = None
        self.ws = None
        self._live_ready = threading.Event()
        self._live_error: str | None = None
        self._shutdown = threading.Event()
        self._load_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._live_generation = 0
        self._live_gpu: int | None = None
        self._live_thread: threading.Thread | None = None
        self._live_client = None  # LiveClient even while it is still loading

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def Health(self, request, context):
        # LocalAI's gRPC health check requires the exact message "OK"; any
        # suffix (e.g. ";live=loading") makes LoadModel fail with
        # "grpc service not ready".  Live status is logged instead.
        return backend_pb2.Reply(message=b"OK")

    def _stop_live(self, wait: bool = True) -> None:
        """Stop the live worker, including one that is still in load()."""
        with self._state_lock:
            self._live_generation += 1
            self._live_ready.clear()
            client = self._live_client
            self._live_client = None
            self.live = None
            thread = self._live_thread
            self._live_thread = None
        if client is not None:
            try:
                client.unload()
            except Exception as err:  # noqa: BLE001
                print(f"[WARN] live worker unload failed: {err}", file=sys.stderr)
        if (
            wait
            and thread is not None
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=_LIVE_STOP_TIMEOUT)
            if thread.is_alive():
                print("[WARN] live load thread still alive after unload", file=sys.stderr)

    def _start_live(self) -> None:
        with self._state_lock:
            if self.cfg is None:
                return
            if self.cfg.live_mode == "off":
                self._live_ready.clear()
                self._live_error = "live mode is off"
                return
            if self.live is not None:
                return
            if self._live_thread is not None and self._live_thread.is_alive():
                return
            self._live_ready.clear()
            self._live_error = None
            self._live_generation += 1
            generation = self._live_generation
            thread = threading.Thread(
                target=self._load_live,
                args=(generation,),
                daemon=True,
                name="live-load",
            )
            self._live_thread = thread
            thread.start()

    def _get_live(self):
        """WS callback.  Starts the lazy live worker on the first connection."""
        if (
            self.cfg is not None
            and self.cfg.live_mode == "lazy"
            and self.live is None
        ):
            self._start_live()
        return self.live

    def _load_live(self, generation: int):
        client = None
        try:
            from live_client import LiveClient

            client = LiveClient(
                cfg=self.cfg.live,
                gpu_index=self._live_gpu if self._live_gpu is not None else 0,
                port=self.cfg.live_worker_port,
            )
            with self._state_lock:
                if generation != self._live_generation or self._shutdown.is_set():
                    return
                self._live_client = client

            client.start()
            client.load()
            with self._state_lock:
                stale = generation != self._live_generation or self._shutdown.is_set()
                if not stale:
                    self.live = client
                    self._live_ready.set()
            if stale:
                client.unload()
                return
            print(
                f"live engine ready (worker pid={client.proc.pid if client.proc else '?'}, "
                f"GPU{self._live_gpu})",
                file=sys.stderr,
            )
            threading.Thread(
                target=self._monitor_live,
                args=(client, generation),
                daemon=True,
                name="live-monitor",
            ).start()
        except Exception as err:  # noqa: BLE001
            if client is not None:
                try:
                    client.unload()
                except Exception:
                    pass
            with self._state_lock:
                if generation == self._live_generation:
                    self._live_error = str(err)
                    self._live_ready.clear()
                    self._live_client = None
                    self.live = None
            print(f"[ERROR] live engine load failed: {err}", file=sys.stderr)
            import traceback

            traceback.print_exc(file=sys.stderr)

    def _monitor_live(self, client, generation: int) -> None:
        while not self._shutdown.is_set():
            if generation != self._live_generation:
                return
            if not client.is_alive():
                with self._state_lock:
                    if generation == self._live_generation:
                        self.live = None
                        self._live_client = None
                        self._live_ready.clear()
                        self._live_error = "live worker exited unexpectedly"
                print("[ERROR] live worker exited unexpectedly", file=sys.stderr)
                return
            time.sleep(2.0)

    def LoadModel(self, request, context):
        with self._load_lock:
            batch = None
            try:
                self._shutdown.clear()
                # Stop the WS listener first so no new lazy live load can
                # start while we are tearing down the old worker.
                if self.ws is not None:
                    try:
                        self.ws.stop()
                    except Exception:
                        pass
                    self.ws = None
                # Stop both old engines before touching VRAM.  This also
                # handles a live worker that is still inside load().
                self._stop_live(wait=True)
                if self.batch is not None:
                    try:
                        self.batch.unload()
                    except Exception:
                        pass
                    self.batch = None

                model_path, _local_only = resolve_model_reference(
                    request, "Qwen/Qwen3-ASR-1.7B"
                )
                cfg = BackendConfig.from_options(model_path, request.Options)

                # Must run before vllm is imported: vLLM reads
                # CUDA_VISIBLE_DEVICES at import/engine-init time.
                batch_gpu = choose_gpu(cfg.gpu)
                apply_gpu_choice(batch_gpu)
                if batch_gpu is None:
                    batch_gpu = visible_gpu_index()
                live_gpu = choose_live_gpu(batch_gpu, cfg.live_gpu)
                self._live_gpu = live_gpu
                print(
                    f"qwen-asr-vllm batch GPU{batch_gpu}, live GPU{live_gpu}, "
                    f"live_mode={cfg.live_mode}",
                    file=sys.stderr,
                )

                from batch_engine import BatchEngine

                batch = BatchEngine(cfg.batch)
                batch.load()
                self.cfg = cfg
                self.batch = batch
                self._live_error = None

                from ws_vosk import start_ws_server

                if cfg.live_mode != "off":
                    self.ws = start_ws_server(
                        cfg.stream_host,
                        cfg.stream_port,
                        self._get_live,
                        self._live_ready,
                        lambda: self._live_error,
                        chunk_size_sec=cfg.live_chunk_size_sec,
                        max_segment_sec=cfg.live_max_segment_sec,
                    )
                if cfg.live_mode == "preload":
                    self._start_live()
                print(
                    f"qwen-asr-vllm loaded; WS /vosk on {cfg.stream_host}:{cfg.stream_port}",
                    file=sys.stderr,
                )
            except Exception as err:  # noqa: BLE001
                print(f"[ERROR] LoadModel failed: {err}", file=sys.stderr)
                import traceback

                traceback.print_exc(file=sys.stderr)
                try:
                    if self.ws is not None:
                        self.ws.stop()
                except Exception:
                    pass
                self.ws = None
                self._stop_live(wait=True)
                if batch is not None:
                    try:
                        batch.unload()
                    except Exception:
                        pass
                self.batch = None
                self.cfg = None
                return backend_pb2.Result(success=False, message=str(err))
        return backend_pb2.Result(success=True, message="Model loaded successfully")

    def begin_shutdown(self) -> None:
        """Non-blocking signal-handler path; never waits on _load_lock."""
        self._shutdown.set()
        self._live_generation += 1
        try:
            if self.ws is not None:
                self.ws.stop()
        except Exception:
            pass

    def Free(self, request, context):
        # LocalAI's Free timeout is ~5 s.  If a LoadModel is in progress we
        # must not block the RPC (or a SIGTERM handler) for the full 58 s.
        if not self._load_lock.acquire(timeout=1.0):
            self._shutdown.set()
            return backend_pb2.Result(success=False, message="load in progress")
        try:
            self._shutdown.set()
            self._live_generation += 1
            if self.ws is not None:
                try:
                    self.ws.stop()
                except Exception:
                    pass
                self.ws = None
            self._stop_live(wait=True)
            if self.batch is not None:
                try:
                    self.batch.unload()
                except Exception:
                    pass
                self.batch = None
            self.cfg = None
            self._live_ready.clear()
        finally:
            self._load_lock.release()
        return backend_pb2.Result(success=True, message="Model unloaded")

    # ------------------------------------------------------------------
    # batch
    # ------------------------------------------------------------------
    def _prepare(self, request):
        cfg = self.cfg
        if cfg is None:
            raise RuntimeError("model not loaded")
        audio_path = request.dst
        if not audio_path or not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        language = None
        if request.language and request.language.strip():
            language = normalize_language(request.language.strip())
        context_text = request.prompt.strip() if request.prompt and request.prompt.strip() else ""
        granularities = list(request.timestamp_granularities or [])
        granularity = "word" if "word" in granularities else "segment"
        requested_ts = bool(granularities)
        wav, sr = read_mono_16k(audio_path)
        if len(wav) <= cfg.chunk_sec * cfg.single_shot_mult * sr:
            pieces = [(wav, sr)]
        else:
            pieces = split_at_silence(
                wav,
                sr,
                chunk_sec=cfg.chunk_sec,
                search_sec=cfg.chunk_search_sec,
                min_sec=cfg.chunk_min_sec,
            )
        return language, context_text, granularity, requested_ts, wav, sr, pieces

    def _merge_ts(self, pieces, results):
        merged = []
        offset = 0.0
        from audio_utils import extract_word_info

        for piece, result in zip(pieces, results):
            for item in (getattr(result, "time_stamps", None) or []):
                start, end, text = extract_word_info(item)
                merged.append((start + offset, end + offset, text))
            wav, sr = piece
            offset += len(wav) / float(sr)
        return merged

    def AudioTranscription(self, request, context):
        batch = self.batch
        if batch is None:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "model not loaded")
        try:
            language, ctx, granularity, requested_ts, wav, sr, pieces = self._prepare(request)
            from engine_base import BatchItem

            want_ts = bool(getattr(batch, "supports_aligner", False)) and (
                requested_ts or self.cfg.batch_timestamps == "always"
            )
            futures_ = [
                batch.enqueue(BatchItem(audio=piece, language=language, context=ctx, want_ts=want_ts))
                for piece in pieces
            ]
            results = [f.result(timeout=900.0) for f in futures_]
            text = join_pieces([r.text for r in results])
            merged = self._merge_ts(pieces, results) if want_ts else []
            segments = _segments_to_proto(merged, granularity) if merged else []
            if not segments and text:
                segments = [backend_pb2.TranscriptSegment(id=0, start=0, end=0, text=text)]
            return backend_pb2.TranscriptResult(
                segments=segments,
                text=text,
                language=(results[0].language or "") if results else "",
                duration=float(len(wav) / sr) if sr else 0.0,
            )
        except Exception as err:  # noqa: BLE001
            print(f"Error in AudioTranscription: {err}", file=sys.stderr)
            import traceback

            traceback.print_exc(file=sys.stderr)
            if isinstance(err, FileNotFoundError):
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(err))
            context.abort(grpc.StatusCode.INTERNAL, f"transcription failed: {err}")

    def AudioTranscriptionStream(self, request, context):
        """SSE path for LocalAI ``stream=true``.

        The batch scheduler resolves chunk futures in order; each resolved
        chunk becomes one delta.  The terminal event carries the full result.
        """
        batch = self.batch
        if batch is None:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "model not loaded")
        try:
            language, ctx, granularity, requested_ts, wav, sr, pieces = self._prepare(request)
            from engine_base import BatchItem

            want_ts = bool(getattr(batch, "supports_aligner", False)) and (
                requested_ts or self.cfg.batch_timestamps == "always"
            )
            futures_ = [
                batch.enqueue(BatchItem(audio=piece, language=language, context=ctx, want_ts=want_ts))
                for piece in pieces
            ]
            texts = []
            results = []
            for fut in futures_:
                result = fut.result(timeout=900.0)
                results.append(result)
                texts.append(result.text)
                if result.text:
                    yield backend_pb2.TranscriptStreamResponse(delta=result.text)

            text = join_pieces(texts)
            merged = self._merge_ts(pieces, results) if want_ts else []
            segments = _segments_to_proto(merged, granularity) if merged else []
            if not segments and text:
                segments = [backend_pb2.TranscriptSegment(id=0, start=0, end=0, text=text)]
            final = backend_pb2.TranscriptResult(
                segments=segments,
                text=text,
                language=(results[0].language or "") if results else "",
                duration=float(len(wav) / sr) if sr else 0.0,
            )
            yield backend_pb2.TranscriptStreamResponse(final_result=final)
        except Exception as err:  # noqa: BLE001
            print(f"Error in AudioTranscriptionStream: {err}", file=sys.stderr)
            import traceback

            traceback.print_exc(file=sys.stderr)
            context.abort(grpc.StatusCode.INTERNAL, f"transcription failed: {err}")

    def AudioTranscriptionLive(self, request_iterator, context):
        """Native gRPC live RPC.

        LocalAI's ``/v1/realtime/transcription_session`` is a 501 stub in the
        current build, so this is not the primary transport.  Keep it
        UNIMPLEMENTED with a clear message rather than silently accepting a
        stream that no HTTP endpoint can drive.
        """
        context.abort(
            grpc.StatusCode.UNIMPLEMENTED,
            "qwen-asr-vllm live transcription uses WebSocket /vosk; "
            "LocalAI /v1/realtime/transcription_session is 501 in this build",
        )


def serve(address):
    servicer = BackendServicer()
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=MAX_WORKERS),
        options=[
            ("grpc.max_message_length", 50 * 1024 * 1024),
            ("grpc.max_send_message_length", 50 * 1024 * 1024),
            ("grpc.max_receive_message_length", 50 * 1024 * 1024),
        ],
        interceptors=get_auth_interceptors(),
    )
    backend_pb2_grpc.add_BackendServicer_to_server(servicer, server)
    server.add_insecure_port(address)
    server.start()
    print("Server started. Listening on: " + address, file=sys.stderr)

    def signal_handler(sig, frame):
        print("Received termination signal. Shutting down...", file=sys.stderr)
        try:
            servicer.begin_shutdown()
        except Exception:
            pass
        server.stop(0)
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        while True:
            time.sleep(_ONE_DAY_IN_SECONDS)
    except KeyboardInterrupt:
        server.stop(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the qwen-asr-vllm gRPC server.")
    parser.add_argument("--addr", default="localhost:50051", help="Address to bind the gRPC server to.")
    args = parser.parse_args()
    serve(args.addr)
