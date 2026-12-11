"""Vosk-compatible WebSocket sidecar on ``stream_port``.

Protocol (what live_transcription ExApp sends):
  * text frame ``{"config": {"sample_rate": 48000, "language": "zh"}}``
  * binary frames: mono s16le PCM at sample_rate
  * ``{"eof": 1}`` / ``{"reset": 1}``

Server replies:
  * ``{"partial": "<cumulative text>"}``
  * ``{"text": "<final segment text>"}``

Contract with backend.py:

    handle = start_ws_server(host, port, live_getter, ready_event, error_getter)
    handle.stop()

``live_getter()`` returns the LiveEngine or None; the handler must wait for
``ready_event`` (with a timeout) before accepting audio.  ``error_getter()``
returns the load error string, if any.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any

from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from audio_utils import (
    SAMPLE_RATE,
    normalize_language,
    pcm_s16_to_float32,
    resample_to_16k,
)

DEFAULT_READY_TIMEOUT_SEC = 120.0
_READY_POLL_INTERVAL_SEC = 0.25


class VoskSession:
    """Pure protocol and segment state machine for one Vosk WebSocket connection."""

    def __init__(
        self,
        engine: Any,
        chunk_size_sec: float = 2.0,
        max_segment_sec: float = 8.0,
    ) -> None:
        self.engine = engine
        self.chunk_size_sec = float(chunk_size_sec)
        self.max_segment_sec = float(max_segment_sec)
        self.sample_rate: int = SAMPLE_RATE
        self.language: str | None = None
        self.context: str = ""
        self.closed: bool = False
        self._state: Any = None
        self._segment_samples: int = 0
        self._last_partial: str = ""

    def _reset_state(self) -> Any:
        self._state = self.engine.init_state(
            language=self.language,
            chunk_size_sec=self.chunk_size_sec,
            context=self.context,
        )
        self._segment_samples = 0
        self._last_partial = ""
        return self._state

    def _ensure_state(self) -> Any:
        if self._state is None:
            return self._reset_state()
        return self._state

    def _finish_current(self) -> str:
        # Skip engine.finish when no audio was fed into the active state so we
        # never invoke qwen_asr.finish_streaming_transcribe on an empty buffer.
        if self._state is None or self._segment_samples == 0:
            self._state = None
            self._segment_samples = 0
            self._last_partial = ""
            return ""
        state = self._state
        self._state = None
        self._segment_samples = 0
        self._last_partial = ""
        return self.engine.finish(state) or ""

    def _apply_config(self, cfg: dict[str, Any]) -> list[dict[str, Any]]:
        if "sample_rate" in cfg and cfg["sample_rate"] is not None:
            try:
                sr = int(cfg["sample_rate"])
            except (TypeError, ValueError):
                return [{"error": "invalid sample_rate"}]
            if sr <= 0:
                return [{"error": f"invalid sample_rate: {sr}"}]
            self.sample_rate = sr

        if "language" in cfg:
            raw_lang = cfg["language"]
            if raw_lang is None:
                self.language = None
            else:
                cleaned = str(raw_lang).strip()
                self.language = normalize_language(cleaned) if cleaned else None

        if "context" in cfg or "prompt" in cfg:
            raw_ctx = cfg.get("context", cfg.get("prompt", ""))
            self.context = str(raw_ctx).strip() if raw_ctx is not None else ""

        # A mid-stream config (e.g. live_transcription.set_language) must take
        # effect immediately; the old state carries the old prompt/language.
        if self._state is not None or self._segment_samples:
            self._reset_state()
        else:
            self._reset_state()
        # Vosk clients built on a request/response loop wait for one reply per
        # control frame.  success is ignored by clients that only parse
        # partial/text.
        return [{"success": True}]

    def handle_text(self, message: str) -> list[dict[str, Any]]:
        """Process a Vosk JSON control/config frame and return response payloads."""
        if self.closed:
            return []
        try:
            payload = json.loads(message)
        except (TypeError, ValueError):
            return [{"error": "invalid JSON"}]
        if not isinstance(payload, dict):
            return [{"error": "expected JSON object"}]

        if "config" in payload:
            cfg = payload["config"]
            if not isinstance(cfg, dict):
                return [{"error": "invalid config"}]
            err = self._apply_config(cfg)
            if err:
                return err

        if payload.get("reset"):
            final = self._finish_current()
            self._reset_state()
            return [{"text": final}]

        if payload.get("eof"):
            final = self._finish_current()
            self.closed = True
            return [{"text": final}]

        # config-only frame already returned success above; unknown commands
        # get one empty reply so a request/response client cannot block.
        return [{"success": False}]

    def handle_audio(self, data: bytes) -> list[dict[str, Any]]:
        """Process a mono s16le PCM frame and always return exactly one reply.

        A request/response Vosk client (live_transcription) blocks on recv()
        after every binary frame.  Returning [] while waiting for a full 2 s
        chunk, or two replies at an 8 s rollover, would desynchronise it.
        """
        if self.closed:
            return []
        if not data:
            return [{"partial": self._last_partial}]
        pcm = pcm_s16_to_float32(data)
        pcm16k = resample_to_16k(pcm, self.sample_rate)
        if len(pcm16k) == 0:
            return [{"partial": self._last_partial}]

        state = self._ensure_state()
        self._segment_samples += len(pcm16k)
        text = self.engine.feed(pcm16k, state) or ""
        self._last_partial = text

        if (
            self.max_segment_sec > 0
            and (self._segment_samples / SAMPLE_RATE) >= self.max_segment_sec
        ):
            final = self._finish_current()
            self._reset_state()
            return [{"text": final}]

        return [{"partial": text}]

    def finish(self) -> str:
        """Finalize any active segment on connection close."""
        if self.closed:
            return ""
        self.closed = True
        return self._finish_current()


class WsHandle:
    """Lifecycle handle returned by ``start_ws_server``."""

    def __init__(
        self,
        server: Any,
        thread: threading.Thread,
        port: int,
        stop_event: threading.Event,
        conns_lock: threading.Lock,
        conns: set[Any],
    ) -> None:
        self._server = server
        self._thread = thread
        self.port = port
        self._stop_event = stop_event
        self._conns_lock = conns_lock
        self._conns = conns
        self._stopped = False
        self._stop_lock = threading.Lock()

    def stop(self) -> None:
        """Shut down the WebSocket server and close active connections."""
        with self._stop_lock:
            if self._stopped:
                return
            self._stopped = True
        self._stop_event.set()
        try:
            self._server.shutdown()
        except Exception:
            pass
        with self._conns_lock:
            active = list(self._conns)
        for conn in active:
            try:
                conn.close()
            except Exception:
                pass
        self._thread.join(timeout=5.0)


def _wait_for_ready(
    live_getter,
    ready_event,
    error_getter,
    stop_event: threading.Event,
    timeout: float,
) -> tuple[Any | None, str | None]:
    """Wait until the live engine is ready, an error is reported, or timeout elapses."""
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        err = error_getter()
        if err:
            return None, str(err)
        if stop_event.is_set():
            return None, "server shutting down"
        remaining = deadline - time.monotonic()
        # Poll in short steps so backend._load_live setting _live_error without
        # setting ready_event is observed promptly instead of waiting 120 s.
        step = min(_READY_POLL_INTERVAL_SEC, max(0.0, remaining))
        if ready_event.wait(timeout=step):
            err = error_getter()
            if err:
                return None, str(err)
            engine = live_getter()
            if engine is None:
                return None, "live engine not available"
            return engine, None
        if remaining <= 0:
            err = error_getter()
            if err:
                return None, str(err)
            return None, "timed out waiting for live engine"


def _send_json(websocket: Any, payload: dict[str, Any]) -> None:
    websocket.send(json.dumps(payload, ensure_ascii=False))


def start_ws_server(
    host,
    port,
    live_getter,
    ready_event,
    error_getter,
    chunk_size_sec: float = 2.0,
    max_segment_sec: float = 8.0,
    ready_timeout: float = DEFAULT_READY_TIMEOUT_SEC,
) -> WsHandle:
    """Start the Vosk-compatible WebSocket server in a daemon thread."""
    stop_event = threading.Event()
    conns_lock = threading.Lock()
    conns: set[Any] = set()

    def _handler(websocket) -> None:
        with conns_lock:
            conns.add(websocket)
        session: VoskSession | None = None
        try:
            # Trigger lazy live loading before blocking in _wait_for_ready.
            try:
                live_getter()
            except Exception:
                pass
            engine, err = _wait_for_ready(
                live_getter,
                ready_event,
                error_getter,
                stop_event,
                ready_timeout,
            )
            if engine is None:
                try:
                    _send_json(websocket, {"error": err or "live engine unavailable"})
                    websocket.close()
                except ConnectionClosed:
                    pass
                return

            session = VoskSession(
                engine,
                chunk_size_sec=chunk_size_sec,
                max_segment_sec=max_segment_sec,
            )
            try:
                for message in websocket:
                    if stop_event.is_set():
                        break
                    if isinstance(message, (bytes, bytearray)):
                        replies = session.handle_audio(bytes(message))
                    else:
                        replies = session.handle_text(str(message))
                    for reply in replies:
                        _send_json(websocket, reply)
                    if session.closed:
                        break
            except ConnectionClosed:
                pass
            except Exception as exc:  # noqa: BLE001
                try:
                    _send_json(websocket, {"error": str(exc)})
                except Exception:
                    pass
        finally:
            if session is not None and not session.closed:
                try:
                    session.finish()
                except Exception:
                    pass
            with conns_lock:
                conns.discard(websocket)

    server = serve(
        _handler,
        host,
        port,
        close_timeout=2.0,
        max_size=4 * 1024 * 1024,
    )
    bound_port = int(server.socket.getsockname()[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True, name="vosk-ws")
    thread.start()
    return WsHandle(
        server=server,
        thread=thread,
        port=bound_port,
        stop_event=stop_event,
        conns_lock=conns_lock,
        conns=conns,
    )
