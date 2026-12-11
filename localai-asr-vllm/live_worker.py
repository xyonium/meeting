"""Separate-process live ASR worker.

Why a subprocess: vLLM has no per-engine device selection; both LLM instances
in one process share CUDA_VISIBLE_DEVICES.  When the batch engine already
fills one V100, the live engine cannot fit next to it.  This worker runs on a
second GPU (selected by the parent) and speaks a tiny local HTTP protocol.

It is internal to the backend; not exposed to LocalAI clients.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from engine_base import EngineConfig
from live_engine import LiveEngine


class _State:
    def __init__(self):
        self.engine: LiveEngine | None = None
        self.states: dict[int, object] = {}
        self.next_id = 1
        self.lock = threading.Lock()


STATE = _State()


def _json(handler, code: int, payload: dict) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def _read_json(handler) -> dict:
    length = int(handler.headers.get("Content-Length", "0") or 0)
    raw = handler.rfile.read(length) if length else b"{}"
    return json.loads(raw.decode("utf-8"))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # silence per-request logs
        pass

    def do_GET(self):
        if self.path == "/health":
            _json(
                self,
                200,
                {
                    "ok": True,
                    "loaded": STATE.engine is not None,
                    "pid": os.getpid(),
                },
            )
        else:
            _json(self, 404, {"error": "not found"})

    def do_POST(self):
        try:
            if self.path == "/load":
                self._load()
            elif self.path == "/init":
                self._init()
            elif self.path == "/feed":
                self._feed()
            elif self.path == "/finish":
                self._finish()
            elif self.path == "/shutdown":
                self._shutdown()
            else:
                _json(self, 404, {"error": "not found"})
        except Exception as err:  # noqa: BLE001
            import traceback

            traceback.print_exc(file=sys.stderr)
            _json(self, 500, {"error": str(err)})

    def _load(self):
        body = _read_json(self)
        cfg = EngineConfig(
            model_path=body["model_path"],
            forced_aligner=None,
            gpu_memory_utilization=float(body.get("gpu_memory_utilization", 0.20)),
            max_model_len=int(body.get("max_model_len", 2048)),
            max_num_seqs=int(body.get("max_num_seqs", 1)),
            max_new_tokens=int(body.get("max_new_tokens", 128)),
            max_inference_batch_size=1,
            enforce_eager=bool(body.get("enforce_eager", True)),
            dtype=str(body.get("dtype", "float16")),
            extra=body.get("extra") or {},
        )
        with STATE.lock:
            if STATE.engine is not None:
                STATE.engine.unload()
            engine = LiveEngine(cfg)
            engine.load()
            STATE.engine = engine
            STATE.states.clear()
        _json(self, 200, {"ok": True})

    def _init(self):
        body = _read_json(self)
        with STATE.lock:
            if STATE.engine is None:
                raise RuntimeError("live worker not loaded")
            state = STATE.engine.init_state(
                language=body.get("language") or None,
                chunk_size_sec=float(body.get("chunk_size_sec", 2.0)),
                context=str(body.get("context") or ""),
            )
            sid = STATE.next_id
            STATE.next_id += 1
            STATE.states[sid] = state
        _json(self, 200, {"state": sid})

    def _feed(self):
        body = _read_json(self)
        sid = int(body["state"])
        pcm = np.frombuffer(base64.b64decode(body["pcm"]), dtype=np.float32)
        with STATE.lock:
            if STATE.engine is None:
                raise RuntimeError("live worker not loaded")
            state = STATE.states.get(sid)
            if state is None:
                raise RuntimeError(f"unknown live state {sid}")
            text = STATE.engine.feed(pcm, state)
        _json(self, 200, {"text": text})

    def _finish(self):
        body = _read_json(self)
        sid = int(body["state"])
        with STATE.lock:
            if STATE.engine is None:
                raise RuntimeError("live worker not loaded")
            state = STATE.states.pop(sid, None)
            if state is None:
                text = ""
            else:
                text = STATE.engine.finish(state)
        _json(self, 200, {"text": text})

    def _shutdown(self):
        _json(self, 200, {"ok": True})
        with STATE.lock:
            if STATE.engine is not None:
                try:
                    STATE.engine.unload()
                except Exception:
                    pass
                STATE.engine = None
        threading.Thread(target=self.server.shutdown, daemon=True).start()


def _install_parent_watch() -> None:
    """Kill our whole process group if the backend parent disappears.

    The worker is started with ``start_new_session=True``, so it is a session
    leader and its vLLM EngineCore child shares the process group.  Without
    this, SIGKILLing the backend leaves both processes holding GPU memory.
    """
    parent = os.getppid()

    def _watch() -> None:
        while True:
            if os.getppid() != parent:
                try:
                    os.killpg(os.getpgrp(), signal.SIGKILL)
                except Exception:
                    os._exit(1)
            time.sleep(2.0)

    threading.Thread(target=_watch, daemon=True, name="parent-watch").start()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    _install_parent_watch()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    print(f"live worker listening on 127.0.0.1:{args.port}", file=sys.stderr)
    server.serve_forever()
    with STATE.lock:
        if STATE.engine is not None:
            try:
                STATE.engine.unload()
            except Exception:
                pass


if __name__ == "__main__":
    main()
