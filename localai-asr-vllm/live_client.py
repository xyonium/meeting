"""Parent-side proxy for live_worker.py (separate GPU/process)."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np

from engine_base import EngineConfig


class LiveClient:
    def __init__(self, cfg: EngineConfig, gpu_index: int, port: int):
        self.cfg = cfg
        self.gpu_index = gpu_index
        self.port = port
        self.proc: subprocess.Popen | None = None

    # ------------------------------------------------------------------
    def _url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def _post(self, path: str, payload: dict, timeout: float = 300.0) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self._url(path),
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get(self, path: str, timeout: float = 2.0) -> dict:
        with urllib.request.urlopen(self._url(path), timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    # ------------------------------------------------------------------
    def start(self, wait_ready: float = 60.0) -> None:
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_worker.py")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_index)
        env["PYTHONPATH"] = os.path.dirname(os.path.abspath(__file__)) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        self.proc = subprocess.Popen(
            [sys.executable, script, "--port", str(self.port)],
            env=env,
            close_fds=True,
        )
        deadline = time.time() + wait_ready
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"live worker exited with code {self.proc.returncode}")
            try:
                if self._get("/health").get("ok"):
                    return
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(0.25)
        raise RuntimeError("live worker did not become healthy")

    def load(self, timeout: float = 300.0) -> None:
        body = {
            "model_path": self.cfg.model_path,
            "gpu_memory_utilization": self.cfg.gpu_memory_utilization,
            "max_model_len": self.cfg.max_model_len,
            "max_num_seqs": self.cfg.max_num_seqs,
            "max_new_tokens": self.cfg.max_new_tokens,
            "enforce_eager": self.cfg.enforce_eager,
            "dtype": self.cfg.dtype,
            "extra": self.cfg.extra,
        }
        self._post("/load", body, timeout=timeout)

    # ------------------------------------------------------------------
    # The methods below are what ws_vosk.VoskSession calls.  ``state`` is an
    # integer id owned by the worker process.
    def init_state(self, language: str | None, chunk_size_sec: float):
        return int(self._post("/init", {
            "language": language,
            "chunk_size_sec": chunk_size_sec,
        }).get("state", 0))

    def feed(self, pcm16k: np.ndarray, state) -> str:
        raw = np.asarray(pcm16k, dtype=np.float32).tobytes()
        return str(self._post("/feed", {
            "state": int(state),
            "pcm": base64.b64encode(raw).decode("ascii"),
        }).get("text", ""))

    def finish(self, state) -> str:
        return str(self._post("/finish", {"state": int(state)}).get("text", ""))

    def unload(self) -> None:
        if self.proc is None:
            return
        try:
            self._post("/shutdown", {}, timeout=10.0)
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
