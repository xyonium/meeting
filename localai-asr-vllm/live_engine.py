"""Live engine: one vLLM LLM dedicated to streaming /vosk.

Contract used by ws_vosk.py:

    engine = LiveEngine(cfg)
    engine.load()
    state = engine.init_state(language="Chinese", chunk_size_sec=2.0)
    text = engine.feed(pcm16k_float32, state)   # cumulative text
    text = engine.finish(state)
    engine.unload()

qwen-asr's streaming API is synchronous and re-feeds all accumulated audio on
every chunk.  A single LiveEngine must therefore be guarded by a lock (the WS
server serialises calls), and each connection owns its own state.
"""
from __future__ import annotations

import gc
import threading
from typing import Any

import numpy as np

from engine_base import EngineConfig, shutdown_vllm_model


def _empty_cuda_cache() -> None:
    """Release cached CUDA memory when PyTorch CUDA is available."""
    try:
        import torch
    except ImportError:
        return
    try:
        cuda = getattr(torch, "cuda", None)
        if cuda is None:
            return
        is_available = getattr(cuda, "is_available", None)
        if is_available is None or is_available():
            cuda.empty_cache()
    except Exception:
        pass


class LiveEngine:
    """Thread-safe wrapper around ``Qwen3ASRModel.LLM`` streaming API."""

    def __init__(self, cfg: EngineConfig) -> None:
        self.cfg = cfg
        self._model: Any = None
        self._lock = threading.Lock()

    def load(self) -> None:
        """Lazy-import ``qwen_asr`` and initialize the streaming vLLM model."""
        with self._lock:
            if self._model is not None:
                return
            # Delay import so CUDA_VISIBLE_DEVICES selection in backend.py takes effect first.
            from qwen_asr import Qwen3ASRModel

            kwargs: dict[str, Any] = {
                "model": self.cfg.model_path,
                "max_new_tokens": self.cfg.max_new_tokens,
                "gpu_memory_utilization": self.cfg.gpu_memory_utilization,
                "max_model_len": self.cfg.max_model_len,
                "max_num_seqs": self.cfg.max_num_seqs,
                "enforce_eager": self.cfg.enforce_eager,
                "dtype": self.cfg.dtype,
            }
            if self.cfg.extra:
                kwargs.update(self.cfg.extra)
            filtered = {k: v for k, v in kwargs.items() if v is not None}
            self._model = Qwen3ASRModel.LLM(**filtered)

    def _require_model(self) -> Any:
        if self._model is None:
            raise RuntimeError("LiveEngine is not loaded")
        return self._model

    def init_state(
        self,
        language: str | None,
        chunk_size_sec: float,
        context: str = "",
    ) -> Any:
        """Create a per-connection streaming state."""
        with self._lock:
            model = self._require_model()
            return model.init_streaming_state(
                language=language or "",
                context=context or "",
                chunk_size_sec=chunk_size_sec,
            )

    def feed(self, pcm16k: np.ndarray, state: Any) -> str:
        """Feed 16 kHz mono float32 PCM into ``state`` and return cumulative text."""
        arr = np.asarray(pcm16k, dtype=np.float32)
        with self._lock:
            model = self._require_model()
            model.streaming_transcribe(arr, state)
            return getattr(state, "text", "") or ""

    def finish(self, state: Any) -> str:
        """Flush ``state`` and return the finalized segment text."""
        with self._lock:
            model = self._require_model()
            model.finish_streaming_transcribe(state)
            return getattr(state, "text", "") or ""

    def unload(self) -> None:
        """Drop the model reference and free memory; safe to call multiple times."""
        with self._lock:
            if self._model is None:
                return
            model = self._model
            self._model = None
            shutdown_vllm_model(model)
            gc.collect()
            _empty_cuda_cache()
