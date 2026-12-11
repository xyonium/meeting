"""Shared types and interfaces for the qwen-asr-vllm backend.

The backend deliberately owns TWO engines (batch and live).  Each engine is a
separate ``vllm.LLM`` instance and is only ever called from its own worker.
This file is the contract between the gRPC/WS shells and the engines.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class EngineConfig:
    model_path: str
    forced_aligner: str | None = None
    gpu_memory_utilization: float = 0.20
    max_model_len: int = 4096
    max_num_seqs: int = 4
    max_new_tokens: int = 1024
    max_inference_batch_size: int = 8
    enforce_eager: bool = True
    dtype: str = "float16"
    # Forced aligner is a plain transformers model; it does not use vLLM.
    aligner_dtype: str = "float16"
    # vLLM extra kwargs (kept small and explicit).
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchItem:
    """One 60 s chunk handed to the batch worker."""

    audio: Any  # (np.ndarray, sr) or path accepted by qwen_asr.transcribe
    language: str | None
    context: str
    want_ts: bool


@dataclass
class BatchResult:
    text: str
    language: str | None = None
    time_stamps: Any | None = None


class BatchEngineProtocol(Protocol):
    has_aligner: bool

    def load(self) -> None: ...
    def enqueue(self, item: BatchItem): ...
    def transcribe(self, items: list[BatchItem]) -> list[BatchResult]: ...
    def unload(self) -> None: ...


class LiveEngineProtocol(Protocol):
    def load(self) -> None: ...
    def init_state(self, language: str | None, chunk_size_sec: float) -> Any: ...
    def feed(self, pcm16k: np.ndarray, state: Any) -> str: ...
    def finish(self, state: Any) -> str: ...
    def unload(self) -> None: ...

def shutdown_vllm_model(model: Any) -> None:
    """Best-effort shutdown of a vLLM ``LLM``'s EngineCore.

    Dropping the Python object is not enough: vLLM 0.14 runs EngineCore in a
    child process, and a busy worker can keep the reference alive past
    LocalAI's Free timeout.  Walk the known qwen-asr/vLLM wrappers and call
    ``engine_core.shutdown()`` if present.  Every step is guarded because this
    is version-specific.
    """
    if model is None:
        return
    candidates = []
    for obj in (model, getattr(model, "model", None), getattr(model, "llm_engine", None)):
        if obj is None:
            continue
        engine = getattr(obj, "llm_engine", None)
        if engine is not None:
            candidates.append(engine)
        candidates.append(obj)
    seen = set()
    for obj in candidates:
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        core = getattr(obj, "engine_core", None)
        if core is None:
            continue
        shutdown = getattr(core, "shutdown", None)
        if not callable(shutdown):
            continue
        try:
            shutdown()
            return
        except Exception:
            continue

