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
