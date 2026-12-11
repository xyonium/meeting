"""Option parsing and GPU placement for the qwen-asr-vllm backend.

LocalAI passes model options as ``key:value`` strings through
``ModelOptions.Options``.  We keep the public option names stable and map them
to the two engine configs here, so ``backend.py`` stays thin.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field

from engine_base import EngineConfig


def _coerce(value: str):
    lowered = value.strip().lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def parse_options(options) -> dict:
    parsed: dict = {}
    for opt in options or []:
        if ":" not in opt:
            continue
        key, value = opt.split(":", 1)
        parsed[key.strip()] = _coerce(value)
    return parsed


@dataclass
class BackendConfig:
    model_path: str = ""
    forced_aligner: str | None = None
    gpu: str = "auto"
    stream_host: str = "0.0.0.0"
    stream_port: int = 2703
    live_worker_port: int = 2710
    live_chunk_size_sec: float = 2.0
    live_max_segment_sec: float = 8.0
    batch: EngineConfig = field(default_factory=lambda: EngineConfig(model_path=""))
    live: EngineConfig = field(default_factory=lambda: EngineConfig(model_path=""))

    @classmethod
    def from_options(cls, model_path: str, options) -> "BackendConfig":
        o = parse_options(options)
        cfg = cls(model_path=model_path)
        cfg.forced_aligner = o.get("forced_aligner") or None
        cfg.gpu = str(o.get("gpu", "auto"))
        cfg.stream_host = str(o.get("stream_host", "0.0.0.0"))
        cfg.stream_port = int(o.get("stream_port", 2703))
        cfg.live_worker_port = int(o.get("live_worker_port", 2710))
        cfg.live_chunk_size_sec = float(o.get("live_chunk_size_sec", 2.0))
        cfg.live_max_segment_sec = float(o.get("live_max_segment_sec", 8.0))
        aligner_dtype = str(o.get("aligner_dtype", "float16"))

        def engine(prefix: str, defaults: dict) -> EngineConfig:
            def get(name, default):
                return o.get(f"{prefix}{name}", default)

            return EngineConfig(
                model_path=model_path,
                forced_aligner=cfg.forced_aligner if prefix == "batch_" else None,
                gpu_memory_utilization=float(get("gpu_memory_utilization", defaults["gpu_memory_utilization"])),
                max_model_len=int(get("max_model_len", defaults["max_model_len"])),
                max_num_seqs=int(get("max_num_seqs", defaults["max_num_seqs"])),
                max_new_tokens=int(get("max_new_tokens", defaults["max_new_tokens"])),
                max_inference_batch_size=int(get("max_inference_batch_size", defaults["max_inference_batch_size"])),
                enforce_eager=bool(get("enforce_eager", True)),
                dtype=str(get("dtype", "float16")),
                aligner_dtype=aligner_dtype,
            )

        cfg.batch = engine("batch_", {
            "gpu_memory_utilization": 0.22,
            "max_model_len": 4096,
            "max_num_seqs": 8,
            "max_new_tokens": 1024,
            "max_inference_batch_size": 8,
        })
        cfg.live = engine("live_", {
            "gpu_memory_utilization": 0.18,
            "max_model_len": 2048,
            "max_num_seqs": 1,
            "max_new_tokens": 128,
            "max_inference_batch_size": 1,
        })
        return cfg


def _gpu_free_mib() -> list[tuple[int, int]]:
    """Return [(index, free_mib)] from nvidia-smi, best effort."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
    except Exception:
        return []
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            rows.append((int(parts[0]), int(parts[1])))
        except ValueError:
            continue
    return rows


def choose_gpu(requested: str, min_free_mib: int = 15 * 1024) -> int | None:
    """Pick a physical GPU for both engines.

    - ``auto``: the GPU with the most free memory (must be >= min_free_mib).
    - ``0`` / ``1``: explicit index.
    - anything else / env already set: do not override, return None.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        return None
    req = (requested or "auto").strip().lower()
    rows = _gpu_free_mib()
    if req == "auto":
        if not rows:
            return None
        index, free = max(rows, key=lambda r: r[1])
        if free < min_free_mib:
            raise RuntimeError(
                f"no GPU has {min_free_mib} MiB free for qwen-asr-vllm "
                f"(best: GPU{index} {free} MiB); lower batch/live "
                f"gpu_memory_utilization or free a GPU"
            )
        return index
    try:
        return int(req)
    except ValueError:
        return None


def choose_live_gpu(exclude: int | None, min_free_mib: int = 7 * 1024) -> int | None:
    """Pick a second GPU for the live worker, distinct from the batch GPU."""
    rows = _gpu_free_mib()
    candidates = [(i, f) for (i, f) in rows if i != exclude and f >= min_free_mib]
    if not candidates:
        return exclude
    return max(candidates, key=lambda r: r[1])[0]


def visible_gpu_index() -> int | None:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw:
        return None
    first = raw.split(",", 1)[0].strip()
    try:
        return int(first)
    except ValueError:
        return None


def apply_gpu_choice(index: int | None) -> None:
    if index is None:
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
