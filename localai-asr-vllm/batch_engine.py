"""Batch engine: one vLLM LLM, 60 s chunks, cross-request dynamic batching.

Contract used by backend.py:

    engine = BatchEngine(cfg)
    engine.load()
    fut = engine.enqueue(BatchItem(...))   # concurrent.futures.Future-like
    result = fut.result(timeout=...)
    engine.unload()

The implementation keeps the old backend's behaviour:
  * one daemon worker thread owns the vLLM engine;
  * collect up to ``cfg.max_inference_batch_size`` items for ~30 ms;
  * call ``Qwen3ASRModel.transcribe(audio=[...], language=[...], context=[...],
    return_time_stamps=...)`` once per sub-batch;
  * never mix ``want_ts`` values in one call.
"""
from __future__ import annotations

from concurrent.futures import Future, InvalidStateError
import gc
import queue
import sys
import threading
import time
from typing import Any

from engine_base import BatchItem, BatchResult, EngineConfig, shutdown_vllm_model

_STOP = object()
_BATCH_WAIT_SEC = 0.030
_UNLOAD_TIMEOUT_SEC = 3.0


def _split_by_want_ts(
    batch: list[tuple[BatchItem, Future[BatchResult]]],
) -> list[tuple[bool, list[tuple[BatchItem, Future[BatchResult]]]]]:
    """Split a collected batch into sub-batches that do not mix want_ts."""
    first_ts = bool(batch[0][0].want_ts)
    primary = [pair for pair in batch if bool(pair[0].want_ts) is first_ts]
    secondary = [pair for pair in batch if bool(pair[0].want_ts) is not first_ts]
    groups = [(first_ts, primary)]
    if secondary:
        groups.append((not first_ts, secondary))
    return groups


def _set_future_result(fut: Future[BatchResult], result: BatchResult) -> None:
    if not fut.done():
        try:
            fut.set_result(result)
        except InvalidStateError:
            pass


def _set_future_exception(fut: Future[BatchResult], exc: BaseException) -> None:
    if not fut.done():
        try:
            fut.set_exception(exc)
        except InvalidStateError:
            pass


class BatchEngine:
    """Single-worker dynamic batching wrapper around ``Qwen3ASRModel.LLM``."""

    has_aligner: bool = False
    supports_aligner: bool = False

    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self.supports_aligner = bool(cfg.forced_aligner)
        self.has_aligner = False
        self._aligner: Any = None
        self._model: Any = None
        self._queue: queue.Queue[Any] | None = None
        self._worker: threading.Thread | None = None
        self._lifecycle_lock = threading.Lock()
        self._queue_lock = threading.Lock()

    def load(self) -> None:
        """Lazily import qwen_asr, load the vLLM model, and start the worker."""
        with self._lifecycle_lock:
            if (
                self._model is not None
                and self._worker is not None
                and self._worker.is_alive()
            ):
                return

            from qwen_asr import Qwen3ASRModel

            cfg = self.cfg
            # Do NOT pass forced_aligner here: the 0.6B aligner is loaded on
            # the first request that actually asks for timestamps.  Most
            # meeting batches are text-only, so this keeps ~1.2 GiB of weights
            # and the aligner activation cache out of the batch GPU.
            raw_kwargs: dict[str, Any] = {
                "model": cfg.model_path,
                "max_inference_batch_size": cfg.max_inference_batch_size,
                "max_new_tokens": cfg.max_new_tokens,
                "gpu_memory_utilization": cfg.gpu_memory_utilization,
                "max_model_len": cfg.max_model_len,
                "max_num_seqs": cfg.max_num_seqs,
                "enforce_eager": cfg.enforce_eager,
                "dtype": cfg.dtype,
            }
            if cfg.extra:
                raw_kwargs.update(cfg.extra)
            kwargs = {k: v for k, v in raw_kwargs.items() if v is not None}

            model = Qwen3ASRModel.LLM(**kwargs)
            q: queue.Queue[Any] = queue.Queue()
            worker = threading.Thread(
                target=self._worker_loop,
                args=(model, q),
                daemon=True,
                name="qwen-asr-batch-worker",
            )
            with self._queue_lock:
                self._model = model
                self.has_aligner = False
                self._queue = q
                self._worker = worker
                worker.start()

    def enqueue(self, item: BatchItem) -> Future[BatchResult]:
        """Submit one BatchItem to the worker queue and return a Future immediately."""
        with self._queue_lock:
            if self._queue is None:
                raise RuntimeError("BatchEngine is not loaded")
            fut: Future[BatchResult] = Future()
            self._queue.put((item, fut))
            return fut

    def transcribe(self, items: list[BatchItem]) -> list[BatchResult]:
        """Enqueue all items and wait for their BatchResult values in order."""
        if not items:
            return []
        futures = [self.enqueue(item) for item in items]
        return [fut.result() for fut in futures]

    def unload(self) -> None:
        """Stop the worker, fail queued requests, and shut down EngineCore."""
        with self._lifecycle_lock:
            with self._queue_lock:
                q = self._queue
                self._queue = None
            if q is not None:
                # Futures already queued must fail immediately; otherwise a
                # request waits up to 900 s after LocalAI unloads the model.
                while True:
                    try:
                        pending = q.get_nowait()
                    except queue.Empty:
                        break
                    if pending is _STOP:
                        continue
                    try:
                        _, fut = pending
                        _set_future_exception(
                            fut, RuntimeError("batch engine unloaded")
                        )
                    except Exception:
                        pass
                q.put(_STOP)

            worker = self._worker
            self._worker = None
            model = self._model
            self._model = None

            if worker is not None and worker is not threading.current_thread():
                worker.join(timeout=_UNLOAD_TIMEOUT_SEC)
                if worker.is_alive():
                    print(
                        "[WARN] batch worker alive after unload timeout; "
                        "shutting down its EngineCore",
                        file=sys.stderr,
                    )

            # Dropping the Python reference is not enough for vLLM 0.14:
            # EngineCore runs in a child process.  Explicit shutdown is a
            # best-effort, version-specific call (see engine_base).
            shutdown_vllm_model(model)
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _worker_loop(self, model: Any, q: queue.Queue[Any]) -> None:
        try:
            max_batch = max(1, int(self.cfg.max_inference_batch_size or 1))
            while True:
                first = q.get()
                if first is _STOP:
                    break

                batch: list[tuple[BatchItem, Future[BatchResult]]] = [first]
                stop_requested = False
                deadline = time.monotonic() + _BATCH_WAIT_SEC

                while len(batch) < max_batch:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        nxt = q.get(timeout=remaining)
                    except queue.Empty:
                        break
                    if nxt is _STOP:
                        stop_requested = True
                        break
                    batch.append(nxt)

                for want_ts, sub_batch in _split_by_want_ts(batch):
                    self._run_sub_batch(model, sub_batch, want_ts)

                if stop_requested:
                    break
        finally:
            model = None

    def _ensure_aligner(self, model: Any) -> None:
        """Load the forced aligner lazily, inside the batch worker thread."""
        if not self.supports_aligner or self._aligner is not None:
            return
        import torch
        from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForcedAligner

        dtype = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }.get(str(self.cfg.aligner_dtype).lower(), torch.float16)
        aligner = Qwen3ForcedAligner.from_pretrained(
            self.cfg.forced_aligner,
            device_map="cuda:0" if torch.cuda.is_available() else "cpu",
            dtype=dtype,
            # The legacy HF cache under /models is not a hub cache; fail fast
            # instead of hanging on a network lookup.
            local_files_only=True,
        )
        model.forced_aligner = aligner
        self._aligner = aligner
        self.has_aligner = True

    def _run_sub_batch(
        self,
        model: Any,
        sub_batch: list[tuple[BatchItem, Future[BatchResult]]],
        want_ts: bool,
    ) -> None:
        try:
            if want_ts:
                self._ensure_aligner(model)
            raw_results = list(
                model.transcribe(
                    audio=[item.audio for item, _ in sub_batch],
                    language=[item.language for item, _ in sub_batch],
                    context=[item.context for item, _ in sub_batch],
                    return_time_stamps=want_ts,
                )
            )
            if len(raw_results) != len(sub_batch):
                raise RuntimeError(
                    f"Qwen3ASRModel.transcribe returned {len(raw_results)} results "
                    f"for {len(sub_batch)} items"
                )
            mapped = [
                BatchResult(
                    text=getattr(r, "text", "") or "",
                    language=getattr(r, "language", None),
                    time_stamps=getattr(r, "time_stamps", None),
                )
                for r in raw_results
            ]
        except Exception as exc:
            for _, fut in sub_batch:
                _set_future_exception(fut, exc)
            return

        for (_, fut), result in zip(sub_batch, mapped):
            _set_future_result(fut, result)
