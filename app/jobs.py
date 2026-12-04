"""Tiny in-process job registry for long-running work.

Transcribing a 90-minute meeting takes minutes and generating minutes takes longer
still; an HTTP request that blocks that long is unusable from a browser and gets
killed by proxies. Jobs run on a small thread pool and the UI polls for status.

Deliberately in-process: one GPU server, one instance, no broker. If this ever runs
on more than one replica the registry must move to Redis or a database -- noted here
so nobody discovers it the hard way.
"""
from __future__ import annotations

import logging
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

MAX_JOBS = 200


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"          # queued | running | done | error
    stage: str = "排队中"
    progress: float = 0.0
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    result: Any = None
    error: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_result: bool = True) -> Dict[str, Any]:
        now = self.finished_at or time.time()
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "stage": self.stage,
            "progress": round(self.progress, 3),
            "elapsed_sec": round(now - (self.started_at or self.created_at), 1),
            "error": self.error,
            "meta": self.meta,
            **({"result": self.result} if include_result else {}),
        }


class JobRegistry:
    def __init__(self, max_workers: int = 2) -> None:
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        # Only one heavy GPU task at a time: a second concurrent ASR run would
        # contend for the same card and slow both down.
        self._workers = max_workers
        self._slots = threading.Semaphore(max_workers)

    def create(self, kind: str, meta: Optional[Dict[str, Any]] = None) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, meta=meta or {})
        with self._lock:
            self._jobs[job.id] = job
            if len(self._jobs) > MAX_JOBS:
                oldest = sorted(self._jobs.values(), key=lambda j: j.created_at)[: len(self._jobs) - MAX_JOBS]
                for old in oldest:
                    if old.status in ("done", "error"):
                        self._jobs.pop(old.id, None)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_recent(self, limit: int = 20) -> List[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)[:limit]

    def set_stage(self, job: Job, stage: str, progress: Optional[float] = None) -> None:
        job.stage = stage
        if progress is not None:
            job.progress = max(0.0, min(1.0, progress))

    def run(self, job: Job, fn: Callable[[Job], Any]) -> None:
        """Queue `fn` on a daemon thread; it receives the job so it can report stages."""

        def _target() -> None:
            with self._slots:
                job.status = "running"
                job.started_at = time.time()
                job.stage = "开始处理"
                try:
                    job.result = fn(job)
                    job.status = "done"
                    job.stage = "完成"
                    job.progress = 1.0
                except Exception as exc:  # keep the traceback for support, not for the UI
                    job.status = "error"
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.stage = "失败"
                    logger.error("job %s (%s) failed: %s\n%s", job.id, job.kind, exc,
                                 traceback.format_exc())
                finally:
                    job.finished_at = time.time()

        threading.Thread(target=_target, name=f"job-{job.id}", daemon=True).start()


registry = JobRegistry(max_workers=1)
