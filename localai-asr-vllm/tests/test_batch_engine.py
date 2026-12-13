from __future__ import annotations

import importlib
from pathlib import Path
import sys
import threading
import types
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from batch_engine import BatchEngine  # noqa: E402
from engine_base import BatchItem, BatchResult, EngineConfig  # noqa: E402


class _FakeModel:
    def __init__(self, on_call=None):
        self.calls: list[dict] = []
        self.on_call = on_call
        self._lock = threading.Lock()

    def transcribe(self, *, audio, language, context, return_time_stamps=False):
        call_info = {
            "audio": list(audio),
            "language": list(language),
            "context": list(context),
            "return_time_stamps": return_time_stamps,
            "thread_id": threading.get_ident(),
        }
        with self._lock:
            idx = len(self.calls)
            self.calls.append(call_info)

        if self.on_call is not None:
            override = self.on_call(idx, call_info)
            if override is not None:
                return override

        out = []
        for pos, (wav_item, lang) in enumerate(zip(audio, language)):
            tag = wav_item[0][0] if isinstance(wav_item, tuple) else wav_item
            ts = [(0.0, 0.5, f"tok-{tag}")] if return_time_stamps else None
            out.append(
                SimpleNamespace(
                    text=f"text-{pos}-{tag}",
                    language=lang or "Chinese",
                    time_stamps=ts,
                )
            )
        return out


@pytest.fixture
def fake_qwen_asr(monkeypatch):
    state: dict = {"llm_calls": [], "model": _FakeModel(), "aligner_calls": []}

    class FakeQwen3ASRModel:
        @classmethod
        def LLM(cls, **kwargs):
            state["llm_calls"].append(kwargs)
            return state["model"]

    fake_mod = types.ModuleType("qwen_asr")
    fake_mod.__path__ = []
    fake_mod.Qwen3ASRModel = FakeQwen3ASRModel
    monkeypatch.setitem(sys.modules, "qwen_asr", fake_mod)

    inference_mod = types.ModuleType("qwen_asr.inference")
    inference_mod.__path__ = []
    monkeypatch.setitem(sys.modules, "qwen_asr.inference", inference_mod)
    aligner_mod = types.ModuleType("qwen_asr.inference.qwen3_forced_aligner")

    class FakeForcedAligner:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            state["aligner_calls"].append((args, kwargs))
            return SimpleNamespace()

    aligner_mod.Qwen3ForcedAligner = FakeForcedAligner
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.qwen3_forced_aligner", aligner_mod)

    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "float16"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float32 = "float32"
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    return state


def _make_item(tag: int, *, want_ts: bool = False, language: str | None = "Chinese", context: str = "") -> BatchItem:
    wav = np.full(160, float(tag), dtype=np.float32)
    return BatchItem(audio=(wav, 16000), language=language, context=context, want_ts=want_ts)


def test_lazy_import_does_not_import_qwen_asr_or_vllm(monkeypatch):
    monkeypatch.delitem(sys.modules, "qwen_asr", raising=False)
    monkeypatch.delitem(sys.modules, "vllm", raising=False)
    import batch_engine

    importlib.reload(batch_engine)
    assert "qwen_asr" not in sys.modules
    assert "vllm" not in sys.modules


def test_load_builds_kwargs_filters_none_and_sets_has_aligner(fake_qwen_asr):
    cfg_with = EngineConfig(
        model_path="Qwen/Qwen3-ASR-1.7B",
        forced_aligner="Qwen/Qwen3-ForcedAligner-0.6B",
        aligner_dtype="bfloat16",
        max_inference_batch_size=8,
        max_new_tokens=512,
        gpu_memory_utilization=0.25,
        max_model_len=4096,
        max_num_seqs=4,
        enforce_eager=False,
        dtype="float16",
    )
    eng_with = BatchEngine(cfg_with)
    eng_with.load()
    try:
        assert eng_with.has_aligner is False
        assert eng_with.supports_aligner is True
        kwargs = fake_qwen_asr["llm_calls"][-1]
        assert kwargs == {
            "model": "Qwen/Qwen3-ASR-1.7B",
            "max_inference_batch_size": 8,
            "max_new_tokens": 512,
            "gpu_memory_utilization": 0.25,
            "max_model_len": 4096,
            "max_num_seqs": 4,
            "enforce_eager": False,
            "dtype": "float16",
        }
    finally:
        eng_with.unload()

    cfg_without = EngineConfig(model_path="Qwen/Qwen3-ASR-1.7B", forced_aligner="")
    eng_without = BatchEngine(cfg_without)
    eng_without.load()
    try:
        assert eng_without.has_aligner is False
        assert eng_without.supports_aligner is False
        kwargs = fake_qwen_asr["llm_calls"][-1]
        assert "forced_aligner" not in kwargs
        assert "forced_aligner_kwargs" not in kwargs
        assert all(v is not None for v in kwargs.values())
    finally:
        eng_without.unload()


def test_coalesce_eight_items_into_one_call(fake_qwen_asr):
    model = fake_qwen_asr["model"]
    engine = BatchEngine(EngineConfig(model_path="m", max_inference_batch_size=8))
    engine.load()
    try:
        items = [_make_item(i, want_ts=False, context=f"ctx-{i}") for i in range(8)]
        results = engine.transcribe(items)

        assert len(results) == 8
        assert len(model.calls) == 1
        call = model.calls[0]
        assert len(call["audio"]) == 8
        assert call["language"] == ["Chinese"] * 8
        assert call["context"] == [f"ctx-{i}" for i in range(8)]
        assert call["return_time_stamps"] is False
        for i, res in enumerate(results):
            assert res == BatchResult(text=f"text-{i}-{float(i)}", language="Chinese", time_stamps=None)
    finally:
        engine.unload()


def test_exceeding_max_batch_size_splits_and_mismatched_results_fail(fake_qwen_asr):
    started = threading.Event()
    release = threading.Event()

    def on_call(idx, _call_info):
        if idx == 0:
            started.set()
            assert release.wait(timeout=5.0)
        return None

    model = fake_qwen_asr["model"]
    model.on_call = on_call
    engine = BatchEngine(EngineConfig(model_path="m", max_inference_batch_size=8))
    engine.load()
    try:
        warmup = engine.enqueue(_make_item(99))
        assert started.wait(timeout=5.0)

        futs = [engine.enqueue(_make_item(i)) for i in range(10)]
        release.set()

        warmup.result(timeout=5.0)
        results = [f.result(timeout=5.0) for f in futs]
        assert len(results) == 10
        assert [len(c["audio"]) for c in model.calls[1:]] == [8, 2]

        # Mismatched result count sets an exception on every future of that sub-batch.
        model.on_call = lambda _idx, _c: [SimpleNamespace(text="only-one")]
        bad_futs = [engine.enqueue(_make_item(20)), engine.enqueue(_make_item(21))]
        for fut in bad_futs:
            with pytest.raises(RuntimeError, match="results"):
                fut.result(timeout=5.0)
    finally:
        release.set()
        engine.unload()


def test_mixed_want_ts_split_into_separate_calls(fake_qwen_asr):
    started = threading.Event()
    release = threading.Event()

    def on_call(idx, _call_info):
        if idx == 0:
            started.set()
            assert release.wait(timeout=5.0)
        return None

    fake_qwen_asr["model"].on_call = on_call
    model = fake_qwen_asr["model"]
    engine = BatchEngine(
        EngineConfig(model_path="m", forced_aligner="aligner", max_inference_batch_size=8)
    )
    engine.load()
    try:
        # Hold the worker inside the warmup call so all 6 mixed items are queued together.
        warmup_fut = engine.enqueue(_make_item(99, want_ts=False))
        assert started.wait(timeout=5.0)

        items = [_make_item(i, want_ts=(i % 2 == 0)) for i in range(6)]
        futs = [engine.enqueue(it) for it in items]
        release.set()

        assert warmup_fut.result(timeout=5.0).text == "text-0-99.0"
        results = [f.result(timeout=5.0) for f in futs]

        # Calls after warmup: one for want_ts=True (indices 0,2,4) and one for want_ts=False (1,3,5).
        batch_calls = model.calls[1:]
        assert len(batch_calls) == 2
        assert {c["return_time_stamps"] for c in batch_calls} == {True, False}
        assert [len(c["audio"]) for c in batch_calls] == [3, 3]

        for i, res in enumerate(results):
            if i % 2 == 0:
                assert res.time_stamps == [(0.0, 0.5, f"tok-{float(i)}")]
            else:
                assert res.time_stamps is None
    finally:
        release.set()
        engine.unload()


def test_exception_reaches_every_future_of_failed_sub_batch(fake_qwen_asr):
    started = threading.Event()
    release = threading.Event()

    def on_call(idx, call_info):
        if idx == 0:
            started.set()
            assert release.wait(timeout=5.0)
            return None
        if call_info["return_time_stamps"] is True:
            raise RuntimeError("aligner failure")
        return None

    fake_qwen_asr["model"].on_call = on_call
    engine = BatchEngine(
        EngineConfig(model_path="m", forced_aligner="aligner", max_inference_batch_size=8)
    )
    engine.load()
    try:
        warmup_fut = engine.enqueue(_make_item(99, want_ts=False))
        assert started.wait(timeout=5.0)

        failing_futs = [engine.enqueue(_make_item(i, want_ts=True)) for i in range(4)]
        ok_futs = [engine.enqueue(_make_item(10 + i, want_ts=False)) for i in range(2)]
        release.set()

        warmup_fut.result(timeout=5.0)
        for fut in failing_futs:
            with pytest.raises(RuntimeError, match="aligner failure"):
                fut.result(timeout=5.0)

        ok_results = [fut.result(timeout=5.0) for fut in ok_futs]
        assert len(ok_results) == 2
        assert all(r.text.startswith("text-") for r in ok_results)

        # Worker stays alive after an exception in a sub-batch.
        after = engine.enqueue(_make_item(50, want_ts=False)).result(timeout=5.0)
        assert after.text == "text-0-50.0"
    finally:
        release.set()
        engine.unload()


def test_result_mapping_handles_missing_and_none_fields(fake_qwen_asr):
    fake_qwen_asr["model"].on_call = lambda _idx, _c: [
        SimpleNamespace(text=None),
        SimpleNamespace(text="hello", language=None, time_stamps=None),
    ]
    engine = BatchEngine(EngineConfig(model_path="m", max_inference_batch_size=8))
    engine.load()
    try:
        res = engine.transcribe([_make_item(0), _make_item(1)])
        assert res == [
            BatchResult(text="", language=None, time_stamps=None),
            BatchResult(text="hello", language=None, time_stamps=None),
        ]
    finally:
        engine.unload()


def test_unload_stops_worker_and_is_idempotent(fake_qwen_asr, monkeypatch):
    empty_cache_calls = 0

    def fake_empty_cache():
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: True,
        empty_cache=fake_empty_cache,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    model = fake_qwen_asr["model"]
    engine = BatchEngine(EngineConfig(model_path="m", max_inference_batch_size=8))

    with pytest.raises(RuntimeError):
        engine.enqueue(_make_item(0))

    engine.load()
    res = engine.enqueue(_make_item(1)).result(timeout=5.0)
    assert res.text == "text-0-1.0"

    worker_tid = model.calls[0]["thread_id"]
    worker_threads = [t for t in threading.enumerate() if t.ident == worker_tid]
    assert len(worker_threads) == 1
    worker_thread = worker_threads[0]
    assert worker_thread.daemon is True
    assert worker_thread.is_alive() is True

    engine.unload()
    assert worker_thread.is_alive() is False
    assert empty_cache_calls == 1

    with pytest.raises(RuntimeError):
        engine.enqueue(_make_item(2))

    # Safe to call twice, and also safe when torch is unavailable.
    monkeypatch.setitem(sys.modules, "torch", None)
    engine.unload()
    assert engine.transcribe([]) == []


def test_unload_fails_queued_requests_and_is_idempotent(fake_qwen_asr):
    eng = BatchEngine(EngineConfig(model_path="m", max_inference_batch_size=8))
    eng.load()
    futures = [eng.enqueue(_make_item(i)) for i in range(16)]
    eng.unload()
    eng.unload()
    for fut in futures:
        assert fut.done()
        try:
            fut.result(timeout=0.1)
        except Exception:
            pass
