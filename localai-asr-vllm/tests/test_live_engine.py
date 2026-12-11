from __future__ import annotations

import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_base import EngineConfig
import live_engine


class _FakeState:
    def __init__(self, language: str, chunk_size_sec: float, context: str = "") -> None:
        self.language = language
        self.chunk_size_sec = chunk_size_sec
        self.context = context
        self.audio_accum = np.zeros(0, dtype=np.float32)
        self.text = ""
        self.finished = False


class _FakeQwenModel:
    def __init__(self, llm_kwargs: dict, delay_sec: float = 0.0) -> None:
        self.llm_kwargs = llm_kwargs
        self.delay_sec = delay_sec
        self.active_calls = 0
        self.max_concurrent_calls = 0
        self.counter_lock = threading.Lock()
        self.states_created: list[_FakeState] = []

    def _enter(self) -> None:
        with self.counter_lock:
            self.active_calls += 1
            if self.active_calls > self.max_concurrent_calls:
                self.max_concurrent_calls = self.active_calls

    def _exit(self) -> None:
        with self.counter_lock:
            self.active_calls -= 1

    def init_streaming_state(
        self,
        language: str = "",
        chunk_size_sec: float = 2.0,
        context: str = "",
    ) -> _FakeState:
        self._enter()
        try:
            state = _FakeState(
                language=language,
                chunk_size_sec=chunk_size_sec,
                context=context,
            )
            self.states_created.append(state)
            return state
        finally:
            self._exit()

    def streaming_transcribe(self, pcm16k: np.ndarray, state: _FakeState) -> None:
        self._enter()
        try:
            if self.delay_sec > 0:
                time.sleep(self.delay_sec)
            state.audio_accum = np.concatenate([state.audio_accum, pcm16k])
            sec = len(state.audio_accum) / 16000.0
            state.text = f"t={sec:.1f}"
        finally:
            self._exit()

    def finish_streaming_transcribe(self, state: _FakeState) -> None:
        self._enter()
        try:
            state.finished = True
            state.text = f"{state.text}!" if state.text else ""
        finally:
            self._exit()


def _install_fake_qwen(monkeypatch, delay_sec: float = 0.0) -> list[_FakeQwenModel]:
    created: list[_FakeQwenModel] = []

    class FakeQwen3ASRModel:
        @classmethod
        def LLM(cls, **kwargs):
            model = _FakeQwenModel(kwargs, delay_sec=delay_sec)
            created.append(model)
            return model

    mod = types.ModuleType("qwen_asr")
    mod.Qwen3ASRModel = FakeQwen3ASRModel
    monkeypatch.setitem(sys.modules, "qwen_asr", mod)
    return created


def test_qwen_asr_not_imported_at_module_top(monkeypatch):
    monkeypatch.delitem(sys.modules, "qwen_asr", raising=False)
    monkeypatch.delitem(sys.modules, "live_engine", raising=False)
    import live_engine as reloaded

    assert "qwen_asr" not in sys.modules
    assert hasattr(reloaded, "LiveEngine")


def test_load_builds_llm_and_filters_none_kwargs(monkeypatch):
    created = _install_fake_qwen(monkeypatch)
    cfg = EngineConfig(
        model_path="/models/qwen3",
        gpu_memory_utilization=0.15,
        max_model_len=2048,
        max_num_seqs=1,
        max_new_tokens=64,
        enforce_eager=True,
        dtype=None,  # type: ignore[arg-type]
        extra={"enable_prefix_caching": False, "ignored_none": None},
    )
    engine = live_engine.LiveEngine(cfg)
    engine.load()
    engine.load()  # idempotent when already loaded

    assert len(created) == 1
    assert created[0].llm_kwargs == {
        "model": "/models/qwen3",
        "max_new_tokens": 64,
        "gpu_memory_utilization": 0.15,
        "max_model_len": 2048,
        "max_num_seqs": 1,
        "enforce_eager": True,
        "enable_prefix_caching": False,
    }


def test_init_state_feed_and_finish(monkeypatch):
    created = _install_fake_qwen(monkeypatch)
    engine = live_engine.LiveEngine(EngineConfig(model_path="Qwen/Qwen3-ASR-1.7B"))
    engine.load()

    state_zh = engine.init_state("Chinese", 2.0)
    assert state_zh.language == "Chinese"
    assert state_zh.chunk_size_sec == 2.0

    state_auto = engine.init_state(None, 1.5)
    assert state_auto.language == ""
    assert state_auto.chunk_size_sec == 1.5

    pcm = np.zeros(16000, dtype=np.float32)
    assert engine.feed(pcm, state_zh) == "t=1.0"
    assert engine.feed(pcm, state_zh) == "t=2.0"
    assert engine.finish(state_zh) == "t=2.0!"
    assert state_zh.finished is True
    assert len(created[0].states_created) == 2


def test_methods_fail_when_not_loaded():
    engine = live_engine.LiveEngine(EngineConfig(model_path="Qwen/Qwen3-ASR-1.7B"))
    with pytest.raises(RuntimeError):
        engine.init_state("Chinese", 2.0)
    with pytest.raises(RuntimeError):
        engine.feed(np.zeros(160, dtype=np.float32), object())
    with pytest.raises(RuntimeError):
        engine.finish(object())


def test_lock_serializes_concurrent_model_calls(monkeypatch):
    created = _install_fake_qwen(monkeypatch, delay_sec=0.015)
    engine = live_engine.LiveEngine(EngineConfig(model_path="Qwen/Qwen3-ASR-1.7B"))
    engine.load()

    states = [engine.init_state("Chinese", 2.0) for _ in range(4)]
    pcm = np.ones(8000, dtype=np.float32)
    errors: list[BaseException] = []

    def worker(state):
        try:
            for _ in range(3):
                engine.feed(pcm, state)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(st,)) for st in states]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert created[0].max_concurrent_calls == 1
    assert all(len(st.audio_accum) == 24000 for st in states)


def test_unload_clears_model_calls_empty_cache_and_is_idempotent(monkeypatch):
    _install_fake_qwen(monkeypatch)
    empty_cache_calls = 0

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: _inc(),
    )

    def _inc():
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    engine = live_engine.LiveEngine(EngineConfig(model_path="Qwen/Qwen3-ASR-1.7B"))
    engine.unload()  # safe even before load
    assert empty_cache_calls == 0

    engine.load()
    engine.unload()
    engine.unload()  # safe twice

    assert engine._model is None
    assert empty_cache_calls == 1
    with pytest.raises(RuntimeError):
        engine.init_state("Chinese", 2.0)
