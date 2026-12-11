from __future__ import annotations

import json
import sys
import threading
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audio_utils import SAMPLE_RATE
from ws_vosk import VoskSession, _wait_for_ready


class _FakeState:
    def __init__(self, state_id: int, language: str | None, chunk_size_sec: float) -> None:
        self.state_id = state_id
        self.language = language
        self.chunk_size_sec = chunk_size_sec
        self.audio_accum = np.zeros(0, dtype=np.float32)
        self.text = ""
        self.finished = False


class _FakeEngine:
    def __init__(self, script: list[str] | None = None) -> None:
        self.script = list(script) if script is not None else []
        self.init_calls: list[tuple[str | None, float]] = []
        self.feed_calls: list[tuple[int, int]] = []
        self.finish_calls: list[int] = []
        self._next_id = 0
        self._feed_idx = 0

    def init_state(
        self,
        language: str | None,
        chunk_size_sec: float,
        context: str = "",
    ) -> _FakeState:
        self._next_id += 1
        self.init_calls.append((language, chunk_size_sec))
        return _FakeState(self._next_id, language, chunk_size_sec)

    def feed(self, pcm16k: np.ndarray, state: _FakeState) -> str:
        state.audio_accum = np.concatenate([state.audio_accum, pcm16k])
        self.feed_calls.append((state.state_id, len(pcm16k)))
        if self._feed_idx < len(self.script):
            state.text = self.script[self._feed_idx]
        else:
            sec = len(state.audio_accum) / SAMPLE_RATE
            state.text = f"s{state.state_id}:{sec:.1f}s"
        self._feed_idx += 1
        return state.text

    def finish(self, state: _FakeState) -> str:
        state.finished = True
        self.finish_calls.append(state.state_id)
        return state.text


def _pcm_bytes(samples: int, value: int = 1000) -> bytes:
    arr = np.full(samples, value, dtype="<i2")
    return arr.tobytes()


def test_config_parsing_normalizes_language_and_ignores_unknown_keys(monkeypatch):
    resample_calls: list[tuple[int, int, int]] = []

    def fake_resample(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        resample_calls.append((len(y), orig_sr, target_sr))
        step = orig_sr // target_sr
        return y[::step].astype(np.float32)

    monkeypatch.setitem(sys.modules, "librosa", types.SimpleNamespace(resample=fake_resample))

    engine = _FakeEngine(["你好"])
    session = VoskSession(engine, chunk_size_sec=2.0, max_segment_sec=8.0)

    replies = session.handle_text(
        json.dumps(
            {
                "config": {
                    "sample_rate": 48000,
                    "language": "zh",
                    "words": True,
                    "max_alternatives": 2,
                }
            }
        )
    )
    assert replies == [{"success": True}]
    assert session.sample_rate == 48000
    assert session.language == "Chinese"
    assert engine.init_calls == [("Chinese", 2.0)]

    # 1 second at 48 kHz -> resampled to 16,000 samples at 16 kHz.
    audio_replies = session.handle_audio(_pcm_bytes(48000))
    assert resample_calls == [(48000, 48000, 16000)]
    assert engine.feed_calls == [(1, 16000)]
    assert audio_replies == [{"partial": "你好"}]


def test_config_defaults_and_invalid_inputs():
    engine = _FakeEngine(["ok"])
    session = VoskSession(engine)
    assert session.sample_rate == 16000
    assert session.language is None

    assert "error" in session.handle_text("{not-json")[0]
    assert "error" in session.handle_text(json.dumps({"config": {"sample_rate": 0}}))[0]
    assert "error" in session.handle_text(json.dumps({"config": "bad"}))[0]
    assert session.handle_text(json.dumps({"unknown_cmd": 1})) == [{"success": False}]

    # Audio without prior config defaults to 16 kHz and language=None.
    replies = session.handle_audio(_pcm_bytes(16000))
    assert engine.init_calls == [(None, 2.0)]
    assert replies == [{"partial": "ok"}]


def test_partial_emission_always_one_reply_per_frame():
    engine = _FakeEngine(["你", "你", "你好", "你好"])
    session = VoskSession(engine, max_segment_sec=10.0)

    assert session.handle_audio(b"") == [{"partial": ""}]
    assert session.handle_audio(b"\x01") == [{"partial": ""}]  # odd byte dropped
    assert session.handle_audio(_pcm_bytes(16000)) == [{"partial": "你"}]
    assert session.handle_audio(_pcm_bytes(16000)) == [{"partial": "你"}]
    assert session.handle_audio(_pcm_bytes(16000)) == [{"partial": "你好"}]
    assert session.handle_audio(_pcm_bytes(16000)) == [{"partial": "你好"}]
    assert len(engine.feed_calls) == 4


def test_eof_finishes_segment_and_closes_session():
    engine = _FakeEngine(["hello", "hello world"])
    session = VoskSession(engine)
    session.handle_text(json.dumps({"config": {"sample_rate": 16000, "language": "en"}}))
    assert engine.init_calls == [("English", 2.0)]

    assert session.handle_audio(_pcm_bytes(16000)) == [{"partial": "hello"}]
    assert session.handle_audio(_pcm_bytes(16000)) == [{"partial": "hello world"}]

    eof_replies = session.handle_text(json.dumps({"eof": 1}))
    assert eof_replies == [{"text": "hello world"}]
    assert engine.finish_calls == [1]
    assert session.closed is True

    # Further frames after EOF are ignored and finish() is idempotent.
    assert session.handle_audio(_pcm_bytes(16000)) == []
    assert session.handle_text(json.dumps({"reset": 1})) == []
    assert session.finish() == ""
    assert engine.finish_calls == [1]


def test_eof_on_empty_stream_does_not_call_engine_finish():
    engine = _FakeEngine()
    session = VoskSession(engine)
    session.handle_text(json.dumps({"config": {"sample_rate": 16000, "language": "zh"}}))
    assert session.handle_text(json.dumps({"eof": 1})) == [{"text": ""}]
    assert engine.finish_calls == []
    assert session.closed is True


def test_reset_drops_state_without_final_and_keeps_config():
    engine = _FakeEngine(["first", "second"])
    session = VoskSession(engine, chunk_size_sec=2.0, max_segment_sec=8.0)
    session.handle_text(json.dumps({"config": {"sample_rate": 16000, "language": "zh"}}))

    assert session.handle_audio(_pcm_bytes(32000)) == [{"partial": "first"}]
    assert session.handle_text(json.dumps({"reset": 1})) == [{"text": "first"}]
    assert engine.finish_calls == [1]
    assert engine.init_calls == [("Chinese", 2.0), ("Chinese", 2.0)]

    assert session.handle_audio(_pcm_bytes(32000)) == [{"partial": "second"}]
    assert engine.feed_calls == [(1, 32000), (2, 32000)]
    assert session.handle_text(json.dumps({"eof": 1})) == [{"text": "second"}]
    assert engine.finish_calls == [1, 2]


def test_8s_segment_rollover_bounds_accumulated_audio():
    engine = _FakeEngine()
    session = VoskSession(engine, chunk_size_sec=2.0, max_segment_sec=8.0)
    session.handle_text(json.dumps({"config": {"sample_rate": 16000, "language": "zh"}}))

    two_sec = _pcm_bytes(32000)
    assert session.handle_audio(two_sec) == [{"partial": "s1:2.0s"}]
    assert session.handle_audio(two_sec) == [{"partial": "s1:4.0s"}]
    assert session.handle_audio(two_sec) == [{"partial": "s1:6.0s"}]
    assert engine.finish_calls == []

    # Reaching 8.0 s emits the partial, finishes segment 1, emits final text,
    # and opens fresh state 2.
    rollover = session.handle_audio(two_sec)
    assert rollover == [{"text": "s1:8.0s"}]
    assert engine.finish_calls == [1]
    assert engine.init_calls == [("Chinese", 2.0), ("Chinese", 2.0)]

    # Next chunk goes into fresh state 2 (re-fed audio stays bounded).
    assert session.handle_audio(two_sec) == [{"partial": "s2:2.0s"}]
    assert engine.feed_calls[-1] == (2, 32000)
    assert session.handle_text(json.dumps({"eof": 1})) == [{"text": "s2:2.0s"}]
    assert engine.finish_calls == [1, 2]


def test_finish_on_abrupt_connection_close():
    engine = _FakeEngine(["partial text"])
    session = VoskSession(engine)
    session.handle_audio(_pcm_bytes(16000))

    assert session.finish() == "partial text"
    assert session.finish() == ""
    assert engine.finish_calls == [1]


def test_wait_for_ready_states():
    ready = threading.Event()
    stop = threading.Event()
    fake_engine = object()

    # Ready immediately
    ready.set()
    eng, err = _wait_for_ready(lambda: fake_engine, ready, lambda: None, stop, timeout=1.0)
    assert eng is fake_engine and err is None

    # Ready set but engine missing
    eng, err = _wait_for_ready(lambda: None, ready, lambda: None, stop, timeout=1.0)
    assert eng is None and err == "live engine not available"

    # Error reported without ready_event set (as in backend._load_live failure)
    ready.clear()
    eng, err = _wait_for_ready(lambda: None, ready, lambda: "CUDA OOM", stop, timeout=10.0)
    assert eng is None and err == "CUDA OOM"

    # Timeout waiting for ready
    eng, err = _wait_for_ready(lambda: None, ready, lambda: None, stop, timeout=0.05)
    assert eng is None and err == "timed out waiting for live engine"
