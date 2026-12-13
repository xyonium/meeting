import os

import config
import pytest


def test_parse_options_types():
    parsed = config.parse_options(["a:1", "b:0.5", "c:true", "d:hello", "bad"])
    assert parsed == {"a": 1, "b": 0.5, "c": True, "d": "hello"}


def test_backend_config_defaults():
    cfg = config.BackendConfig.from_options("/models/asr", [])
    assert cfg.batch.max_model_len == 4096
    assert cfg.batch.max_inference_batch_size == 4
    assert cfg.live.max_model_len == 2048
    assert cfg.live.max_num_seqs == 1
    assert cfg.batch.max_num_seqs == 4
    assert cfg.batch.gpu_memory_utilization == 0.26
    assert cfg.live.gpu_memory_utilization == 0.20
    assert cfg.stream_port == 2703
    assert cfg.live_mode == "preload"
    assert cfg.chunk_sec == 60.0
    assert cfg.batch_timestamps == "always"


def test_backend_config_overrides():
    cfg = config.BackendConfig.from_options(
        "/models/asr",
        [
            "gpu:1",
            "stream_port:2800",
            "batch_gpu_memory_utilization:0.25",
            "batch_max_model_len:8192",
            "live_chunk_size_sec:1.5",
            "forced_aligner:Qwen/Qwen3-ForcedAligner-0.6B",
        ],
    )
    assert cfg.gpu == "1"
    assert cfg.stream_port == 2800
    assert cfg.batch.gpu_memory_utilization == 0.25
    assert cfg.batch.max_model_len == 8192
    assert cfg.live_chunk_size_sec == 1.5
    assert cfg.batch.forced_aligner == "Qwen/Qwen3-ForcedAligner-0.6B"
    assert cfg.live.forced_aligner is None


def test_choose_gpu_respects_env(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    assert config.choose_gpu("auto") is None


def test_choose_gpu_explicit(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert config.choose_gpu("1") == 1


def test_choose_gpu_auto(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(config, "_gpu_free_mib", lambda: [(0, 5000), (1, 20000), (2, 15000)])
    assert config.choose_gpu("auto", min_free_mib=15000) == 1


def test_apply_gpu_choice(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    config.apply_gpu_choice(1)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"


def test_vllm_extra_and_live_mode_and_chunk_options():
    cfg = config.BackendConfig.from_options(
        "/models/asr",
        [
            "live_mode:lazy",
            "live_gpu:2",
            "batch_max_num_seqs:8",
            "batch_vllm_max_num_batched_tokens:4096",
            "live_vllm_max_num_batched_tokens:2048",
            "chunk_sec:45",
            "chunk_search_sec:4",
            "chunk_min_sec:15",
        ],
    )
    assert cfg.live_mode == "lazy"
    assert cfg.live_gpu == "2"
    assert cfg.batch.extra == {"max_num_batched_tokens": 4096}
    assert cfg.live.extra == {"max_num_batched_tokens": 2048}
    assert cfg.chunk_sec == 45
    assert cfg.chunk_search_sec == 4
    assert cfg.chunk_min_sec == 15


def test_chunk_env_defaults(monkeypatch):
    monkeypatch.setenv("QWEN_ASR_CHUNK_SEC", "30")
    monkeypatch.setenv("QWEN_ASR_CHUNK_SEARCH_SEC", "3")
    monkeypatch.setenv("QWEN_ASR_CHUNK_MIN_SEC", "10")
    cfg = config.BackendConfig.from_options("/models/asr", [])
    assert cfg.chunk_sec == 30
    assert cfg.chunk_search_sec == 3
    assert cfg.chunk_min_sec == 10


def test_invalid_live_mode_rejected():
    with pytest.raises(ValueError):
        config.BackendConfig.from_options("/models/asr", ["live_mode:on"])
