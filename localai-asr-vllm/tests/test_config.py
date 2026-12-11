import os

import config


def test_parse_options_types():
    parsed = config.parse_options(["a:1", "b:0.5", "c:true", "d:hello", "bad"])
    assert parsed == {"a": 1, "b": 0.5, "c": True, "d": "hello"}


def test_backend_config_defaults():
    cfg = config.BackendConfig.from_options("/models/asr", [])
    assert cfg.batch.max_model_len == 4096
    assert cfg.batch.max_inference_batch_size == 8
    assert cfg.live.max_model_len == 2048
    assert cfg.live.max_num_seqs == 1
    assert cfg.stream_port == 2703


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
