"""Build-time verification; runs in the backend image, no GPU required."""
import importlib.metadata as md
import os
import sys

sys.path.insert(0, os.environ.get("BACKEND_DIR", "/"))

import grpc
import librosa
import qwen_asr
import soundfile
import torch
import vllm
import websockets

import backend_pb2  # noqa: F401  (proves the LocalAI proto is on the path)

arch = (torch._C._cuda_getArchFlags() or "").split()
assert "sm_70" in arch, f"V100 (sm_70) missing from torch arch flags: {arch}"
assert vllm.__version__ == "0.14.0", f"unexpected vllm {vllm.__version__}"
assert md.version("qwen-asr") == "0.0.6", f"unexpected qwen-asr {md.version('qwen-asr')}"
assert hasattr(qwen_asr.Qwen3ASRModel, "LLM"), "qwen_asr.Qwen3ASRModel.LLM missing"

print(
    "VERIFIED",
    "torch", torch.__version__,
    "vllm", vllm.__version__,
    "qwen-asr", md.version("qwen-asr"),
    "grpc", grpc.__version__,
    "websockets", websockets.__version__,
    "arch", arch,
)
