"""ASR engines: Qwen3-ASR-1.7B (V100 FP16-safe) and FunASR Paraformer-zh."""
from __future__ import annotations

import logging
import os
from typing import List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)
SAMPLE_RATE = 16000


def select_safe_dtype(device: str, forced_dtype: Optional[str] = None) -> torch.dtype:
    """V100 (Volta, CC 7.0) lacks native BF16 tensor cores; auto-select FP16 on CC < 8.0."""
    if forced_dtype:
        d = forced_dtype.lower()
        if d in ("fp16", "float16"):
            return torch.float16
        if d in ("bf16", "bfloat16"):
            return torch.bfloat16
        if d in ("fp32", "float32"):
            return torch.float32
    if not torch.cuda.is_available() or not device.startswith("cuda"):
        return torch.float32
    dev_idx = int(device.split(":")[1]) if ":" in device else 0
    major, _ = torch.cuda.get_device_capability(dev_idx)
    if major < 8:
        logger.info("GPU CC %d.x (<8.0, e.g. V100) detected -> using torch.float16", major)
        return torch.float16
    return torch.bfloat16


class Qwen3ASREngine:
    """Qwen3-ASR-1.7B transformers backend, V100-safe FP16 + chunked batch inference."""

    def __init__(
        self,
        model_path: str = "/models/qwen3-asr-1.7b",
        device: str = "cuda:0",
        dtype: Optional[str] = None,
        batch_size: int = 8,
        max_new_tokens: int = 1024,
    ) -> None:
        self.model_path = model_path if os.path.isdir(model_path) else "Qwen/Qwen3-ASR-1.7B"
        self.device = device if torch.cuda.is_available() else "cpu"
        self.dtype = select_safe_dtype(self.device, dtype)
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self._model = None

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from qwen_asr import Qwen3ASRModel

        logger.info(
            "Loading Qwen3-ASR from %s (device=%s, dtype=%s, max_new_tokens=%d)...",
            self.model_path,
            self.device,
            self.dtype,
            self.max_new_tokens,
        )
        local_only = os.path.isdir(self.model_path)
        self._model = Qwen3ASRModel.from_pretrained(
            self.model_path,
            dtype=self.dtype,
            device_map=self.device,
            attn_implementation="sdpa",
            max_inference_batch_size=self.batch_size,
            max_new_tokens=self.max_new_tokens,
            local_files_only=local_only,
        )
        logger.info("Qwen3-ASR loaded successfully.")

    def transcribe_chunks(
        self,
        chunks: List[Tuple[np.ndarray, int]],
        language: Optional[str] = "Chinese",
        context: str = "",
    ) -> List[str]:
        if not chunks:
            return []
        self.ensure_loaded()
        outputs: List[str] = []
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i : i + self.batch_size]
            langs = [language] * len(batch) if language else None
            ctxs = [context] * len(batch) if context else ""
            res = self._model.transcribe(
                audio=batch,
                language=langs,
                context=ctxs,
            )
            for item in res:
                outputs.append((item.text or "").strip())
        return outputs


class ParaformerASREngine:
    """FunASR Paraformer-zh + CT-Punc industrial Chinese ASR engine."""

    def __init__(self, device: str = "cuda:0") -> None:
        self.device = device if torch.cuda.is_available() else "cpu"
        self._asr = None
        self._punc = None

    def ensure_loaded(self) -> None:
        if self._asr is not None:
            return
        from funasr import AutoModel

        logger.info("Loading FunASR paraformer-zh + ct-punc on %s ...", self.device)
        self._asr = AutoModel(
            model="paraformer-zh",
            model_revision="v2.0.4",
            device=self.device,
            disable_update=True,
            disable_pbar=True,
        )
        self._punc = AutoModel(
            model="ct-punc",
            model_revision="v2.0.4",
            device=self.device,
            disable_update=True,
            disable_pbar=True,
        )
        logger.info("FunASR paraformer-zh + ct-punc loaded.")

    def transcribe_chunks(
        self,
        chunks: List[Tuple[np.ndarray, int]],
        language: Optional[str] = "Chinese",
        context: str = "",
    ) -> List[str]:
        if not chunks:
            return []
        self.ensure_loaded()
        outputs: List[str] = []
        for wav, _sr in chunks:
            res = self._asr.generate(input=wav.astype(np.float32), batch_size_s=300)
            raw_text = (res[0].get("text", "") if res else "").strip()
            if raw_text:
                p_res = self._punc.generate(input=raw_text)
                text = (p_res[0].get("text", raw_text) if p_res else raw_text).strip()
            else:
                text = ""
            outputs.append(text)
        return outputs
