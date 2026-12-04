"""ASR engines: Qwen3-ASR-1.7B (V100 FP16-safe) and FunASR Paraformer-zh."""
from __future__ import annotations

import json
import logging
import os
import time
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000

# qwen_asr 只认完整英文语言名（"Chinese"），但 OpenAI 兼容客户端普遍传 ISO 码（"zh"）。
# 不转换就直接 ValueError，所以所有引擎都必须先过这里。
_LANG_NAMES = (
    "Chinese English Cantonese Arabic German French Spanish Portuguese "
    "Indonesian Italian Korean Russian Thai Vietnamese Japanese Turkish Hindi "
    "Malay Dutch Swedish Danish Finnish Polish Czech Filipino Persian Greek "
    "Romanian Hungarian Macedonian"
).split()
_LANG_CODES = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ar": "Arabic",
    "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese",
    "id": "Indonesian", "it": "Italian", "ko": "Korean", "ru": "Russian",
    "th": "Thai", "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish",
    "hi": "Hindi", "ms": "Malay", "nl": "Dutch", "sv": "Swedish", "da": "Danish",
    "fi": "Finnish", "pl": "Polish", "cs": "Czech", "fil": "Filipino",
    "tl": "Filipino", "fa": "Persian", "el": "Greek", "ro": "Romanian",
    "hu": "Hungarian", "mk": "Macedonian",
}


def normalize_language(language: Optional[str]) -> Optional[str]:
    """ISO 码/大小写 -> qwen_asr 认的完整语言名；无法识别就原样返回。"""
    if not language:
        return language
    key = language.strip()
    if not key:
        return language
    low = key.lower()
    for name in _LANG_NAMES:
        if low == name.lower():
            return name
    code = low.replace("_", "-").split("-", 1)[0]
    return _LANG_CODES.get(code, key)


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
            lang = normalize_language(language)
            langs = [lang] * len(batch) if lang else None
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


class LocalAIASREngine:
    """把转写交给 LocalAI 的 qwen3-asr 后端（模型不再由本服务加载）。

    接口与本地引擎保持一致：切好的片段列表进，文本列表出。
    后端带动态批处理，所以这里要并发提交 —— 单个请求无法批量，
    并发起来的多个请求会被后端合成一批。
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        model: str = "qwen3-asr-batched",
        concurrency: int = 8,
        timeout: float = 300.0,
        api_key: Optional[str] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.concurrency = max(1, int(concurrency))
        self.timeout = timeout
        self.api_key = api_key

    def ensure_loaded(self) -> None:
        """模型生命周期归 LocalAI 管，这里只需要服务可达。"""
        return None

    def _encode_wav(self, wav: np.ndarray, sr: int) -> bytes:
        import io

        buf = io.BytesIO()
        sf.write(buf, wav.astype(np.float32), sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def _post_one(self, audio: bytes, language: Optional[str], context: str,
                  attempts: int = 3) -> str:
        last: Optional[Exception] = None
        for n in range(attempts):
            try:
                return self._post_once(audio, language, context)
            except Exception as exc:  # 网络抖动 / LocalAI 重启
                last = exc
                if n + 1 < attempts:
                    logger.warning("LocalAI ASR failed (attempt %d/%d): %s", n + 1, attempts, exc)
                    time.sleep(0.5 * (n + 1))
        raise RuntimeError(f"LocalAI ASR failed after {attempts} attempts: {last}")

    def _post_once(self, audio: bytes, language: Optional[str], context: str) -> str:
        import urllib.error
        import urllib.request
        import uuid

        boundary = "----" + uuid.uuid4().hex
        parts: list[bytes] = []
        fields = [("model", self.model)]
        if language:
            fields.append(("language", language))
        if context:
            fields.append(("prompt", context))
        for key, value in fields:
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n'
                f"{value}\r\n".encode()
            )
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="chunk.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
        )
        parts.append(audio)
        parts.append(f"\r\n--{boundary}--\r\n".encode())
        body = b"".join(parts)

        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/v1/audio/transcriptions",
            data=body, headers=headers, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:200]
            raise RuntimeError(f"LocalAI ASR HTTP {exc.code}: {detail}") from exc
        return (payload.get("text") or "").strip()

    def transcribe_chunks(
        self,
        chunks: List[Tuple[np.ndarray, int]],
        language: Optional[str] = "Chinese",
        context: str = "",
    ) -> List[str]:
        if not chunks:
            return []
        from concurrent.futures import ThreadPoolExecutor

        lang = normalize_language(language)
        encoded = [self._encode_wav(wav, sr) for wav, sr in chunks]
        outputs: List[str] = [""] * len(encoded)
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(encoded))) as pool:
            futures = {
                pool.submit(self._post_one, audio, lang, context): idx
                for idx, audio in enumerate(encoded)
            }
            for fut in futures:
                idx = futures[fut]
                outputs[idx] = fut.result()
        return outputs
