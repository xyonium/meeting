"""Audio decoding, chunking, resampling and timestamp helpers.

Pure functions only: no vLLM, no gRPC, no proto.  Both the batch and live
paths use this module, which is why it is written before either engine.
"""
from __future__ import annotations

import os
import subprocess
import unicodedata

import numpy as np

SAMPLE_RATE = 16000

# Languages Qwen3-ASR validates against.  Kept in sync with qwen_asr.
SUPPORTED_LANGUAGES = (
    "Chinese", "English", "Cantonese", "Arabic", "German", "French", "Spanish",
    "Portuguese", "Indonesian", "Italian", "Korean", "Russian", "Thai",
    "Vietnamese", "Japanese", "Turkish", "Hindi", "Malay", "Dutch", "Swedish",
    "Danish", "Finnish", "Polish", "Czech", "Filipino", "Persian", "Greek",
    "Romanian", "Hungarian", "Macedonian",
)
_LANGUAGE_CODE_TO_NAME = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ar": "Arabic",
    "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese",
    "id": "Indonesian", "it": "Italian", "ko": "Korean", "ru": "Russian",
    "th": "Thai", "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish",
    "hi": "Hindi", "ms": "Malay", "nl": "Dutch", "sv": "Swedish",
    "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
    "fil": "Filipino", "tl": "Filipino", "fa": "Persian", "el": "Greek",
    "ro": "Romanian", "hu": "Hungarian", "mk": "Macedonian",
}


def normalize_language(language: str | None) -> str | None:
    """Map ISO 639-1 (``de`` / ``de-DE``) to the full name qwen_asr wants."""
    if not language:
        return language
    key = language.strip()
    if not key:
        return language
    lowered = key.lower()
    for name in SUPPORTED_LANGUAGES:
        if lowered == name.lower():
            return name
    code = lowered.replace("_", "-").split("-", 1)[0]
    return _LANGUAGE_CODE_TO_NAME.get(code, key)


def read_mono_16k(path: str) -> tuple[np.ndarray, int]:
    """Read any audio file as mono float32 at 16 kHz.

    libsndfile (soundfile) handles WAV/FLAC/OGG but not AAC/M4A/MP4.  The
    ffmpeg fallback is the production patch from the old backend and is
    mandatory: without it M4A silently loses timestamps.
    """
    import soundfile as sf

    try:
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        ffmpeg = os.environ.get("FFMPEG_BINARY", "ffmpeg")
        proc = subprocess.run(
            [
                ffmpeg, "-nostdin", "-v", "error", "-i", str(path),
                "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1",
                "-ar", str(SAMPLE_RATE), "-",
            ],
            capture_output=True,
            check=True,
        )
        wav = np.frombuffer(proc.stdout, dtype=np.float32)
        sr = SAMPLE_RATE

    if getattr(wav, "ndim", 1) > 1:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        import librosa

        wav = librosa.resample(np.asarray(wav, dtype=np.float32), orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE
    return np.asarray(wav, dtype=np.float32), sr


def split_at_silence(
    wav: np.ndarray,
    sr: int,
    chunk_sec: float = 60.0,
    search_sec: float = 6.0,
    min_sec: float = 20.0,
) -> list[tuple[np.ndarray, int]]:
    """Cut audio into ~chunk_sec pieces, each at a low-energy 20 ms frame."""
    total = len(wav)
    step = int(chunk_sec * sr)
    search = max(1, int(search_sec * sr))
    frame = max(1, int(0.02 * sr))

    if total <= step:
        return [(wav, sr)]

    pieces: list[tuple[np.ndarray, int]] = []
    pos = 0
    while pos < total:
        if total - pos <= step:
            pieces.append((wav[pos:], sr))
            break

        ideal = pos + step
        lo = max(pos + 1, ideal - search)
        seg = wav[lo:ideal]
        cut = ideal
        n = len(seg) // frame
        if n > 0:
            energy = np.abs(seg[: n * frame]).reshape(n, frame).mean(axis=1)
            cut = lo + int(np.argmin(energy)) * frame

        if cut - pos < min_sec * sr:
            cut = ideal

        pieces.append((wav[pos:cut], sr))
        pos = cut

    return pieces


def pcm_s16_to_float32(data: bytes) -> np.ndarray:
    """Little-endian signed 16-bit PCM -> float32 in [-1, 1]."""
    if not data:
        return np.zeros(0, dtype=np.float32)
    # Drop a trailing odd byte from a partial frame.
    if len(data) % 2:
        data = data[:-1]
    return (np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0)


def resample_to_16k(pcm: np.ndarray, src_rate: int) -> np.ndarray:
    if src_rate == SAMPLE_RATE or len(pcm) == 0:
        return np.asarray(pcm, dtype=np.float32)
    import librosa

    return librosa.resample(
        np.asarray(pcm, dtype=np.float32), orig_sr=src_rate, target_sr=SAMPLE_RATE
    )


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0xF900 <= cp <= 0xFAFF
        or 0x3040 <= cp <= 0x309F
        or 0x30A0 <= cp <= 0x30FF
        or 0xAC00 <= cp <= 0xD7AF
    )


def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch).startswith("P")


_NO_SPACE_AFTER = set("，。！？；：、）》」』】…")


def smart_join(tokens) -> str:
    """Join aligner tokens: no spaces inside CJK, spaces between Latin."""
    if not tokens:
        return ""
    out = [tokens[0]]
    for token in tokens[1:]:
        if not token:
            continue
        prev_ch = out[-1][-1] if out[-1] else ""
        curr_ch = token[0]
        if _is_punct(curr_ch):
            out.append(token)
        elif prev_ch in _NO_SPACE_AFTER:
            out.append(token)
        elif prev_ch and _is_cjk(prev_ch) and _is_cjk(curr_ch):
            out.append(token)
        elif prev_ch and (_is_cjk(prev_ch) or _is_cjk(curr_ch)):
            out.append(token)
        else:
            out.append(" " + token)
    return "".join(out)


def join_pieces(texts) -> str:
    """Join chunk texts, adding a space only between Latin alphanumerics."""
    out = ""
    for text in texts:
        text = (text or "").strip()
        if not text:
            continue
        if out:
            prev = out[-1]
            if prev.isascii() and prev.isalnum() and text[0].isascii() and text[0].isalnum():
                out += " "
        out += text
    return out


def extract_word_info(item) -> tuple[float, float, str]:
    """Return (start_sec, end_sec, text) from a ForcedAlignItem or tuple."""
    if hasattr(item, "start_time") and hasattr(item, "end_time") and hasattr(item, "text"):
        return (
            float(item.start_time) if item.start_time is not None else 0.0,
            float(item.end_time) if item.end_time is not None else 0.0,
            str(item.text) if item.text else "",
        )
    if isinstance(item, (list, tuple)) and len(item) >= 3:
        return (
            float(item[0]) if item[0] is not None else 0.0,
            float(item[1]) if item[1] is not None else 0.0,
            item[2] if item[2] is not None else "",
        )
    return (0.0, 0.0, "")


def _gap_threshold(time_stamps) -> float:
    if len(time_stamps) < 2:
        return 0.0
    gaps = []
    for i in range(1, len(time_stamps)):
        _, prev_end, _ = extract_word_info(time_stamps[i - 1])
        curr_start, _, _ = extract_word_info(time_stamps[i])
        gaps.append(curr_start - prev_end)
    if not gaps:
        return 0.0
    gaps.sort()
    return max(gaps[len(gaps) // 2] * 4, 0.3)


def build_segment_tuples(time_stamps, granularity: str = "segment") -> list[tuple[float, float, str]]:
    """Turn aligner items into (start_sec, end_sec, text) segments."""
    if not time_stamps:
        return []
    if granularity == "word":
        return [extract_word_info(item) for item in time_stamps]

    threshold = _gap_threshold(time_stamps)
    out: list[tuple[float, float, str]] = []
    buf_text: list[str] = []
    buf_start: float | None = None
    buf_end = 0.0
    prev_end: float | None = None

    for item in time_stamps:
        start, end, text = extract_word_info(item)
        if prev_end is not None and (start - prev_end) >= threshold and buf_text and buf_start is not None:
            out.append((buf_start, buf_end, smart_join(buf_text)))
            buf_text = []
            buf_start = None
        if buf_start is None:
            buf_start = start
        buf_text.append(text)
        buf_end = end
        prev_end = end

    if buf_text and buf_start is not None:
        out.append((buf_start, buf_end, smart_join(buf_text)))
    return out
