import numpy as np
import pytest

import audio_utils as au


def test_normalize_language():
    assert au.normalize_language("zh") == "Chinese"
    assert au.normalize_language("de-DE") == "German"
    assert au.normalize_language("Chinese") == "Chinese"
    assert au.normalize_language("xx") == "xx"
    assert au.normalize_language(None) is None


def test_split_at_silence_short_is_one_piece():
    wav = np.zeros(30 * 16000, dtype=np.float32)
    pieces = au.split_at_silence(wav, 16000)
    assert len(pieces) == 1
    assert len(pieces[0][0]) == len(wav)


def test_split_at_silence_long_covers_all_samples():
    wav = np.zeros(130 * 16000, dtype=np.float32)
    pieces = au.split_at_silence(wav, 16000, chunk_sec=60, search_sec=6, min_sec=20)
    assert len(pieces) >= 3
    assert sum(len(p[0]) for p in pieces) == len(wav)
    # every cut is within one chunk window (+ search region)
    for p in pieces[:-1]:
        assert len(p[0]) <= 60 * 16000


def test_join_pieces_spacing():
    assert au.join_pieces(["你好", "世界"]) == "你好世界"
    assert au.join_pieces(["hello", "world"]) == "hello world"
    assert au.join_pieces(["你好", "world"]) == "你好world"
    assert au.join_pieces(["", " x "]) == "x"


def test_smart_join_cjk_and_latin():
    assert au.smart_join(["你", "好"]) == "你好"
    assert au.smart_join(["hello", "world"]) == "hello world"
    assert au.smart_join(["你", "好", "，", "world"]) == "你好，world"


def test_pcm_s16_to_float32():
    pcm = np.array([0, 16384, -32768], dtype="<i2").tobytes()
    out = au.pcm_s16_to_float32(pcm)
    assert out.dtype == np.float32
    assert out[0] == 0.0
    assert abs(out[1] - 0.5) < 1e-6
    assert out[2] == -1.0
    # trailing odd byte is dropped, not a crash
    assert len(au.pcm_s16_to_float32(b"\x00")) == 0


def test_resample_16k_is_identity():
    pcm = np.zeros(1600, dtype=np.float32)
    assert au.resample_to_16k(pcm, 16000) is not None
    assert len(au.resample_to_16k(pcm, 16000)) == 1600


def test_build_segment_tuples_word():
    class Item:
        def __init__(self, s, e, t):
            self.start_time, self.end_time, self.text = s, e, t

    items = [Item(0.0, 0.2, "你"), Item(0.2, 0.4, "好")]
    out = au.build_segment_tuples(items, "word")
    assert out == [(0.0, 0.2, "你"), (0.2, 0.4, "好")]


def test_build_segment_tuples_segment_gap():
    class Item:
        def __init__(self, s, e, t):
            self.start_time, self.end_time, self.text = s, e, t

    items = [Item(0.0, 0.2, "你"), Item(0.2, 0.4, "好"), Item(1.2, 1.4, "世"), Item(1.4, 1.6, "界")]
    out = au.build_segment_tuples(items, "segment")
    assert len(out) == 2
    assert out[0][2] == "你好"
    assert out[1][2] == "世界"
