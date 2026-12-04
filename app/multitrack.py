"""Multi-microphone speaker localisation, overlap detection and per-speaker
channel selection.

Why spatial cues beat voiceprints in a reverberant room
------------------------------------------------------
With a single far-field microphone the only handle on "who is talking" is the
voiceprint (CAM++).  Reverberation and a shared mic push two different speakers'
embeddings towards each other, which is exactly what makes single-mic clustering
over-segment one person into several clusters.

With N microphones placed around the room we get a second, orthogonal signal: for
a given talker the ratio of energies across the mics is roughly constant, because
the talker does not move much relative to the mics.  Clustering the *normalised
per-frame energy vector* therefore groups frames by talker position, and that
grouping is barely affected by reverberation.

Two further wins fall out of the same signal:
* each talker can be transcribed from the microphone with the best SNR for that
  talker, which improves ASR accuracy rather than merely labelling it;
* a frame with high total energy but no dominant microphone is overlapping
  speech -- the regime where an autoregressive ASR model starts inventing text.

All tracks must be time-synchronised (same sample rate, same start instant),
which is what a multi-input capture device gives us.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000


@dataclass
class MicSegment:
    """One contiguous speech span attributed to one talker."""

    start: float
    end: float
    speaker: str
    best_channel: int
    snr_margin: float          # how strongly the best channel dominates
    overlap: bool = False
    overlap_ratio: float = 0.0
    overlap_spans: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class MultitrackResult:
    segments: List[MicSegment] = field(default_factory=list)
    num_speakers: int = 0
    overlap_sec: float = 0.0
    speech_sec: float = 0.0
    overlap_intervals: List[Tuple[float, float]] = field(default_factory=list)
    profile_centroids: Dict[str, np.ndarray] = field(default_factory=dict)


def frame_energy(
    tracks: Sequence[np.ndarray],
    sr: int = SAMPLE_RATE,
    frame_sec: float = 0.05,
) -> np.ndarray:
    """Per-frame RMS energy matrix of shape (n_frames, n_mics)."""
    n_mics = len(tracks)
    if n_mics == 0:
        return np.zeros((0, 0), dtype=np.float32)
    n = min(len(t) for t in tracks)
    hop = max(1, int(frame_sec * sr))
    n_frames = n // hop
    if n_frames == 0:
        return np.zeros((0, n_mics), dtype=np.float32)
    E = np.zeros((n_frames, n_mics), dtype=np.float32)
    for k, t in enumerate(tracks):
        x = np.asarray(t[: n_frames * hop], dtype=np.float32).reshape(n_frames, hop)
        E[:, k] = np.sqrt(np.mean(x * x, axis=1) + 1e-12)
    return E


def speech_mask(E: np.ndarray, rel_floor: float = 0.06) -> np.ndarray:
    """Frames that contain speech on at least one microphone.

    Uses a relative floor against the loudest frames rather than an absolute
    threshold, so a quiet far-field talker is not thrown away (the mistake the
    reviewers warned about with low-energy filtering).
    """
    if E.size == 0:
        return np.zeros((0,), dtype=bool)
    agg = E.max(axis=1)
    peak = float(np.percentile(agg, 99)) if agg.size else 0.0
    if peak <= 0:
        return np.zeros(len(agg), dtype=bool)
    return agg >= peak * rel_floor


def normalise_profiles(E: np.ndarray) -> np.ndarray:
    """Turn per-frame energies into a position fingerprint.

    Cosine similarity on raw gain vectors is too coarse: two talkers a couple of
    metres apart still score 0.8, which merges them. Working in the **log domain
    and mean-centring** turns the fingerprint into relative level differences
    between microphones, i.e. approximately decibels, where distinct positions are
    genuinely far apart and microphone-to-microphone level jitter is small.
    """
    logE = np.log(E + 1e-9)
    return logE - logE.mean(axis=1, keepdims=True)


def cluster_positions(
    profiles: np.ndarray,
    max_speakers: int = 6,
    distance_threshold: float = 0.45,
) -> np.ndarray:
    """Euclidean agglomerative clustering in the log-dB profile space.

    `distance_threshold` is a natural-log level difference summed over microphones;
    0.45 keeps frames of one talker together (jitter is ~0.03) while separating two
    talkers even when they sit only two metres apart (~1.0 apart in this space).
    Surplus clusters are folded afterwards by `_fold_to_cap`.
    """
    from sklearn.cluster import AgglomerativeClustering

    n = profiles.shape[0]
    if n < 3:
        return np.zeros(n, dtype=int)

    model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="euclidean",
        linkage="average",
    )
    labels = model.fit_predict(profiles)
    return _fold_to_cap(labels, max_speakers)


def _fold_to_cap(labels: np.ndarray, max_speakers: int) -> np.ndarray:
    labels = labels.copy()
    while True:
        uniq, counts = np.unique(labels, return_counts=True)
        if len(uniq) <= max_speakers:
            return labels
        smallest = uniq[np.argmin(counts)]
        largest = uniq[np.argmax(counts)]
        labels[labels == smallest] = largest


def dual_pitch_overlap(
    tracks: Sequence[np.ndarray],
    sr: int = SAMPLE_RATE,
    frame_sec: float = 0.05,
    win_sec: float = 0.04,
    fmin: float = 70.0,
    fmax: float = 400.0,
    second_peak_ratio: float = 0.55,
    harmonic_tolerance: float = 0.12,
    chunk: int = 4096,
) -> np.ndarray:
    """Detect two simultaneous voices from the autocorrelation pitch structure.

    Energy-based tests fail exactly where overlap matters most: if one talker is
    clearly louder, the blended level vector still sits near that talker's centroid.
    Pitch is independent of level.  Two people speaking at once produce two
    harmonic series, so the normalised autocorrelation of the frame has two
    comparably tall peaks at their two pitch periods (unless the periods are
    harmonically related, in which case one talker can explain both).

    The signal analysed is the microphone with the highest energy in that frame.
    """
    n_frames = 0
    if not tracks:
        return np.zeros(0, dtype=bool)
    n = min(len(t) for t in tracks)
    hop = max(1, int(frame_sec * sr))
    win = max(64, int(win_sec * sr))
    n_frames = max(0, 1 + (n - win) // hop)
    if n_frames <= 0:
        return np.zeros(0, dtype=bool)

    E = frame_energy(tracks, sr=sr, frame_sec=frame_sec)
    loudest = np.argmax(E[:n_frames], axis=1)

    lag_min = max(2, int(sr / fmax))
    lag_max = min(win - 2, int(sr / fmin))
    if lag_max <= lag_min + 4:
        return np.zeros(n_frames, dtype=bool)

    out = np.zeros(n_frames, dtype=bool)
    frames = np.arange(n_frames)
    for c0 in range(0, n_frames, chunk):
        idx = frames[c0 : c0 + chunk]
        # Gather each frame from its own loudest microphone.
        block = np.empty((len(idx), win), dtype=np.float32)
        for r, fi in enumerate(idx):
            t = tracks[int(loudest[fi])]
            start = fi * hop
            block[r] = t[start : start + win]
        block -= block.mean(axis=1, keepdims=True)

        spec = np.fft.rfft(block, n=2 * win, axis=1)
        ac = np.fft.irfft(spec * np.conj(spec), axis=1)[:, :win]
        ac = ac / (ac[:, :1] + 1e-9)

        seg = ac[:, lag_min:lag_max]
        if seg.shape[1] < 8:
            continue
        # First peak
        a1 = np.argmax(seg, axis=1)
        h1 = seg[np.arange(len(idx)), a1]
        # Suppress a neighbourhood around the first peak, then take the second
        mask = np.ones_like(seg, dtype=bool)
        sup = 12
        for r, p in enumerate(a1):
            mask[r, max(0, p - sup) : min(seg.shape[1], p + sup + 1)] = False
        cand = np.where(mask, seg, -np.inf)
        a2 = np.argmax(cand, axis=1)
        h2 = cand[np.arange(len(idx)), a2]

        ratio = h2 / (h1 + 1e-9)
        lag1 = a1.astype(np.float32) + lag_min
        lag2 = a2.astype(np.float32) + lag_min
        period_ratio = lag2 / (lag1 + 1e-9)
        nearest_int = np.round(period_ratio)
        harmonic = np.abs(period_ratio - nearest_int) < harmonic_tolerance

        out[idx] = (h1 > 0.30) & (ratio >= second_peak_ratio) & (~harmonic)
    return out


def detect_overlap_from_profiles(
    profiles: np.ndarray,
    labels: np.ndarray,
    sigma: float = 3.0,
    min_abs: float = 0.35,
) -> np.ndarray:
    """Flag blocks whose position fingerprint fits no known talker.

    When two people speak at once the blended energy vector is a mix of two
    positions and therefore sits *between* the learned centroids -- far from every
    one of them, while genuine frames of a single talker sit close to their own
    centroid.  This test is geometry independent (it needs no absolute threshold on
    mic level ratios, which depends on room and mic placement) and it also catches
    the case the ratio test misses, where one talker simply dominates.
    """
    n = len(labels)
    if n == 0:
        return np.zeros(0, dtype=bool)

    centroids = {}
    for lbl in sorted(set(int(x) for x in labels if x >= 0)):
        sel = labels == lbl
        if np.any(sel):
            centroids[lbl] = profiles[sel].mean(axis=0)
    if not centroids:
        return np.zeros(n, dtype=bool)

    keys = sorted(centroids)
    C = np.vstack([centroids[k] for k in keys])
    d = np.linalg.norm(profiles[:, None, :] - C[None, :, :], axis=2)
    nearest = d.min(axis=1)

    valid = labels >= 0
    if not np.any(valid):
        return np.zeros(n, dtype=bool)
    base = nearest[valid]
    med = float(np.median(base))
    mad = float(np.median(np.abs(base - med))) + 1e-6
    thr = max(min_abs, med + sigma * 1.4826 * mad)
    return (nearest > thr) | (~valid)


def _smooth_energy(E: np.ndarray, k: int = 7) -> np.ndarray:
    """Moving average over frames to suppress per-frame noise before ratios."""
    if E.shape[0] < k:
        return E
    kernel = np.ones(k, dtype=np.float32) / k
    out = np.empty_like(E)
    for c in range(E.shape[1]):
        out[:, c] = np.convolve(E[:, c], kernel, mode="same")
    return out


def detect_overlap(E: np.ndarray, dominance: float = 1.35, rel_floor: float = 0.06) -> np.ndarray:
    """Frames where two microphones carry comparable energy: overlapping speech.

    Only frames above the speech floor are considered -- otherwise the microphone
    noise floor produces a top/second ratio of ~1 everywhere and everything looks
    like overlap.  Energies are smoothed first because a single 50 ms frame is too
    noisy for a ratio test.
    """
    n_frames, n_mics = E.shape
    if n_mics < 2:
        return np.zeros(n_frames, dtype=bool)
    Es = _smooth_energy(E)
    agg = Es.max(axis=1)
    peak = float(np.percentile(agg, 99)) if agg.size else 0.0
    active = agg >= peak * rel_floor
    srt = np.sort(Es, axis=1)
    top, second = srt[:, -1], srt[:, -2]
    ratio = (top + 1e-9) / (second + 1e-9)
    return (ratio < dominance) & active


def _smooth_labels(labels: np.ndarray, min_frames: int = 12) -> np.ndarray:
    """Remove runs shorter than `min_frames` (default 0.6s at 50ms hop)."""
    out = labels.copy()
    n = len(out)
    i = 0
    while i < n:
        j = i
        while j < n and out[j] == out[i]:
            j += 1
        if j - i < min_frames and i > 0:
            out[i:j] = out[i - 1]
        i = j
    return out


def overlap_intervals(
    overlap: np.ndarray,
    frame_sec: float,
    min_dur: float = 0.20,
    merge_gap: float = 0.30,
) -> List[Tuple[float, float]]:
    """Turn a boolean per-frame overlap mask into sub-segment time spans.

    Reporting overlap only at whole-segment granularity hides the case that matters
    most: a one-second interruption inside a twenty-second turn.  At segment level
    that contributes 5% and never crosses the "this segment is overlapping" bar,
    yet it is exactly the moment an autoregressive ASR model starts inventing text.
    Merging with a small gap tolerance avoids shredding one real interruption into
    several pieces.
    """
    n = len(overlap)
    if n == 0:
        return []
    idx = np.where(overlap)[0]
    if idx.size == 0:
        return []

    spans: List[Tuple[int, int]] = []
    start = prev = int(idx[0])
    for i in idx[1:].tolist():
        if (i - prev - 1) * frame_sec <= merge_gap:
            prev = i
        else:
            spans.append((start, prev))
            start = prev = i
    spans.append((start, prev))

    out: List[Tuple[float, float]] = []
    for a, b in spans:
        s_, e_ = a * frame_sec, (b + 1) * frame_sec
        if e_ - s_ >= min_dur:
            out.append((round(s_, 3), round(e_, 3)))
    return out


def _split_long_span(
    span: List[int],
    E: np.ndarray,
    frame_sec: float,
    max_dur: float,
    min_dur: float,
) -> List[List[int]]:
    """Recursively cut a talker's frame run at its quietest interior point."""
    if not span:
        return []
    dur = (span[-1] - span[0] + 1) * frame_sec
    if dur <= max_dur or len(span) < 4:
        return [span]
    agg = E[span].max(axis=1)
    mid = len(span) // 2
    lo, hi = max(1, mid - int(6.0 / frame_sec)), min(len(span) - 1, mid + int(6.0 / frame_sec))
    if hi <= lo:
        cut = mid
    else:
        cut = lo + int(np.argmin(agg[lo:hi]))
    left, right = span[:cut], span[cut:]
    # Guarantee forward progress, otherwise fall back to a hard mid split.
    if not left or not right:
        left, right = span[:mid], span[mid:]
    return _split_long_span(left, E, frame_sec, max_dur, min_dur) + \
        _split_long_span(right, E, frame_sec, max_dur, min_dur)


def build_segments(
    labels: np.ndarray,
    E: np.ndarray,
    frame_sec: float,
    overlap: np.ndarray,
    min_dur: float = 0.4,
    max_dur: float = 20.0,
) -> List[MicSegment]:
    """Turn per-frame talker labels into speech segments with a best channel."""
    n_frames = len(labels)
    if n_frames == 0:
        return []

    segments: List[MicSegment] = []
    i = 0
    while i < n_frames:
        j = i
        while j < n_frames and labels[j] == labels[i]:
            j += 1
        run = list(range(i, j))
        i = j
        if (run[-1] - run[0] + 1) * frame_sec < min_dur:
            continue
        for part in _split_long_span(run, E, frame_sec, max_dur, min_dur):
            s_ = part[0] * frame_sec
            e_ = (part[-1] + 1) * frame_sec
            if e_ - s_ < min_dur:
                continue
            ch_mean = E[part].mean(axis=0)
            best_ch = int(np.argmax(ch_mean))
            srt = np.sort(ch_mean)
            margin = float(srt[-1] / (srt[-2] + 1e-9)) if len(srt) > 1 else 1.0
            ov = overlap[part]
            local = overlap_intervals(ov, frame_sec)
            spans = [(round(s_ + a, 3), round(s_ + b, 3)) for a, b in local]
            segments.append(
                MicSegment(
                    start=round(s_, 3),
                    end=round(e_, 3),
                    speaker=f"Speaker {int(labels[part[0]]) + 1}",
                    best_channel=best_ch,
                    snr_margin=round(margin, 3),
                    overlap=bool(spans),
                    overlap_ratio=round(float(ov.mean()), 3),
                    overlap_spans=spans,
                )
            )
    return segments


def aggregate_blocks(E: np.ndarray, block_frames: int) -> np.ndarray:
    """Average energy over `block_frames` consecutive frames.

    A single 50 ms frame is far too noisy for a level-ratio fingerprint: during a
    quiet syllable inside a turn the microphone noise floor dominates and the
    profile points in a random direction, which is what split one real talker into
    three clusters in testing.  Averaging energy over half a second raises the SNR
    by ~7 dB and makes the fingerprint stable.
    """
    if block_frames <= 1:
        return E
    n = E.shape[0] // block_frames
    if n == 0:
        return E
    return E[: n * block_frames].reshape(n, block_frames, E.shape[1]).mean(axis=1)


def analyse_tracks(
    tracks: Sequence[np.ndarray],
    sr: int = SAMPLE_RATE,
    max_speakers: int = 6,
    frame_sec: float = 0.05,
    distance_threshold: float = 0.45,
    block_sec: float = 0.5,
) -> MultitrackResult:
    """Full multi-mic analysis: speech frames -> positions -> segments."""
    E = frame_energy(tracks, sr=sr, frame_sec=frame_sec)
    if E.size == 0:
        return MultitrackResult()

    mask = speech_mask(E)
    if not np.any(mask):
        return MultitrackResult()

    block_frames = max(1, int(round(block_sec / frame_sec)))
    Eb = aggregate_blocks(E, block_frames)
    n_blocks = Eb.shape[0]
    if n_blocks == 0:
        return MultitrackResult()

    # A block participates in clustering when most of its frames carry speech.
    m = mask[: n_blocks * block_frames].reshape(n_blocks, block_frames).mean(axis=1) >= 0.5
    if not np.any(m):
        return MultitrackResult()

    bidx = np.where(m)[0]
    profiles = normalise_profiles(Eb[bidx])
    labels_blocks = cluster_positions(
        profiles, max_speakers=max_speakers, distance_threshold=distance_threshold
    )

    # Expand block labels back to per-frame labels (-1 = silence).
    # Only the blocks selected by `bidx` were clustered, so they must be written
    # back at their own indices; expanding the compact label array directly would
    # shift every label earlier in time whenever a block was skipped.
    block_labels = np.full(n_blocks, -1, dtype=int)
    block_labels[bidx] = labels_blocks
    labels = np.full(len(E), -1, dtype=int)
    expanded = np.repeat(block_labels, block_frames)
    labels[: len(expanded)] = expanded
    labels = _fill_silence(labels)
    labels = _smooth_labels(labels)
    # Map arbitrary block ids to contiguous 0..K-1
    uniq = sorted(set(int(x) for x in labels if x >= 0))
    remap = {u: i for i, u in enumerate(uniq)}
    labels = np.array([remap[int(x)] if x >= 0 else -1 for x in labels], dtype=int)
    labels = _fill_silence(labels)

    # Overlap: blend frames are far from every talker centroid.  Expand the
    # per-block verdict back to frames so downstream code keeps one time base.
    ov_blocks = detect_overlap_from_profiles(profiles, labels_blocks)
    overlap = np.zeros(len(E), dtype=bool)
    ov_full_blocks = np.zeros(n_blocks, dtype=bool)
    ov_full_blocks[bidx] = ov_blocks
    expanded_ov = np.repeat(ov_full_blocks, block_frames)
    overlap[: len(expanded_ov)] = expanded_ov
    # Second opinion from microphone level ratios.
    #
    # A third idea -- detecting two simultaneous pitch tracks in the frame's
    # autocorrelation -- was implemented and then measured against ground truth: the
    # h2/h1 and period-ratio distributions of overlapping and clean frames are
    # indistinguishable (median ratio 0.778 in both), best achievable F1 0.028.
    # Energy/periodicity alone cannot see overlap once one talker dominates, so that
    # detector is deliberately not used; a trained OSD model is required for real
    # recall. See scripts/diagnose_overlap.py for the measurement.
    overlap = overlap | detect_overlap(E)
    segments = build_segments(labels, E, frame_sec, overlap)

    overlap_frames = int(np.sum(overlap & mask))
    centroids: Dict[str, np.ndarray] = {}
    for lbl in sorted(set(int(x) for x in labels if x >= 0)):
        sel = (labels == lbl) & mask
        if np.any(sel):
            centroids[f"Speaker {lbl + 1}"] = normalise_profiles(E[sel]).mean(axis=0)

    global_intervals = overlap_intervals(overlap & mask, frame_sec)
    return MultitrackResult(
        segments=segments,
        num_speakers=len(centroids),
        overlap_sec=round(sum(e - s_ for s_, e in global_intervals), 1),
        speech_sec=round(float(np.sum(mask)) * frame_sec, 1),
        overlap_intervals=global_intervals,
        profile_centroids=centroids,
    )


def profiles_full_mean(E_sel: np.ndarray) -> np.ndarray:
    m = E_sel.mean(axis=0)
    n = np.linalg.norm(m) + 1e-12
    return m / n


def _fill_silence(labels: np.ndarray) -> np.ndarray:
    """Give silent frames the label of the nearest speech frame (no -1 left)."""
    out = labels.copy()
    n = len(out)
    if n == 0:
        return out
    last = -1
    for i in range(n):
        if out[i] >= 0:
            last = out[i]
        elif last >= 0:
            out[i] = last
    first = -1
    for i in range(n - 1, -1, -1):
        if labels[i] >= 0:
            first = labels[i]
            break
    for i in range(n):
        if out[i] < 0:
            out[i] = first if first >= 0 else 0
        else:
            break
    return out


def best_channel_audio(tracks: Sequence[np.ndarray], seg: MicSegment, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Slice the segment from its best-SNR microphone."""
    i0, i1 = int(seg.start * sr), int(seg.end * sr)
    t = tracks[seg.best_channel]
    i0 = max(0, min(i0, len(t)))
    i1 = max(i0, min(i1, len(t)))
    return t[i0:i1]
