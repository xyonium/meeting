"""Speaker diarization (FSMN-VAD + CAM++ + Spectral Clustering) and voiceprint registry."""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg
import soundfile as sf
import torch
from funasr import AutoModel
from sklearn.cluster import AgglomerativeClustering, KMeans

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000


@dataclass
class DiarizedSegment:
    start: float
    end: float
    speaker: str
    matched_name: Optional[str] = None
    match_score: Optional[float] = None
    channel: str = "mono"


class VoiceprintStore:
    """Simple persistent JSON store of L2-normalized CAM++ speaker embeddings."""

    def __init__(self, store_path: str | Path) -> None:
        self.path = Path(store_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: Dict[str, Dict] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to load voiceprint store %s: %s", self.path, exc)
                self._data = {}

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def enroll(self, user_id: str, display_name: str, embedding: np.ndarray) -> Dict:
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        self._data[user_id] = {
            "user_id": user_id,
            "display_name": display_name,
            "dim": int(vec.shape[0]),
            "embedding": vec.tolist(),
        }
        self._save()
        return {"user_id": user_id, "display_name": display_name, "dim": int(vec.shape[0])}

    def delete(self, user_id: str) -> bool:
        if user_id in self._data:
            del self._data[user_id]
            self._save()
            return True
        return False

    def list_users(self) -> List[Dict]:
        return [
            {
                "user_id": v["user_id"],
                "display_name": v["display_name"],
                "dim": v["dim"],
            }
            for v in self._data.values()
        ]

    def match(
        self,
        cluster_centroids: Dict[str, np.ndarray],
        candidate_user_ids: Optional[Sequence[str]] = None,
        threshold: float = 0.48,
    ) -> Dict[str, Tuple[str, float]]:
        """Greedy 1-to-1 cosine matching from speaker clusters to enrolled employees."""
        if not self._data or not cluster_centroids:
            return {}

        allowed = set(candidate_user_ids) if candidate_user_ids else set(self._data.keys())
        enrolled = {
            uid: (entry["display_name"], np.asarray(entry["embedding"], dtype=np.float32))
            for uid, entry in self._data.items()
            if uid in allowed
        }
        if not enrolled:
            return {}

        pairs: List[Tuple[float, str, str, str]] = []
        for spk_id, centroid in cluster_centroids.items():
            c = centroid / (np.linalg.norm(centroid) + 1e-12)
            for uid, (name, emb) in enrolled.items():
                score = float(np.dot(c, emb))
                if score >= threshold:
                    pairs.append((score, spk_id, uid, name))

        pairs.sort(key=lambda x: x[0], reverse=True)
        used_spk = set()
        used_uid = set()
        matches: Dict[str, Tuple[str, float]] = {}
        for score, spk_id, uid, name in pairs:
            if spk_id in used_spk or uid in used_uid:
                continue
            used_spk.add(spk_id)
            used_uid.add(uid)
            matches[spk_id] = (name, round(score, 4))
        return matches


def _cluster_speaker_embeddings(
    embeddings: np.ndarray,
    durations: np.ndarray,
    num_speakers: Optional[int] = None,
    min_speakers: int = 1,
    max_speakers: int = 6,
    distance_threshold: float = 0.72,
    min_cluster_share: float = 0.025,
) -> np.ndarray:
    """Room-debiased cosine Agglomerative Clustering for single-mic multi-speaker meetings.

    1. Only fit clustering on clean windows (>= 1.2s) so short backchannels ("嗯/对") do not distort centroids.
    2. Apply session-level mean subtraction + L2 re-normalization to cancel shared room reverberation
       and single-microphone frequency-response bias.
    3. Use average-linkage cosine distance (invariant to recording duration N).
    4. Assign short windows to the nearest discovered speaker centroid.
    """
    n = embeddings.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=int)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
    X_raw = embeddings / norms

    # Separate reliable speech windows (>= 1.5s) from tiny backchannel windows.
    # Reviewer guidance: short backchannels ("嗯/对") pull centroids toward each other
    # and are a primary cause of over-segmentation, so they never shape the clusters.
    long_mask = durations >= 1.5
    if int(long_mask.sum()) < max(4, min_speakers):
        long_mask = np.ones(n, dtype=bool)
    X_long_raw = X_raw[long_mask]

    # Single-speaker guard BEFORE mean-subtraction: if even raw embeddings are tightly clustered
    # (90% of pairs > 0.78 cosine sim), don't force-split one speaker into two.
    if num_speakers is None and min_speakers <= 1 and X_long_raw.shape[0] >= 4:
        sample = X_long_raw[:: max(1, X_long_raw.shape[0] // 200)]
        raw_sim = sample @ sample.T
        off = raw_sim[~np.eye(sample.shape[0], dtype=bool)]
        if np.percentile(off, 10) > 0.76:
            return np.zeros(n, dtype=int)

    # Session-level mean subtraction to remove shared room/mic acoustic bias
    session_mean = X_long_raw.mean(axis=0, keepdims=True)
    X_all_c = X_raw - session_mean
    X_all_c = X_all_c / (np.linalg.norm(X_all_c, axis=1, keepdims=True) + 1e-12)
    X_long_c = X_all_c[long_mask]

    if num_speakers is not None:
        k = max(1, min(num_speakers, X_long_c.shape[0]))
        if k == 1:
            return np.zeros(n, dtype=int)
        long_labels = AgglomerativeClustering(
            n_clusters=k,
            metric="cosine",
            linkage="average",
        ).fit_predict(X_long_c)
    else:
        long_labels = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=distance_threshold,
            metric="cosine",
            linkage="average",
        ).fit_predict(X_long_c)

        # Absorb tiny noisy micro-clusters (< 0.8% of long windows or < 5 windows) into nearest major speaker
        min_cluster_windows = max(5, int(X_long_c.shape[0] * 0.008))
        long_labels = _absorb_tiny_clusters(
            X_long_c,
            long_labels,
            min_cluster_windows=min_cluster_windows,
            max_speakers=max_speakers,
        )

        # Enforce min_speakers if requested
        if len(set(long_labels.tolist())) < min_speakers and X_long_c.shape[0] >= min_speakers:
            long_labels = AgglomerativeClustering(
                n_clusters=min_speakers,
                metric="cosine",
                linkage="average",
            ).fit_predict(X_long_c)

        # Merge overly close clusters in centered space (cosine sim >= 0.45)
        if len(set(long_labels.tolist())) > max(1, min_speakers):
            long_labels = _merge_similar_clusters(X_long_c, long_labels, merge_threshold=0.45)

        # Merge clusters that carry too little *speech time* to be a real participant.
        # Rooms typically have 6 people at most and 3 dominant speakers; a cluster that
        # holds < 2.5% of the speech is almost always one dominant speaker drifting closer
        # to / further from the microphone, not a separate person.
        long_labels = _merge_low_share_clusters(
            X_long_c,
            long_labels,
            durations[long_mask],
            min_share=min_cluster_share,
            max_speakers=max_speakers,
        )

    long_labels = _reindex_by_count(long_labels)

    # Assign all windows (including short <1.2s windows) to the nearest major cluster centroid in centered space
    uniq = sorted(set(long_labels.tolist()))
    centroids_c = np.vstack([
        (X_long_c[long_labels == u].mean(axis=0))
        / (np.linalg.norm(X_long_c[long_labels == u].mean(axis=0)) + 1e-12)
        for u in uniq
    ])
    full_labels = np.empty(n, dtype=int)
    full_labels[long_mask] = long_labels
    short_mask = ~long_mask
    if np.any(short_mask):
        sims = X_all_c[short_mask] @ centroids_c.T
        full_labels[short_mask] = np.argmax(sims, axis=1)

    # 5-window majority filter to suppress single-frame speaker jitter during continuous speech
    full_labels = _smooth_label_sequence(full_labels, radius=2)

    # Hard guarantee of the room-size prior: a meeting room holds a handful of people,
    # so never emit more than `max_speakers` clusters. Any surplus is folded, smallest
    # speech share first, into the nearest surviving centroid.
    full_labels = _enforce_speaker_cap(full_labels, durations, max_speakers)
    return _reindex_by_count(full_labels)


def _enforce_speaker_cap(labels: np.ndarray, durations: np.ndarray, max_speakers: int) -> np.ndarray:
    """Fold the smallest-duration clusters until at most `max_speakers` remain."""
    labels = labels.copy()
    while True:
        uniq = sorted(set(labels.tolist()))
        if len(uniq) <= max_speakers:
            return labels
        share = {u: float(np.sum(durations[labels == u])) for u in uniq}
        smallest = min(uniq, key=lambda u: share[u])
        rest = [u for u in uniq if u != smallest]
        # Reassign the folded cluster by temporal proximity of its windows' centroid
        # in duration space is not meaningful; merge into the largest cluster instead.
        largest = max(rest, key=lambda u: share[u])
        labels[labels == smallest] = largest


def _smooth_label_sequence(labels: np.ndarray, radius: int = 2) -> np.ndarray:
    """Suppress isolated 1-2 frame speaker label glitches via local majority voting."""
    n = len(labels)
    if n < 2 * radius + 1:
        return labels
    out = labels.copy()
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        window = labels[lo:hi]
        vals, counts = np.unique(window, return_counts=True)
        out[i] = vals[int(np.argmax(counts))]
    return out


def _reindex_by_count(labels: np.ndarray) -> np.ndarray:
    counts = sorted(
        [(int((labels == u).sum()), u) for u in set(labels.tolist())],
        reverse=True,
    )
    mapping = {old: idx for idx, (_, old) in enumerate(counts)}
    return np.array([mapping[int(x)] for x in labels], dtype=int)


def _absorb_tiny_clusters(
    X: np.ndarray,
    labels: np.ndarray,
    min_cluster_windows: int = 4,
    max_speakers: int = 6,
) -> np.ndarray:
    labels = labels.copy()
    uniq_counts = sorted(
        [(int((labels == u).sum()), u) for u in set(labels.tolist())],
        reverse=True,
    )
    major = [u for cnt, u in uniq_counts if cnt >= min_cluster_windows][:max_speakers]
    if not major:
        major = [uniq_counts[0][1]]
    major_set = set(major)
    minor = [u for _, u in uniq_counts if u not in major_set]
    if not minor:
        return labels

    centroids = {}
    for u in major:
        c = X[labels == u].mean(axis=0)
        centroids[u] = c / (np.linalg.norm(c) + 1e-12)
    major_ids = list(centroids.keys())
    major_mat = np.vstack([centroids[u] for u in major_ids])

    for u in minor:
        idxs = np.where(labels == u)[0]
        sims = X[idxs] @ major_mat.T
        best = np.argmax(sims, axis=1)
        for pos, b in zip(idxs, best):
            labels[pos] = major_ids[int(b)]
    return labels


def _merge_low_share_clusters(
    X: np.ndarray,
    labels: np.ndarray,
    durations: np.ndarray,
    min_share: float = 0.025,
    max_speakers: int = 6,
) -> np.ndarray:
    """Fold clusters holding < `min_share` of total speech into their nearest big cluster."""
    labels = labels.copy()
    uniq = sorted(set(labels.tolist()))
    if len(uniq) <= 1:
        return labels

    total = float(np.sum(durations)) or 1.0
    share = {u: float(np.sum(durations[labels == u])) / total for u in uniq}
    keep = sorted([u for u in uniq if share[u] >= min_share], key=lambda u: -share[u])[:max_speakers]

    # Never fold everything away: fall back to the single biggest cluster if the
    # threshold is too aggressive for a very short recording.
    if not keep:
        keep = [max(uniq, key=lambda u: share[u])]
    drop = [u for u in uniq if u not in set(keep)]
    if not drop:
        return labels

    centroids = {}
    for u in keep:
        c = X[labels == u].mean(axis=0)
        centroids[u] = c / (np.linalg.norm(c) + 1e-12)
    keep_ids = list(centroids.keys())
    keep_mat = np.vstack([centroids[u] for u in keep_ids])

    for u in drop:
        idxs = np.where(labels == u)[0]
        if idxs.size == 0:
            continue
        sims = X[idxs] @ keep_mat.T
        best = np.argmax(sims, axis=1)
        for pos, b in zip(idxs, best):
            labels[pos] = keep_ids[int(b)]
    return labels


def _merge_similar_clusters(X: np.ndarray, labels: np.ndarray, merge_threshold: float = 0.68) -> np.ndarray:
    """Iteratively merge cluster pairs whose L2-normalized centroids exceed merge_threshold."""
    labels = labels.copy()
    while True:
        uniq = sorted(set(labels.tolist()))
        if len(uniq) <= 1:
            break
        centroids = {}
        for u in uniq:
            c = X[labels == u].mean(axis=0)
            centroids[u] = c / (np.linalg.norm(c) + 1e-12)
        best_sim = -1.0
        best_pair = None
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                u, v = uniq[i], uniq[j]
                s = float(np.dot(centroids[u], centroids[v]))
                if s > best_sim:
                    best_sim = s
                    best_pair = (u, v)
        if best_pair is not None and best_sim >= merge_threshold:
            u, v = best_pair
            labels[labels == v] = u
        else:
            break
    # Re-index labels 0..K-1 by total count descending
    counts = sorted(
        [(int((labels == u).sum()), u) for u in set(labels.tolist())],
        reverse=True,
    )
    mapping = {old: idx for idx, (_, old) in enumerate(counts)}
    return np.array([mapping[int(x)] for x in labels], dtype=int)


class MeetingDiarizer:
    """FSMN-VAD + CAM++ speaker diarizer with optional employee voiceprint matching."""

    def __init__(
        self,
        device: str = "cuda:0",
        voiceprint_store_path: str = "/data/voiceprints.json",
    ) -> None:
        self.device = device if torch.cuda.is_available() else "cpu"
        self.store = VoiceprintStore(voiceprint_store_path)
        self._vad_model = None
        self._spk_model = None

    def unload_models(self) -> None:
        """Drop the FunASR models so their GPU memory can be reused.

        They are rebuilt by ensure_loaded() on the next call, so this only costs a cold
        start (a couple of seconds).
        """
        self._vad_model = None
        self._spk_model = None
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    def ensure_loaded(self) -> None:
        if self._vad_model is None:
            logger.info("Loading FunASR FSMN-VAD on %s ...", self.device)
            self._vad_model = AutoModel(
                model="fsmn-vad",
                model_revision="v2.0.4",
                device=self.device,
                disable_update=True,
                disable_pbar=True,
            )
        if self._spk_model is None:
            logger.info("Loading FunASR CAM++ speaker embedding model on %s ...", self.device)
            self._spk_model = AutoModel(
                model="cam++",
                model_revision="v2.0.2",
                device=self.device,
                disable_update=True,
                disable_pbar=True,
            )

    def extract_embedding(self, wav_16k: np.ndarray) -> np.ndarray:
        self.ensure_loaded()
        res = self._spk_model.generate(input=wav_16k.astype(np.float32))
        emb = res[0]["spk_embedding"]
        if isinstance(emb, torch.Tensor):
            emb = emb.detach().cpu().numpy()
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(emb))
        return emb / norm if norm > 0 else emb

    def enroll_from_wav(self, user_id: str, display_name: str, wav_path: str) -> Dict:
        wav, sr = sf.read(wav_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SAMPLE_RATE:
            raise ValueError(f"Expected {SAMPLE_RATE}Hz WAV, got {sr}Hz")
        self.ensure_loaded()
        # Use VAD to strip silence before extracting enrollment voiceprint
        vad_res = self._vad_model.generate(input=wav, max_single_segment_time=30000)
        segs = vad_res[0].get("value", []) if vad_res else []
        if segs:
            speech_chunks = [
                wav[int(s * SAMPLE_RATE / 1000) : int(e * SAMPLE_RATE / 1000)]
                for s, e in segs
                if (e - s) >= 300
            ]
            if speech_chunks:
                wav = np.concatenate(speech_chunks)
        emb = self.extract_embedding(wav)
        return self.store.enroll(user_id, display_name, emb)

    def diarize(
        self,
        wav_path: str,
        num_speakers: Optional[int] = None,
        min_speakers: int = 1,
        max_speakers: int = 6,
        window_sec: float = 1.5,
        step_sec: float = 1.5,   # non-overlapping: overlapping windows dilute cluster centroids
        max_segment_sec: float = 20.0,
        merge_gap_sec: float = 1.0,
        candidate_speakers: Optional[Sequence[str]] = None,
        voiceprint_threshold: float = 0.48,
        channel_label: str = "mono",
        speaker_prefix: str = "Speaker",
    ) -> Tuple[List[DiarizedSegment], Dict[str, np.ndarray]]:
        self.ensure_loaded()

        wav, sr = sf.read(wav_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SAMPLE_RATE:
            raise ValueError(f"Expected 16kHz WAV, got {sr}Hz")
        total_dur = len(wav) / SAMPLE_RATE
        logger.info("Running FSMN-VAD on %.1fs audio (%s)...", total_dur, channel_label)

        # Step 1: VAD (chunked internally by FunASR FSMN-VAD)
        vad_res = self._vad_model.generate(
            input=wav,
            max_single_segment_time=30000,
        )
        raw_vad_ms = vad_res[0].get("value", []) if vad_res else []
        vad_intervals: List[Tuple[float, float]] = [
            (s / 1000.0, e / 1000.0)
            for s, e in raw_vad_ms
            if (e - s) >= 250  # discard <0.25s noise bursts
        ]
        if not vad_intervals:
            return [], {}

        logger.info("VAD detected %d speech intervals.", len(vad_intervals))

        # Step 2: Build sliding sub-segments for CAM++ speaker embeddings
        sub_segs: List[Tuple[float, float]] = []
        for s, e in vad_intervals:
            dur = e - s
            if dur <= window_sec:
                sub_segs.append((s, e))
            else:
                cur = s
                while cur + window_sec < e:
                    sub_segs.append((cur, cur + window_sec))
                    cur += step_sec
                if e - cur >= 0.4:
                    sub_segs.append((max(s, e - window_sec), e))

        logger.info("Extracting CAM++ embeddings for %d sub-segments...", len(sub_segs))
        embeddings: List[np.ndarray] = []
        valid_sub_segs: List[Tuple[float, float]] = []
        for idx_sub, (s, e) in enumerate(sub_segs, 1):
            i0 = max(0, int(s * SAMPLE_RATE))
            i1 = min(len(wav), int(e * SAMPLE_RATE))
            chunk = wav[i0:i1]
            if len(chunk) < int(0.25 * SAMPLE_RATE):
                continue
            emb = self.extract_embedding(chunk)
            embeddings.append(emb)
            valid_sub_segs.append((s, e))
            if idx_sub % 500 == 0:
                logger.info("  CAM++ progress: %d / %d", idx_sub, len(sub_segs))

        if not embeddings:
            return [], {}

        emb_matrix = np.vstack(embeddings)
        durations = np.array([e - s for s, e in valid_sub_segs], dtype=np.float32)
        logger.info("Clustering %d embeddings...", emb_matrix.shape[0])
        labels = _cluster_speaker_embeddings(
            emb_matrix,
            durations=durations,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )

        # Compute cluster centroids & re-order speaker IDs by first appearance
        first_seen: Dict[int, float] = {}
        for (s, _), lbl in zip(valid_sub_segs, labels):
            lbl_i = int(lbl)
            if lbl_i not in first_seen:
                first_seen[lbl_i] = s
        ordered_old = sorted(first_seen.keys(), key=lambda x: first_seen[x])
        id_map = {old: f"{speaker_prefix} {idx + 1}" for idx, old in enumerate(ordered_old)}

        centroids: Dict[str, np.ndarray] = {}
        for old_id, spk_name in id_map.items():
            c = emb_matrix[labels == old_id].mean(axis=0)
            centroids[spk_name] = c / (np.linalg.norm(c) + 1e-12)

        # Match against enrolled employee voiceprint store
        vp_matches = self.store.match(
            centroids,
            candidate_user_ids=candidate_speakers,
            threshold=voiceprint_threshold,
        )

        # Step 3: Resolve overlapping sliding windows into non-overlapping timeline
        # Prefer splitting long same-speaker turns at natural VAD pauses (>= 0.25s) to avoid mid-word cuts.
        timeline_segs: List[DiarizedSegment] = []
        for idx, ((s, e), lbl) in enumerate(zip(valid_sub_segs, labels)):
            spk = id_map[int(lbl)]
            seg_s = s
            seg_e = e
            if timeline_segs and seg_s < timeline_segs[-1].end:
                mid = 0.5 * (seg_s + timeline_segs[-1].end)
                if timeline_segs[-1].speaker == spk:
                    seg_s = timeline_segs[-1].end
                else:
                    timeline_segs[-1].end = mid
                    seg_s = mid
            if seg_e <= seg_s + 0.05:
                continue

            matched = vp_matches.get(spk)
            prev = timeline_segs[-1] if timeline_segs else None
            gap = (seg_s - prev.end) if prev is not None else 999.0
            cur_dur = (prev.end - prev.start) if prev is not None else 0.0
            # Soft limit at 8s if there's any pause (>=0.15s); hard cap at max_segment_sec (12s).
            # Shorter segments keep each autoregressive decode well-conditioned and
            # limit how much the model can invent on overlapping / far-field audio.
            should_soft_split = prev is not None and cur_dur >= 15.0 and gap >= 0.15
            if (
                prev is not None
                and prev.speaker == spk
                and gap <= merge_gap_sec
                and (seg_e - prev.start) <= max_segment_sec
                and not should_soft_split
            ):
                prev.end = round(seg_e, 3)
            else:
                timeline_segs.append(
                    DiarizedSegment(
                        start=round(seg_s, 3),
                        end=round(seg_e, 3),
                        speaker=spk,
                        matched_name=matched[0] if matched else None,
                        match_score=matched[1] if matched else None,
                        channel=channel_label,
                    )
                )

        # Step 4: Smooth isolated tiny blips (< 2.0s sandwiched by same speaker)
        smoothed = self._smooth_short_blips(timeline_segs, max_blip_sec=2.0, max_segment_sec=max_segment_sec)
        logger.info(
            "Diarization finished (%s): %d speakers, %d merged segments (<= %.0fs each).",
            channel_label,
            len(id_map),
            len(smoothed),
            max_segment_sec,
        )
        return smoothed, centroids

    @staticmethod
    def _smooth_short_blips(
        segs: List[DiarizedSegment], max_blip_sec: float, max_segment_sec: float
    ) -> List[DiarizedSegment]:
        if len(segs) < 3:
            return segs
        out = [segs[0]]
        i = 1
        while i < len(segs):
            cur = segs[i]
            if (
                i + 1 < len(segs)
                and (cur.end - cur.start) < max_blip_sec
                and out[-1].speaker == segs[i + 1].speaker
                and (segs[i + 1].end - out[-1].start) <= max_segment_sec
            ):
                out[-1].end = segs[i + 1].end
                i += 2
                continue
            if (
                out[-1].speaker == cur.speaker
                and (cur.start - out[-1].end) <= 1.0
                and (cur.end - out[-1].start) <= max_segment_sec
            ):
                out[-1].end = cur.end
            else:
                out.append(cur)
            i += 1
        return out
