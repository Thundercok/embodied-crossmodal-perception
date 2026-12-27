"""
Open-Set Temporal Sign Spotter & Few-Shot Personal Sign Enrollment (Pillar 3).

Upgrades static 56-D single-frame posture counting into a 62-D spatio-temporal
trajectory spotter (`56-D canonical hand + 2-D wrist velocity + 4-D face-relative coords`)
using Sakoe-Chiba banded Subsequence DTW with open-set margin rejection and 2-5 shot
live user enrollment.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ecp.sign.hand_features import BBox, Point2D, extract_canonical_56d, is_hand_near_face


def extract_kinematic_frame_62d(
    hand_points: Sequence[Point2D],
    prev_hand_points: Optional[Sequence[Point2D]] = None,
    dt: float = 0.05,
    face_bbox: Optional[BBox] = None,
) -> np.ndarray:
    """
    Extracts a 62-D spatio-temporal feature vector:
    - [0..55]: 56-D canonical translation/scale/rotation/handedness-invariant posture
    - [56..57]: palm-scale-normalized wrist velocity (vx, vy)
    - [58..61]: face-relative wrist & index-tip coordinates (zeros if no face detected)
    """
    feats56, meta = extract_canonical_56d(hand_points)
    scale = max(1e-3, float(meta["scale"]))
    dt_safe = max(1e-3, float(dt))

    if prev_hand_points is not None and len(prev_hand_points) == 21:
        vx = (hand_points[0][0] - prev_hand_points[0][0]) / (scale * dt_safe)
        vy = (hand_points[0][1] - prev_hand_points[0][1]) / (scale * dt_safe)
        vx = max(-6.0, min(6.0, vx))
        vy = max(-6.0, min(6.0, vy))
    else:
        vx, vy = 0.0, 0.0

    if face_bbox is not None:
        fx1, fy1, fx2, fy2 = face_bbox
        fcx = 0.5 * (fx1 + fx2)
        fcy = 0.5 * (fy1 + fy2)
        fh = max(1e-3, fy2 - fy1)
        rel_wx = (hand_points[0][0] - fcx) / fh
        rel_wy = (hand_points[0][1] - fcy) / fh
        rel_ix = (hand_points[8][0] - fcx) / fh
        rel_iy = (hand_points[8][1] - fcy) / fh
    else:
        rel_wx = rel_wy = rel_ix = rel_iy = 0.0

    return np.asarray(feats56 + [vx, vy, rel_wx, rel_wy, rel_ix, rel_iy], dtype=np.float32)


def subsequence_dtw_distance(
    seq_a: np.ndarray,
    seq_b: np.ndarray,
    band: int = 4,
) -> float:
    """
    Sakoe-Chiba banded DTW distance normalized by path length `(len(seq_a) + len(seq_b))`.
    Emphasizes engineered finger geometry (42..55) and wrist motion (56..57).
    """
    n, d = seq_a.shape
    m, d2 = seq_b.shape
    if d != d2 or n == 0 or m == 0:
        return float("inf")

    weights = np.ones(d, dtype=np.float32)
    weights[42:56] = 2.2   # Finger distances & curls
    weights[56:58] = 1.6   # Wrist velocity trajectory

    # Pairwise weighted Euclidean frame distance
    diff = seq_a[:, None, :] - seq_b[None, :, :]
    cost_mat = np.sqrt(np.sum((diff * diff) * weights[None, None, :], axis=-1))

    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    dp[0, 0] = 0.0
    eff_band = max(band, abs(n - m) + 1)

    for i in range(1, n + 1):
        j_lo = max(1, i - eff_band)
        j_hi = min(m, i + eff_band)
        for j in range(j_lo, j_hi + 1):
            c = cost_mat[i - 1, j - 1]
            dp[i, j] = c + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

    return float(dp[n, m] / max(1, n + m))


@dataclass
class SignPrototype:
    sign_id: str
    phrase_vi: str
    templates: List[np.ndarray]   # Each (T, 62)
    threshold: float
    requires_motion: bool = False


@dataclass(frozen=True)
class SignSpotResult:
    sign_id: str
    phrase_vi: str
    distance: float
    confidence: float


def _make_static_template(base_vec: np.ndarray, length: int = 8) -> np.ndarray:
    return np.repeat(base_vec[None, :], length, axis=0)


def _seed_default_prototypes() -> Dict[str, SignPrototype]:
    """Seeds 8 core assistive communicative signs (static + dynamic motion trajectories)."""
    # Canonical template helper using simple finger-curl & velocity signatures
    def vec(idx_ext: float, mid_ext: float, ring_ext: float, pinky_ext: float, thumb_idx: float, vx: float = 0.0, vy: float = 0.0) -> np.ndarray:
        v = np.zeros(62, dtype=np.float32)
        v[43] = thumb_idx
        v[46] = 1.25
        v[47] = 1.85 if idx_ext > 0.5 else 0.85
        v[48] = 1.95 if mid_ext > 0.5 else 0.85
        v[49] = 1.80 if ring_ext > 0.5 else 0.82
        v[50] = 1.55 if pinky_ext > 0.5 else 0.78
        v[51] = 0.85
        v[52] = 0.92 if idx_ext > 0.5 else -0.25
        v[53] = 0.92 if mid_ext > 0.5 else -0.25
        v[54] = 0.90 if ring_ext > 0.5 else -0.25
        v[55] = 0.88 if pinky_ext > 0.5 else -0.25
        v[56] = vx
        v[57] = vy
        return v

    # Dynamic wave: open palm oscillating left-right
    wave_frames = [vec(1, 1, 1, 1, 1.3, vx=(1.6 if i % 4 < 2 else -1.6)) for i in range(10)]
    # Upward two-finger help raise
    help_frames = [vec(1, 1, 0, 0, 1.1, vy=-1.4) for _ in range(8)]
    # Lateral fist shake ("Không")
    no_frames = [vec(0, 0, 0, 0, 0.7, vx=(1.4 if i % 4 < 2 else -1.4)) for i in range(8)]
    # Rapid open-fist alternation ("SOS")
    sos_frames = [
        vec(1, 1, 1, 1, 1.3) if i % 2 == 0 else vec(0, 0, 0, 0, 0.7)
        for i in range(10)
    ]

    return {
        "stop": SignPrototype("stop", "Dừng lại", [_make_static_template(vec(1, 1, 1, 1, 1.3))], threshold=4.2, requires_motion=False),
        "yes": SignPrototype("yes", "Tôi đồng ý", [_make_static_template(vec(0, 1, 1, 1, 0.22))], threshold=4.2, requires_motion=False),
        "hello_wave": SignPrototype("hello_wave", "Xin chào", [np.stack(wave_frames)], threshold=4.6, requires_motion=True),
        "need_help": SignPrototype("need_help", "Tôi cần hỗ trợ", [np.stack(help_frames)], threshold=4.5, requires_motion=True),
        "no_shake": SignPrototype("no_shake", "Không", [np.stack(no_frames)], threshold=4.5, requires_motion=True),
        "sos_flash": SignPrototype("sos_flash", "Khẩn cấp SOS", [np.stack(sos_frames)], threshold=4.7, requires_motion=True),
    }


class TemporalSignSpotter:
    """Sliding-window open-set DTW sign spotter with near-face suppression and few-shot enroll."""

    def __init__(self, window_len: int = 16, hold_frames: int = 2) -> None:
        self.window_len = window_len
        self.hold_frames = hold_frames
        self.prototypes: Dict[str, SignPrototype] = _seed_default_prototypes()

        self._buffer: Deque[np.ndarray] = deque(maxlen=window_len)
        self._prev_pts: Optional[Sequence[Point2D]] = None
        self._prev_time: Optional[float] = None
        self._candidate_id: Optional[str] = None
        self._candidate_streak: int = 0

    def push_landmarks(
        self,
        hand_points: Sequence[Point2D],
        timestamp: float,
        face_bbox: Optional[BBox] = None,
    ) -> Optional[SignSpotResult]:
        if is_hand_near_face(hand_points, face_bbox, head_top_margin_ratio=0.25):
            self._buffer.clear()
            self._prev_pts = None
            self._candidate_streak = 0
            return None

        dt = (timestamp - self._prev_time) if self._prev_time is not None else 0.05
        feat = extract_kinematic_frame_62d(hand_points, self._prev_pts, dt=dt, face_bbox=face_bbox)
        self._prev_pts = hand_points
        self._prev_time = timestamp
        self._buffer.append(feat)

        if len(self._buffer) < 6:
            return None

        window = np.stack(list(self._buffer)[-10:], axis=0)
        motion_energy = float(np.mean(np.linalg.norm(window[:, 56:58], axis=1)))

        best_proto: Optional[SignPrototype] = None
        best_dist = float("inf")
        for proto in self.prototypes.values():
            if proto.requires_motion and motion_energy < 0.35:
                continue
            for tpl in proto.templates:
                d = subsequence_dtw_distance(window[-len(tpl):], tpl)
                if d < best_dist:
                    best_dist = d
                    best_proto = proto

        if best_proto is None or best_dist > best_proto.threshold:
            self._candidate_id = None
            self._candidate_streak = 0
            return None

        if best_proto.sign_id == self._candidate_id:
            self._candidate_streak += 1
        else:
            self._candidate_id = best_proto.sign_id
            self._candidate_streak = 1

        if self._candidate_streak < self.hold_frames:
            return None

        conf = max(0.0, min(0.99, 1.0 - (best_dist / (best_proto.threshold * 1.4))))
        return SignSpotResult(
            sign_id=best_proto.sign_id,
            phrase_vi=best_proto.phrase_vi,
            distance=round(best_dist, 3),
            confidence=round(conf, 3),
        )

    def enroll_few_shot(
        self,
        sign_id: str,
        phrase_vi: str,
        clips: Sequence[np.ndarray],
        requires_motion: bool = True,
    ) -> SignPrototype:
        """
        Enrolls a new personal sign from 2-5 user demonstration clips (each shape `(T, 62)`).
        Computes pairwise DTW spread to set an adaptive tight open-set threshold.
        """
        if len(clips) < 2:
            raise ValueError("Need at least 2 demonstration clips for few-shot enrollment.")
        pair_dists: List[float] = []
        for i in range(len(clips)):
            for j in range(i + 1, len(clips)):
                pair_dists.append(subsequence_dtw_distance(clips[i], clips[j]))
        spread = max(pair_dists) if pair_dists else 1.5
        threshold = max(2.2, spread * 1.65 + 0.8)
        proto = SignPrototype(
            sign_id=sign_id,
            phrase_vi=phrase_vi,
            templates=[np.asarray(c, dtype=np.float32) for c in clips],
            threshold=round(threshold, 3),
            requires_motion=requires_motion,
        )
        self.prototypes[sign_id] = proto
        return proto

    def reset(self) -> None:
        self._buffer.clear()
        self._prev_pts = None
        self._prev_time = None
        self._candidate_id = None
        self._candidate_streak = 0
