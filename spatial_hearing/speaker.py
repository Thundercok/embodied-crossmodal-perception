"""Active-speaker selection from mouth opening and voice activity."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Sequence, Tuple

import numpy as np

from ecp.kinematics.one_euro import OneEuroFilter

# MediaPipe Face Mesh indices used for a scale-normalized mouth aspect ratio.
_UPPER_LIP = 13
_LOWER_LIP = 14
_LEFT_MOUTH = 61
_RIGHT_MOUTH = 291
_LEFT_EYE = 33
_RIGHT_EYE = 263


@dataclass
class FaceObservation:
    face_id: int
    bbox_xyxy: Tuple[float, float, float, float]
    mouth_open: float
    mouth_activity: float
    anchor_xy: Tuple[float, float]


@dataclass(frozen=True)
class SpeakerDecision:
    face_id: Optional[int]
    confidence: float
    reason: str
    uncertain: bool


def mouth_aspect_ratio(landmarks_xy: Sequence[Tuple[float, float]]) -> float:
    """Vertical lip gap divided by mouth width. Landmarks are pixel or normalized xy."""
    if len(landmarks_xy) <= _RIGHT_MOUTH:
        raise ValueError(f"need MediaPipe mouth landmarks, got {len(landmarks_xy)}")
    upper = np.asarray(landmarks_xy[_UPPER_LIP], dtype=np.float64)
    lower = np.asarray(landmarks_xy[_LOWER_LIP], dtype=np.float64)
    left = np.asarray(landmarks_xy[_LEFT_MOUTH], dtype=np.float64)
    right = np.asarray(landmarks_xy[_RIGHT_MOUTH], dtype=np.float64)
    width = float(np.linalg.norm(right - left))
    if width < 1e-6:
        return 0.0
    gap = float(np.linalg.norm(lower - upper))
    return gap / width


def face_anchor(landmarks_xy: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    """Point just to the right of the face, used to pin a caption bubble."""
    xs = [p[0] for p in landmarks_xy]
    ys = [p[1] for p in landmarks_xy]
    return (max(xs), (min(ys) + max(ys)) * 0.35)


def face_bbox(landmarks_xy: Sequence[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in landmarks_xy]
    ys = [p[1] for p in landmarks_xy]
    return (min(xs), min(ys), max(xs), max(ys))


def box_iou(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return 0.0 if denom <= 1e-9 else inter / denom


def suppress_overlapping_faces(
    faces: Sequence[FaceObservation],
    iou_threshold: float = 0.45,
) -> List[FaceObservation]:
    """Keep the larger box when two detections cover the same face."""
    ranked = sorted(
        faces,
        key=lambda f: (f.bbox_xyxy[2] - f.bbox_xyxy[0]) * (f.bbox_xyxy[3] - f.bbox_xyxy[1]),
        reverse=True,
    )
    kept: List[FaceObservation] = []
    for face in ranked:
        if all(box_iou(face.bbox_xyxy, other.bbox_xyxy) < iou_threshold for other in kept):
            kept.append(face)
    kept.sort(key=lambda f: f.face_id)
    return kept


class MouthActivityTracker:
    """Per-face mouth-opening history, smoothed with the ECP 1-euro filter."""

    def __init__(self, history: int = 12) -> None:
        if history < 3:
            raise ValueError("history must be >= 3")
        self.history = history
        self._filters: dict[int, OneEuroFilter] = {}
        self._series: dict[int, List[float]] = {}

    def update(self, face_id: int, mouth_open: float, timestamp: float) -> float:
        if not (math.isfinite(mouth_open) and math.isfinite(timestamp)):
            raise ValueError("mouth sample must be finite")
        filt = self._filters.get(face_id)
        if filt is None:
            filt = OneEuroFilter(min_cutoff=1.4, beta=0.02)
            self._filters[face_id] = filt
            self._series[face_id] = []
        smoothed = filt.filter(float(mouth_open), float(timestamp))
        series = self._series[face_id]
        series.append(smoothed)
        if len(series) > self.history:
            del series[0 : len(series) - self.history]
        if len(series) < 3:
            return 0.0
        arr = np.asarray(series, dtype=np.float64)
        # Speaking mouths oscillate; a still open or closed mouth stays flat.
        activity = float(np.std(arr) + 0.35 * (np.max(arr) - np.min(arr)))
        return activity

    def forget_missing(self, live_ids: Sequence[int]) -> None:
        live = set(live_ids)
        for face_id in list(self._series):
            if face_id not in live:
                self._series.pop(face_id, None)
                self._filters.pop(face_id, None)


def select_active_speaker(
    faces: Sequence[FaceObservation],
    vad_active: bool,
    vad_probability: float,
    activity_threshold: float = 0.012,
    ambiguity_ratio: float = 0.82,
) -> SpeakerDecision:
    """Pick the face whose mouth is moving while voice is present.

    Disagreement lowers confidence:
    - voice without a moving mouth -> no speaker, uncertain
    - two mouths moving similarly -> best face, uncertain
    - mouth moving without voice -> no caption speaker
    """
    if not (0.0 <= vad_probability <= 1.0) or not math.isfinite(vad_probability):
        raise ValueError("vad_probability must be in [0, 1]")
    if not faces:
        if vad_active:
            return SpeakerDecision(None, 0.15, "voice_without_face", True)
        return SpeakerDecision(None, 0.0, "silent", False)

    ranked = sorted(faces, key=lambda f: f.mouth_activity, reverse=True)
    best = ranked[0]
    second = ranked[1] if len(ranked) > 1 else None

    if not vad_active:
        if best.mouth_activity >= activity_threshold:
            return SpeakerDecision(None, 0.25, "mouth_without_voice", True)
        return SpeakerDecision(None, 0.0, "silent", False)

    if best.mouth_activity < activity_threshold:
        return SpeakerDecision(None, round(0.2 * vad_probability, 4), "voice_without_mouth", True)

    margin = best.mouth_activity
    if second is not None and second.mouth_activity >= activity_threshold:
        margin = best.mouth_activity - second.mouth_activity
        if second.mouth_activity >= ambiguity_ratio * best.mouth_activity:
            conf = 0.45 * vad_probability
            return SpeakerDecision(best.face_id, round(conf, 4), "ambiguous_mouths", True)

    # Mouth activity saturates quickly; combine with VAD probability.
    mouth_score = float(np.clip(best.mouth_activity / 0.05, 0.0, 1.0))
    conf = float(np.clip(0.35 * vad_probability + 0.65 * mouth_score, 0.0, 1.0))
    uncertain = conf < 0.55
    return SpeakerDecision(best.face_id, round(conf, 4), "ok" if not uncertain else "weak_agreement", uncertain)
