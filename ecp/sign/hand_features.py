"""
56-D Canonical Invariant Hand Feature Extractor & Intentionality Gate for MediaPipe Hands.

MediaPipe Hands uses the exact same 21-joint topology (0=Wrist .. 20=PinkyTip) as
the archived GestureFlow pipeline (`export_features.py` / `PostureClassifier.swift`).

Invariances guaranteed:
1. Translation invariance (wrist anchored at origin).
2. Scale invariance (normalized by wrist -> middle_mcp palm length).
3. In-plane rotation invariance (wrist -> middle_mcp aligned to +Y).
4. Handedness invariance (left hand mirrored into canonical right-hand frame).

Palm orientation: without a handedness label, "mirrored" is inferred from the
pinky_mcp/index_mcp x-order, which flips both for a left hand and for a right hand
turned palm-out, so those two map to the same features. Pass MediaPipe's `handedness`
label to mirror by hand identity instead; the geometric x-order is then kept in the
coordinates and reported as `meta["palm_sign"]` (+1 / -1).
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

Point2D = Tuple[float, float]
BBox = Tuple[float, float, float, float]  # (x_min, y_min, x_max, y_max)


def is_hand_near_face(
    hand_points: Sequence[Point2D],
    face_bbox: Optional[BBox],
    head_top_margin_ratio: float = 0.25,
) -> bool:
    """
    Intentionality gate preventing head-scratching, glasses adjustment, or chin-resting
    from misfiring as deliberate sign language gestures (ported from Finding F3).
    """
    if face_bbox is None or not hand_points:
        return False
    fx1, fy1, fx2, fy2 = face_bbox
    fh = max(1e-3, fy2 - fy1)
    # Extend guard box 25% above detected face to cover top-of-head scratching (Y grows downward)
    guarded_y1 = max(0.0, fy1 - head_top_margin_ratio * fh)
    # Check index tip (8) and palm center (9)
    probe_indices = (8, 9) if len(hand_points) >= 10 else (0,)
    for idx in probe_indices:
        px, py = hand_points[idx]
        if fx1 <= px <= fx2 and guarded_y1 <= py <= fy2:
            return True
    return False


def extract_canonical_56d(
    raw_points: Sequence[Point2D],
    handedness: Optional[str] = None,
) -> Tuple[List[float], Dict[str, float]]:
    """
    Transforms 21 image-space MediaPipe landmarks (origin top-left, Y downward)
    into a 56-D invariant posture feature vector (42 canonical coords + 14 geometric metrics).

    `handedness`: optional MediaPipe label ("Left"/"Right", case-insensitive) expressed in
    the same image frame as `raw_points`. When given, a "Left" hand is mirrored into the
    right-hand frame and palm-in vs palm-out stay distinguishable. When None, mirroring is
    inferred geometrically (legacy behaviour; palm orientation is then not recoverable).
    """
    if len(raw_points) != 21:
        raise ValueError(f"Expected 21 MediaPipe hand landmarks, got {len(raw_points)}")
    if not all(math.isfinite(c) for p in raw_points for c in p):
        raise ValueError("Hand landmarks must be finite (got NaN or inf)")
    hand_label: Optional[str] = None
    if handedness is not None:
        hand_label = handedness.strip().lower()
        if hand_label not in ("left", "right"):
            raise ValueError(f"handedness must be 'Left' or 'Right', got {handedness!r}")

    w_x, w_y = raw_points[0]
    # Convert from top-left screen coordinates (Y down) to wrist-centered Cartesian (+Y up)
    translated = [(p[0] - w_x, w_y - p[1]) for p in raw_points]

    m_x, m_y = translated[9]
    scale = math.hypot(m_x, m_y)
    if scale < 1e-6:
        scale = 1.0
    scaled = [(p[0] / scale, p[1] / scale) for p in translated]

    # Rotate so wrist -> middle_mcp (9) aligns vertically with +Y (pi / 2)
    current_angle = math.atan2(scaled[9][1], scaled[9][0])
    delta_theta = (math.pi / 2.0) - current_angle
    cos_d = math.cos(delta_theta)
    sin_d = math.sin(delta_theta)
    rotated = [
        (p[0] * cos_d - p[1] * sin_d, p[0] * sin_d + p[1] * cos_d)
        for p in scaled
    ]

    # Geometric side of the pinky_mcp (17) relative to index_mcp (5): +1 for a right hand
    # seen palm-facing (or a left hand palm-away), -1 otherwise.
    palm_sign = 1.0 if (rotated[17][0] - rotated[5][0]) >= 0.0 else -1.0
    if hand_label is not None:
        is_mirrored = hand_label == "left"
    else:
        is_mirrored = palm_sign < 0.0
    canonical = [(-p[0], p[1]) for p in rotated] if is_mirrored else rotated

    coords_42: List[float] = []
    for x, y in canonical:
        coords_42.append(round(x, 6))
        coords_42.append(round(y, 6))

    def dist(i: int, j: int) -> float:
        return math.hypot(canonical[i][0] - canonical[j][0], canonical[i][1] - canonical[j][1])

    def joint_cos(p_base: int, p_mid: int, p_tip: int) -> float:
        v1_x = canonical[p_mid][0] - canonical[p_base][0]
        v1_y = canonical[p_mid][1] - canonical[p_base][1]
        v2_x = canonical[p_tip][0] - canonical[p_mid][0]
        v2_y = canonical[p_tip][1] - canonical[p_mid][1]
        n1 = math.hypot(v1_x, v1_y)
        n2 = math.hypot(v2_x, v2_y)
        if n1 < 1e-6 or n2 < 1e-6:
            return 1.0
        dot = (v1_x * v2_x + v1_y * v2_y) / (n1 * n2)
        return max(-1.0, min(1.0, dot))

    tip_wrist = [math.hypot(canonical[i][0], canonical[i][1]) for i in (4, 8, 12, 16, 20)]
    curls = [
        joint_cos(1, 2, 4),
        joint_cos(5, 6, 8),
        joint_cos(9, 10, 12),
        joint_cos(13, 14, 16),
        joint_cos(17, 18, 20),
    ]

    engineered = [
        round(dist(5, 17), 6),
        round(dist(4, 8), 6),
        round(dist(4, 12), 6),
        round(dist(8, 12), 6),
        *(round(d, 6) for d in tip_wrist),
        *(round(c, 6) for c in curls),
    ]

    meta = {
        "scale": scale,
        "delta_theta": delta_theta,
        "is_mirrored": float(is_mirrored),
        "palm_sign": palm_sign,
    }
    return coords_42 + engineered, meta
