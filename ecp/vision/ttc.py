"""
Monocular Time-to-Collision (TTC), projective range proxy, and lens occlusion check
for chest-mounted smartphone navigation.

Adapted from `MonocularDepthEstimator.swift` (GestureFlow archive):
fuses zero-lag optical expansion div(v) with 1-Euro smoothed projective distance Z
so stationary background objects do not spam alerts while approaching hazards trigger
immediate warnings.
"""

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

from ecp.kinematics.one_euro import OneEuroFilter
from ecp.profiles import DirectionZone

# Nominal physical widths (meters) for common urban obstacle classes (YOLO nano)
NOMINAL_CLASS_WIDTH_M: Dict[str, float] = {
    "person": 0.48,
    "bicycle": 0.60,
    "motorcycle": 0.75,
    "car": 1.75,
    "pole": 0.18,
    "chair": 0.50,
    "stairs": 1.10,
    "door": 0.85,
    "obstacle": 0.50,
}


@dataclass(frozen=True)
class HazardKinematics:
    distance_m: float
    approach_speed_mps: float   # Positive when closing in (-dZ/dt > 0)
    optical_divergence: float   # Positive when bounding box expands radially
    ttc_s: Optional[float]      # Seconds until impact; None if stationary/receding
    direction: DirectionZone
    is_imminent: bool


def classify_bearing(center_x_norm: float) -> DirectionZone:
    """Maps normalized horizontal image center [0, 1] into egocentric left/center/right."""
    if center_x_norm < 0.35:
        return DirectionZone.LEFT
    if center_x_norm > 0.65:
        return DirectionZone.RIGHT
    return DirectionZone.CENTER


def check_camera_occlusion(
    luma_mean: float,
    luma_std: float,
    max_dark_mean: float = 18.0,
    min_texture_std: float = 6.0,
) -> bool:
    """
    Detects when the chest-mounted camera is covered by clothing, hand, or strap twist.
    Args:
        luma_mean: Mean grayscale intensity in [0, 255].
        luma_std: Spatial standard deviation of grayscale intensity in [0, 255].
    """
    if luma_mean <= max_dark_mean and luma_std <= min_texture_std * 1.5:
        return True
    if luma_std <= min_texture_std and luma_mean < 90.0:
        return True
    return False


class ObstacleTTCEstimator:
    """
    Tracks a single obstacle track across frames to estimate distance Z and Time-to-Collision.

    Optical physics identity:
        div(v) = (1 / s) * (ds / dt) = - (dZ / dt) / Z
    where s is apparent angular span (normalized box diagonal).
    """

    def __init__(
        self,
        normalized_focal_length: float = 0.78,
        ttc_warn_threshold_s: float = 2.5,
        hard_proximity_m: float = 0.85,
        min_approach_mps: float = 0.18,
    ) -> None:
        self.focal = normalized_focal_length
        self.ttc_warn_threshold_s = ttc_warn_threshold_s
        self.hard_proximity_m = hard_proximity_m
        self.min_approach_mps = min_approach_mps

        self._z_filter = OneEuroFilter(min_cutoff=0.45, beta=0.03)
        self._prev_span: Optional[float] = None
        self._prev_z: Optional[float] = None
        self._prev_time: Optional[float] = None
        self._closing_speed: float = 0.0

    def update(
        self,
        bbox_norm: Tuple[float, float, float, float],
        timestamp: float,
        category: str = "obstacle",
    ) -> HazardKinematics:
        """
        Args:
            bbox_norm: Normalized (x_min, y_min, x_max, y_max) in [0, 1].
            timestamp: Monotonic frame timestamp in seconds.
            category: Detected obstacle class name.
        """
        x1, y1, x2, y2 = bbox_norm
        width = max(1e-3, x2 - x1)
        height = max(1e-3, y2 - y1)
        span = math.hypot(width, height)
        center_x = 0.5 * (x1 + x2)

        nominal_w = NOMINAL_CLASS_WIDTH_M.get(category, NOMINAL_CLASS_WIDTH_M["obstacle"])
        raw_z = (self.focal * nominal_w) / width
        clamped_z = min(12.0, max(0.20, raw_z))
        z_m = self._z_filter.filter(clamped_z, timestamp)

        divergence = 0.0
        if self._prev_span is not None and self._prev_z is not None and self._prev_time is not None:
            dt = max(1e-3, timestamp - self._prev_time)
            divergence = (span - self._prev_span) / (dt * max(1e-2, self._prev_span))
            optical_closing = z_m * divergence          # Positive when approaching
            finite_diff_closing = (self._prev_z - z_m) / dt
            fused = 0.65 * optical_closing + 0.35 * finite_diff_closing
            self._closing_speed = 0.55 * self._closing_speed + 0.45 * fused

        self._prev_span = span
        self._prev_z = z_m
        self._prev_time = timestamp

        ttc_s: Optional[float] = None
        if self._closing_speed >= self.min_approach_mps:
            ttc_s = z_m / self._closing_speed

        is_imminent = (z_m <= self.hard_proximity_m) or (
            ttc_s is not None and ttc_s <= self.ttc_warn_threshold_s
        )

        return HazardKinematics(
            distance_m=round(z_m, 3),
            approach_speed_mps=round(self._closing_speed, 3),
            optical_divergence=round(divergence, 4),
            ttc_s=round(ttc_s, 3) if ttc_s is not None else None,
            direction=classify_bearing(center_x),
            is_imminent=is_imminent,
        )

    def reset(self) -> None:
        self._z_filter.reset()
        self._prev_span = None
        self._prev_z = None
        self._prev_time = None
        self._closing_speed = 0.0
