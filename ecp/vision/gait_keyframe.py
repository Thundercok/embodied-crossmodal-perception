"""
Gait-Synchronized Keyframe Selector & Frame Validity Gate (Pillar 1).

Chest-mounted cameras oscillate with every footstep. Instead of feeding motion-blurred
frames into OCR or Face Recognition (causing gibberish reads), this module:
1. Measures discrete Laplacian sharpness and global frame-to-frame motion.
2. Classifies frame validity (`ok` / `warn` / `reject`) with Vietnamese user guidance.
3. Fires `is_gait_apex = True` at the local sharpness peak / motion minimum of the stride cycle.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Literal, Optional, Tuple

import numpy as np

FrameValidityStatus = Literal["ok", "warn", "reject"]


@dataclass(frozen=True)
class FrameQualityReport:
    status: FrameValidityStatus
    reason: Optional[str]
    message_vi: Optional[str]
    sharpness_score: float
    motion_blur_px: float
    luma_mean: float
    is_gait_apex: bool


def compute_laplacian_sharpness(gray: np.ndarray) -> float:
    """Pure NumPy 3x3 discrete Laplacian variance (higher = sharper edges)."""
    if gray.ndim != 2 or gray.shape[0] < 4 or gray.shape[1] < 4:
        return 0.0
    g = gray.astype(np.float32)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(np.var(lap))


def estimate_global_motion_px(prev_gray_small: np.ndarray, curr_gray_small: np.ndarray) -> float:
    """Fast chest-pendulum motion proxy combining row/col projection shift and L1 change."""
    if prev_gray_small.shape != curr_gray_small.shape or prev_gray_small.size == 0:
        return 0.0
    p = prev_gray_small.astype(np.float32)
    c = curr_gray_small.astype(np.float32)
    mean_diff = float(np.mean(np.abs(c - p)))

    # 1D vertical & horizontal projection cross-correlation shift over [-6..+6] px
    row_p = np.mean(p, axis=1)
    row_c = np.mean(c, axis=1)
    best_shift = 0
    best_err = float("inf")
    for s in range(-6, 7):
        if s == 0:
            err = float(np.mean(np.abs(row_c - row_p)))
        elif s > 0:
            err = float(np.mean(np.abs(row_c[s:] - row_p[:-s])))
        else:
            err = float(np.mean(np.abs(row_c[:s] - row_p[-s:])))
        if err < best_err:
            best_err = err
            best_shift = abs(s)

    return round(max(float(best_shift), mean_diff * 0.15), 2)


class GaitKeyframeSelector:
    """Selects sharp, low-motion stride apex frames for OCR, Face, and VLM queries."""

    def __init__(
        self,
        window_size: int = 5,
        min_sharpness: float = 35.0,
        max_motion_px: float = 4.5,
    ) -> None:
        self.window_size = window_size
        self.min_sharpness = min_sharpness
        self.max_motion_px = max_motion_px
        self._prev_small: Optional[np.ndarray] = None
        self._sharp_hist: Deque[float] = deque(maxlen=window_size)
        self._motion_hist: Deque[float] = deque(maxlen=window_size)

    def evaluate(self, gray: np.ndarray) -> FrameQualityReport:
        luma_mean = float(np.mean(gray))
        sharpness = compute_laplacian_sharpness(gray)

        # Downsample via slicing for O(1) motion check
        step_y = max(1, gray.shape[0] // 48)
        step_x = max(1, gray.shape[1] // 64)
        small = gray[::step_y, ::step_x]
        motion = (
            estimate_global_motion_px(self._prev_small, small)
            if self._prev_small is not None
            else 0.0
        )
        self._prev_small = small

        if luma_mean < 18.0:
            return FrameQualityReport(
                status="reject",
                reason="too_dark",
                message_vi="Ảnh quá tối hoặc camera bị che.",
                sharpness_score=round(sharpness, 2),
                motion_blur_px=motion,
                luma_mean=round(luma_mean, 1),
                is_gait_apex=False,
            )
        if luma_mean > 245.0:
            return FrameQualityReport(
                status="reject",
                reason="overexposed",
                message_vi="Ảnh bị lóa sáng, vui lòng xoay nhẹ góc nhìn.",
                sharpness_score=round(sharpness, 2),
                motion_blur_px=motion,
                luma_mean=round(luma_mean, 1),
                is_gait_apex=False,
            )

        self._sharp_hist.append(sharpness)
        self._motion_hist.append(motion)

        if sharpness < self.min_sharpness or motion > self.max_motion_px:
            return FrameQualityReport(
                status="warn",
                reason="motion_blur",
                message_vi="Ảnh đang rung do bước đi, đang bắt nhịp nét...",
                sharpness_score=round(sharpness, 2),
                motion_blur_px=motion,
                luma_mean=round(luma_mean, 1),
                is_gait_apex=False,
            )

        # Stride apex: sharpness is at/near window peak and motion is below window median
        is_apex = True
        if len(self._sharp_hist) >= 3:
            is_apex = (sharpness >= 0.92 * max(self._sharp_hist)) and (
                motion <= float(np.median(self._motion_hist)) + 0.3
            )

        return FrameQualityReport(
            status="ok",
            reason=None,
            message_vi=None,
            sharpness_score=round(sharpness, 2),
            motion_blur_px=motion,
            luma_mean=round(luma_mean, 1),
            is_gait_apex=is_apex,
        )

    def reset(self) -> None:
        self._prev_small = None
        self._sharp_hist.clear()
        self._motion_hist.clear()
