"""
3D Ground-Plane Walkable Corridor & Metric Depth Calibration (Pillar 1).

Fits a RANSAC 3D ground plane to the lower-trapezoid walkable ROI in chest-mounted
camera coordinates (+X right, +Y down, +Z forward), calibrates monocular relative
disparity to metric depth using nominal chest height (1.18m), and detects:
- Class-agnostic protruding 3D obstacles (h >= +0.18m)
- Downward stairs / curbs / drop-offs (h <= -0.15m)
- 5-sector polar clearance field (10h, 11h, 12h, 1h, 2h) and safest clock-hour bearing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float = 65.0) -> "CameraIntrinsics":
        fx = (0.5 * width) / math.tan(math.radians(hfov_deg) * 0.5)
        fy = fx
        return cls(fx=fx, fy=fy, cx=0.5 * width, cy=0.5 * height)


@dataclass(frozen=True)
class GroundPlaneModel:
    """Plane equation n_x*X + n_y*Y + n_z*Z + d = 0, oriented so height above floor h = -(n.p + d)."""

    normal: np.ndarray
    offset_d: float
    camera_height_m: float
    pitch_deg: float
    inlier_ratio: float


@dataclass(frozen=True)
class Corridor3DResult:
    ground_plane: Optional[GroundPlaneModel]
    has_3d_obstacle: bool
    nearest_obstacle_m: Optional[float]
    obstacle_clock_hour: Optional[int]
    has_dropoff: bool
    nearest_dropoff_m: Optional[float]
    polar_clearance_m: Dict[int, float]  # Keys: 10, 11, 12, 1, 2
    safest_clock_hour: int


def backproject_depth(depth_m: np.ndarray, intrinsics: CameraIntrinsics) -> np.ndarray:
    """Returns (H, W, 3) float32 3D point cloud in camera coordinates (+X right, +Y down, +Z forward)."""
    h, w = depth_m.shape
    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]
    z = depth_m.astype(np.float32)
    x = ((u - intrinsics.cx) / intrinsics.fx) * z
    y = ((v - intrinsics.cy) / intrinsics.fy) * z
    return np.stack((x, y, z), axis=-1)


def fit_ground_plane_ransac(
    points_3d: np.ndarray,
    n_iters: int = 48,
    inlier_thresh_m: float = 0.06,
    min_upward_ny: float = 0.55,
    seed: int = 42,
) -> Optional[GroundPlaneModel]:
    """
    Fits a 3D ground plane to `(N, 3)` candidate points.
    Normal is oriented so `normal[1] < 0` (pointing upward in +Y-down camera coords),
    meaning points above the floor have positive signed height `h(p) = -(n . p + d)`.
    """
    if points_3d.ndim != 2 or points_3d.shape[1] != 3 or len(points_3d) < 12:
        return None

    rng = np.random.default_rng(seed)
    n_pts = len(points_3d)
    best_inliers: Optional[np.ndarray] = None
    best_count = 0

    for _ in range(n_iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = points_3d[idx[0]], points_3d[idx[1]], points_3d[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n))
        if norm < 1e-6:
            continue
        n = n / norm
        if abs(float(n[1])) < min_upward_ny:
            continue
        if n[1] > 0.0:
            n = -n
        d = -float(np.dot(n, p0))
        dist = np.abs(points_3d @ n + d)
        inliers = dist <= inlier_thresh_m
        cnt = int(np.count_nonzero(inliers))
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers

    if best_inliers is None or best_count < max(8, int(0.18 * n_pts)):
        return None

    inlier_pts = points_3d[best_inliers]
    centroid = np.mean(inlier_pts, axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    n_refined = vt[-1]
    if abs(float(n_refined[1])) < min_upward_ny:
        return None
    if n_refined[1] > 0.0:
        n_refined = -n_refined
    d_refined = -float(np.dot(n_refined, centroid))

    # Camera origin is (0,0,0); with upward normal (n_y < 0), height above floor h(p) = n.p + d
    cam_h = d_refined
    pitch_rad = math.asin(max(-1.0, min(1.0, float(-n_refined[2]))))
    return GroundPlaneModel(
        normal=n_refined.astype(np.float32),
        offset_d=float(d_refined),
        camera_height_m=round(cam_h, 3),
        pitch_deg=round(math.degrees(pitch_rad), 2),
        inlier_ratio=round(best_count / n_pts, 3),
    )


def calibrate_relative_depth_from_chest_height(
    inv_depth: np.ndarray,
    intrinsics: CameraIntrinsics,
    nominal_chest_height_m: float = 1.18,
) -> Tuple[np.ndarray, Optional[GroundPlaneModel]]:
    """
    Converts uncalibrated monocular inverse-depth/disparity into metric depth Z (meters)
    by fitting a RANSAC ground plane on the lower walkable ROI and scaling so camera_height == 1.18m.
    """
    h, w = inv_depth.shape
    inv_safe = np.maximum(inv_depth.astype(np.float32), 1e-3)
    pseudo_z = 1.0 / inv_safe

    # Sample lower-center trapezoid ROI for floor candidates
    y0 = int(h * 0.56)
    x0, x1 = int(w * 0.20), int(w * 0.80)
    cloud = backproject_depth(pseudo_z, intrinsics)
    roi_pts = cloud[y0:h, x0:x1].reshape(-1, 3)

    plane = fit_ground_plane_ransac(roi_pts, n_iters=42, inlier_thresh_m=0.08 * float(np.median(pseudo_z)))
    if plane is not None and plane.camera_height_m > 0.05:
        scale = nominal_chest_height_m / plane.camera_height_m
        depth_m = np.clip(pseudo_z * scale, 0.25, 15.0)
        scaled_plane = GroundPlaneModel(
            normal=plane.normal,
            offset_d=plane.offset_d * scale,
            camera_height_m=round(nominal_chest_height_m, 3),
            pitch_deg=plane.pitch_deg,
            inlier_ratio=plane.inlier_ratio,
        )
        return depth_m, scaled_plane

    # Fallback: normalize median lower-half depth to 2.2m walking horizon
    med = float(np.median(pseudo_z[y0:h, x0:x1]))
    scale = 2.2 / max(1e-3, med)
    return np.clip(pseudo_z * scale, 0.25, 15.0), None


def _x_to_clock_hour(x_m: float, z_m: float) -> int:
    angle_deg = math.degrees(math.atan2(x_m, max(0.1, z_m)))
    if angle_deg < -18.0:
        return 10
    if angle_deg < -6.0:
        return 11
    if angle_deg <= 6.0:
        return 12
    if angle_deg <= 18.0:
        return 1
    return 2


def analyze_walkable_corridor(
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    corridor_half_width_m: float = 0.38,
    max_range_m: float = 4.5,
    obstacle_height_m: float = 0.18,
    dropoff_depth_m: float = -0.20,
    ground_plane: Optional[GroundPlaneModel] = None,
) -> Corridor3DResult:
    """
    Analyzes 3D walkable corridor for protruding obstacles, downward drop-offs/stairs,
    and 5-sector polar clearance (10h, 11h, 12h, 1h, 2h).
    """
    h, w = depth_m.shape
    cloud = backproject_depth(depth_m, intrinsics)

    if ground_plane is None:
        roi = cloud[int(h * 0.56) : h, int(w * 0.20) : int(w * 0.80)].reshape(-1, 3)
        ground_plane = fit_ground_plane_ransac(roi)

    x_map = cloud[..., 0]
    z_map = cloud[..., 2]

    if ground_plane is not None:
        height_above_floor = (
            cloud[..., 0] * ground_plane.normal[0]
            + cloud[..., 1] * ground_plane.normal[1]
            + cloud[..., 2] * ground_plane.normal[2]
            + ground_plane.offset_d
        )
    else:
        # Approximate floor height from nominal 1.18m chest mount
        height_above_floor = 1.18 - cloud[..., 1]

    in_corridor = (np.abs(x_map) <= corridor_half_width_m) & (z_map >= 0.30) & (z_map <= max_range_m)

    # 3D Protruding Obstacles (waist-and-below hazards: 0.18m .. 1.75m above floor)
    obs_mask = in_corridor & (height_above_floor >= obstacle_height_m) & (height_above_floor <= 1.75)
    has_obs = int(np.count_nonzero(obs_mask)) >= 12
    nearest_obs_m: Optional[float] = None
    obs_hour: Optional[int] = None
    if has_obs:
        obs_zs = z_map[obs_mask]
        nearest_obs_m = round(float(np.percentile(obs_zs, 10)), 2)
        obs_xs = x_map[obs_mask]
        obs_hour = _x_to_clock_hour(float(np.median(obs_xs)), nearest_obs_m)

    # 3D Drop-offs / Downward Stairs: ONLY valid when a pitched walkable floor plane is verified
    has_dropoff = False
    nearest_drop_m: Optional[float] = None
    if (
        ground_plane is not None
        and ground_plane.inlier_ratio >= 0.50
        and 4.0 <= ground_plane.pitch_deg <= 45.0
    ):
        fg_floor = in_corridor & (np.abs(height_above_floor) <= 0.10) & (z_map < 2.2)
        if int(np.count_nonzero(fg_floor)) >= 25:
            drop_mask = in_corridor & (height_above_floor <= dropoff_depth_m) & (z_map <= 2.4)
            if int(np.count_nonzero(drop_mask)) >= 25:
                has_dropoff = True
                nearest_drop_m = round(float(np.percentile(z_map[drop_mask], 10)), 2)

    # 5-Sector Polar Clearance Field (10h, 11h, 12h, 1h, 2h)
    angles_deg = np.degrees(np.arctan2(x_map, np.maximum(0.1, z_map)))
    sector_bounds = {
        10: (-32.0, -18.0),
        11: (-18.0, -6.0),
        12: (-6.0, 6.0),
        1: (6.0, 18.0),
        2: (18.0, 32.0),
    }
    polar_clearance: Dict[int, float] = {}
    blocking = (
        (height_above_floor >= obstacle_height_m)
        & (height_above_floor <= 1.75)
        & (z_map >= 0.30)
        & (z_map <= max_range_m)
    )
    for hour, (a_lo, a_hi) in sector_bounds.items():
        sec_mask = blocking & (angles_deg >= a_lo) & (angles_deg < a_hi)
        if int(np.count_nonzero(sec_mask)) >= 8:
            polar_clearance[hour] = round(float(np.percentile(z_map[sec_mask], 10)), 2)
        else:
            polar_clearance[hour] = round(max_range_m, 2)

    # Prefer straight (12h) on ties
    safest_hour = max((12, 11, 1, 10, 2), key=lambda hr: (polar_clearance[hr], 1 if hr == 12 else 0))

    return Corridor3DResult(
        ground_plane=ground_plane,
        has_3d_obstacle=has_obs,
        nearest_obstacle_m=nearest_obs_m,
        obstacle_clock_hour=obs_hour,
        has_dropoff=has_dropoff,
        nearest_dropoff_m=nearest_drop_m,
        polar_clearance_m=polar_clearance,
        safest_clock_hour=safest_hour,
    )


class MonocularDepthEstimatorMPS:
    """Lazy wrapper around Depth-Anything-V2-Small (~99 MB fp16 on Apple Silicon MPS)."""

    def __init__(self, model_id: str = "depth-anything/Depth-Anything-V2-Small-hf") -> None:
        self.model_id = model_id
        self._model = None
        self._device = None
        self._torch = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForDepthEstimation

        self._torch = torch
        self._device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if self._device == "mps" else torch.float32
        self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id, torch_dtype=dtype)
        self._model.to(self._device)
        self._model.eval()

    def predict_inverse_depth(self, frame_rgb: np.ndarray, target_hw: Tuple[int, int] = (196, 252)) -> np.ndarray:
        """
        Runs Depth-Anything-V2-Small on `(196, 252)` (multiples of 14) and returns float32
        inverse-depth array of shape `target_hw`.
        """
        self._ensure_loaded()
        torch = self._torch
        assert torch is not None and self._model is not None

        h_t, w_t = target_hw
        # Fast bilinear resize via numpy/PIL-free or torch interpolate
        tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        tensor = torch.nn.functional.interpolate(tensor, size=(h_t, w_t), mode="bilinear", align_corners=False)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        tensor = (tensor - mean) / std
        if self._device == "mps":
            tensor = tensor.half()
        tensor = tensor.to(self._device)

        with torch.no_grad():
            out = self._model(pixel_values=tensor).predicted_depth
        return out.squeeze(0).float().cpu().numpy()
