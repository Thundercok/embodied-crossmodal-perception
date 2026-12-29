"""
Kalman Hazard Belief Tracker (Pillar 2).

Maintains a 2-state constant-velocity Kalman filter `[Z, dZ/dt]` per tracked hazard
so noisy frame-to-frame bounding-box jitter does not trigger spurious alerts, while
genuinely closing obstacles yield calibrated collision probability P(Z + dZ*tau <= d_min).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from ecp.profiles import DirectionZone


@dataclass(frozen=True)
class HazardBeliefState:
    track_id: str
    category: str
    direction: DirectionZone
    clock_hour: int
    z_m: float
    dz_mps: float               # Negative = approaching user
    sigma_z: float
    sigma_dz: float
    collision_prob: float       # P(collision within horizon) in [0, 1]
    ttc_mean_s: Optional[float]
    age_frames: int
    is_3d_dropoff: bool = False


def _require_finite(**values: float) -> None:
    for name, value in values.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"Non-finite {name}: {value!r}")


class KalmanHazardTrack:
    """2-state [Z, dZ/dt] Kalman filter for a single obstacle or 3D drop-off."""

    def __init__(
        self,
        track_id: str,
        category: str,
        direction: DirectionZone,
        clock_hour: int,
        initial_z_m: float,
        timestamp: float,
        is_3d_dropoff: bool = False,
    ) -> None:
        _require_finite(initial_z_m=initial_z_m, timestamp=timestamp)
        self.track_id = track_id
        self.category = category
        self.direction = direction
        self.clock_hour = clock_hour
        self.is_3d_dropoff = is_3d_dropoff

        self.x = np.array([float(initial_z_m), 0.0], dtype=np.float64)
        self.P = np.diag([0.25, 0.45]).astype(np.float64)
        self.last_time = float(timestamp)
        self.age_frames = 1

    def predict(self, timestamp: float, accel_var: float = 0.65) -> None:
        dt = max(1e-3, float(timestamp) - self.last_time)
        self.last_time = float(timestamp)
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        Q = accel_var * np.array([[0.25 * dt4, 0.5 * dt3], [0.5 * dt3, dt2]], dtype=np.float64)
        self.x = F @ self.x
        self.x[0] = max(0.15, self.x[0])
        self.P = F @ self.P @ F.T + Q

    def update(
        self,
        z_obs: float,
        timestamp: float,
        dz_obs: Optional[float] = None,
        confidence: float = 0.85,
        sharpness_ok: bool = True,
        direction: Optional[DirectionZone] = None,
        clock_hour: Optional[int] = None,
    ) -> None:
        """
        A non-finite range, range rate or timestamp raises ValueError and leaves the
        track untouched: one NaN depth reading would otherwise pin the range at the
        0.15 m floor with a NaN velocity and report collision_prob 0.99 for good.
        """
        _require_finite(z_obs=z_obs, timestamp=timestamp)
        if dz_obs is not None:
            _require_finite(dz_obs=dz_obs)
        self.predict(timestamp)
        if direction is not None:
            self.direction = direction
        if clock_hour is not None:
            self.clock_hour = clock_hour
        self.age_frames += 1

        # Scale measurement noise inversely with detector confidence & frame sharpness
        conf_clamped = max(0.25, min(1.0, float(confidence)))
        blur_mult = 1.0 if sharpness_ok else 2.4
        r_z = (0.08 / conf_clamped) * blur_mult

        if dz_obs is not None:
            H = np.eye(2, dtype=np.float64)
            z_vec = np.array([float(z_obs), float(dz_obs)], dtype=np.float64)
            r_dz = (0.28 / conf_clamped) * blur_mult
            R = np.diag([r_z, r_dz]).astype(np.float64)
        else:
            H = np.array([[1.0, 0.0]], dtype=np.float64)
            z_vec = np.array([float(z_obs)], dtype=np.float64)
            R = np.array([[r_z]], dtype=np.float64)

        y = z_vec - (H @ self.x)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[0] = max(0.15, self.x[0])
        I = np.eye(2, dtype=np.float64)
        self.P = (I - K @ H) @ self.P

    def collision_probability(
        self,
        horizon_s: float = 2.5,
        personal_space_m: float = 0.55,
    ) -> float:
        """
        Predictive Gaussian probability P(Z(t + tau) <= personal_space_m) under
        closing motion or immediate proximity.
        """
        z = float(self.x[0])
        dz = float(self.x[1])
        if z <= personal_space_m:
            return 0.99

        # Stationary or receding objects beyond personal space have negligible collision risk
        if dz >= -0.05:
            return 0.02

        g = np.array([1.0, horizon_s], dtype=np.float64)
        mu_pred = float(g @ self.x)
        var_pred = max(1e-4, float(g @ self.P @ g.T))
        sigma_pred = math.sqrt(var_pred)
        z_score = (personal_space_m - mu_pred) / sigma_pred
        prob = 0.5 * math.erfc(-z_score / math.sqrt(2.0))
        return round(max(0.0, min(1.0, prob)), 4)

    def snapshot(self) -> HazardBeliefState:
        z = float(self.x[0])
        dz = float(self.x[1])
        ttc = (z / (-dz)) if dz <= -0.15 else None
        return HazardBeliefState(
            track_id=self.track_id,
            category=self.category,
            direction=self.direction,
            clock_hour=self.clock_hour,
            z_m=round(z, 3),
            dz_mps=round(dz, 3),
            sigma_z=round(math.sqrt(max(1e-6, float(self.P[0, 0]))), 3),
            sigma_dz=round(math.sqrt(max(1e-6, float(self.P[1, 1]))), 3),
            collision_prob=self.collision_probability(),
            ttc_mean_s=round(ttc, 3) if ttc is not None else None,
            age_frames=self.age_frames,
            is_3d_dropoff=self.is_3d_dropoff,
        )


class MultiHazardBeliefTracker:
    """Manages active Kalman tracks across frames with automatic coasting expiration."""

    def __init__(self, max_coast_s: float = 0.9) -> None:
        self.max_coast_s = max_coast_s
        self._tracks: Dict[str, KalmanHazardTrack] = {}

    def update_detection(
        self,
        category: str,
        direction: DirectionZone,
        clock_hour: int,
        z_obs: float,
        timestamp: float,
        dz_obs: Optional[float] = None,
        confidence: float = 0.85,
        sharpness_ok: bool = True,
        is_3d_dropoff: bool = False,
    ) -> HazardBeliefState:
        key = f"{category}:{direction.value}"
        trk = self._tracks.get(key)
        if trk is None:
            trk = KalmanHazardTrack(
                track_id=key,
                category=category,
                direction=direction,
                clock_hour=clock_hour,
                initial_z_m=z_obs,
                timestamp=timestamp,
                is_3d_dropoff=is_3d_dropoff,
            )
            if dz_obs is not None:
                trk.update(
                    z_obs=z_obs,
                    timestamp=timestamp + 1e-3,
                    dz_obs=dz_obs,
                    confidence=confidence,
                    sharpness_ok=sharpness_ok,
                    direction=direction,
                    clock_hour=clock_hour,
                )
            self._tracks[key] = trk
        else:
            trk.update(
                z_obs=z_obs,
                timestamp=timestamp,
                dz_obs=dz_obs,
                confidence=confidence,
                sharpness_ok=sharpness_ok,
                direction=direction,
                clock_hour=clock_hour,
            )
        return trk.snapshot()

    def prune(self, now: float) -> List[HazardBeliefState]:
        expired = [k for k, t in self._tracks.items() if (now - t.last_time) > self.max_coast_s]
        for k in expired:
            del self._tracks[k]
        return [t.snapshot() for t in self._tracks.values()]

    def active_beliefs(self) -> List[HazardBeliefState]:
        return [t.snapshot() for t in self._tracks.values()]

    def reset(self) -> None:
        self._tracks.clear()
