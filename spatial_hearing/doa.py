"""Direction of arrival for an N-microphone array.

GCC-PHAT estimates the delay between one microphone pair. SRP-PHAT steers
those pairwise correlations over candidate azimuths for a known array
geometry. One or two channels cannot support a stable azimuth on the
laptop fallback path, so `estimate_direction` returns "no direction"
until at least three channels are present.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

import numpy as np

SPEED_OF_SOUND_M_S = 343.0
MIN_CHANNELS_FOR_DIRECTION = 3


@dataclass(frozen=True)
class ArrayGeometry:
    """Microphone positions in metres, shape (n_mics, 2), x right, y forward."""

    positions_xy: np.ndarray
    sample_rate: int = 16000

    def __post_init__(self) -> None:
        pos = np.asarray(self.positions_xy, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[1] != 2 or pos.shape[0] < 2:
            raise ValueError("positions_xy must have shape (n_mics, 2) with n_mics >= 2")
        if not np.all(np.isfinite(pos)):
            raise ValueError("microphone positions must be finite")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        object.__setattr__(self, "positions_xy", pos)

    @property
    def n_mics(self) -> int:
        return int(self.positions_xy.shape[0])

    def max_tau_s(self) -> float:
        span = 0.0
        for i in range(self.n_mics):
            for j in range(i + 1, self.n_mics):
                span = max(span, float(np.linalg.norm(self.positions_xy[i] - self.positions_xy[j])))
        return span / SPEED_OF_SOUND_M_S + 1.0 / self.sample_rate


@dataclass(frozen=True)
class DirectionEstimate:
    azimuth_deg: Optional[float]
    confidence: float
    available: bool
    reason: str
    method: str

    @property
    def zone(self) -> str:
        if not self.available or self.azimuth_deg is None:
            return "unknown"
        if self.azimuth_deg < -25.0:
            return "left"
        if self.azimuth_deg > 25.0:
            return "right"
        return "center"


def circular_array(n_mics: int = 4, radius_m: float = 0.045, sample_rate: int = 16000) -> ArrayGeometry:
    """Evenly spaced ring. Mic 0 sits on the +y (forward) axis."""
    if n_mics < 2:
        raise ValueError("n_mics must be >= 2")
    if radius_m <= 0:
        raise ValueError("radius_m must be positive")
    angles = np.linspace(0.0, 2.0 * math.pi, n_mics, endpoint=False)
    # angle 0 -> forward (+y); positive azimuth later is toward +x (right)
    xy = np.stack([radius_m * np.sin(angles), radius_m * np.cos(angles)], axis=1)
    return ArrayGeometry(positions_xy=xy, sample_rate=sample_rate)


def gcc_phat(
    sig: np.ndarray,
    refsig: np.ndarray,
    sample_rate: int,
    max_tau: Optional[float] = None,
    interp: int = 16,
) -> Tuple[float, np.ndarray]:
    """Return (tau_seconds, correlation) where tau > 0 means `sig` lags `refsig`."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if interp < 1:
        raise ValueError("interp must be >= 1")
    sig = np.asarray(sig, dtype=np.float64).reshape(-1)
    refsig = np.asarray(refsig, dtype=np.float64).reshape(-1)
    if sig.size == 0 or refsig.size == 0:
        raise ValueError("signals must be non-empty")
    if not (np.all(np.isfinite(sig)) and np.all(np.isfinite(refsig))):
        raise ValueError("signals must be finite")

    n = int(sig.size + refsig.size)
    SIG = np.fft.rfft(sig, n=n)
    REFSIG = np.fft.rfft(refsig, n=n)
    cross = SIG * np.conj(REFSIG)
    denom = np.abs(cross)
    cross = cross / np.maximum(denom, 1e-12)
    cc = np.fft.irfft(cross, n=interp * n)

    max_shift = int(interp * n / 2)
    if max_tau is not None:
        if max_tau <= 0:
            raise ValueError("max_tau must be positive")
        max_shift = min(max_shift, int(interp * sample_rate * max_tau))
    cc = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
    shift = int(np.argmax(np.abs(cc))) - max_shift
    tau = shift / float(interp * sample_rate)
    return tau, cc


def _pair_correlations(
    multi: np.ndarray,
    geometry: ArrayGeometry,
    interp: int,
) -> dict[Tuple[int, int], Tuple[np.ndarray, int]]:
    n_mics = multi.shape[0]
    max_tau = geometry.max_tau_s()
    out: dict[Tuple[int, int], Tuple[np.ndarray, int]] = {}
    for i in range(n_mics):
        for j in range(i + 1, n_mics):
            _tau, cc = gcc_phat(
                multi[i],
                multi[j],
                geometry.sample_rate,
                max_tau=max_tau,
                interp=interp,
            )
            max_shift = (cc.size - 1) // 2
            out[(i, j)] = (cc, max_shift)
    return out


def _lookup_cc(cc: np.ndarray, max_shift: int, tau_s: float, sample_rate: int, interp: int) -> float:
    shift = int(round(tau_s * sample_rate * interp))
    shift = max(-max_shift, min(max_shift, shift))
    return float(cc[shift + max_shift])


def srp_phat(
    multichannel: np.ndarray,
    geometry: ArrayGeometry,
    azimuth_step_deg: float = 2.0,
    interp: int = 8,
) -> DirectionEstimate:
    """Steered-response power with PHAT weighting over frontal azimuths."""
    audio = np.asarray(multichannel, dtype=np.float64)
    if audio.ndim != 2:
        raise ValueError("multichannel audio must have shape (n_mics, n_samples)")
    if audio.shape[0] != geometry.n_mics:
        raise ValueError(
            f"expected {geometry.n_mics} channels, got {audio.shape[0]}"
        )
    if audio.shape[1] < 16:
        raise ValueError("need at least 16 samples for SRP-PHAT")
    if not np.all(np.isfinite(audio)):
        raise ValueError("audio must be finite")
    if azimuth_step_deg <= 0:
        raise ValueError("azimuth_step_deg must be positive")

    pairs = _pair_correlations(audio, geometry, interp=interp)
    azimuths = np.arange(-90.0, 90.0 + 0.5 * azimuth_step_deg, azimuth_step_deg)
    scores = np.zeros(azimuths.shape[0], dtype=np.float64)
    positions = geometry.positions_xy

    for idx, az_deg in enumerate(azimuths):
        az = math.radians(float(az_deg))
        direction = np.array([math.sin(az), math.cos(az)], dtype=np.float64)
        # Arrival time relative to the array origin. A mic closer to the source hears first.
        taus = -(positions @ direction) / SPEED_OF_SOUND_M_S
        total = 0.0
        for (i, j), (cc, max_shift) in pairs.items():
            # gcc_phat(sig=mic_i, ref=mic_j): tau > 0 means mic i lags mic j
            tdoa = float(taus[i] - taus[j])
            total += _lookup_cc(cc, max_shift, tdoa, geometry.sample_rate, interp)
        scores[idx] = total

    best = int(np.argmax(scores))
    peak = float(scores[best])
    # Softmax-like peak sharpness against the mean of the steered response.
    centered = scores - float(np.mean(scores))
    denom = float(np.max(np.abs(centered))) + 1e-9
    confidence = float(np.clip(centered[best] / denom, 0.0, 1.0))
    # A flat map is untrustworthy even if argmax exists.
    if float(np.std(scores)) < 1e-4:
        confidence = 0.0
    return DirectionEstimate(
        azimuth_deg=round(float(azimuths[best]), 2),
        confidence=round(confidence, 4),
        available=True,
        reason="ok",
        method="srp-phat",
    )


def estimate_direction(
    multichannel: np.ndarray,
    geometry: Optional[ArrayGeometry] = None,
    sample_rate: int = 16000,
) -> DirectionEstimate:
    """Live-app entry point. Falls back to no direction for 1–2 channels."""
    audio = np.asarray(multichannel, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio.reshape(1, -1)
    if audio.ndim != 2:
        raise ValueError("audio must be 1-D mono or 2-D (n_mics, n_samples)")
    n_mics = int(audio.shape[0])
    if n_mics < MIN_CHANNELS_FOR_DIRECTION:
        return DirectionEstimate(
            azimuth_deg=None,
            confidence=0.0,
            available=False,
            reason=f"no_direction_{n_mics}_channel",
            method="none",
        )
    if geometry is None:
        geometry = circular_array(n_mics=n_mics, sample_rate=sample_rate)
    elif geometry.n_mics != n_mics:
        raise ValueError("geometry mic count does not match audio channels")
    return srp_phat(audio, geometry)


def azimuth_to_image_x(azimuth_deg: float, width: int) -> int:
    """Map frontal azimuth (-90 left .. +90 right) onto a camera column."""
    if width <= 1:
        raise ValueError("width must be > 1")
    clipped = max(-90.0, min(90.0, float(azimuth_deg)))
    x = (clipped + 90.0) / 180.0 * (width - 1)
    return int(round(x))
