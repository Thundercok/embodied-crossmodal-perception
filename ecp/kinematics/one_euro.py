"""
Adaptive 1-Euro Filter for chest-mounted camera anti-shake stabilization.
Reference: Casiez et al., CHI 2012 ("1€ Filter: A Simple Speed-based Low-pass Filter").

Damps walking torso sway at low speeds while keeping near-zero phase lag when an
obstacle rushes toward the user or hands execute fast sign transitions.
"""

import math
from typing import Optional, Tuple


class _LowPass:
    __slots__ = ("_last",)

    def __init__(self) -> None:
        self._last: Optional[float] = None

    @property
    def last(self) -> Optional[float]:
        return self._last

    def apply(self, value: float, alpha: float) -> float:
        if self._last is None:
            self._last = value
            return value
        out = alpha * value + (1.0 - alpha) * self._last
        self._last = out
        return out

    def reset(self) -> None:
        self._last = None


class OneEuroFilter:
    """Speed-adaptive first-order low-pass filter."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0:
            raise ValueError("Cutoff frequencies must be strictly positive.")
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x = _LowPass()
        self._dx = _LowPass()
        self._last_time: Optional[float] = None

    @staticmethod
    def _alpha(cutoff_hz: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff_hz)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, value: float, timestamp: float) -> float:
        """
        Filters one sample. A non-finite value or timestamp raises ValueError and leaves
        the state untouched (one NaN landmark would otherwise turn every later output
        into NaN). A timestamp earlier than the previous one restarts the filter at this
        sample instead of differentiating across the clock jump.
        """
        if not (math.isfinite(value) and math.isfinite(timestamp)):
            raise ValueError(f"Non-finite sample: value={value!r}, timestamp={timestamp!r}")
        if self._last_time is not None and timestamp < self._last_time:
            self.reset()
        if self._last_time is None:
            self._last_time = timestamp
            return self._x.apply(value, 1.0)

        dt = max(1e-4, timestamp - self._last_time)
        self._last_time = timestamp

        prev = self._x.last if self._x.last is not None else value
        dx = (value - prev) / dt
        edx = self._dx.apply(dx, self._alpha(self.d_cutoff, dt))

        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self._x.apply(value, self._alpha(cutoff, dt))

    def reset(self) -> None:
        self._x.reset()
        self._dx.reset()
        self._last_time = None


class Point2DFilter:
    """Synchronized 2D (x, y) 1-Euro filter for MediaPipe keypoints and box centers."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.008) -> None:
        self._fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)

    def filter(self, x: float, y: float, timestamp: float) -> Tuple[float, float]:
        # Validate the whole sample first: if y were rejected after x was filtered, the
        # two axes would drift apart in time and state.
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(timestamp)):
            raise ValueError(f"Non-finite sample: x={x!r}, y={y!r}, timestamp={timestamp!r}")
        return self._fx.filter(x, timestamp), self._fy.filter(y, timestamp)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
