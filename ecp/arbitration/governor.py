"""
Stateful sensor governor around `recommended_sensor_schedule`.

`recommended_sensor_schedule(profile, mobility, intent)` is a pure lookup: it has no
memory, so a mobility classifier that flickers between WALKING and STATIONARY makes
the camera FPS flap every frame, and it has no battery or thermal input. The governor
adds three things on top of it without changing the lookup:

1. Dwell-time hysteresis: a change to a *higher* FPS (more sensing) is applied at once;
   a change to a lower or equal FPS waits until the current tier has been held for
   `min_dwell_s`.
2. Battery / thermal throttling: below `low_battery_pct`, or at or above
   `hot_thermal_status` (Android `PowerManager.THERMAL_STATUS_*`, 3 = SEVERE), the FPS
   is capped at `throttled_fps_cap` for every tier except an explicit interactive voice
   request. Each input has its own hysteresis band so the throttle does not toggle on
   a noisy reading.
3. Input hygiene: a non-finite clock raises `ValueError`; an unknown (None/NaN/negative)
   battery or thermal reading keeps the previous throttle state; a clock that goes
   backwards restarts the dwell timer instead of freezing the governor.

Pure Python, no dependencies, deterministic for a given input sequence.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from ecp.arbitration.fusion import recommended_sensor_schedule
from ecp.profiles import ImpairmentProfile, MobilityState

INTERACTIVE_TIER = "tier2_interactive"
THROTTLED_SUFFIX = "_throttled"


@dataclass(frozen=True)
class GovernorDecision:
    tier: str
    fps: int
    throttled: bool
    changed: bool


class SensorGovernor:
    """Dwell-time + battery/thermal governor over the 3-tier sensor schedule."""

    def __init__(
        self,
        min_dwell_s: float = 2.0,
        low_battery_pct: float = 15.0,
        battery_recover_pct: float = 20.0,
        hot_thermal_status: int = 3,
        thermal_recover_status: int = 1,
        throttled_fps_cap: int = 5,
    ) -> None:
        if min_dwell_s < 0 or not math.isfinite(min_dwell_s):
            raise ValueError("min_dwell_s must be a finite value >= 0")
        if battery_recover_pct < low_battery_pct:
            raise ValueError("battery_recover_pct must be >= low_battery_pct")
        if thermal_recover_status >= hot_thermal_status:
            raise ValueError("thermal_recover_status must be < hot_thermal_status")
        if throttled_fps_cap < 0:
            raise ValueError("throttled_fps_cap must be >= 0")
        self.min_dwell_s = min_dwell_s
        self.low_battery_pct = low_battery_pct
        self.battery_recover_pct = battery_recover_pct
        self.hot_thermal_status = hot_thermal_status
        self.thermal_recover_status = thermal_recover_status
        self.throttled_fps_cap = throttled_fps_cap
        self.reset()

    def reset(self) -> None:
        self._current: Optional[Tuple[str, int]] = None
        self._since: float = float("-inf")
        self._last_now: Optional[float] = None
        self._battery_low: bool = False
        self._thermal_hot: bool = False

    @property
    def current(self) -> Optional[Tuple[str, int]]:
        return self._current

    @property
    def throttle_active(self) -> bool:
        return self._battery_low or self._thermal_hot

    def _update_battery(self, battery_pct: Optional[float]) -> None:
        if battery_pct is None or isinstance(battery_pct, bool):
            return
        try:
            b = float(battery_pct)
        except (TypeError, ValueError):
            return
        if not math.isfinite(b) or b < 0.0 or b > 100.0:
            return  # unknown reading: keep the previous state
        if self._battery_low:
            if b >= self.battery_recover_pct:
                self._battery_low = False
        elif b < self.low_battery_pct:
            self._battery_low = True

    def _update_thermal(self, thermal_status: Optional[int]) -> None:
        if thermal_status is None or isinstance(thermal_status, bool):
            return
        try:
            t = float(thermal_status)
        except (TypeError, ValueError):
            return
        if not math.isfinite(t) or t < 0:
            return
        if self._thermal_hot:
            if t <= self.thermal_recover_status:
                self._thermal_hot = False
        elif t >= self.hot_thermal_status:
            self._thermal_hot = True

    def _target(
        self,
        profile: ImpairmentProfile,
        mobility: MobilityState,
        explicit_voice_intent: str,
    ) -> Tuple[Tuple[str, int], bool]:
        tier, fps = recommended_sensor_schedule(profile, mobility, explicit_voice_intent)
        if tier != INTERACTIVE_TIER and self.throttle_active and fps > self.throttled_fps_cap:
            return (tier + THROTTLED_SUFFIX, self.throttled_fps_cap), True
        return (tier, fps), False

    def decide(
        self,
        now: float,
        profile: ImpairmentProfile,
        mobility: MobilityState,
        explicit_voice_intent: str = "",
        battery_pct: Optional[float] = None,
        thermal_status: Optional[int] = None,
    ) -> GovernorDecision:
        now_f = float(now)
        if not math.isfinite(now_f):
            raise ValueError(f"non-finite governor timestamp: {now!r}")
        if self._last_now is not None and now_f < self._last_now:
            # Clock went backwards: restart the dwell timer from the new clock.
            self._since = now_f
        self._last_now = now_f

        self._update_battery(battery_pct)
        self._update_thermal(thermal_status)
        want, throttled = self._target(profile, mobility, explicit_voice_intent)

        changed = False
        if self._current is None:
            self._current, self._since, changed = want, now_f, True
        elif want != self._current:
            escalate = want[1] > self._current[1]
            dwell_done = (now_f - self._since) >= self.min_dwell_s
            # A throttle that newly applies lowers FPS for safety of the device; it
            # must not wait out the dwell, otherwise a SEVERE thermal state persists.
            newly_throttled = throttled and not self._current[0].endswith(THROTTLED_SUFFIX)
            if escalate or dwell_done or newly_throttled:
                self._current, self._since, changed = want, now_f, True

        tier, fps = self._current
        return GovernorDecision(
            tier=tier,
            fps=fps,
            throttled=tier.endswith(THROTTLED_SUFFIX),
            changed=changed,
        )

    def step(
        self,
        now: float,
        profile: ImpairmentProfile,
        mobility: MobilityState,
        explicit_voice_intent: str = "",
        battery_pct: Optional[float] = None,
        thermal_status: Optional[int] = None,
    ) -> Tuple[str, int]:
        """Same `(tier_name, target_camera_fps)` shape as `recommended_sensor_schedule`."""
        d = self.decide(now, profile, mobility, explicit_voice_intent, battery_pct, thermal_status)
        return (d.tier, d.fps)
