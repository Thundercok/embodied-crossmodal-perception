"""
SensorGovernor (ECP-12): dwell-time hysteresis and battery/thermal throttling on top of
the stateless `recommended_sensor_schedule` lookup.
"""

import math
import unittest

from ecp.arbitration import SensorGovernor, recommended_sensor_schedule
from ecp.profiles import ImpairmentProfile, MobilityState

P = ImpairmentProfile
M = MobilityState


class TestDwellHysteresis(unittest.TestCase):
    def test_first_step_matches_stateless_lookup(self) -> None:
        for prof in P:
            for mob in M:
                gov = SensorGovernor()
                self.assertEqual(gov.step(0.0, prof, mob), recommended_sensor_schedule(prof, mob))

    def test_imu_flicker_does_not_flap_fps(self) -> None:
        gov = SensorGovernor(min_dwell_s=2.0)
        fps = []
        for i in range(6):
            mob = M.WALKING if i % 2 == 0 else M.STATIONARY
            fps.append(gov.step(i * 0.1, P.BLIND, mob)[1])
        self.assertEqual(fps, [15] * 6)
        # The stateless lookup flaps on the same input.
        flap = [recommended_sensor_schedule(P.BLIND, M.WALKING if i % 2 == 0 else M.STATIONARY)[1] for i in range(6)]
        self.assertEqual(flap, [15, 5, 15, 5, 15, 5])

    def test_deescalation_waits_for_dwell_then_applies(self) -> None:
        gov = SensorGovernor(min_dwell_s=2.0)
        self.assertEqual(gov.step(0.0, P.BLIND, M.WALKING), ("tier2_navigation", 15))
        self.assertEqual(gov.step(1.99, P.BLIND, M.STATIONARY), ("tier2_navigation", 15))
        self.assertEqual(gov.step(2.0, P.BLIND, M.STATIONARY), ("tier1_standby_watch", 5))

    def test_escalation_is_immediate(self) -> None:
        gov = SensorGovernor(min_dwell_s=10.0)
        self.assertEqual(gov.step(0.0, P.BLIND, M.STATIONARY), ("tier1_standby_watch", 5))
        self.assertEqual(gov.step(0.01, P.BLIND, M.WALKING), ("tier2_navigation", 15))
        self.assertEqual(gov.step(0.02, P.BLIND, M.STATIONARY, "read_text"), ("tier2_interactive", 24))

    def test_clock_regression_restarts_dwell(self) -> None:
        gov = SensorGovernor(min_dwell_s=2.0)
        gov.step(1000.0, P.BLIND, M.WALKING)
        # Clock jumps back: dwell restarts at t=5, so de-escalation needs t >= 7.
        self.assertEqual(gov.step(5.0, P.BLIND, M.STATIONARY)[1], 15)
        self.assertEqual(gov.step(6.9, P.BLIND, M.STATIONARY)[1], 15)
        self.assertEqual(gov.step(7.0, P.BLIND, M.STATIONARY)[1], 5)

    def test_non_finite_clock_rejected(self) -> None:
        gov = SensorGovernor()
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                gov.step(bad, P.BLIND, M.WALKING)

    def test_reset_forgets_state(self) -> None:
        gov = SensorGovernor(min_dwell_s=100.0)
        gov.step(0.0, P.BLIND, M.WALKING)
        gov.reset()
        self.assertIsNone(gov.current)
        self.assertEqual(gov.step(0.1, P.BLIND, M.STATIONARY), ("tier1_standby_watch", 5))

    def test_deterministic(self) -> None:
        seq = [(i * 0.3, M.WALKING if (i * 7) % 3 else M.STATIONARY, 50.0 - i * 3) for i in range(20)]
        runs = []
        for _ in range(2):
            gov = SensorGovernor()
            runs.append([gov.step(t, P.BLIND, m, battery_pct=b) for t, m, b in seq])
        self.assertEqual(runs[0], runs[1])


class TestBatteryThermal(unittest.TestCase):
    def test_low_battery_caps_navigation_fps_immediately(self) -> None:
        gov = SensorGovernor(min_dwell_s=60.0)
        self.assertEqual(gov.step(0.0, P.BLIND, M.WALKING, battery_pct=80.0), ("tier2_navigation", 15))
        d = gov.decide(0.1, P.BLIND, M.WALKING, battery_pct=14.0)
        self.assertEqual((d.tier, d.fps, d.throttled), ("tier2_navigation_throttled", 5, True))

    def test_battery_hysteresis_band(self) -> None:
        gov = SensorGovernor(low_battery_pct=15.0, battery_recover_pct=20.0)
        self.assertEqual(gov.step(0.0, P.BLIND, M.WALKING, battery_pct=14.9)[1], 5)
        # Inside the band: stays throttled.
        self.assertEqual(gov.step(1.0, P.BLIND, M.WALKING, battery_pct=17.0)[1], 5)
        self.assertEqual(gov.step(2.0, P.BLIND, M.WALKING, battery_pct=19.9)[1], 5)
        # Recovered (charging): escalation back to 15 fps is immediate.
        self.assertEqual(gov.step(2.1, P.BLIND, M.WALKING, battery_pct=20.0), ("tier2_navigation", 15))

    def test_thermal_severe_throttles_and_recovers_with_hysteresis(self) -> None:
        gov = SensorGovernor(hot_thermal_status=3, thermal_recover_status=1)
        self.assertEqual(gov.step(0.0, P.DEAF, M.CONVERSING, thermal_status=3), ("tier2_sign_tracking_throttled", 5))
        self.assertEqual(gov.step(1.0, P.DEAF, M.CONVERSING, thermal_status=2)[1], 5)
        self.assertEqual(gov.step(2.0, P.DEAF, M.CONVERSING, thermal_status=1), ("tier2_sign_tracking", 20))

    def test_interactive_request_is_never_throttled(self) -> None:
        gov = SensorGovernor()
        self.assertEqual(
            gov.step(0.0, P.BLIND, M.STATIONARY, "describe_scene", battery_pct=3.0, thermal_status=4),
            ("tier2_interactive", 24),
        )

    def test_zero_fps_tier_is_untouched_by_throttle(self) -> None:
        gov = SensorGovernor()
        d = gov.decide(0.0, P.DEAF, M.WALKING, battery_pct=1.0, thermal_status=6)
        self.assertEqual((d.tier, d.fps, d.throttled), ("tier0_audio_imu_only", 0, False))

    def test_unknown_readings_keep_previous_state(self) -> None:
        gov = SensorGovernor()
        gov.step(0.0, P.BLIND, M.WALKING, battery_pct=10.0)
        self.assertTrue(gov.throttle_active)
        for i, bad in enumerate((None, math.nan, math.inf, -5.0, 150.0, "abc")):
            self.assertEqual(gov.step(1.0 + i, P.BLIND, M.WALKING, battery_pct=bad)[1], 5, bad)
        gov2 = SensorGovernor()
        for i, bad in enumerate((None, math.nan, -1.0, -math.inf)):
            self.assertEqual(gov2.step(float(i), P.BLIND, M.WALKING, battery_pct=bad, thermal_status=bad), ("tier2_navigation", 15))
        self.assertFalse(gov2.throttle_active)

    def test_invalid_configuration_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SensorGovernor(min_dwell_s=-1.0)
        with self.assertRaises(ValueError):
            SensorGovernor(low_battery_pct=20.0, battery_recover_pct=10.0)
        with self.assertRaises(ValueError):
            SensorGovernor(hot_thermal_status=2, thermal_recover_status=2)


if __name__ == "__main__":
    unittest.main()
