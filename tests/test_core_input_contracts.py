"""
Round-2 input-contract edge cases across ecp/: partial state updates, non-finite
readings and wrong-typed inputs.
"""

import math
import random
import unittest

from ecp.arbitration import SensorGovernor
from ecp.kinematics.one_euro import Point2DFilter
from ecp.profiles import ImpairmentProfile, MobilityState
from ecp.telemetry import PrivacySafeRingBuffer
from ecp.vision import check_camera_occlusion

BLIND = ImpairmentProfile.BLIND


class TestPoint2DFilterAtomic(unittest.TestCase):
    def test_bad_y_does_not_advance_x(self) -> None:
        p = Point2DFilter()
        ref = Point2DFilter()
        for i in range(5):
            t = i / 30.0
            p.filter(0.1 * i, 0.5, t)
            ref.filter(0.1 * i, 0.5, t)
        with self.assertRaises(ValueError):
            p.filter(0.9, float("nan"), 5 / 30.0)
        # The rejected sample must leave both axes untouched, so the next output matches
        # a filter that never saw it.
        self.assertEqual(p.filter(0.6, 0.5, 6 / 30.0), ref.filter(0.6, 0.5, 6 / 30.0))

    def test_bad_timestamp_rejected_before_any_axis_moves(self) -> None:
        p = Point2DFilter()
        p.filter(0.2, 0.2, 0.0)
        with self.assertRaises(ValueError):
            p.filter(0.3, 0.3, float("inf"))
        self.assertEqual(p.filter(0.2, 0.2, 1 / 30.0), (0.2, 0.2))


class TestOcclusionNonFinite(unittest.TestCase):
    def test_nan_luma_raises(self) -> None:
        # numpy's mean/std of an empty frame is NaN; that must not read as "lens clear".
        for mean, std in ((math.nan, 3.0), (5.0, math.nan), (math.inf, 1.0)):
            with self.assertRaises(ValueError):
                check_camera_occlusion(mean, std)


class TestRingBufferWindowContract(unittest.TestCase):
    def test_bad_window_rejected(self) -> None:
        for bad in (0.0, -1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                PrivacySafeRingBuffer(window_seconds=bad)

    def test_bad_max_frames_rejected(self) -> None:
        for bad in (0, -5):
            with self.assertRaises(ValueError):
                PrivacySafeRingBuffer(max_frames=bad)

    def test_horizon_holds_for_random_rates(self) -> None:
        rng = random.Random(11)
        for _ in range(50):
            buf = PrivacySafeRingBuffer(window_seconds=4.0)
            t = 0.0
            for _ in range(rng.randint(1, 600)):
                t += rng.uniform(0.001, 0.2)
                buf.append(t, {"x": 1})
            snap = buf.snapshot()
            self.assertTrue(snap)
            self.assertEqual(snap[-1]["timestamp"], t)
            self.assertGreaterEqual(snap[0]["timestamp"], t - 4.0)
            ts = [e["timestamp"] for e in snap]
            self.assertEqual(ts, sorted(ts))


class TestGovernorBatteryType(unittest.TestCase):
    def test_bool_battery_is_ignored_like_bool_thermal(self) -> None:
        gov = SensorGovernor()
        d = gov.decide(0.0, BLIND, MobilityState.WALKING, battery_pct=True)
        self.assertFalse(d.throttled)  # float(True) == 1.0 % would have throttled
        self.assertFalse(gov.throttle_active)


if __name__ == "__main__":
    unittest.main()
