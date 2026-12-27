"""
Range/TTC track fusion in `ObstacleTTCEstimator` (the repo's only "depth-track fusion":
projective range from a class-width prior fused with optical divergence; there is no
depth sensor input). Covers bbox validity, class flicker, stale/out-of-order frames,
frame saturation, units and determinism. Finding IDs refer to the notes (ECP-xx).
"""

import unittest

from ecp.profiles import DirectionZone
from ecp.vision import ObstacleTTCEstimator, classify_bearing

FPS = 30.0


def _centered(width: float, y1: float = 0.2, y2: float = 0.9):
    return (0.5 - width / 2.0, y1, 0.5 + width / 2.0, y2)


class TestUnitsAndBearing(unittest.TestCase):
    def test_distance_is_meters_and_clamped(self) -> None:
        far = ObstacleTTCEstimator().update(_centered(0.01), 0.0, "person")
        self.assertEqual(far.distance_m, 12.0)
        near = ObstacleTTCEstimator().update(_centered(0.99), 0.0, "pole")
        self.assertGreaterEqual(near.distance_m, 0.20)
        # 0.78 * 0.48 m / 0.20 = 1.872 m for a person box 20% of frame width
        mid = ObstacleTTCEstimator().update(_centered(0.20), 0.0, "person")
        self.assertAlmostEqual(mid.distance_m, 1.872, places=3)

    def test_unknown_category_uses_generic_obstacle_width(self) -> None:
        a = ObstacleTTCEstimator().update(_centered(0.2), 0.0, "obstacle")
        b = ObstacleTTCEstimator().update(_centered(0.2), 0.0, "trash_can")
        self.assertEqual(a.distance_m, b.distance_m)

    def test_bearing_boundaries(self) -> None:
        self.assertEqual(classify_bearing(0.3499), DirectionZone.LEFT)
        self.assertEqual(classify_bearing(0.35), DirectionZone.CENTER)
        self.assertEqual(classify_bearing(0.65), DirectionZone.CENTER)
        self.assertEqual(classify_bearing(0.6501), DirectionZone.RIGHT)

    def test_determinism(self) -> None:
        def run():
            est = ObstacleTTCEstimator()
            return [est.update(_centered(0.1 + 0.02 * i), i / FPS, "person") for i in range(20)]

        self.assertEqual(run(), run())


class TestTrackFusionBugs(unittest.TestCase):
    def test_stationary_box_with_class_flicker_is_not_imminent(self) -> None:
        """ECP-03: YOLO flicking car<->person on a static box faked a 0.6 s TTC."""
        est = ObstacleTTCEstimator()
        for i in range(30):
            cat = "car" if i % 2 == 0 else "person"
            kin = est.update((0.30, 0.3, 0.70, 0.9), i / FPS, cat)
            self.assertFalse(kin.is_imminent, f"frame {i}: {kin}")

    def test_vehicle_filling_frame_stays_imminent(self) -> None:
        """ECP-02: once a car is wider than the view, Z saturates at 1.365 m and the alarm drops."""
        est = ObstacleTTCEstimator()
        width = 0.2
        last = None
        for i in range(60):
            width = min(1.0, width * 1.08)
            last = est.update(_centered(width), i / FPS, "car")
        assert last is not None
        self.assertTrue(last.is_imminent, last)

    def test_out_of_order_frame_does_not_fake_approach(self) -> None:
        """ECP-04: a frame 0.05 s older than the last one hit dt=1 ms and produced ~5.7 m/s."""
        est = ObstacleTTCEstimator()
        for i in range(5):
            est.update((0.40, 0.3, 0.60, 0.9), i * 0.1, "person")
        kin = est.update((0.39, 0.3, 0.61, 0.9), 0.35, "person")
        self.assertFalse(kin.is_imminent, kin)

    def test_duplicate_timestamp_does_not_fake_approach(self) -> None:
        est = ObstacleTTCEstimator()
        est.update((0.40, 0.3, 0.60, 0.9), 1.0, "person")
        kin = est.update((0.38, 0.3, 0.62, 0.9), 1.0, "person")
        self.assertFalse(kin.is_imminent, kin)

    def test_reacquired_after_gap_starts_fresh_kinematics(self) -> None:
        """ECP-04: closing speed must not be differentiated across a 5 s track gap."""
        est = ObstacleTTCEstimator()
        for i in range(10):
            est.update((0.45, 0.3, 0.55, 0.9), i / FPS, "person")
        kin = est.update((0.30, 0.3, 0.70, 0.9), 5.0, "person")
        self.assertEqual(kin.approach_speed_mps, 0.0)
        self.assertEqual(kin.optical_divergence, 0.0)

    def test_inverted_bbox_is_rejected_not_reported_far(self) -> None:
        """ECP-13: (x2 < x1) was silently mapped to 12 m / not imminent."""
        with self.assertRaises(ValueError):
            ObstacleTTCEstimator().update((0.9, 0.9, 0.1, 0.1), 0.0, "person")

    def test_nan_bbox_is_rejected(self) -> None:
        """ECP-13: NaN width collapsed to 1 mm -> 12 m."""
        with self.assertRaises(ValueError):
            ObstacleTTCEstimator().update((float("nan"), 0.2, 0.6, 0.9), 0.0, "person")

    def test_out_of_frame_box_is_clipped_before_range(self) -> None:
        """ECP-13: (-0.5, 1.5) gave width 2.0; after clipping it is a frame-saturating box."""
        kin = ObstacleTTCEstimator().update((-0.5, 0.0, 1.5, 1.0), 0.0, "person")
        self.assertTrue(kin.is_imminent)
        self.assertEqual(kin.direction, DirectionZone.CENTER)


class TestBehaviourThatIsFine(unittest.TestCase):
    def test_static_box_without_flicker_is_quiet(self) -> None:
        est = ObstacleTTCEstimator()
        for i in range(60):
            kin = est.update((0.40, 0.3, 0.60, 0.9), i / FPS, "person")
        self.assertIsNone(kin.ttc_s)
        self.assertFalse(kin.is_imminent)

    def test_receding_object_has_no_ttc(self) -> None:
        est = ObstacleTTCEstimator()
        for i in range(20):
            kin = est.update(_centered(0.40 * (0.97 ** i)), i / FPS, "person")
        self.assertIsNone(kin.ttc_s)


if __name__ == "__main__":
    unittest.main()
