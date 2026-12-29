import math
import unittest

from ecp.arbitration.kalman_belief import KalmanHazardTrack, MultiHazardBeliefTracker
from ecp.profiles import DirectionZone


class TestKalmanNonFinite(unittest.TestCase):
    def test_nan_range_is_rejected_and_track_is_unchanged(self):
        tracker = MultiHazardBeliefTracker()
        tracker.update_detection("car", DirectionZone.CENTER, 12, 5.0, 0.0)
        with self.assertRaises(ValueError):
            tracker.update_detection("car", DirectionZone.CENTER, 12, float("nan"), 0.033)
        state = tracker.update_detection("car", DirectionZone.CENTER, 12, 5.0, 0.066)
        self.assertTrue(math.isfinite(state.dz_mps))
        self.assertGreater(state.z_m, 4.0)
        self.assertLess(state.collision_prob, 0.5)

    def test_nan_range_rate_and_timestamp_are_rejected(self):
        trk = KalmanHazardTrack("car:center", "car", DirectionZone.CENTER, 12, 5.0, 0.0)
        with self.assertRaises(ValueError):
            trk.update(5.0, 0.033, dz_obs=float("inf"))
        with self.assertRaises(ValueError):
            trk.update(5.0, float("nan"))
        with self.assertRaises(ValueError):
            KalmanHazardTrack("car:center", "car", DirectionZone.CENTER, 12, float("nan"), 0.0)
        self.assertEqual(trk.snapshot().z_m, 5.0)


if __name__ == "__main__":
    unittest.main()
