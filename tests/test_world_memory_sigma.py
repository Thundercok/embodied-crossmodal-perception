import unittest

from ecp.arbitration.kalman_belief import HazardBeliefState
from ecp.local_ai.scene_graph import SpatialWorldMemory
from ecp.profiles import DirectionZone


class TestWorldMemorySigma(unittest.TestCase):
    @staticmethod
    def _sigma_after_unseen(fps: float, unseen_s: float = 2.0) -> float:
        memory = SpatialWorldMemory()
        seen = HazardBeliefState("bottle:center", "bottle", DirectionZone.CENTER, 12, 1.0, 0.0, 0.1, 0.1, 0.02, None, 3)
        memory.ingest_frame(0.0, [seen], 12, {})
        frames = int(round(unseen_s * fps))
        for i in range(1, frames + 1):
            memory.ingest_frame(i / fps, [], 12, {})
        return memory.find_entity("bottle", unseen_s)[0].sigma_m

    def test_sigma_grows_with_time_unseen_not_with_frame_count(self):
        slow = self._sigma_after_unseen(5.0)
        fast = self._sigma_after_unseen(30.0)
        self.assertAlmostEqual(slow, 0.1 + 0.22 * 2.0, places=3)
        self.assertAlmostEqual(fast, slow, places=3)


if __name__ == "__main__":
    unittest.main()
