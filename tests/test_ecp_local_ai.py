"""Deterministic unit tests for ecp/local_ai (Intent Router, Spatial Memory, Power Governor)."""

import unittest

from ecp.arbitration.kalman_belief import HazardBeliefState
from ecp.local_ai import (
    HeterogeneousPowerGovernor,
    IntentType,
    LocalVietnameseIntentRouter,
    SpatialWorldMemory,
)
from ecp.profiles import DirectionZone, ImpairmentProfile, MobilityState


class TestLocalAISystems(unittest.TestCase):
    def test_intent_router_routes_7_intents_and_abstains_on_gibberish(self) -> None:
        router = LocalVietnameseIntentRouter()
        cases = [
            ("hướng nào đi thẳng thoáng nhất", IntentType.NAVIGATE_PATH, None),
            ("đọc giúp biển hiệu trước mặt", IntentType.READ_TEXT_OCR, None),
            ("tìm giúp chai nước của tôi", IntentType.FIND_OBJECT, "bottle"),
            ("điện thoại tôi để đâu rồi", IntentType.FIND_OBJECT, "cell phone"),
            ("ai đang đứng trước mặt vậy", IntentType.WHO_IS_AHEAD, None),
            ("có tiếng còi xe nào không", IntentType.CHECK_SOUNDS, None),
            ("trước mặt tôi có gì", IntentType.SCENE_SUMMARY, None),
            ("cứu tôi với khẩn cấp", IntentType.EMERGENCY_SOS, None),
        ]
        for query, exp_intent, exp_slot in cases:
            res = router.route(query)
            self.assertFalse(res.abstained, f"Should not abstain on: {query}")
            self.assertEqual(res.intent, exp_intent)
            self.assertLess(res.latency_ms, 5.0)
            if exp_slot is not None:
                self.assertEqual(res.target_slot, exp_slot)

        noise = router.route("asdfghjkl qwerty zxcvb 998877")
        self.assertTrue(noise.abstained)
        self.assertEqual(noise.intent, IntentType.ABSTAIN)

    def test_spatial_world_memory_occluded_recall_expiry_and_hallucination_guard(self) -> None:
        mem = SpatialWorldMemory(memory_horizon_s=8.0)
        bottle = HazardBeliefState(
            track_id="bottle:right",
            category="bottle",
            direction=DirectionZone.RIGHT,
            clock_hour=2,
            z_m=1.1,
            dz_mps=0.0,
            sigma_z=0.12,
            sigma_dz=0.10,
            collision_prob=0.02,
            ttc_mean_s=None,
            age_frames=5,
        )
        mem.ingest_frame(
            now=10.0,
            beliefs=[bottle],
            safest_clock_hour=12,
            polar_clearance_m={10: 4.5, 11: 4.5, 12: 4.5, 1: 4.5, 2: 1.1},
        )
        # 5 seconds later without seeing bottle: still remembered with larger sigma_m
        mem.ingest_frame(
            now=15.0,
            beliefs=[],
            safest_clock_hour=12,
            polar_clearance_m={10: 4.5, 11: 4.5, 12: 4.5, 1: 4.5, 2: 4.5},
        )
        found = mem.find_entity("bottle", now=15.0)
        self.assertIsNotNone(found)
        assert found is not None
        ent, age = found
        self.assertAlmostEqual(age, 5.0, places=1)
        self.assertGreater(ent.sigma_m, 0.12)

        # Hallucination verifier accepts grounded numbers, rejects invented bearings/distances
        self.assertTrue(mem.verify_slm_response("Chai nước ở hướng 2 giờ, cách 1.1 mét.", now=15.0))
        self.assertFalse(mem.verify_slm_response("Chai nước ở hướng 7 giờ, cách 9.9 mét.", now=15.0))

        # After > 8.0s, entity expires
        mem.ingest_frame(now=19.0, beliefs=[], safest_clock_hour=12, polar_clearance_m={12: 4.5})
        self.assertIsNone(mem.find_entity("bottle", now=19.0))

    def test_power_governor_cuts_power_and_throttles_thermals(self) -> None:
        gov = HeterogeneousPowerGovernor()
        blind_walk = gov.allocate(ImpairmentProfile.BLIND, MobilityState.WALKING, is_gait_apex=False)
        self.assertGreater(blind_walk.power_saved_pct, 70.0)

        deaf_walk = gov.allocate(ImpairmentProfile.DEAF, MobilityState.WALKING)
        self.assertLess(deaf_walk.total_power_mw, 50.0)

        hot = gov.allocate(ImpairmentProfile.BLIND, MobilityState.WALKING, device_temp_c=39.5)
        self.assertTrue(hot.thermal_throttled)
        self.assertLess(hot.total_power_mw, blind_walk.total_power_mw)


if __name__ == "__main__":
    unittest.main()
