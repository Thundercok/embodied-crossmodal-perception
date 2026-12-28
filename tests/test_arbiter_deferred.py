"""
ECP-17: alerts blocked by a higher-priority alert that is still playing are queued and
re-offered by `AlertArbiter.next_deferred`, not silently dropped.
"""

import unittest

from ecp.arbitration import AlertArbiter
from ecp.profiles import AlertPriority, DirectionZone, ImpairmentProfile, PerceptionEvent

DEAF = ImpairmentProfile.DEAF


def _ev(
    category: str,
    t: float,
    priority: AlertPriority,
    conf: float = 0.9,
    direction: DirectionZone = DirectionZone.CENTER,
) -> PerceptionEvent:
    return PerceptionEvent(
        category=category,
        direction=direction,
        confidence=conf,
        timestamp=t,
        priority=priority,
    )


class TestDeferredAlerts(unittest.TestCase):
    def test_doorbell_during_hazard_is_queued_then_delivered(self) -> None:
        arb = AlertArbiter()
        self.assertIsNotNone(arb.evaluate(_ev("pole", 0.0, AlertPriority.COLLISION_HAZARD), DEAF, 1.4))
        self.assertIsNone(arb.evaluate(_ev("doorbell", 0.5, AlertPriority.ENV_SOUND_ALERT), DEAF))
        self.assertEqual([e.category for e in arb.deferred], ["doorbell"])
        # Still playing the hazard: nothing is re-offered yet.
        self.assertIsNone(arb.next_deferred(1.0, DEAF))
        replay = arb.next_deferred(1.4, DEAF)
        self.assertIsNotNone(replay)
        assert replay is not None
        self.assertEqual(replay.event.category, "doorbell")
        self.assertEqual(replay.event.timestamp, 1.4)
        self.assertEqual(arb.deferred, [])

    def test_low_priority_chatter_is_still_dropped(self) -> None:
        arb = AlertArbiter()
        arb.evaluate(_ev("pole", 0.0, AlertPriority.COLLISION_HAZARD), DEAF)
        self.assertIsNone(arb.evaluate(_ev("sign_text", 0.5, AlertPriority.SCENE_AND_OCR), DEAF))
        self.assertIsNone(arb.evaluate(_ev("chat", 0.6, AlertPriority.CONVERSATION), DEAF))
        self.assertEqual(arb.deferred, [])

    def test_highest_priority_first_then_oldest(self) -> None:
        arb = AlertArbiter()
        arb.evaluate(_ev("help", 0.0, AlertPriority.SOS_EMERGENCY), DEAF, 2.0)
        arb.evaluate(_ev("doorbell", 0.2, AlertPriority.ENV_SOUND_ALERT), DEAF)
        arb.evaluate(_ev("horn", 0.3, AlertPriority.ENV_SOUND_ALERT), DEAF)
        arb.evaluate(_ev("stairs", 0.4, AlertPriority.COLLISION_HAZARD), DEAF)
        order = []
        t = 2.0
        while True:
            d = arb.next_deferred(t, DEAF, 1.0)
            if d is None:
                break
            order.append(d.event.category)
            t += 1.0
        self.assertEqual(order, ["stairs", "doorbell", "horn"])

    def test_stale_entries_expire(self) -> None:
        arb = AlertArbiter(deferred_max_age_s=3.0)
        arb.evaluate(_ev("pole", 0.0, AlertPriority.COLLISION_HAZARD), DEAF, 1.0)
        arb.evaluate(_ev("doorbell", 0.5, AlertPriority.ENV_SOUND_ALERT), DEAF)
        self.assertIsNone(arb.next_deferred(3.6, DEAF))
        self.assertEqual(arb.deferred, [])

    def test_queue_is_bounded(self) -> None:
        arb = AlertArbiter(deferred_capacity=4)
        arb.evaluate(_ev("pole", 0.0, AlertPriority.COLLISION_HAZARD), DEAF, 10.0)
        for i in range(50):
            arb.evaluate(_ev(f"sound{i}", 0.1 + i * 0.01, AlertPriority.ENV_SOUND_ALERT), DEAF)
        self.assertEqual(len(arb.deferred), 4)
        self.assertEqual(arb.deferred[-1].category, "sound49")

    def test_replay_respects_cooldown(self) -> None:
        arb = AlertArbiter(hazard_cooldown_s=2.5)
        arb.evaluate(_ev("doorbell", 0.0, AlertPriority.ENV_SOUND_ALERT), DEAF, 0.2)
        arb.evaluate(_ev("pole", 0.3, AlertPriority.COLLISION_HAZARD), DEAF, 1.0)
        arb.evaluate(_ev("doorbell", 0.5, AlertPriority.ENV_SOUND_ALERT), DEAF)
        # Doorbell already announced at t=0; replay at t=1.3 is inside its cooldown.
        self.assertIsNone(arb.next_deferred(1.3, DEAF))

    def test_reset_and_clock_regression_clear_queue(self) -> None:
        arb = AlertArbiter()
        arb.evaluate(_ev("pole", 100.0, AlertPriority.COLLISION_HAZARD), DEAF)
        arb.evaluate(_ev("doorbell", 100.5, AlertPriority.ENV_SOUND_ALERT), DEAF)
        self.assertEqual(len(arb.deferred), 1)
        arb.evaluate(_ev("chat", 1.0, AlertPriority.CONVERSATION), DEAF)
        self.assertEqual(arb.deferred, [])
        arb.evaluate(_ev("pole", 2.0, AlertPriority.COLLISION_HAZARD), DEAF)
        arb.evaluate(_ev("doorbell", 2.5, AlertPriority.ENV_SOUND_ALERT), DEAF)
        arb.reset()
        self.assertEqual(arb.deferred, [])



class TestDeferredEviction(unittest.TestCase):
    def test_flood_of_lower_priority_does_not_evict_hazard(self) -> None:
        arb = AlertArbiter(deferred_capacity=4)
        arb.evaluate(_ev("sos", 0.0, AlertPriority.SOS_EMERGENCY), DEAF, 5.0)
        arb.evaluate(_ev("pole", 0.1, AlertPriority.COLLISION_HAZARD), DEAF)
        for i in range(20):
            arb.evaluate(_ev(f"sound{i}", 0.2 + i * 0.01, AlertPriority.ENV_SOUND_ALERT), DEAF)
        cats = [e.category for e in arb.deferred]
        self.assertEqual(len(cats), 4)
        self.assertIn("pole", cats)
        replay = arb.next_deferred(5.0, DEAF)
        assert replay is not None
        self.assertEqual(replay.event.category, "pole")

    def test_repeats_of_one_alert_take_one_slot(self) -> None:
        arb = AlertArbiter(deferred_capacity=3)
        arb.evaluate(_ev("pole", 0.0, AlertPriority.COLLISION_HAZARD), DEAF, 5.0)
        arb.evaluate(_ev("doorbell", 0.1, AlertPriority.ENV_SOUND_ALERT), DEAF)
        arb.evaluate(_ev("siren", 0.2, AlertPriority.ENV_SOUND_ALERT), DEAF)
        for i in range(30):  # detector re-fires the horn every frame
            arb.evaluate(_ev("horn", 0.3 + i / 30.0, AlertPriority.ENV_SOUND_ALERT), DEAF)
        cats = [e.category for e in arb.deferred]
        self.assertEqual(sorted(cats), ["doorbell", "horn", "siren"])
        horn = [e for e in arb.deferred if e.category == "horn"][0]
        self.assertAlmostEqual(horn.timestamp, 0.3 + 29 / 30.0)

    def test_same_category_other_direction_is_separate(self) -> None:
        arb = AlertArbiter()
        arb.evaluate(_ev("pole", 0.0, AlertPriority.SOS_EMERGENCY), DEAF, 5.0)
        arb.evaluate(_ev("car", 0.1, AlertPriority.COLLISION_HAZARD, direction=DirectionZone.LEFT), DEAF)
        arb.evaluate(_ev("car", 0.2, AlertPriority.COLLISION_HAZARD, direction=DirectionZone.RIGHT), DEAF)
        self.assertEqual(len(arb.deferred), 2)


if __name__ == "__main__":
    unittest.main()
