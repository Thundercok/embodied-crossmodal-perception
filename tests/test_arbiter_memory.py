"""
Time-based alert memory of `AlertArbiter` (the repo's only time-expiring memory of
"what was already announced where"): cooldown expiry boundaries on an injected clock,
re-acquisition, clock regression, priority escalation, NaN inputs and map growth.

Finding IDs refer to notes/embodied-crossmodal-perception.md (ECP-xx).
"""

import unittest

from ecp.arbitration import AlertArbiter
from ecp.profiles import AlertPriority, DirectionZone, ImpairmentProfile, PerceptionEvent

BLIND = ImpairmentProfile.BLIND


def _ev(
    category: str,
    t: float,
    priority: AlertPriority = AlertPriority.COLLISION_HAZARD,
    ttc: "float | None" = None,
    conf: float = 0.9,
    direction: DirectionZone = DirectionZone.CENTER,
) -> PerceptionEvent:
    return PerceptionEvent(
        category=category,
        direction=direction,
        confidence=conf,
        timestamp=t,
        ttc_s=ttc,
        priority=priority,
    )


class TestCooldownExpiryBoundaries(unittest.TestCase):
    def test_hazard_cooldown_expires_exactly_at_boundary(self) -> None:
        arb = AlertArbiter(hazard_cooldown_s=2.5)
        self.assertIsNotNone(arb.evaluate(_ev("pole", 0.0, ttc=2.0), BLIND))
        self.assertIsNone(arb.evaluate(_ev("pole", 2.4999, ttc=2.0), BLIND))
        # Boundary is exclusive on suppression: (now - prev) == cooldown fires again.
        self.assertIsNotNone(arb.evaluate(_ev("pole", 2.5, ttc=2.0), BLIND))

    def test_info_cooldown_uses_longer_window(self) -> None:
        arb = AlertArbiter(info_cooldown_s=5.0)
        ocr = AlertPriority.SCENE_AND_OCR
        self.assertIsNotNone(arb.evaluate(_ev("ocr_text", 0.0, ocr), BLIND, utterance_duration_s=0.1))
        self.assertIsNone(arb.evaluate(_ev("ocr_text", 4.9, ocr), BLIND))
        self.assertIsNotNone(arb.evaluate(_ev("ocr_text", 5.0, ocr), BLIND))

    def test_same_category_other_direction_is_independent(self) -> None:
        arb = AlertArbiter()
        self.assertIsNotNone(arb.evaluate(_ev("car", 0.0, ttc=2.0), BLIND, utterance_duration_s=0.0))
        left = _ev("car", 0.1, ttc=2.0, direction=DirectionZone.LEFT)
        self.assertIsNotNone(arb.evaluate(left, BLIND))

    def test_reacquired_track_after_expiry_fires_again(self) -> None:
        arb = AlertArbiter(hazard_cooldown_s=2.5)
        self.assertIsNotNone(arb.evaluate(_ev("person", 10.0, ttc=2.2), BLIND))
        # Track lost, then the same (category, direction) re-appears after the window.
        self.assertIsNotNone(arb.evaluate(_ev("person", 13.0, ttc=2.2), BLIND))

    def test_sos_bypasses_cooldown_and_confidence(self) -> None:
        arb = AlertArbiter()
        sos = AlertPriority.SOS_EMERGENCY
        self.assertIsNotNone(arb.evaluate(_ev("sos", 1.0, sos, conf=0.0), BLIND))
        self.assertIsNotNone(arb.evaluate(_ev("sos", 1.0, sos, conf=0.0), BLIND))

    def test_confidence_threshold_edge(self) -> None:
        arb = AlertArbiter(min_confidence=0.5)
        self.assertIsNone(arb.evaluate(_ev("pole", 0.0, conf=0.4999), BLIND))
        self.assertIsNotNone(arb.evaluate(_ev("pole", 0.0, conf=0.5), BLIND))


class TestTtcBreakthroughEdges(unittest.TestCase):
    def test_ttc_exactly_1_2_does_not_break_through(self) -> None:
        arb = AlertArbiter()
        arb.evaluate(_ev("car", 0.0, ttc=3.0), BLIND, utterance_duration_s=0.0)
        self.assertIsNone(arb.evaluate(_ev("car", 0.5, ttc=1.2), BLIND))

    def test_ttc_exactly_55_percent_breaks_through(self) -> None:
        arb = AlertArbiter()
        arb.evaluate(_ev("car", 0.0, ttc=2.0), BLIND, utterance_duration_s=0.0)
        self.assertIsNotNone(arb.evaluate(_ev("car", 0.5, ttc=0.55 * 2.0), BLIND))

    def test_ttc_drop_not_steep_enough_is_suppressed(self) -> None:
        arb = AlertArbiter()
        arb.evaluate(_ev("car", 0.0, ttc=2.0), BLIND, utterance_duration_s=0.0)
        self.assertIsNone(arb.evaluate(_ev("car", 0.5, ttc=1.15), BLIND))


class TestMemoryBugs(unittest.TestCase):
    def test_info_mention_does_not_mask_collision_hazard(self) -> None:
        """ECP-01: same (category, direction) narrated as scene info, then a real hazard."""
        arb = AlertArbiter()
        info = _ev("obstacle", 0.0, AlertPriority.SCENE_AND_OCR)
        self.assertIsNotNone(arb.evaluate(info, BLIND))
        hazard = _ev("obstacle", 1.6, AlertPriority.COLLISION_HAZARD, ttc=2.0)
        self.assertIsNotNone(
            arb.evaluate(hazard, BLIND),
            "collision hazard suppressed by the cooldown of an earlier informational mention",
        )

    def test_nan_confidence_is_rejected(self) -> None:
        """ECP-05: `nan < min_confidence` is False, so NaN passed the gate."""
        arb = AlertArbiter()
        self.assertIsNone(arb.evaluate(_ev("pole", 0.0, ttc=2.0, conf=float("nan")), BLIND))

    def test_clock_regression_does_not_mute_hazards(self) -> None:
        """ECP-06: timestamps from a reset/mixed clock must not suppress hazards for the whole gap."""
        arb = AlertArbiter()
        self.assertIsNotNone(arb.evaluate(_ev("stairs", 1000.0, ttc=2.0), BLIND))
        self.assertIsNotNone(arb.evaluate(_ev("stairs", 5.0, ttc=2.0), BLIND))

    def test_small_reordering_is_still_deduplicated(self) -> None:
        arb = AlertArbiter()
        self.assertIsNotNone(arb.evaluate(_ev("stairs", 10.0, ttc=2.0), BLIND))
        self.assertIsNone(arb.evaluate(_ev("stairs", 9.9, ttc=2.0), BLIND))

    def test_nan_ttc_does_not_poison_future_breakthrough(self) -> None:
        arb = AlertArbiter()
        arb.evaluate(_ev("car", 0.0, ttc=float("nan")), BLIND, utterance_duration_s=0.0)
        self.assertIsNotNone(arb.evaluate(_ev("car", 0.5, ttc=0.9), BLIND))

    def test_cooldown_map_is_bounded_for_open_ended_categories(self) -> None:
        """ECP-15: per-key memory grows without bound if categories carry labels."""
        arb = AlertArbiter()
        for i in range(2000):
            arb.evaluate(
                _ev(f"familiar_face:{i}", float(i) * 10.0, AlertPriority.SCENE_AND_OCR), BLIND
            )
        self.assertLessEqual(len(arb._last_fired_at), 512)

    def test_determinism_same_sequence_same_decisions(self) -> None:
        seq = [
            _ev("car", 0.0, ttc=2.4),
            _ev("car", 0.4, ttc=2.0),
            _ev("ocr_text", 0.5, AlertPriority.SCENE_AND_OCR),
            _ev("car", 1.0, ttc=1.0),
            _ev("car", 3.6, ttc=2.0),
        ]

        def run() -> list:
            arb = AlertArbiter()
            out = []
            for e in seq:
                r = arb.evaluate(e, BLIND)
                out.append(None if r is None else (r.sequence_id, r.modality, r.preempts_current))
            return out

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
