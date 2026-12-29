"""Unit tests verifying core mathematical, routing, privacy, and evaluation invariants."""

import math
import unittest

from ecp.arbitration import AlertArbiter, fuse_posteriors, recommended_sensor_schedule
from ecp.eval import GroundTruthWindow, PredictedTrigger, evaluate_event_stream
from ecp.kinematics import OneEuroFilter
from ecp.profiles import (
    AlertPriority,
    DirectionZone,
    ImpairmentProfile,
    MobilityState,
    OutputModality,
    PerceptionEvent,
    allowed_modalities,
)
from ecp.telemetry import PrivacySafeRingBuffer, PrivacyViolationError
from ecp.vision import ObstacleTTCEstimator, check_camera_occlusion
from server.app import SceneQueryRequest, build_vietnamese_system_prompt, validate_scene_request


class TestProfilesAndArbitration(unittest.TestCase):
    def test_blind_deaf_routes_strictly_to_haptic_code(self) -> None:
        self.assertEqual(
            allowed_modalities(ImpairmentProfile.BLIND_DEAF),
            frozenset({OutputModality.HAPTIC_CODE}),
        )
        arbiter = AlertArbiter()
        ev = PerceptionEvent(
            category="obstacle",
            direction=DirectionZone.CENTER,
            confidence=0.92,
            timestamp=10.0,
            distance_m=1.1,
            ttc_s=1.4,
            priority=AlertPriority.COLLISION_HAZARD,
        )
        alert = arbiter.evaluate(ev, ImpairmentProfile.BLIND_DEAF)
        self.assertIsNotNone(alert)
        assert alert is not None
        self.assertEqual(alert.modality, OutputModality.HAPTIC_CODE)
        self.assertFalse(alert.companion_haptic)

    def test_anti_repeat_suppresses_duplicate_but_allows_acute_ttc_escalation(self) -> None:
        arbiter = AlertArbiter(hazard_cooldown_s=3.0)
        first = PerceptionEvent(
            category="motorcycle",
            direction=DirectionZone.CENTER,
            confidence=0.88,
            timestamp=1.0,
            ttc_s=2.4,
            priority=AlertPriority.COLLISION_HAZARD,
        )
        duplicate = PerceptionEvent(
            category="motorcycle",
            direction=DirectionZone.CENTER,
            confidence=0.90,
            timestamp=1.6,
            ttc_s=2.1,
            priority=AlertPriority.COLLISION_HAZARD,
        )
        escalated = PerceptionEvent(
            category="motorcycle",
            direction=DirectionZone.CENTER,
            confidence=0.95,
            timestamp=2.0,
            ttc_s=0.9,
            priority=AlertPriority.COLLISION_HAZARD,
        )

        self.assertIsNotNone(arbiter.evaluate(first, ImpairmentProfile.BLIND))
        self.assertIsNone(arbiter.evaluate(duplicate, ImpairmentProfile.BLIND))
        urgent = arbiter.evaluate(escalated, ImpairmentProfile.BLIND)
        self.assertIsNotNone(urgent)

    def test_hazard_preempts_ongoing_scene_narration(self) -> None:
        arbiter = AlertArbiter()
        ocr_ev = PerceptionEvent(
            category="ocr_text",
            direction=DirectionZone.CENTER,
            confidence=0.85,
            timestamp=5.0,
            priority=AlertPriority.SCENE_AND_OCR,
            text_payload="Trạm xe buýt Bến Thành",
        )
        stairs_ev = PerceptionEvent(
            category="stairs",
            direction=DirectionZone.CENTER,
            confidence=0.91,
            timestamp=5.3,
            ttc_s=1.5,
            priority=AlertPriority.COLLISION_HAZARD,
        )
        first = arbiter.evaluate(ocr_ev, ImpairmentProfile.BLIND, utterance_duration_s=3.0)
        self.assertIsNotNone(first)
        second = arbiter.evaluate(stairs_ev, ImpairmentProfile.BLIND)
        self.assertIsNotNone(second)
        assert second is not None
        self.assertTrue(second.preempts_current)
        self.assertTrue(second.companion_haptic)

    def test_bayesian_context_fusion_suppresses_walking_ocr_misfires(self) -> None:
        raw = {"obstacle": 0.45, "ocr_text": 0.45, "idle": 0.10}
        fused = fuse_posteriors(raw, ImpairmentProfile.BLIND, MobilityState.WALKING)
        self.assertGreater(fused["obstacle"], 4.0 * fused["ocr_text"])
        self.assertAlmostEqual(sum(fused.values()), 1.0, places=6)

    def test_battery_sensor_schedule_shuts_off_camera_for_deaf_idle(self) -> None:
        tier, fps = recommended_sensor_schedule(ImpairmentProfile.DEAF, MobilityState.WALKING)
        self.assertEqual(tier, "tier0_audio_imu_only")
        self.assertEqual(fps, 0)
        nav_tier, nav_fps = recommended_sensor_schedule(ImpairmentProfile.BLIND, MobilityState.WALKING)
        self.assertEqual(nav_tier, "tier2_navigation")
        self.assertGreater(nav_fps, 0)


class TestVisionFeatures(unittest.TestCase):
    def test_one_euro_damps_jitter_and_tracks_step(self) -> None:
        adaptive = OneEuroFilter(min_cutoff=0.8, beta=0.2)
        static_lp = OneEuroFilter(min_cutoff=0.8, beta=0.0)
        noisy = [1.0 + (0.04 if i % 2 == 0 else -0.04) for i in range(10)]
        for i, v in enumerate(noisy):
            out_a = adaptive.filter(v, i * 0.033)
            static_lp.filter(v, i * 0.033)
        self.assertLess(abs(out_a - 1.0), 0.03)

        # On a sudden jump to 5.0, speed-adaptive cutoff responds >2x faster than fixed low-pass
        fast_a = adaptive.filter(5.0, 10 * 0.033)
        fast_s = static_lp.filter(5.0, 10 * 0.033)
        self.assertGreater(fast_a - fast_s, 1.0)
        next_a = adaptive.filter(5.0, 11 * 0.033)
        next_s = static_lp.filter(5.0, 11 * 0.033)
        self.assertGreater(next_a, 4.0)
        self.assertGreater(next_a - next_s, 1.8)

    def test_ttc_distinguishes_stationary_from_approaching_obstacle(self) -> None:
        stationary = ObstacleTTCEstimator()
        for step in range(5):
            kin = stationary.update((0.40, 0.35, 0.60, 0.75), timestamp=step * 0.1, category="person")
        self.assertIsNone(kin.ttc_s)
        self.assertFalse(kin.is_imminent)

        approaching = ObstacleTTCEstimator()
        boxes = [
            (0.45, 0.42, 0.55, 0.62),
            (0.42, 0.39, 0.58, 0.66),
            (0.38, 0.34, 0.62, 0.72),
            (0.31, 0.27, 0.69, 0.80),
        ]
        last = None
        for idx, b in enumerate(boxes):
            last = approaching.update(b, timestamp=idx * 0.15, category="person")
        assert last is not None
        self.assertIsNotNone(last.ttc_s)
        self.assertTrue(last.is_imminent)
        self.assertEqual(last.direction, DirectionZone.CENTER)

    def test_camera_occlusion_detection(self) -> None:
        self.assertTrue(check_camera_occlusion(luma_mean=6.0, luma_std=2.1))
        self.assertFalse(check_camera_occlusion(luma_mean=118.0, luma_std=42.0))


class TestPrivacyEvaluationAndServer(unittest.TestCase):
    def test_privacy_ring_buffer_rejects_unconsented_raw_media(self) -> None:
        buf = PrivacySafeRingBuffer(window_seconds=4.0)
        buf.append(1.0, {"bbox": [0.2, 0.3, 0.5, 0.8], "imu_walking": True})
        self.assertEqual(len(buf), 1)
        with self.assertRaises(PrivacyViolationError):
            buf.append(1.2, {"jpeg_bytes": b"\xff\xd8\xff"}, has_media_consent=False)

    def test_event_evaluation_computes_recall_miss_false_alarms_and_latency(self) -> None:
        gt = [
            GroundTruthWindow("obstacle", 2.0, 3.0),
            GroundTruthWindow("obstacle", 10.0, 11.0),
            GroundTruthWindow("horn", 20.0, 21.0),
        ]
        preds = [
            PredictedTrigger("obstacle", 2.18),   # TP, 180 ms
            PredictedTrigger("obstacle", 6.50),   # Idle False Alarm
            PredictedTrigger("horn", 20.12),      # TP, 120 ms
        ]
        rep = evaluate_event_stream(gt, preds, session_duration_s=63.0)
        self.assertEqual(rep.detected_events, 2)
        self.assertEqual(rep.missed_events, 1)
        self.assertEqual(rep.false_alarms, 1)
        self.assertAlmostEqual(rep.recall, 2 / 3, places=4)
        self.assertAlmostEqual(rep.latency_p50_ms or 0.0, 150.0, places=1)

    def test_server_consent_enforcement_and_vietnamese_prompt(self) -> None:
        denied = SceneQueryRequest(
            question_vi="Trước mặt tôi có gì?",
            profile=ImpairmentProfile.BLIND,
            mobility=MobilityState.WALKING,
            user_consented_frame_upload=False,
            detected_objects=["person"],
            ocr_snippets=[],
        )
        self.assertIsNotNone(validate_scene_request(denied))
        prompt = build_vietnamese_system_prompt(ImpairmentProfile.BLIND, MobilityState.WALKING)
        self.assertIn("18 từ", prompt)


if __name__ == "__main__":
    unittest.main()
