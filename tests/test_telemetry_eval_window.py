"""
4-second privacy ring buffer (time-window expiry on an injected clock, capacity,
clock regression, nested-media privacy) and event-level evaluation edge cases.
Finding IDs refer to the notes (ECP-xx).
"""

import math
import unittest

from ecp.eval import GroundTruthWindow, PredictedTrigger, evaluate_event_stream, wilson_ci_95
from ecp.telemetry import PrivacySafeRingBuffer, PrivacyViolationError


class TestWindowExpiry(unittest.TestCase):
    def test_entry_exactly_window_old_is_kept_then_evicted(self) -> None:
        buf = PrivacySafeRingBuffer(window_seconds=4.0)
        buf.append(0.0, {"k": 0})
        buf.append(4.0, {"k": 1})
        self.assertEqual([e["timestamp"] for e in buf.snapshot()], [0.0, 4.0])
        buf.append(4.0001, {"k": 2})
        self.assertEqual([e["timestamp"] for e in buf.snapshot()], [4.0, 4.0001])

    def test_window_holds_four_seconds_at_100hz(self) -> None:
        """ECP-08: max_frames=240 silently cut the 4 s window to 2.39 s at 100 Hz IMU."""
        buf = PrivacySafeRingBuffer(window_seconds=4.0)
        for i in range(1000):
            buf.append(i / 100.0, {"imu": i})
        snap = buf.snapshot()
        self.assertGreaterEqual(snap[-1]["timestamp"] - snap[0]["timestamp"], 3.99)

    def test_clock_regression_starts_fresh_window(self) -> None:
        """ECP-08: after a backwards jump, older-clock entries never aged out."""
        buf = PrivacySafeRingBuffer(window_seconds=4.0)
        for t in (100.0, 101.0, 102.0):
            buf.append(t, {"t": t})
        buf.append(3.0, {"t": 3.0})
        self.assertEqual([e["timestamp"] for e in buf.snapshot()], [3.0])

    def test_snapshot_is_isolated_from_buffer(self) -> None:
        buf = PrivacySafeRingBuffer()
        buf.append(0.0, {"bbox": [0.1, 0.2, 0.3, 0.4]})
        snap = buf.snapshot()
        snap[0]["bbox"].append("tampered")
        self.assertEqual(buf.snapshot()[0]["bbox"], [0.1, 0.2, 0.3, 0.4])


class TestPrivacyGate(unittest.TestCase):
    def test_top_level_forbidden_key_rejected(self) -> None:
        with self.assertRaises(PrivacyViolationError):
            PrivacySafeRingBuffer().append(0.0, {"face_embedding": [0.1] * 128})

    def test_consent_allows_media(self) -> None:
        buf = PrivacySafeRingBuffer()
        buf.append(0.0, {"raw_audio": b"\x00\x01"}, has_media_consent=True)
        self.assertEqual(len(buf), 1)

    def test_nested_forbidden_key_rejected(self) -> None:
        """ECP-07: {'debug': {'raw_image': ...}} bypassed the top-level-only check."""
        with self.assertRaises(PrivacyViolationError):
            PrivacySafeRingBuffer().append(0.0, {"debug": {"raw_image": b"\xff\xd8"}})

    def test_case_variant_key_rejected(self) -> None:
        """ECP-07: 'Raw_Audio' is not in the lower-case denylist."""
        with self.assertRaises(PrivacyViolationError):
            PrivacySafeRingBuffer().append(0.0, {"Raw_Audio": [0, 1, 2]})

    def test_binary_blob_under_innocent_key_rejected(self) -> None:
        """ECP-07: JPEG bytes stored as 'thumbnail' were accepted."""
        with self.assertRaises(PrivacyViolationError):
            PrivacySafeRingBuffer().append(0.0, {"thumbnail": b"\xff\xd8\xff\xe0"})

    def test_structural_record_accepted(self) -> None:
        buf = PrivacySafeRingBuffer()
        buf.append(0.0, {"bbox": [0.2, 0.3, 0.5, 0.8], "joints": [[0.1, 0.2]] * 21, "imu": {"walking": True}})
        self.assertEqual(len(buf), 1)


class TestEvaluation(unittest.TestCase):
    def test_wilson_edges(self) -> None:
        self.assertEqual(wilson_ci_95(0, 0), (0.0, 0.0))
        lo, hi = wilson_ci_95(10, 10)
        self.assertLess(lo, 1.0)
        self.assertEqual(hi, 1.0)
        lo, hi = wilson_ci_95(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.0)

    def test_trigger_in_grace_period_is_tp_not_fa(self) -> None:
        rep = evaluate_event_stream(
            [GroundTruthWindow("horn", 1.0, 2.0)], [PredictedTrigger("horn", 2.35)], 60.0
        )
        self.assertEqual((rep.detected_events, rep.false_alarms), (1, 0))

    def test_wrong_category_inside_window_is_fa(self) -> None:
        rep = evaluate_event_stream(
            [GroundTruthWindow("horn", 1.0, 2.0)], [PredictedTrigger("obstacle", 1.5)], 60.0
        )
        self.assertEqual((rep.detected_events, rep.false_alarms), (0, 1))

    def test_overlapping_windows_can_both_be_detected(self) -> None:
        """ECP-10: second trigger always re-hit the first (already matched) window."""
        gt = [GroundTruthWindow("obstacle", 0.0, 5.0), GroundTruthWindow("obstacle", 3.0, 6.0)]
        preds = [PredictedTrigger("obstacle", 1.0), PredictedTrigger("obstacle", 4.0)]
        rep = evaluate_event_stream(gt, preds, 60.0)
        self.assertEqual((rep.detected_events, rep.missed_events, rep.false_alarms), (2, 0, 0))

    def test_idle_time_uses_union_of_windows(self) -> None:
        """ECP-10: overlapping windows were subtracted twice -> idle floor 1e-3 min -> x1000 FA/min."""
        gt = [GroundTruthWindow("obstacle", 0.0, 40.0), GroundTruthWindow("obstacle", 30.0, 50.0)]
        rep = evaluate_event_stream(gt, [PredictedTrigger("horn", 55.0)], 60.0)
        # Union is 50 s, idle is 10 s = 1/6 min, 1 FA -> 6.0 FA/min
        self.assertAlmostEqual(rep.false_alarms_per_min, 6.0, places=3)

    def test_no_idle_time_gives_undefined_rate(self) -> None:
        rep = evaluate_event_stream(
            [GroundTruthWindow("obstacle", 0.0, 60.0)], [PredictedTrigger("horn", 10.0)], 60.0
        )
        self.assertTrue(math.isnan(rep.false_alarms_per_min))


if __name__ == "__main__":
    unittest.main()
