"""Active-speaker selection from synthetic mouth activity. No MediaPipe weights."""

import unittest

from spatial_hearing.sensors import ImuSample, stabilize_point
from spatial_hearing.speaker import (
    FaceObservation,
    MouthActivityTracker,
    mouth_aspect_ratio,
    select_active_speaker,
    suppress_overlapping_faces,
)


def _face(face_id: int, activity: float) -> FaceObservation:
    return FaceObservation(
        face_id=face_id,
        bbox_xyxy=(10.0, 10.0, 80.0, 90.0),
        mouth_open=0.1,
        mouth_activity=activity,
        anchor_xy=(80.0, 30.0),
    )


def _mesh(mouth_gap: float) -> list[tuple[float, float]]:
    pts = [(0.0, 0.0)] * 292
    pts[13] = (50.0, 50.0)
    pts[14] = (50.0, 50.0 + mouth_gap)
    pts[61] = (30.0, 55.0)
    pts[291] = (70.0, 55.0)
    return pts


class TestMouthMath(unittest.TestCase):
    def test_larger_lip_gap_raises_mar(self) -> None:
        closed = mouth_aspect_ratio(_mesh(2.0))
        opened = mouth_aspect_ratio(_mesh(12.0))
        self.assertGreater(opened, closed)
        self.assertAlmostEqual(closed, 2.0 / 40.0, places=5)

    def test_tracker_reports_higher_activity_for_oscillating_mouth(self) -> None:
        still = MouthActivityTracker(history=8)
        talking = MouthActivityTracker(history=8)
        still_act = 0.0
        talk_act = 0.0
        for i in range(8):
            t = 0.05 * i
            still_act = still.update(0, 0.08, t)
            talk_act = talking.update(1, 0.08 + 0.06 * ((-1) ** i), t)
        self.assertGreater(talk_act, still_act)


class TestSpeakerSelection(unittest.TestCase):
    def test_picks_the_moving_mouth_when_voice_is_active(self) -> None:
        decision = select_active_speaker(
            [_face(0, 0.004), _face(1, 0.040)],
            vad_active=True,
            vad_probability=0.9,
        )
        self.assertEqual(decision.face_id, 1)
        self.assertFalse(decision.uncertain)
        self.assertEqual(decision.reason, "ok")

    def test_voice_without_mouth_is_uncertain_and_unassigned(self) -> None:
        decision = select_active_speaker(
            [_face(0, 0.003), _face(1, 0.004)],
            vad_active=True,
            vad_probability=0.88,
        )
        self.assertIsNone(decision.face_id)
        self.assertTrue(decision.uncertain)
        self.assertEqual(decision.reason, "voice_without_mouth")

    def test_two_moving_mouths_are_marked_ambiguous(self) -> None:
        decision = select_active_speaker(
            [_face(0, 0.040), _face(1, 0.038)],
            vad_active=True,
            vad_probability=0.9,
        )
        self.assertEqual(decision.face_id, 0)
        self.assertTrue(decision.uncertain)
        self.assertEqual(decision.reason, "ambiguous_mouths")

    def test_mouth_without_voice_does_not_open_a_caption(self) -> None:
        decision = select_active_speaker(
            [_face(0, 0.05)],
            vad_active=False,
            vad_probability=0.1,
        )
        self.assertIsNone(decision.face_id)
        self.assertEqual(decision.reason, "mouth_without_voice")


class TestFaceNms(unittest.TestCase):
    def test_overlapping_duplicate_detections_collapse_to_one(self) -> None:
        a = _face(0, 0.02)
        b = FaceObservation(
            face_id=1,
            bbox_xyxy=(12.0, 12.0, 78.0, 88.0),
            mouth_open=0.1,
            mouth_activity=0.02,
            anchor_xy=(78.0, 30.0),
        )
        kept = suppress_overlapping_faces([a, b])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].face_id, 0)


class TestImuStabilize(unittest.TestCase):
    def test_stub_identity_and_yaw_shift(self) -> None:
        x, y = stabilize_point(100.0, 50.0, ImuSample(timestamp=0.0), focal_px=500.0)
        self.assertEqual((x, y), (100.0, 50.0))
        x2, y2 = stabilize_point(
            100.0,
            50.0,
            ImuSample(timestamp=0.0, yaw_rad=0.1, pitch_rad=0.0, stubbed=False),
            focal_px=500.0,
        )
        self.assertAlmostEqual(x2, 50.0)
        self.assertAlmostEqual(y2, 50.0)
