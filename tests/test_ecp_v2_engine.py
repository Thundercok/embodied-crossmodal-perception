"""Deterministic unit tests for ECP v0.2 3D geometry, Kalman-VoI, Sign, Audio, Face, and Haptics."""

import math
from typing import Tuple
import unittest

import numpy as np

from ecp.arbitration import MultiHazardBeliefTracker, VoIChannelScheduler
from ecp.audio import SoundRadarEngine
from ecp.haptics import encode_spatial_hazard_haptic, encode_speech_intent_haptic
from ecp.profiles import AlertPriority, DirectionZone, ImpairmentProfile, MobilityState
from ecp.sign import TemporalSignSpotter
from ecp.telemetry import PrivacyViolationError
from ecp.vision import (
    CameraIntrinsics,
    FamiliarFaceRegistry,
    GaitKeyframeSelector,
    analyze_walkable_corridor,
    calibrate_relative_depth_from_chest_height,
)


def _synthetic_floor_depth(h: int = 96, w: int = 128, chest_h: float = 1.18, pitch_deg: float = 12.0) -> Tuple[np.ndarray, CameraIntrinsics]:
    intr = CameraIntrinsics.from_fov(w, h, hfov_deg=65.0)
    v = np.arange(h, dtype=np.float32)[:, None]
    y_norm = (v - intr.cy) / intr.fy
    theta = math.radians(pitch_deg)
    # Ray direction y_world = y_norm * cos(theta) + sin(theta); floor at y_world > 0
    denom = np.maximum(0.08, y_norm * math.cos(theta) + math.sin(theta))
    z_floor = np.clip(chest_h / denom, 0.4, 12.0)
    return np.repeat(z_floor, w, axis=1).astype(np.float32), intr


def _make_hand(cx: float = 0.5, cy: float = 0.65, open_palm: bool = True) -> list[tuple[float, float]]:
    if open_palm:
        return [
            (cx, cy),
            (cx - 0.05, cy - 0.04), (cx - 0.09, cy - 0.09), (cx - 0.12, cy - 0.14), (cx - 0.15, cy - 0.18),
            (cx - 0.04, cy - 0.15), (cx - 0.05, cy - 0.22), (cx - 0.05, cy - 0.27), (cx - 0.05, cy - 0.32),
            (cx, cy - 0.16), (cx, cy - 0.24), (cx, cy - 0.30), (cx, cy - 0.35),
            (cx + 0.04, cy - 0.15), (cx + 0.05, cy - 0.22), (cx + 0.05, cy - 0.27), (cx + 0.05, cy - 0.31),
            (cx + 0.08, cy - 0.12), (cx + 0.10, cy - 0.18), (cx + 0.11, cy - 0.23), (cx + 0.12, cy - 0.27),
        ]
    return [(cx, cy)] * 21


class TestPillar1CorridorAndGait(unittest.TestCase):
    def test_ransac_calibration_and_3d_obstacle_plus_dropoff(self) -> None:
        z_true, intr = _synthetic_floor_depth(h=96, w=128, chest_h=1.18, pitch_deg=25.0)
        # Uncalibrated inverse depth scaled by arbitrary factor 7.5
        inv_depth = 7.5 / z_true
        depth_m, plane = calibrate_relative_depth_from_chest_height(inv_depth, intr, nominal_chest_height_m=1.18)
        self.assertIsNotNone(plane)
        assert plane is not None
        self.assertAlmostEqual(plane.camera_height_m, 1.18, places=2)

        # Inject protruding obstacle in center-left corridor (11h-12h) at ~1.6m
        obs_depth = depth_m.copy()
        obs_depth[42:68, 52:74] = 1.60
        res_obs = analyze_walkable_corridor(obs_depth, intr, ground_plane=plane)
        self.assertTrue(res_obs.has_3d_obstacle)
        self.assertIsNotNone(res_obs.nearest_obstacle_m)
        self.assertIn(res_obs.safest_clock_hour, (10, 11, 1, 2))

        # Inject downward drop-off / stairs in center forward corridor
        drop_depth = depth_m.copy()
        drop_depth[55:80, 50:78] = 2.35
        res_drop = analyze_walkable_corridor(drop_depth, intr, ground_plane=plane)
        self.assertTrue(res_drop.has_dropoff)
        self.assertIsNotNone(res_drop.nearest_dropoff_m)

    def test_horizontal_room_wall_without_floor_never_triggers_false_dropoff(self) -> None:
        intr = CameraIntrinsics.from_fov(128, 96, hfov_deg=65.0)
        # Horizontal desk/room view: back wall at 3.5m, person at 0.75m, no floor plane
        room_depth = np.full((96, 128), 3.5, dtype=np.float32)
        room_depth[25:92, 42:86] = 0.75
        res = analyze_walkable_corridor(room_depth, intr, ground_plane=None, max_range_m=4.5)
        self.assertFalse(res.has_dropoff)
        self.assertTrue(all(v <= 4.5 for v in res.polar_clearance_m.values()))

    def test_gait_keyframe_rejects_blur_and_detects_sharp_apex(self) -> None:
        sel = GaitKeyframeSelector(min_sharpness=25.0, max_motion_px=4.0)
        dark = np.full((64, 64), 5, dtype=np.uint8)
        self.assertEqual(sel.evaluate(dark).status, "reject")

        # Sharp checkerboard pattern simulating crisp signage at stride apex
        sel.reset()
        sharp = np.zeros((64, 64), dtype=np.uint8)
        sharp[::2, ::2] = 220
        sharp[1::2, 1::2] = 220
        rep = sel.evaluate(sharp)
        self.assertEqual(rep.status, "ok")
        self.assertTrue(rep.is_gait_apex)


class TestPillar2KalmanAndVoI(unittest.TestCase):
    def test_kalman_separates_stationary_clutter_from_closing_hazard(self) -> None:
        tracker = MultiHazardBeliefTracker()
        # Stationary noisy object at 2.8m
        b_stat = None
        for i in range(6):
            z = 2.8 + (0.04 if i % 2 == 0 else -0.04)
            b_stat = tracker.update_detection("chair", DirectionZone.CENTER, 12, z, timestamp=i * 0.1)
        assert b_stat is not None
        self.assertLess(b_stat.collision_prob, 0.10)

        # Approaching person closing from 2.6m -> 1.1m
        b_close = None
        for i in range(6):
            z = 2.6 - i * 0.30
            b_close = tracker.update_detection("person", DirectionZone.CENTER, 12, z, timestamp=10.0 + i * 0.15, dz_obs=-2.0)
        assert b_close is not None
        self.assertGreater(b_close.collision_prob, 0.70)

    def test_voi_scheduler_preempts_and_homes_target(self) -> None:
        sched = VoIChannelScheduler()
        sched.set_homing_target("chai nước")
        self.assertEqual(sched.homing_target, "bottle")

        homing = sched.evaluate_homing("bottle", clock_hour=2, distance_m=1.1, profile=ImpairmentProfile.BLIND, now=5.0)
        self.assertIsNotNone(homing)
        assert homing is not None
        self.assertIn("2 giờ", homing.spoken_vi)

        # Ongoing OCR narration gets preempted by high-risk hazard
        sched.notify_channel_busy(AlertPriority.SCENE_AND_OCR, now=6.0, duration_s=3.0)
        tracker = MultiHazardBeliefTracker()
        for i in range(4):
            b = tracker.update_detection("person", DirectionZone.CENTER, 12, 2.0 - i * 0.35, timestamp=6.1 + i * 0.1, dz_obs=-2.5)
        dec = sched.evaluate_hazard(b, ImpairmentProfile.BLIND, MobilityState.WALKING, now=6.4)
        self.assertTrue(dec.should_fire)
        self.assertTrue(dec.preempts_current)

    def test_voi_refractory_gate_blocks_repeated_dropoff_spam(self) -> None:
        sched = VoIChannelScheduler(min_repeat_interval_s=4.5)
        tracker = MultiHazardBeliefTracker()
        fire_count = 0
        for i in range(20):
            t = 10.0 + i * 0.2
            b = tracker.update_detection("dropoff", DirectionZone.CENTER, 12, 1.5, t, is_3d_dropoff=True)
            dec = sched.evaluate_hazard(b, ImpairmentProfile.BLIND, MobilityState.WALKING, now=t)
            if dec.should_fire:
                fire_count += 1
        self.assertEqual(fire_count, 1)


class TestPillar3SignAudioFaceHaptics(unittest.TestCase):
    def test_temporal_sign_spotter_rejects_near_face_and_enrolls_few_shot(self) -> None:
        spotter = TemporalSignSpotter(hold_frames=2)
        face = (0.40, 0.25, 0.60, 0.50)
        # Hand near face must be suppressed
        for i in range(8):
            self.assertIsNone(spotter.push_landmarks(_make_hand(0.50, 0.35), timestamp=i * 0.05, face_bbox=face))

        # Enroll custom 2-shot dynamic sign
        clip_a = np.random.default_rng(1).normal(0.0, 0.02, size=(8, 62)).astype(np.float32)
        clip_a[:, 56] = 1.2
        clip_b = clip_a + 0.01
        proto = spotter.enroll_few_shot("custom_wave", "Mở cửa giúp", [clip_a, clip_b])
        self.assertEqual(proto.phrase_vi, "Mở cửa giúp")

    def test_sound_radar_and_personal_enrollment(self) -> None:
        radar = SoundRadarEngine(hazard_threshold=0.20)
        alert = radar.evaluate_scores({"Vehicle horn, car horn, honking": 0.62, "Speech": 0.10})
        self.assertIsNotNone(alert)
        assert alert is not None
        self.assertEqual(alert.key, "coi_xe")

        v1 = np.zeros(521, dtype=np.float32)
        v1[12] = 0.9
        radar.personal.enroll_sound("Chuông nhà", [v1])
        self.assertIsNotNone(radar.personal.match(v1))
        other = np.zeros(521, dtype=np.float32)
        other[99] = 0.9
        self.assertIsNone(radar.personal.match(other))

    def test_face_registry_consent_and_purge(self) -> None:
        reg = FamiliarFaceRegistry()
        lms = [(0.5 + 0.01 * (i % 5), 0.5 + 0.01 * (i // 50), 0.0) for i in range(468)]
        lms[33] = (0.42, 0.45, 0.0)
        lms[263] = (0.58, 0.45, 0.0)
        with self.assertRaises(PrivacyViolationError):
            reg.enroll("An", [lms], has_consent=False)

        reg.enroll("An", [lms], has_consent=True)
        match = reg.identify(lms)
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match[0], "An")
        self.assertEqual(reg.purge_all(), 1)
        self.assertEqual(reg.list_names(), [])

    def test_spatial_haptic_codec_distinguishes_left_center_right(self) -> None:
        left = encode_spatial_hazard_haptic("person", 10, 0.85)
        center = encode_spatial_hazard_haptic("person", 12, 0.85)
        right = encode_spatial_hazard_haptic("person", 2, 0.85)
        self.assertNotEqual(left.pattern_ms, center.pattern_ms)
        self.assertNotEqual(center.pattern_ms, right.pattern_ms)
        self.assertEqual(encode_speech_intent_haptic("stop").code_label, "STOP")


def _studio_missing() -> str:
    """Why the Web Cockpit runtime can't start here, or "" when it can.

    StudioRuntime loads YOLO, OpenCV and the local model weights (weights/ is not in git),
    so this test runs only on a machine set up for the studio, not on CI.
    """
    import importlib.util
    from pathlib import Path

    for mod in ("fastapi", "httpx", "cv2", "ultralytics"):
        if importlib.util.find_spec(mod) is None:
            return f"{mod} not installed"
    weights = Path(__file__).resolve().parent.parent / "weights" / "yolo11n.pt"
    if not weights.is_file():
        return f"{weights.relative_to(weights.parents[1])} not present"
    return ""


@unittest.skipIf(_studio_missing(), _studio_missing() or "studio runtime available")
class TestStudioScenarioAndRoutes(unittest.TestCase):
    def test_scenario_bundle_covers_all_four_phases_and_routes(self) -> None:
        from fastapi.testclient import TestClient
        from server.studio import StudioRuntime, create_studio_app

        rt = StudioRuntime(enable_camera=False, enable_mic=False, enable_tts=False)
        try:
            # Phase 0: blur, Phase 1: sharp, Phase 2: closing moto, Phase 3: 3D drop-off
            for step in (5, 45, 95, 135):
                frame, depth_m, plane, dets = rt.generate_scenario_bundle(step)
                self.assertEqual(frame.shape, (360, 640, 3))
                self.assertEqual(depth_m.shape, (96, 128))
                res = analyze_walkable_corridor(depth_m, CameraIntrinsics.from_fov(128, 96, 65.0), ground_plane=plane)
                if step == 135:
                    self.assertTrue(res.has_dropoff)
                if step == 95:
                    self.assertEqual(len(dets), 1)

            client = TestClient(create_studio_app(rt))
            # Enroll sign requires >= 10 frames
            self.assertEqual(client.post("/api/sign/enroll", json={"phrase_vi": "Mở cửa"}).status_code, 400)
            for _ in range(12):
                rt._recent_hand_62d.append(np.zeros(62, dtype=np.float32))
            r_ok = client.post("/api/sign/enroll", json={"phrase_vi": "Mở cửa"})
            self.assertEqual(r_ok.status_code, 200)
            self.assertIn("Mở cửa", r_ok.json()["enrolled_signs"])
        finally:
            rt.close()


if __name__ == "__main__":
    unittest.main()
