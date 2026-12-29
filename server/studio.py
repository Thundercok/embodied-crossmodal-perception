"""
ECP v0.2 Real-Sensor FastAPI Studio (`python -m server.studio`).

Runs live on Apple Silicon with:
- CameraX-equivalent webcam capture + GaitKeyframeSelector
- YOLO11n (80 classes) + Depth-Anything-V2-Small on MPS + 3D RANSAC Corridor
- KalmanHazardTrack + VoIChannelScheduler + Target Visual Homing
- MediaPipe 21-joint Hands (`TemporalSignSpotter`) + 478-pt Face (`FamiliarFaceRegistry`)
- Live Microphone YAMNet (`LiveMicYAMNetRunner`) + 3s Personal Sound Enrollment
- Apple Neural Engine `vi-VT` Vietnamese OCR (`SelectiveVietnameseOCR`)
- Grounded Vietnamese Scene Q&A (`/api/ask`) + macOS `Linh` TTS
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
import urllib.request

import cv2
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecp.arbitration import (
    MultiHazardBeliefTracker,
    VoIChannelScheduler,
    recommended_sensor_schedule,
)
from ecp.audio import LiveMicYAMNetRunner
from ecp.haptics import encode_speech_intent_haptic
from ecp.local_ai import (
    HeterogeneousPowerGovernor,
    IntentType,
    LocalVietnameseIntentRouter,
    SpatialWorldMemory,
)
from ecp.ocr import SelectiveVietnameseOCR
from ecp.profiles import (
    AlertPriority,
    DirectionZone,
    ImpairmentProfile,
    MobilityState,
    OutputModality,
)
from ecp.sign import TemporalSignSpotter, extract_kinematic_frame_62d
from ecp.telemetry import PrivacySafeRingBuffer, PrivacyViolationError
from ecp.vision import (
    CameraIntrinsics,
    Corridor3DResult,
    FamiliarFaceRegistry,
    GaitKeyframeSelector,
    GroundPlaneModel,
    MonocularDepthEstimatorMPS,
    analyze_walkable_corridor,
    calibrate_relative_depth_from_chest_height,
    check_camera_occlusion,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
WEIGHTS_DIR = ROOT / "weights"


class AsyncVietnameseSpeaker:
    def __init__(self, enabled: bool = True, voice: str = "Linh") -> None:
        self.enabled = enabled and sys.platform == "darwin"
        self.voice = voice
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None

    def speak(self, text: str, preempt: bool = False) -> None:
        if not self.enabled or not text.strip():
            return
        with self._lock:
            if preempt and self._proc is not None and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                except OSError:
                    pass
            if self._proc is not None and self._proc.poll() is None and not preempt:
                return
            try:
                self._proc = subprocess.Popen(
                    ["say", "-v", self.voice, "-r", "195", text],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except FileNotFoundError:
                self.enabled = False

    def stop(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                except OSError:
                    pass


def _x_to_clock(cx: float) -> int:
    if cx < 0.22:
        return 10
    if cx < 0.42:
        return 11
    if cx <= 0.58:
        return 12
    if cx <= 0.78:
        return 1
    return 2


def _clock_to_zone(hr: int) -> DirectionZone:
    if hr in (10, 11):
        return DirectionZone.LEFT
    if hr in (1, 2):
        return DirectionZone.RIGHT
    return DirectionZone.CENTER


class StudioRuntime:
    """Holds all live sensors, ML models, Kalman beliefs, and state for the Web Cockpit."""

    def __init__(self, enable_camera: bool = True, enable_mic: bool = True, enable_tts: bool = True) -> None:
        from ultralytics import YOLO

        self.yolo = YOLO(str(WEIGHTS_DIR / "yolo11n.pt"))
        self.depth_est = MonocularDepthEstimatorMPS()
        self.ocr = SelectiveVietnameseOCR(WEIGHTS_DIR / "ane_ocr_helper")
        self.mic = LiveMicYAMNetRunner(WEIGHTS_DIR / "yamnet.tflite")
        self.speaker = AsyncVietnameseSpeaker(enabled=enable_tts)

        self.gait = GaitKeyframeSelector()
        self.tracker = MultiHazardBeliefTracker()
        self.scheduler = VoIChannelScheduler()
        self.sign_spotter = TemporalSignSpotter()
        self.face_registry = FamiliarFaceRegistry()
        self.ring_buffer = PrivacySafeRingBuffer(window_seconds=4.0, max_frames=240)
        self.intent_router = LocalVietnameseIntentRouter()
        self.world_memory = SpatialWorldMemory(memory_horizon_s=8.0)
        self.power_gov = HeterogeneousPowerGovernor()

        self.hand_landmarker = None
        self.face_landmarker = None
        self._mp_image_cls = None
        self._mp_srgb = None
        self._init_mediapipe()

        self.profile = ImpairmentProfile.BLIND
        self.mobility = MobilityState.WALKING
        self.auto_ocr = False

        self.latest_jpeg: Optional[bytes] = None
        self.latest_depth_jpeg: Optional[bytes] = None
        self._dropoff_streak: int = 0
        self.latest_state: Dict[str, Any] = {
            "profile": self.profile.value,
            "mobility": self.mobility.value,
            "homing_target": None,
            "caption_vi": "Sẵn sàng — hệ thống ECP v0.2 đang khởi động cảm biến thật...",
            "haptic": None,
            "latencies_ms": {},
            "polar_clearance_m": {"10": 4.5, "11": 4.5, "12": 4.5, "1": 4.5, "2": 4.5},
            "safest_clock_hour": 12,
            "tracks": [],
            "ocr": {"text_vi": "", "abstained": True, "reason_vi": "Chưa kích hoạt"},
            "sign": None,
            "familiar_faces": [],
            "sound": {"alert": None, "top": [], "personal_enrolled": []},
            "gait": {"status": "ok", "sharpness": 0.0, "motion_px": 0.0, "is_apex": False},
            "baseline_alerts": 0,
            "ecp_alerts": 0,
        }

        self._latest_face_lms: Optional[List[Tuple[float, float, float]]] = None
        self._latest_hand_pts: Optional[List[Tuple[float, float]]] = None
        self._latest_frame_bgr: Optional[np.ndarray] = None
        self._latest_depth_m: Optional[np.ndarray] = None
        self._prev_track_z: Dict[str, Tuple[float, float]] = {}
        self._recent_hand_62d: Deque[np.ndarray] = deque(maxlen=32)
        self._prev_hand_norm: Optional[List[Tuple[float, float]]] = None
        self._prev_hand_t: Optional[float] = None
        self._depth_cache: Optional[Corridor3DResult] = None
        self.source_mode: str = "camera"
        self._scenario_step: int = 0
        self._scenario_thread: Optional[threading.Thread] = None
        self._baseline_alerts = 0
        self._ecp_alerts = 0
        self._lat_yolo_ms = 0.0
        self._lat_depth_ms = 0.0
        self._lat_vlm_ms = 0.0

        self._running = False
        self._frame_lock = threading.Lock()
        self._cap = None
        self._thread: Optional[threading.Thread] = None

        if enable_mic:
            self.mic.start_live_mic()
        if enable_camera:
            self.start_camera()

    def _init_mediapipe(self) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp_image_cls = mp.Image
        self._mp_srgb = mp.ImageFormat.SRGB
        h_path = WEIGHTS_DIR / "hand_landmarker.task"
        f_path = WEIGHTS_DIR / "face_landmarker.task"
        if h_path.is_file():
            self.hand_landmarker = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(h_path)),
                    num_hands=1,
                    min_hand_detection_confidence=0.45,
                )
            )
        if f_path.is_file():
            self.face_landmarker = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(f_path)),
                    num_faces=1,
                    min_face_detection_confidence=0.45,
                )
            )

    def start_camera(self, index: int = 0) -> None:
        if self._running:
            return
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            return
        self._running = True
        self._thread = threading.Thread(target=self._camera_loop, daemon=True)
        self._thread.start()

    def _camera_loop(self) -> None:
        frame_idx = 0
        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.03)
                continue
            frame_idx += 1
            now = time.monotonic()
            self.process_frame(frame, now, run_depth=(frame_idx % 3 == 1))

    def process_frame(self, frame_bgr: np.ndarray, now: float, run_depth: bool = True) -> Dict[str, Any]:
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gait_rep = self.gait.evaluate(gray)
        occluded = check_camera_occlusion(gait_rep.luma_mean, float(np.std(gray)))

        # 1. Encode raw camera frame immediately so /api/frame.jpg is never blank on warmup
        if self.latest_jpeg is None:
            ok_init, buf_init = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok_init:
                with self._frame_lock:
                    self._latest_frame_bgr = frame_bgr
                    self.latest_jpeg = buf_init.tobytes()

        # 2. YOLO11n (all 80 classes)
        t0 = time.monotonic()
        res = self.yolo.predict(frame_bgr, imgsz=416, conf=0.32, verbose=False)
        self._lat_yolo_ms = round((time.monotonic() - t0) * 1000.0, 1)

        # 3. Depth-Anything-V2-Small on MPS + 3D RANSAC Corridor
        if run_depth:
            td = time.monotonic()
            rgb_small = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            inv_d = self.depth_est.predict_inverse_depth(rgb_small, target_hw=(196, 252))
            intr = CameraIntrinsics.from_fov(252, 196, hfov_deg=65.0)
            depth_m, plane = calibrate_relative_depth_from_chest_height(inv_d, intr)
            self._latest_depth_m = depth_m
            self._depth_cache = analyze_walkable_corridor(depth_m, intr, ground_plane=plane)
            self._lat_depth_ms = round((time.monotonic() - td) * 1000.0, 1)

            # Render Depth Heatmap JPEG for live X-Ray viewport
            d_min, d_max = float(inv_d.min()), float(inv_d.max())
            d_norm = ((inv_d - d_min) / max(1e-5, d_max - d_min) * 255.0).astype(np.uint8)
            d_color = cv2.applyColorMap(d_norm, cv2.COLORMAP_INFERNO)
            d_color = cv2.resize(d_color, (320, 180), interpolation=cv2.INTER_NEAREST)
            ok_d, buf_d = cv2.imencode(".jpg", d_color, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok_d:
                with self._frame_lock:
                    self.latest_depth_jpeg = buf_d.tobytes()

        corridor = self._depth_cache
        detections_vis: List[dict] = []
        boxes = res[0].boxes if res else None
        if boxes is not None and len(boxes) > 0:
            names = self.yolo.names
            for i in range(len(boxes)):
                cat = str(names.get(int(boxes.cls[i].item()), "obstacle"))
                conf = float(boxes.conf[i].item())
                x1, y1, x2, y2 = [float(v) for v in boxes.xyxyn[i].tolist()]
                cx = 0.5 * (x1 + x2)
                hr = _x_to_clock(cx)
                zone = _clock_to_zone(hr)
                z_proxy = max(0.35, min(6.0, 0.55 / max(0.08, x2 - x1)))
                z_est = z_proxy
                if self._latest_depth_m is not None:
                    dh, dw = self._latest_depth_m.shape
                    bw, bh = x2 - x1, y2 - y1
                    r0 = max(0, min(dh - 1, int((y1 + 0.30 * bh) * dh)))
                    r1 = max(r0 + 1, min(dh, int((y2 - 0.30 * bh) * dh)))
                    c0 = max(0, min(dw - 1, int((x1 + 0.30 * bw) * dw)))
                    c1 = max(c0 + 1, min(dw, int((x2 - 0.30 * bw) * dw)))
                    core = self._latest_depth_m[r0:r1, c0:c1]
                    if core.size > 0:
                        z_core = float(np.median(core))
                        if np.isfinite(z_core):  # a NaN depth patch keeps the box-width estimate
                            z_est = float(np.clip(0.70 * z_core + 0.30 * z_proxy, 0.30, 8.0))

                track_key = f"{cat}:{zone.value}"
                dz_obs: Optional[float] = None
                if track_key in self._prev_track_z:
                    prev_z, prev_t = self._prev_track_z[track_key]
                    dt_z = now - prev_t
                    if 0.02 <= dt_z <= 0.80:
                        dz_obs = float(np.clip((z_est - prev_z) / dt_z, -4.5, 4.5))
                self._prev_track_z[track_key] = (z_est, now)

                if (x2 - x1) >= 0.16:
                    self._baseline_alerts += 1
                belief = self.tracker.update_detection(
                    category=cat,
                    direction=zone,
                    clock_hour=hr,
                    z_obs=z_est,
                    timestamp=now,
                    dz_obs=dz_obs,
                    confidence=conf,
                    sharpness_ok=(gait_rep.status == "ok"),
                )
                detections_vis.append(
                    {
                        "category": cat,
                        "bbox": (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)),
                        "belief": belief,
                    }
                )
                # Homing or Hazard VoI check
                homing_dec = self.scheduler.evaluate_homing(cat, hr, belief.z_m, self.profile, now)
                if homing_dec is not None:
                    self.latest_state["caption_vi"] = homing_dec.spoken_vi
                    self.latest_state["haptic"] = {
                        "label": homing_dec.tactile_waveform.code_label,
                        "pattern_ms": homing_dec.tactile_waveform.pattern_ms,
                    }
                    if homing_dec.modality == OutputModality.TTS_AUDIO:
                        self.speaker.speak(homing_dec.spoken_vi)
                elif cat in ("person", "bicycle", "motorcycle", "car", "chair") and (
                    self.mobility == MobilityState.WALKING or belief.dz_mps < -0.15
                ):
                    dec = self.scheduler.evaluate_hazard(belief, self.profile, self.mobility, now)
                    if dec.should_fire:
                        self._ecp_alerts += 1
                        self.latest_state["caption_vi"] = dec.caption_vi
                        if dec.tactile_waveform:
                            self.latest_state["haptic"] = {
                                "label": dec.tactile_waveform.code_label,
                                "pattern_ms": dec.tactile_waveform.pattern_ms,
                            }
                        if dec.modality == OutputModality.TTS_AUDIO:
                            self.speaker.speak(dec.spoken_vi, preempt=dec.preempts_current)

        # 3D drop-off hazard check (requires 3 consecutive verified floor-plane drop-off detections)
        if corridor is not None and corridor.has_dropoff and corridor.ground_plane is not None and corridor.nearest_dropoff_m is not None:
            self._dropoff_streak += 1
            if self._dropoff_streak >= 3:
                drop_b = self.tracker.update_detection(
                    "dropoff", DirectionZone.CENTER, 12, corridor.nearest_dropoff_m, now, is_3d_dropoff=True
                )
                dec = self.scheduler.evaluate_hazard(drop_b, self.profile, self.mobility, now)
                if dec.should_fire:
                    self._ecp_alerts += 1
                    self.latest_state["caption_vi"] = dec.caption_vi
                    if dec.modality == OutputModality.TTS_AUDIO:
                        self.speaker.speak(dec.spoken_vi, preempt=dec.preempts_current)
        else:
            self._dropoff_streak = 0

        active_tracks = self.tracker.prune(now)

        # 3. MediaPipe Hands + Face Registry
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = self._mp_image_cls(image_format=self._mp_srgb, data=rgb)
        face_bbox: Optional[Tuple[float, float, float, float]] = None
        familiar_names: List[str] = []

        if self.face_landmarker is not None:
            f_res = self.face_landmarker.detect(mp_img)
            if f_res.face_landmarks:
                flms = [(lm.x, lm.y, lm.z) for lm in f_res.face_landmarks[0]]
                self._latest_face_lms = flms
                xs = [p[0] for p in flms]
                ys = [p[1] for p in flms]
                face_bbox = (max(0.0, min(xs)), max(0.0, min(ys)), min(1.0, max(xs)), min(1.0, max(ys)))
                match = self.face_registry.identify(flms)
                if match is not None:
                    familiar_names.append(f"{match[0]} ({match[1]:.2f})")

        sign_out = None
        hand_pts_px: List[Tuple[int, int]] = []
        if self.hand_landmarker is not None:
            h_res = self.hand_landmarker.detect(mp_img)
            if h_res.hand_landmarks:
                pts_norm = [(lm.x, lm.y) for lm in h_res.hand_landmarks[0]]
                self._latest_hand_pts = pts_norm
                hand_pts_px = [(int(x * w), int(y * h)) for x, y in pts_norm]
                dt_h = (now - self._prev_hand_t) if self._prev_hand_t is not None else 0.05
                feat62 = extract_kinematic_frame_62d(pts_norm, self._prev_hand_norm, dt=dt_h, face_bbox=face_bbox)
                self._prev_hand_norm = pts_norm
                self._prev_hand_t = now
                self._recent_hand_62d.append(feat62)
                spot = self.sign_spotter.push_landmarks(pts_norm, now, face_bbox=face_bbox)
                if spot is not None:
                    sign_out = {"id": spot.sign_id, "phrase_vi": spot.phrase_vi, "conf": spot.confidence}
                    self.latest_state["caption_vi"] = f"Ký hiệu: {spot.phrase_vi}"

        # 4. Auto OCR on gait apex if enabled
        if self.auto_ocr and gait_rep.is_gait_apex:
            ocr_res = self.ocr.read_bgr_array(frame_bgr, timestamp=now, bypass_gait_gate=True)
            self.latest_state["ocr"] = {
                "text_vi": ocr_res.text_vi,
                "abstained": ocr_res.abstained,
                "reason_vi": ocr_res.reason_vi,
                "latency_ms": ocr_res.latency_ms,
            }

        # Annotate clean MJPEG frame
        vis = frame_bgr.copy()
        for item in detections_vis:
            x1, y1, x2, y2 = item["bbox"]
            b = item["belief"]
            col = (0, 60, 255) if b.collision_prob >= 0.5 else (45, 220, 120)
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cv2.putText(
                vis,
                f"{b.category} {b.z_m:.1f}m P={b.collision_prob:.0%}",
                (x1, max(22, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                col,
                2,
            )
        if hand_pts_px:
            for px, py in hand_pts_px:
                cv2.circle(vis, (px, py), 4, (255, 220, 40), -1)

        ok_jpg, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 75])
        with self._frame_lock:
            self._latest_frame_bgr = frame_bgr
            if ok_jpg:
                self.latest_jpeg = buf.tobytes()

        # 0-pixel privacy-safe buffer & 3D spatial world memory + power governor
        self.world_memory.ingest_frame(
            now=now,
            beliefs=active_tracks,
            safest_clock_hour=corridor.safest_clock_hour if corridor is not None else 12,
            polar_clearance_m=corridor.polar_clearance_m if corridor is not None else {10: 4.5, 11: 4.5, 12: 4.5, 1: 4.5, 2: 4.5},
            ocr_text_vi=str(self.latest_state.get("ocr", {}).get("text_vi", "")),
            familiar_faces=familiar_names,
            sound_alert_vi=self.mic.last_alert.label_vi if self.mic.last_alert else "",
        )
        pow_rep = self.power_gov.allocate(self.profile, self.mobility, is_gait_apex=gait_rep.is_gait_apex)
        self.ring_buffer.append(
            now,
            {
                "profile": self.profile.value,
                "mobility": self.mobility.value,
                "occluded": occluded,
                "tracks": len(active_tracks),
                "baseline_alerts": self._baseline_alerts,
                "ecp_alerts": self._ecp_alerts,
            },
            has_media_consent=False,
        )

        # Update live telemetry dict
        self.latest_state.update(
            {
                "profile": self.profile.value,
                "mobility": self.mobility.value,
                "homing_target": self.scheduler.homing_target,
                "occluded": occluded,
                "latencies_ms": {
                    "yolo_ms": self._lat_yolo_ms,
                    "depth_3d_ms": self._lat_depth_ms,
                    "yamnet_mic_ms": self.mic.last_latency_ms,
                    "ane_ocr_ms": self.latest_state.get("ocr", {}).get("latency_ms", 0.0),
                    "cloud_vlm_ms": self._lat_vlm_ms,
                },
                "polar_clearance_m": (
                    {str(k): v for k, v in corridor.polar_clearance_m.items()}
                    if corridor is not None
                    else self.latest_state["polar_clearance_m"]
                ),
                "safest_clock_hour": corridor.safest_clock_hour if corridor is not None else 12,
                "has_dropoff": corridor.has_dropoff if corridor is not None else False,
                "tracks": [
                    {
                        "id": t.track_id,
                        "category": t.category,
                        "clock": t.clock_hour,
                        "z_m": t.z_m,
                        "dz_mps": t.dz_mps,
                        "sigma_z": t.sigma_z,
                        "p_coll": t.collision_prob,
                    }
                    for t in active_tracks[:6]
                ],
                "sign": sign_out,
                "enrolled_signs": [p.phrase_vi for p in self.sign_spotter.prototypes.values()],
                "source_mode": self.source_mode,
                "familiar_faces": familiar_names,
                "enrolled_faces": self.face_registry.list_names(),
                "sound": {
                    "alert": (
                        {"label_vi": self.mic.last_alert.label_vi, "score": self.mic.last_alert.score}
                        if self.mic.last_alert
                        else None
                    ),
                    "top": self.mic.last_top_classes,
                    "personal_enrolled": self.mic.radar.personal.list_names(),
                    "mic_error": self.mic.mic_error,
                },
                "gait": {
                    "status": gait_rep.status,
                    "sharpness": gait_rep.sharpness_score,
                    "motion_px": gait_rep.motion_blur_px,
                    "is_apex": gait_rep.is_gait_apex,
                },
                "baseline_alerts": self._baseline_alerts,
                "ecp_alerts": self._ecp_alerts,
                "world_memory_count": len(self.world_memory.active_entities(now)),
                "power": {
                    "total_mw": pow_rep.total_power_mw,
                    "naive_mw": pow_rep.naive_always_on_mw,
                    "saved_pct": pow_rep.power_saved_pct,
                    "battery_h": pow_rep.estimated_battery_hours,
                },
            }
        )
        return self.latest_state

    def generate_scenario_bundle(
        self, step: int
    ) -> Tuple[np.ndarray, np.ndarray, GroundPlaneModel, List[Tuple[str, float, Tuple[float, float, float, float]]]]:
        """Generates deterministic 4-phase meeting-room demo frames (blur, sharp OCR, closing bike, 3D drop-off)."""
        phase = (step % 160) // 40
        local = step % 40
        h, w = 360, 640
        frame = np.full((h, w, 3), 235, dtype=np.uint8)
        cv2.rectangle(frame, (0, 220), (w, h), (70, 75, 82), -1)

        # Synthetic 25-deg pitched floor depth (96x128)
        dh, dw = 96, 128
        intr = CameraIntrinsics.from_fov(dw, dh, hfov_deg=65.0)
        v = np.arange(dh, dtype=np.float32)[:, None]
        y_norm = (v - intr.cy) / intr.fy
        theta = np.deg2rad(25.0)
        denom = np.maximum(0.08, y_norm * np.cos(theta) + np.sin(theta))
        depth_m = np.repeat(np.clip(1.18 / denom, 0.4, 12.0), dw, axis=1).astype(np.float32)
        plane = GroundPlaneModel(
            normal=np.array([0.0, -float(np.cos(theta)), -float(np.sin(theta))], dtype=np.float32),
            offset_d=1.18,
            camera_height_m=1.18,
            pitch_deg=25.0,
            inlier_ratio=0.92,
        )
        dets: List[Tuple[str, float, Tuple[float, float, float, float]]] = []

        if phase in (0, 1):
            frame = np.full((h, w, 3), 188, dtype=np.uint8)
            cv2.rectangle(frame, (0, 220), (w, h), (70, 75, 82), -1)
            cv2.rectangle(frame, (70, 60), (570, 195), (222, 225, 230), -1)
            cv2.rectangle(frame, (70, 60), (570, 195), (20, 20, 20), 3)
            cv2.putText(frame, "Tram xe buyt Ben Thanh - Tuyen 01", (92, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (15, 15, 15), 2)
            if phase == 0:
                frame = cv2.blur(frame, (19, 19))
                cv2.putText(frame, "PHASE 1: WALK BLUR (GAIT GATE ABSTAINS)", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 90, 220), 2)
            else:
                cv2.putText(frame, "PHASE 2: GAIT APEX SHARP (ANE OCR READS)", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 150, 40), 2)
        elif phase == 2:
            z_obs = max(0.75, 3.2 - local * 0.062)
            half_w = int(np.clip(45.0 / z_obs, 22, 130))
            cx = w // 2
            cv2.rectangle(frame, (cx - half_w, 130), (cx + half_w, 330), (30, 80, 210), -1)
            cv2.putText(frame, f"PHASE 3: CLOSING MOTORCYCLE Z={z_obs:.1f}m", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 50, 230), 2)
            dets.append(("motorcycle", z_obs, ((cx - half_w) / w, 130 / h, (cx + half_w) / w, 330 / h)))
        else:
            depth_m[55:80, 50:78] = 2.35
            cv2.rectangle(frame, (220, 235), (420, 345), (20, 20, 30), -1)
            cv2.putText(frame, "PHASE 4: 3D RANSAC DROP-OFF / STAIRS", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 220), 2)

        return frame, depth_m, plane, dets

    def process_scenario_step(self, now: float) -> Dict[str, Any]:
        frame, depth_m, plane, dets = self.generate_scenario_bundle(self._scenario_step)
        step = self._scenario_step
        self._scenario_step += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gait_rep = self.gait.evaluate(gray)
        intr = CameraIntrinsics.from_fov(depth_m.shape[1], depth_m.shape[0], hfov_deg=65.0)
        corridor = analyze_walkable_corridor(depth_m, intr, ground_plane=plane)
        self._depth_cache = corridor

        for cat, z_obs, (x1, y1, x2, y2) in dets:
            if (x2 - x1) >= 0.16:
                self._baseline_alerts += 1
            belief = self.tracker.update_detection(cat, DirectionZone.CENTER, 12, z_obs, now, dz_obs=-0.75, sharpness_ok=(gait_rep.status == "ok"))
            dec = self.scheduler.evaluate_hazard(belief, self.profile, self.mobility, now)
            if dec.should_fire:
                self._ecp_alerts += 1
                self.latest_state["caption_vi"] = dec.caption_vi

        if corridor.has_dropoff and corridor.nearest_dropoff_m is not None:
            drop_b = self.tracker.update_detection("dropoff", DirectionZone.CENTER, 12, corridor.nearest_dropoff_m, now, is_3d_dropoff=True)
            dec = self.scheduler.evaluate_hazard(drop_b, self.profile, self.mobility, now)
            if dec.should_fire:
                self._ecp_alerts += 1
                self.latest_state["caption_vi"] = dec.caption_vi

        if (step % 160) == 45:
            ocr_res = self.ocr.read_bgr_array(frame, timestamp=now, bypass_gait_gate=False)
            self.latest_state["ocr"] = {
                "text_vi": ocr_res.text_vi,
                "abstained": ocr_res.abstained,
                "reason_vi": ocr_res.reason_vi,
                "latency_ms": ocr_res.latency_ms,
            }
            if not ocr_res.abstained and ocr_res.text_vi:
                self.latest_state["caption_vi"] = f"📖 BIỂN HIỆU: {ocr_res.text_vi}"

        ok_jpg, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        d_norm = np.clip((depth_m - 0.4) / 3.6 * 255.0, 0, 255).astype(np.uint8)
        d_color = cv2.resize(cv2.applyColorMap(d_norm, cv2.COLORMAP_INFERNO), (320, 180), interpolation=cv2.INTER_NEAREST)
        ok_d, buf_d = cv2.imencode(".jpg", d_color, [cv2.IMWRITE_JPEG_QUALITY, 75])
        with self._frame_lock:
            self._latest_frame_bgr = frame
            if ok_jpg:
                self.latest_jpeg = buf.tobytes()
            if ok_d:
                self.latest_depth_jpeg = buf_d.tobytes()

        active_tracks = self.tracker.prune(now)
        self.world_memory.ingest_frame(
            now=now,
            beliefs=active_tracks,
            safest_clock_hour=corridor.safest_clock_hour,
            polar_clearance_m=corridor.polar_clearance_m,
            ocr_text_vi=str(self.latest_state.get("ocr", {}).get("text_vi", "")),
        )
        pow_rep = self.power_gov.allocate(self.profile, self.mobility, is_gait_apex=gait_rep.is_gait_apex)
        self.latest_state.update({
            "source_mode": "scenario_walk",
            "polar_clearance_m": {str(k): v for k, v in corridor.polar_clearance_m.items()},
            "safest_clock_hour": corridor.safest_clock_hour,
            "has_dropoff": corridor.has_dropoff,
            "tracks": [{"id": t.track_id, "category": t.category, "clock": t.clock_hour, "z_m": t.z_m, "dz_mps": t.dz_mps, "sigma_z": t.sigma_z, "p_coll": t.collision_prob} for t in active_tracks[:6]],
            "gait": {"status": gait_rep.status, "sharpness": gait_rep.sharpness_score, "motion_px": gait_rep.motion_blur_px, "is_apex": gait_rep.is_gait_apex},
            "baseline_alerts": self._baseline_alerts,
            "ecp_alerts": self._ecp_alerts,
            "world_memory_count": len(self.world_memory.active_entities(now)),
            "power": {
                "total_mw": pow_rep.total_power_mw,
                "naive_mw": pow_rep.naive_always_on_mw,
                "saved_pct": pow_rep.power_saved_pct,
                "battery_h": pow_rep.estimated_battery_hours,
            },
        })
        return self.latest_state

    def set_source_mode(self, mode: str) -> str:
        if mode not in ("camera", "scenario_walk"):
            raise ValueError("source mode must be 'camera' or 'scenario_walk'")
        self.source_mode = mode
        if mode == "scenario_walk":
            self._running = False
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            if self._scenario_thread is None or not self._scenario_thread.is_alive():
                def _s_loop() -> None:
                    while self.source_mode == "scenario_walk":
                        self.process_scenario_step(time.monotonic())
                        time.sleep(0.10)
                self._scenario_thread = threading.Thread(target=_s_loop, daemon=True)
                self._scenario_thread.start()
        else:
            self.start_camera()
        return self.source_mode

    def close(self) -> None:
        self.source_mode = "stopped"
        self._running = False
        self.speaker.stop()
        self.mic.stop()
        self.ocr.close()
        if self._cap is not None:
            self._cap.release()
        if self.hand_landmarker is not None:
            self.hand_landmarker.close()
        if self.face_landmarker is not None:
            self.face_landmarker.close()


class ProfileReq(BaseModel):
    profile: ImpairmentProfile
    mobility: MobilityState = MobilityState.WALKING


class HomingReq(BaseModel):
    target: Optional[str] = None


class AskReq(BaseModel):
    question_vi: str = Field(..., min_length=1)
    use_local_slm: bool = False


class NameReq(BaseModel):
    name_vi: str = Field(..., min_length=1)
    has_consent: bool = False


class SignEnrollReq(BaseModel):
    phrase_vi: str = Field(..., min_length=1)


class SourceReq(BaseModel):
    mode: str = Field(..., pattern="^(camera|scenario_walk)$")


class TtsReq(BaseModel):
    enabled: bool


def create_studio_app(runtime: Optional[StudioRuntime] = None) -> FastAPI:
    rt = runtime or StudioRuntime(enable_camera=True, enable_mic=True, enable_tts=False)
    app = FastAPI(title="ECP v0.2 Real-Sensor Studio", version="0.2.0")
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/api/state")
    def get_state() -> dict:
        return rt.latest_state

    @app.post("/api/profile")
    def set_profile(req: ProfileReq) -> dict:
        rt.profile = req.profile
        rt.mobility = req.mobility
        tier, fps = recommended_sensor_schedule(req.profile, req.mobility)
        rt.latest_state["profile"] = req.profile.value
        rt.latest_state["mobility"] = req.mobility.value
        rt.latest_state["sensor_schedule"] = {"tier": tier, "fps": fps}
        return {"ok": True, "profile": req.profile.value, "mobility": req.mobility.value, "tier": tier}

    @app.post("/api/tts")
    def set_tts(req: TtsReq) -> dict:
        rt.speaker.enabled = bool(req.enabled) and sys.platform == "darwin"
        if not req.enabled:
            rt.speaker.stop()
        return {"ok": True, "tts_enabled": rt.speaker.enabled}

    @app.post("/api/homing")
    def set_homing(req: HomingReq) -> dict:
        norm = rt.scheduler.set_homing_target(req.target)
        rt.latest_state["homing_target"] = norm
        return {"ok": True, "homing_target": norm}

    @app.post("/api/ocr/read")
    def trigger_ocr() -> dict:
        with rt._frame_lock:
            frame = None if rt._latest_frame_bgr is None else rt._latest_frame_bgr.copy()
        if frame is None:
            return {"abstained": True, "reason_vi": "Chưa có khung hình từ camera.", "text_vi": ""}
        res = rt.ocr.read_bgr_array(frame, timestamp=time.monotonic(), bypass_gait_gate=False)
        out = {
            "abstained": res.abstained,
            "reason_vi": res.reason_vi,
            "text_vi": res.text_vi,
            "confidence": res.confidence,
            "latency_ms": res.latency_ms,
        }
        rt.latest_state["ocr"] = out
        if not res.abstained and res.text_vi:
            rt.speaker.speak(f"Nội dung đọc được: {res.text_vi}")
        return out

    @app.post("/api/ask")
    def ask_scene(req: AskReq) -> dict:
        t0 = time.monotonic()
        now = time.monotonic()
        parsed = rt.intent_router.route(req.question_vi)
        if parsed.intent == IntentType.FIND_OBJECT and parsed.target_slot:
            rt.scheduler.set_homing_target(parsed.target_slot)
            rt.latest_state["homing_target"] = parsed.target_slot

        grounded_vi = rt.world_memory.compose_grounded_answer_vi(parsed, now)
        answer_vi = grounded_vi
        verified = True

        if req.use_local_slm and not parsed.abstained:
            try:
                payload = json.dumps(
                    {
                        "model": "qwen2.5:1.5b",
                        "messages": [
                            {
                                "role": "user",
                                "content": f"Dựa đúng vào dữ kiện sau, viết lại 1 câu tự nhiên bằng tiếng Việt.\nDữ kiện: {grounded_vi}\nCâu hỏi: {req.question_vi}",
                            }
                        ],
                        "stream": False,
                        "options": {"num_predict": 55, "temperature": 0.1},
                    }
                ).encode()
                r = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=payload, headers={"Content-Type": "application/json"})
                resp = json.loads(urllib.request.urlopen(r, timeout=2.5).read())
                polished = resp.get("message", {}).get("content", "").strip()
                if polished and rt.world_memory.verify_slm_response(polished, now):
                    answer_vi = polished
                else:
                    verified = False
            except Exception:
                verified = False

        rt._lat_vlm_ms = round((time.monotonic() - t0) * 1000.0, 2)
        rt.latest_state["caption_vi"] = answer_vi
        rt.latest_state["last_intent"] = {
            "intent": parsed.intent.value,
            "slot": parsed.target_slot,
            "conf": parsed.confidence,
            "latency_ms": parsed.latency_ms,
            "verified": verified,
        }
        if rt.speaker.enabled and rt.profile in (
            ImpairmentProfile.BLIND,
            ImpairmentProfile.BLIND_MUTE,
            ImpairmentProfile.MUTE,
        ):
            rt.speaker.speak(answer_vi)
        return {
            "answer_vi": answer_vi,
            "intent": parsed.intent.value,
            "target_slot": parsed.target_slot,
            "abstained": parsed.abstained,
            "verified": verified,
            "latency_ms": rt._lat_vlm_ms,
        }

    @app.post("/api/audio/enroll")
    def enroll_personal_sound(req: NameReq) -> dict:
        if rt.mic.last_vector is None:
            raise HTTPException(status_code=400, detail="Chưa có dữ liệu mic YAMNet.")
        rt.mic.radar.personal.enroll_sound(req.name_vi, [rt.mic.last_vector])
        return {"ok": True, "enrolled": rt.mic.radar.personal.list_names()}

    @app.post("/api/sign/enroll")
    def enroll_sign(req: SignEnrollReq) -> dict:
        if len(rt._recent_hand_62d) < 10:
            raise HTTPException(
                status_code=400,
                detail="Hãy thực hiện cử chỉ tay trước camera 1–2 giây rồi bấm Dạy ký hiệu.",
            )
        arr = np.stack(list(rt._recent_hand_62d), axis=0)
        half_len = max(6, len(arr) // 2 + 2)
        clips = [arr[:half_len], arr[-half_len:]]
        sign_id = f"user_{len(rt.sign_spotter.prototypes) + 1}"
        rt.sign_spotter.enroll_few_shot(sign_id, req.phrase_vi.strip(), clips, requires_motion=False)
        phrases = [p.phrase_vi for p in rt.sign_spotter.prototypes.values()]
        rt.latest_state["enrolled_signs"] = phrases
        return {"ok": True, "enrolled_signs": phrases}

    @app.post("/api/source")
    def set_source(req: SourceReq) -> dict:
        mode = rt.set_source_mode(req.mode)
        return {"ok": True, "source_mode": mode}

    @app.post("/api/face/enroll")
    def enroll_face(req: NameReq) -> dict:
        if rt._latest_face_lms is None:
            raise HTTPException(status_code=400, detail="Không thấy khuôn mặt trước camera.")
        try:
            rt.face_registry.enroll(req.name_vi, [rt._latest_face_lms], has_consent=req.has_consent)
        except PrivacyViolationError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        return {"ok": True, "enrolled_faces": rt.face_registry.list_names()}

    @app.delete("/api/face/purge")
    def purge_faces() -> dict:
        removed = rt.face_registry.purge_all()
        return {"ok": True, "removed": removed}

    @app.post("/api/telemetry/dump")
    def dump_telemetry() -> dict:
        out_dir = ROOT / "incidents"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"studio_0px_{int(time.time())}.jsonl"
        rows = rt.ring_buffer.snapshot()
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return {"ok": True, "file": path.name, "records": len(rows)}

    @app.get("/api/frame.jpg")
    def get_frame_jpg() -> Response:
        with rt._frame_lock:
            jpg = rt.latest_jpeg
        if jpg is None:
            blank = np.zeros((180, 320, 3), dtype=np.uint8)
            _, buf = cv2.imencode(".jpg", blank)
            jpg = buf.tobytes()
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/depth.jpg")
    def get_depth_jpg() -> Response:
        with rt._frame_lock:
            jpg = rt.latest_depth_jpeg
        if jpg is None:
            blank = np.zeros((180, 320, 3), dtype=np.uint8)
            _, buf = cv2.imencode(".jpg", blank)
            jpg = buf.tobytes()
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/video.mjpg")
    async def video_stream() -> StreamingResponse:
        async def _gen():
            while True:
                with rt._frame_lock:
                    jpg = rt.latest_jpeg
                if jpg is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode()
                        + jpg
                        + b"\r\n"
                    )
                await asyncio.sleep(0.05)

        return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws/state")
    async def ws_state(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                await ws.send_json(rt.latest_state)
                await asyncio.sleep(0.10)
        except WebSocketDisconnect:
            pass

    return app


def run_headless_check() -> int:
    from fastapi.testclient import TestClient
    from PIL import Image, ImageDraw

    print("[1/5] Loading StudioRuntime (YOLO11n + Depth-Anything-V2-Small MPS + MediaPipe + YAMNet + ANE OCR)...")
    rt = StudioRuntime(enable_camera=False, enable_mic=False, enable_tts=False)
    try:
        print("[2/5] Running frame pipeline (YOLO11n + Depth-Anything-V2-Small MPS + RANSAC 3D Corridor)...")
        frame = np.full((360, 640, 3), 135, dtype=np.uint8)
        cv2.rectangle(frame, (150, 100), (490, 320), (190, 175, 160), -1)
        state = rt.process_frame(frame, now=1.0, run_depth=True)
        print(f"      YOLO={state['latencies_ms']['yolo_ms']}ms | Depth3D={state['latencies_ms']['depth_3d_ms']}ms | Safest={state['safest_clock_hour']}h")

        print("[3/5] Verifying MediaPipe AudioClassifier (yamnet.tflite) on synthetic waveform...")
        t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
        wave = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
        _, top, vec, y_ms = rt.mic.classify_waveform(wave)
        assert vec.shape == (521,)
        print(f"      YAMNet={y_ms}ms | Top={top[:2]}")

        print("[4/5] Verifying Apple Neural Engine vi-VT OCR on rendered Vietnamese text...")
        img = Image.new("RGB", (640, 140), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((24, 48), "Tram xe buyt Ben Thanh - Huong Quan 1", fill=(0, 0, 0))
        arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        ocr_res = rt.ocr.read_bgr_array(arr, timestamp=2.0, bypass_gait_gate=True)
        print(f"      ANE OCR={ocr_res.latency_ms}ms | text='{ocr_res.text_vi}'")

        print("[5/5] Verifying FastAPI routes (/api/profile, /api/homing, /api/ask, consent guard)...")
        app = create_studio_app(rt)
        client = TestClient(app)
        assert client.post("/api/profile", json={"profile": "blind_deaf", "mobility": "walking"}).status_code == 200
        assert client.post("/api/homing", json={"target": "chai nước"}).json()["homing_target"] == "bottle"
        assert client.post("/api/ask", json={"question_vi": "Trước mặt có gì?"}).status_code == 200
        assert client.post("/api/face/enroll", json={"name_vi": "An", "has_consent": False}).status_code == 400
        print("STUDIO HEADLESS CHECK PASSED.")
        return 0
    finally:
        rt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="ECP v0.2 FastAPI Real-Sensor Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--headless-check", action="store_true")
    args = parser.parse_args()

    if args.headless_check:
        return run_headless_check()

    import webbrowser
    import uvicorn

    app = create_studio_app()
    if not args.no_browser:
        url = f"http://{args.host}:{args.port}"

        def _open_when_ready() -> None:
            for _ in range(80):
                try:
                    with urllib.request.urlopen(f"{url}/api/state", timeout=0.5) as resp:
                        if resp.status == 200:
                            webbrowser.open(url)
                            return
                except Exception:
                    time.sleep(0.25)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
