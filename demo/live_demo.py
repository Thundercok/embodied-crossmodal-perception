#!/usr/bin/env python3
"""
ECP Multimodal Live Demo — YOLO11n (80 classes) + TTC + MediaPipe 21-Joint Hands + Face Gate.

Showcases the complete `ecp/` reference core live on a Mac webcam or recorded video:
- All 80 COCO classes via YOLO11n with distance + optical-divergence Time-to-Collision (TTC)
- Real MediaPipe HandLandmarker (21 joints) -> 56-D canonical invariant posture features
- Real MediaPipe FaceLandmarker bbox -> upper-head intentionality gate (head-scratch suppression)
- Lens occlusion guard on Luma channel (`check_camera_occlusion`)
- Preemptive priority alert routing & anti-repeat cooldowns (`AlertArbiter`)
- Live scene narration in Vietnamese (`Linh`) synthesized from objects currently in view (`o` key)
- All 6 sensory impairment profiles (`1`-`6`, `6` = `BLIND_DEAF` haptic-only)
- 0-pixel 4-second flight-recorder dump (`PrivacySafeRingBuffer`, `d` key)

Usage:
    .venv/bin/python demo/live_demo.py
    .venv/bin/python demo/live_demo.py --video path/to/walk.mp4 --no-tts
    .venv/bin/python demo/live_demo.py --headless-check
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecp.arbitration import AlertArbiter, recommended_sensor_schedule
from ecp.eval import GroundTruthWindow, PredictedTrigger, evaluate_event_stream
from ecp.profiles import (
    AlertPriority,
    DirectionZone,
    ImpairmentProfile,
    MobilityState,
    OutputModality,
    PerceptionEvent,
)
from ecp.sign import extract_canonical_56d, is_hand_near_face
from ecp.telemetry import PrivacySafeRingBuffer
from ecp.vision import ObstacleTTCEstimator, check_camera_occlusion

PROFILE_ORDER = [
    ImpairmentProfile.BLIND,
    ImpairmentProfile.DEAF,
    ImpairmentProfile.MUTE,
    ImpairmentProfile.DEAF_MUTE,
    ImpairmentProfile.BLIND_MUTE,
    ImpairmentProfile.BLIND_DEAF,
]

PROFILE_LABELS_EN = {
    ImpairmentProfile.BLIND: "1: BLIND (TTS + Haptic)",
    ImpairmentProfile.DEAF: "2: DEAF (Caption + Sign + Haptic)",
    ImpairmentProfile.MUTE: "3: MUTE (Caption + TTS)",
    ImpairmentProfile.DEAF_MUTE: "4: DEAF_MUTE (Caption + Sign + Haptic)",
    ImpairmentProfile.BLIND_MUTE: "5: BLIND_MUTE (TTS + Haptic)",
    ImpairmentProfile.BLIND_DEAF: "6: BLIND_DEAF (Haptic ONLY)",
}

# Vietnamese translations for common desk & urban COCO classes (fallback = raw English class)
VI_LABELS: Dict[str, str] = {
    "person": "người",
    "bicycle": "xe đạp",
    "car": "ô tô",
    "motorcycle": "xe máy",
    "bus": "xe buýt",
    "truck": "xe tải",
    "dog": "chó",
    "cat": "mèo",
    "backpack": "ba lô",
    "umbrella": "ô dù",
    "handbag": "túi xách",
    "suitcase": "va li",
    "bottle": "chai nước",
    "cup": "ly nước",
    "chair": "ghế",
    "couch": "ghế sofa",
    "potted plant": "chậu cây",
    "dining table": "bàn",
    "tv": "màn hình",
    "laptop": "laptop",
    "mouse": "chuột máy tính",
    "remote": "điều khiển",
    "keyboard": "bàn phím",
    "cell phone": "điện thoại",
    "book": "sách",
    "clock": "đồng hồ",
    "scissors": "kéo",
    "toothbrush": "bàn chải",
}

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)

HAPTIC_GLYPHS = {
    AlertPriority.SOS_EMERGENCY: "■■■ ■■■ ■■■  [SOS]",
    AlertPriority.COLLISION_HAZARD: "● ● ● ●  [FAST]",
    AlertPriority.ENV_SOUND_ALERT: "▬ ● ▬  [SOUND]",
    AlertPriority.SCENE_AND_OCR: "●  [INFO]",
    AlertPriority.CONVERSATION: "·  [CHAT]",
}

SIGN_TO_VI = {
    "OPEN_PALM": ("Xin chào / Dừng lại", "Xin chào"),
    "TWO_FINGERS": ("Cần hỗ trợ", "Tôi cần hỗ trợ"),
    "PINCH": ("Đồng ý / Xác nhận", "Tôi đồng ý"),
    "FIST": ("Không / Từ chối", "Không"),
}


def classify_posture_from_56d(features: Sequence[float]) -> str:
    """
    Lightweight rule baseline over the 56-D canonical invariant feature vector
    (`ecp.sign.extract_canonical_56d`).
    Indices:
      43 = thumb_index_dist
      46..50 = tip_wrist distances (thumb, index, middle, ring, pinky)
      51..55 = finger curl cosines (1.0 = straight, < 0.3 = curled)
    """
    if len(features) != 56:
        return "NEUTRAL"
    thumb_index_dist = features[43]
    idx_ext = features[47] > 1.35 and features[52] > 0.55
    mid_ext = features[48] > 1.40 and features[53] > 0.55
    ring_ext = features[49] > 1.25 and features[54] > 0.45
    pinky_ext = features[50] > 1.05 and features[55] > 0.45

    if thumb_index_dist < 0.38 and mid_ext:
        return "PINCH"
    ext_count = sum((idx_ext, mid_ext, ring_ext, pinky_ext))
    if ext_count == 4:
        return "OPEN_PALM"
    if idx_ext and mid_ext and not ring_ext and not pinky_ext:
        return "TWO_FINGERS"
    if ext_count == 0 and features[47] < 1.15 and features[48] < 1.15:
        return "FIST"
    return "NEUTRAL"


class AsyncVietnameseSpeaker:
    """Non-blocking macOS `say -v Linh` wrapper with immediate preemption support."""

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


def _vi_dir(direction: DirectionZone) -> str:
    return {
        DirectionZone.LEFT: "bên trái",
        DirectionZone.CENTER: "phía trước",
        DirectionZone.RIGHT: "bên phải",
        DirectionZone.AMBIENT: "xung quanh",
    }[direction]


def _ascii_dir(direction: DirectionZone) -> str:
    return {
        DirectionZone.LEFT: "left",
        DirectionZone.CENTER: "center",
        DirectionZone.RIGHT: "right",
        DirectionZone.AMBIENT: "ambient",
    }[direction]


def _format_caption(category: str, direction: DirectionZone, dist_m: Optional[float], ttc_s: Optional[float]) -> Tuple[str, str]:
    if category == "camera_occluded":
        return ("CAMERA OCCLUDED - uncover chest lens", "Camera đang bị che. Vui lòng kiểm tra dây đeo ngực.")
    if category == "sos":
        return ("SOS EMERGENCY DISPATCHED", "Đã gửi cảnh báo khẩn cấp SOS.")
    if category == "horn":
        return ("ENV SOUND: VEHICLE HORN DETECTED", "Cảnh báo: nghe thấy tiếng còi xe.")

    vi_name = VI_LABELS.get(category, category)
    dist_txt = f"{dist_m:.1f}m" if dist_m is not None else ""
    ttc_txt = f" TTC {ttc_s:.1f}s" if ttc_s is not None else ""
    overlay = f"{category.upper()} {_ascii_dir(direction)} {dist_txt}{ttc_txt}".strip()
    if ttc_s is not None and ttc_s <= 2.5:
        speech = f"Chú ý {vi_name} {_vi_dir(direction)}, sắp tới gần"
    elif dist_m is not None:
        speech = f"{vi_name} {_vi_dir(direction)}, khoảng {dist_m:.1f} mét"
    else:
        speech = f"{vi_name} {_vi_dir(direction)}"
    return (overlay, speech)


class DemoEngine:
    """Multimodal pipeline: YOLO11n (80 classes) + TTC + MediaPipe Hands/Face + AlertArbiter."""

    def __init__(self, weights_dir: Path, imgsz: int = 416, conf: float = 0.30) -> None:
        from ultralytics import YOLO

        self.weights_dir = weights_dir
        self.model = YOLO(str(weights_dir / "yolo11n.pt"))
        self.imgsz = imgsz
        self.conf = conf

        # Optional MediaPipe Tasks API (hand 21-joint + face gate)
        self.hand_landmarker = None
        self.face_landmarker = None
        self._init_mediapipe()

        self.arbiter = AlertArbiter(hazard_cooldown_s=2.2, info_cooldown_s=3.2, min_confidence=0.30)
        self.ring_buffer = PrivacySafeRingBuffer(window_seconds=4.0, max_frames=240)
        self.trackers: Dict[Tuple[str, DirectionZone], ObstacleTTCEstimator] = {}

        self.profile: ImpairmentProfile = ImpairmentProfile.BLIND
        self.mobility: MobilityState = MobilityState.WALKING
        self.baseline_alerts: int = 0
        self.ecp_alerts: int = 0
        self.preemptions: int = 0
        self.near_face_suppressions: int = 0
        self.last_detections: List[dict] = []
        self.last_sign: str = "NONE"
        self.last_caption: str = "Ready — show hand signs, objects, or press [o] Scene, [1-6] Profile"
        self.last_haptic: str = ""
        self.last_modality: str = "tts_audio"
        self.last_alert_time: float = -10.0

    def _init_mediapipe(self) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            hand_model = self.weights_dir / "hand_landmarker.task"
            face_model = self.weights_dir / "face_landmarker.task"

            if hand_model.is_file():
                self.hand_landmarker = vision.HandLandmarker.create_from_options(
                    vision.HandLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(hand_model)),
                        num_hands=2,
                        min_hand_detection_confidence=0.45,
                        min_tracking_confidence=0.45,
                    )
                )
            if face_model.is_file():
                self.face_landmarker = vision.FaceLandmarker.create_from_options(
                    vision.FaceLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(face_model)),
                        num_faces=1,
                        min_face_detection_confidence=0.45,
                    )
                )
            self._mp_image_cls = mp.Image
            self._mp_srgb = mp.ImageFormat.SRGB
        except Exception as exc:
            print(f"WARNING: MediaPipe init skipped ({exc})", file=sys.stderr)
            self.hand_landmarker = None
            self.face_landmarker = None

    def close(self) -> None:
        if self.hand_landmarker is not None:
            self.hand_landmarker.close()
        if self.face_landmarker is not None:
            self.face_landmarker.close()

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        speaker: Optional[AsyncVietnameseSpeaker] = None,
    ) -> Tuple[List[dict], List[dict], Optional[Tuple[float, float, float, float]], bool]:
        """Runs occlusion guard + YOLO11n (all 80 classes) + MediaPipe Face/Hand + AlertArbiter."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        luma_mean = float(gray.mean())
        luma_std = float(gray.std())
        occluded = check_camera_occlusion(luma_mean=luma_mean, luma_std=luma_std)

        detections: List[dict] = []
        hands_out: List[dict] = []
        face_bbox: Optional[Tuple[float, float, float, float]] = None
        h, w = frame_bgr.shape[:2]

        if occluded:
            ev = PerceptionEvent(
                category="camera_occluded",
                direction=DirectionZone.CENTER,
                confidence=1.0,
                timestamp=timestamp,
                priority=AlertPriority.COLLISION_HAZARD,
            )
            self.baseline_alerts += 1
            self._dispatch(ev, timestamp, speaker)
        else:
            # 1. YOLO11n — ALL 80 COCO classes (person, phone, bottle, cup, book, laptop, etc.)
            results = self.model.predict(
                frame_bgr, imgsz=self.imgsz, conf=self.conf, verbose=False
            )
            boxes = results[0].boxes if results else None
            if boxes is not None and len(boxes) > 0:
                names = self.model.names
                for i in range(len(boxes)):
                    cls_id = int(boxes.cls[i].item())
                    cat = str(names.get(cls_id, "obstacle"))
                    conf = float(boxes.conf[i].item())
                    x1, y1, x2, y2 = [float(v) for v in boxes.xyxyn[i].tolist()]
                    cx = 0.5 * (x1 + x2)
                    zone = (
                        DirectionZone.LEFT
                        if cx < 0.35
                        else (DirectionZone.RIGHT if cx > 0.65 else DirectionZone.CENTER)
                    )
                    key = (cat, zone)
                    tracker = self.trackers.get(key)
                    if tracker is None:
                        tracker = ObstacleTTCEstimator(ttc_warn_threshold_s=2.5, hard_proximity_m=1.05)
                        self.trackers[key] = tracker
                    kin = tracker.update((x1, y1, x2, y2), timestamp=timestamp, category=cat)

                    if (x2 - x1) >= 0.16:
                        self.baseline_alerts += 1

                    det = {
                        "category": cat,
                        "confidence": round(conf, 3),
                        "bbox_px": (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)),
                        "distance_m": kin.distance_m,
                        "ttc_s": kin.ttc_s,
                        "direction": kin.direction,
                        "imminent": kin.is_imminent,
                    }
                    detections.append(det)

                    if kin.is_imminent and (cat in ("person", "bicycle", "motorcycle", "car", "bus", "truck", "dog")):
                        ev = PerceptionEvent(
                            category=cat,
                            direction=kin.direction,
                            confidence=conf,
                            timestamp=timestamp,
                            distance_m=kin.distance_m,
                            ttc_s=kin.ttc_s,
                            priority=AlertPriority.COLLISION_HAZARD,
                        )
                        self._dispatch(ev, timestamp, speaker)

            # 2. MediaPipe Face + 21-Joint Hands + 56-D Canonical Posture + Near-Face Gate
            if self.hand_landmarker is not None or self.face_landmarker is not None:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_img = self._mp_image_cls(image_format=self._mp_srgb, data=rgb)

                if self.face_landmarker is not None:
                    f_res = self.face_landmarker.detect(mp_img)
                    if f_res.face_landmarks:
                        flms = f_res.face_landmarks[0]
                        xs = [lm.x for lm in flms]
                        ys = [lm.y for lm in flms]
                        face_bbox = (max(0.0, min(xs)), max(0.0, min(ys)), min(1.0, max(xs)), min(1.0, max(ys)))

                if self.hand_landmarker is not None:
                    h_res = self.hand_landmarker.detect(mp_img)
                    for hlms in h_res.hand_landmarks:
                        pts_norm = [(lm.x, lm.y) for lm in hlms]
                        near_face = is_hand_near_face(pts_norm, face_bbox, head_top_margin_ratio=0.25)
                        feats56, _ = extract_canonical_56d(pts_norm)
                        posture = classify_posture_from_56d(feats56)

                        if near_face:
                            self.near_face_suppressions += 1
                            status = "SUPPRESSED (NEAR FACE)"
                        else:
                            status = posture
                            if posture in SIGN_TO_VI:
                                self.last_sign = posture
                                overlay_vi, speak_vi = SIGN_TO_VI[posture]
                                ev = PerceptionEvent(
                                    category=f"sign_{posture.lower()}",
                                    direction=DirectionZone.CENTER,
                                    confidence=0.90,
                                    timestamp=timestamp,
                                    priority=AlertPriority.CONVERSATION,
                                    text_payload=overlay_vi,
                                )
                                self._dispatch(
                                    ev,
                                    timestamp,
                                    speaker=speaker,
                                    override_caption=f"SIGN [{posture}] -> {speak_vi}",
                                    override_speech=speak_vi,
                                    utterance_duration_s=1.8,
                                )

                        hands_out.append(
                            {
                                "pts_px": [(int(x * w), int(y * h)) for x, y in pts_norm],
                                "posture": posture,
                                "near_face": near_face,
                                "status": status,
                            }
                        )

        self.last_detections = detections

        # 0-pixel privacy-safe telemetry entry
        self.ring_buffer.append(
            timestamp,
            {
                "profile": self.profile.value,
                "mobility": self.mobility.value,
                "occluded": occluded,
                "luma_mean": round(luma_mean, 1),
                "detections": [
                    {
                        "category": d["category"],
                        "direction": d["direction"].value,
                        "distance_m": d["distance_m"],
                        "ttc_s": d["ttc_s"],
                        "imminent": d["imminent"],
                    }
                    for d in detections
                ],
                "hands": [
                    {"posture": hd["posture"], "near_face": hd["near_face"]}
                    for hd in hands_out
                ],
                "baseline_alerts": self.baseline_alerts,
                "ecp_alerts": self.ecp_alerts,
            },
            has_media_consent=False,
        )
        return detections, hands_out, face_bbox, occluded

    def describe_live_scene(self, timestamp: float, speaker: Optional[AsyncVietnameseSpeaker] = None) -> bool:
        """Synthesizes a concise Vietnamese scene summary directly from live YOLO detections."""
        if not self.last_detections:
            return self.inject_event(
                "scene_desc",
                AlertPriority.SCENE_AND_OCR,
                timestamp,
                "SCENE: Clear view, no objects detected",
                "Trước mặt chưa thấy vật thể rõ ràng.",
                utterance_duration_s=2.4,
                speaker=speaker,
            )
        # Keep top 3 largest/closest distinct items
        unique: List[dict] = []
        seen = set()
        for d in sorted(self.last_detections, key=lambda x: x["distance_m"]):
            key = (d["category"], d["direction"])
            if key in seen:
                continue
            seen.add(key)
            unique.append(d)
            if len(unique) >= 3:
                break

        en_parts = [f"{d['category']}({_ascii_dir(d['direction'])},{d['distance_m']:.1f}m)" for d in unique]
        vi_parts = [
            f"{VI_LABELS.get(d['category'], d['category'])} {_vi_dir(d['direction'])}"
            for d in unique
        ]
        overlay = "SCENE: " + ", ".join(en_parts)
        speech = "Trước mặt có " + ", ".join(vi_parts)
        return self.inject_event(
            "scene_desc",
            AlertPriority.SCENE_AND_OCR,
            timestamp,
            overlay,
            speech,
            utterance_duration_s=3.2,
            speaker=speaker,
        )

    def inject_event(
        self,
        category: str,
        priority: AlertPriority,
        timestamp: float,
        overlay_text: str,
        speech_text: str,
        utterance_duration_s: float = 2.8,
        speaker: Optional[AsyncVietnameseSpeaker] = None,
    ) -> bool:
        ev = PerceptionEvent(
            category=category,
            direction=DirectionZone.CENTER,
            confidence=0.95,
            timestamp=timestamp,
            priority=priority,
            text_payload=overlay_text,
        )
        return self._dispatch(
            ev,
            timestamp,
            speaker=speaker,
            override_caption=overlay_text,
            override_speech=speech_text,
            utterance_duration_s=utterance_duration_s,
        )

    def _dispatch(
        self,
        ev: PerceptionEvent,
        timestamp: float,
        speaker: Optional[AsyncVietnameseSpeaker] = None,
        override_caption: Optional[str] = None,
        override_speech: Optional[str] = None,
        utterance_duration_s: float = 1.6,
    ) -> bool:
        alert = self.arbiter.evaluate(
            ev, profile=self.profile, utterance_duration_s=utterance_duration_s
        )
        if alert is None:
            return False

        self.ecp_alerts += 1
        if alert.preempts_current:
            self.preemptions += 1
        self.last_alert_time = timestamp
        self.last_modality = alert.modality.value

        cap_default, speech_default = _format_caption(
            ev.category, ev.direction, ev.distance_m, ev.ttc_s
        )
        self.last_caption = override_caption or cap_default
        speech = override_speech or speech_default
        if alert.preempts_current:
            self.last_caption = f"[PREEMPT] {self.last_caption}"

        if alert.modality == OutputModality.HAPTIC_CODE or alert.companion_haptic:
            self.last_haptic = HAPTIC_GLYPHS.get(ev.priority, "● ●")
        else:
            self.last_haptic = ""

        if speaker is not None and alert.modality == OutputModality.TTS_AUDIO:
            speaker.speak(speech, preempt=alert.preempts_current)
        return True

    def dump_ring_buffer(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"incident_{int(time.time())}.jsonl"
        rows = self.ring_buffer.snapshot()
        with out_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return out_path


def draw_hud(
    frame: np.ndarray,
    engine: DemoEngine,
    detections: List[dict],
    hands: List[dict],
    face_bbox: Optional[Tuple[float, float, float, float]],
    occluded: bool,
    fps: float,
    now: float,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # 1. Face intentionality guard box (dotted amber outline)
    if face_bbox is not None:
        fx1, fy1, fx2, fy2 = face_bbox
        fh = fy2 - fy1
        gy1 = max(0.0, fy1 - 0.25 * fh)
        cv2.rectangle(
            canvas,
            (int(fx1 * w), int(gy1 * h)),
            (int(fx2 * w), int(fy2 * h)),
            (0, 190, 255),
            1,
        )
        cv2.putText(
            canvas,
            "FACE GUARD (+25% head)",
            (int(fx1 * w), max(106, int(gy1 * h) - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (0, 190, 255),
            1,
        )

    # 2. All-class YOLO bounding boxes + TTC badges
    for d in detections:
        x1, y1, x2, y2 = d["bbox_px"]
        color = (0, 60, 255) if d["imminent"] else (45, 220, 110)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        ttc_str = f" TTC:{d['ttc_s']:.1f}s" if d["ttc_s"] is not None else ""
        label = f"{d['category']} {d['confidence']:.2f} | {d['distance_m']:.1f}m{ttc_str}"
        cv2.putText(canvas, label, (x1, max(104, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 2)

    # 3. MediaPipe 21-joint hand skeleton + 56-D gesture label
    for hd in hands:
        pts = hd["pts_px"]
        bone_color = (0, 150, 255) if hd["near_face"] else (255, 220, 40)
        for i, j in HAND_CONNECTIONS:
            cv2.line(canvas, pts[i], pts[j], bone_color, 2)
        for px, py in pts:
            cv2.circle(canvas, (px, py), 4, (255, 255, 255), -1)
            cv2.circle(canvas, (px, py), 2, bone_color, -1)
        wx, wy = pts[0]
        cv2.putText(
            canvas,
            f"56D: {hd['status']}",
            (max(12, wx - 40), max(108, wy + 26)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            bone_color,
            2,
        )

    # 4. Top status bar
    cv2.rectangle(canvas, (0, 0), (w, 90), (16, 20, 26), -1)
    tier, target_fps = recommended_sensor_schedule(engine.profile, engine.mobility)
    top_line = f"{PROFILE_LABELS_EN[engine.profile]}  |  {engine.mobility.value.upper()}  |  {tier} ({target_fps}fps)"
    cv2.putText(canvas, top_line, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 244, 248), 2)

    stats = (
        f"FPS:{fps:4.1f} | Objects:{len(detections)} | Hands:{len(hands)} | "
        f"Base:{engine.baseline_alerts} vs ECP:{engine.ecp_alerts} | "
        f"Preempt:{engine.preemptions} | FaceBlock:{engine.near_face_suppressions}"
    )
    cv2.putText(canvas, stats, (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 230, 255), 1)
    cv2.putText(
        canvas,
        "Keys: [1-6] Profile  [w] Mobility  [o] Describe Scene  [h] Horn  [s] SOS  [d] Dump 0-px JSONL  [q] Quit",
        (14, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (170, 180, 190),
        1,
    )

    if occluded:
        cv2.rectangle(canvas, (0, 90), (w, 132), (0, 30, 220), -1)
        cv2.putText(
            canvas,
            "LENS OCCLUDED DETECTED (LUMA FAST-PATH)",
            (16, 118),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
        )

    # 5. Bottom high-contrast caption & haptic bar
    active_flash = (now - engine.last_alert_time) < 2.2
    bar_color = (18, 22, 28) if not active_flash else (20, 52, 100)
    cv2.rectangle(canvas, (0, h - 78), (w, h), bar_color, -1)
    cv2.putText(
        canvas,
        f"[{engine.last_modality.upper()}] {engine.last_caption}"[:96],
        (14, h - 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
    )
    if engine.last_haptic:
        cv2.putText(
            canvas,
            f"HAPTIC: {engine.last_haptic}",
            (14, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (80, 220, 255),
            2,
        )
    return canvas


def run_headless_check(weights_dir: Path) -> int:
    print("[1/4] Loading YOLO11n + MediaPipe Hand/Face models...")
    engine = DemoEngine(weights_dir=weights_dir, imgsz=320, conf=0.30)
    try:
        print(
            f"      Hands={'OK' if engine.hand_landmarker else 'SKIP'} | "
            f"Face={'OK' if engine.face_landmarker else 'SKIP'}"
        )

        print("[2/4] Running inference on synthetic frame + occluded frame...")
        lit = np.full((360, 640, 3), 130, dtype=np.uint8)
        cv2.rectangle(lit, (120, 80), (520, 290), (200, 180, 150), -1)
        _, _, _, occ_lit = engine.process_frame(lit, timestamp=1.0, speaker=None)
        assert not occ_lit

        dark = np.full((360, 640, 3), 4, dtype=np.uint8)
        _, _, _, occ_dark = engine.process_frame(dark, timestamp=1.5, speaker=None)
        assert occ_dark

        print("[3/4] Testing live scene narration preemption & blind-deaf haptic-only...")
        engine.profile = ImpairmentProfile.BLIND
        assert engine.describe_live_scene(4.0, speaker=None)
        assert engine.inject_event("sos", AlertPriority.SOS_EMERGENCY, 4.2, "SOS", "SOS")
        assert engine.preemptions >= 1

        engine.profile = ImpairmentProfile.BLIND_DEAF
        assert engine.inject_event("horn", AlertPriority.ENV_SOUND_ALERT, 8.0, "Horn", "Còi xe")
        assert engine.last_modality == OutputModality.HAPTIC_CODE.value

        print("[4/4] Dumping 0-pixel 4s buffer & running ecp.eval metrics...")
        dump_path = engine.dump_ring_buffer(ROOT / "incidents")
        gt = [GroundTruthWindow("camera_occluded", 1.4, 2.2), GroundTruthWindow("horn", 7.8, 8.6)]
        preds = [PredictedTrigger("camera_occluded", 1.5), PredictedTrigger("horn", 8.0)]
        rep = evaluate_event_stream(gt, preds, session_duration_s=30.0)
        print(f"      Dump OK: {dump_path.name} ({len(engine.ring_buffer)} records, 0 pixels)")
        print(f"      Sample eval: recall={rep.recall}, miss={rep.miss_rate}, p50={rep.latency_p50_ms}ms")
        print("HEADLESS CHECK PASSED.")
        return 0
    finally:
        engine.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="ECP Multimodal Live Demo")
    parser.add_argument("--video", type=str, default=None, help="Optional video file instead of webcam")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--weights-dir", type=str, default=str(ROOT / "weights"))
    parser.add_argument("--no-tts", action="store_true", help="Disable macOS Vietnamese voice output")
    parser.add_argument("--headless-check", action="store_true", help="Run non-GUI verification and exit")
    args = parser.parse_args()

    weights_dir = Path(args.weights_dir)
    if args.headless_check:
        return run_headless_check(weights_dir)

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        print(f"ERROR: Could not open video source ({args.video or args.camera}).", file=sys.stderr)
        return 1

    engine = DemoEngine(weights_dir=weights_dir, imgsz=416, conf=0.30)
    speaker = AsyncVietnameseSpeaker(enabled=not args.no_tts)
    mobility_cycle = [MobilityState.WALKING, MobilityState.STATIONARY, MobilityState.CONVERSING]
    mob_idx = 0
    prev_t = time.monotonic()
    fps = 0.0

    win_name = "ECP Multimodal Demo — YOLO11n (80) + MediaPipe 21-Joint + Face Gate"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1120, 660)
    brought_to_front = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("WARNING: Camera frame read returned False; stopping.", file=sys.stderr)
                break
            now = time.monotonic()
            dt = max(1e-3, now - prev_t)
            fps = 0.85 * fps + 0.15 * (1.0 / dt)
            prev_t = now

            dets, hands, face_bbox, occ = engine.process_frame(frame, timestamp=now, speaker=speaker)
            vis = draw_hud(frame, engine, dets, hands, face_bbox, occ, fps, now)
            cv2.imshow(win_name, vis)

            if not brought_to_front:
                brought_to_front = True
                if sys.platform == "darwin":
                    subprocess.Popen(
                        [
                            "osascript",
                            "-e",
                            'tell application "System Events" to set frontmost of every process whose unix id is '
                            f'{os.getpid()} to true',
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif ord("1") <= key <= ord("6"):
                engine.profile = PROFILE_ORDER[key - ord("1")]
                engine.last_caption = f"Switched profile -> {PROFILE_LABELS_EN[engine.profile]}"
            elif key == ord("w"):
                mob_idx = (mob_idx + 1) % len(mobility_cycle)
                engine.mobility = mobility_cycle[mob_idx]
            elif key == ord("o"):
                engine.describe_live_scene(now, speaker=speaker)
            elif key == ord("h"):
                engine.inject_event(
                    "horn",
                    AlertPriority.ENV_SOUND_ALERT,
                    now,
                    "ENV SOUND: Vehicle horn nearby",
                    "Cảnh báo tiếng còi xe",
                    utterance_duration_s=1.8,
                    speaker=speaker,
                )
            elif key == ord("s"):
                engine.inject_event(
                    "sos",
                    AlertPriority.SOS_EMERGENCY,
                    now,
                    "SOS EMERGENCY TRIGGERED",
                    "Đã kích hoạt cảnh báo khẩn cấp SOS",
                    utterance_duration_s=2.0,
                    speaker=speaker,
                )
            elif key == ord("d"):
                out_path = engine.dump_ring_buffer(ROOT / "incidents")
                engine.last_caption = f"Saved 0-pixel 4s dump -> {out_path.name}"
    finally:
        engine.close()
        speaker.stop()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
