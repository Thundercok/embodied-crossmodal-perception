#!/usr/bin/env python3
"""
ECP Live Demo — Real YOLO11n + Monocular TTC + Bayesian Profile Routing + 0-Pixel Telemetry.

Runs on macOS webcam or recorded video (`--video`) and showcases the exact `ecp/` reference
core live:
- Lens occlusion detection on Luma channel (`check_camera_occlusion`)
- Real YOLO11n obstacle detection -> optical-divergence Time-to-Collision (`ObstacleTTCEstimator`)
- Preemptive priority routing & anti-repeat cooldowns (`AlertArbiter`)
- Live counter: Naive Baseline alerts vs. ECP TTC-gated alerts
- All 6 sensory impairment profiles (keys 1-6) with macOS `Linh` Vietnamese TTS (`say`)
- 0-pixel 4-second flight-recorder dump (`PrivacySafeRingBuffer`, key `d`)

Usage:
    .venv/bin/python demo/live_demo.py
    .venv/bin/python demo/live_demo.py --video path/to/walk.mp4 --no-tts
    .venv/bin/python demo/live_demo.py --headless-check
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

# COCO classes relevant to pedestrian obstacle navigation
OBSTACLE_CLASSES = {
    "person": "person",
    "bicycle": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "car",
    "truck": "car",
    "chair": "chair",
    "couch": "chair",
    "potted plant": "obstacle",
    "dining table": "obstacle",
    "backpack": "obstacle",
    "suitcase": "obstacle",
    "bench": "obstacle",
    "dog": "obstacle",
}

HAPTIC_GLYPHS = {
    AlertPriority.SOS_EMERGENCY: "■■■ ■■■ ■■■  [SOS]",
    AlertPriority.COLLISION_HAZARD: "● ● ● ●  [FAST]",
    AlertPriority.ENV_SOUND_ALERT: "▬ ● ▬  [SOUND]",
    AlertPriority.SCENE_AND_OCR: "●  [INFO]",
    AlertPriority.CONVERSATION: "·  [CHAT]",
}


class AsyncVietnameseSpeaker:
    """Non-blocking macOS `say -v Linh` wrapper with preemption support."""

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


def _vi_direction(direction: DirectionZone) -> str:
    return {
        DirectionZone.LEFT: "ben trai",
        DirectionZone.CENTER: "phia truoc",
        DirectionZone.RIGHT: "ben phai",
        DirectionZone.AMBIENT: "xung quanh",
    }[direction]


def _vi_speak_direction(direction: DirectionZone) -> str:
    return {
        DirectionZone.LEFT: "bên trái",
        DirectionZone.CENTER: "phía trước",
        DirectionZone.RIGHT: "bên phải",
        DirectionZone.AMBIENT: "xung quanh",
    }[direction]


def _vi_category(category: str) -> str:
    return {
        "person": "người",
        "bicycle": "xe đạp",
        "motorcycle": "xe máy",
        "car": "ô tô",
        "chair": "ghế",
        "obstacle": "vật cản",
        "camera_occluded": "camera bị che",
        "horn": "còi xe",
        "sos": "khẩn cấp SOS",
    }.get(category, category)


def _format_caption(category: str, direction: DirectionZone, dist_m: Optional[float], ttc_s: Optional[float]) -> Tuple[str, str]:
    """Returns (ascii_overlay_caption, vietnamese_tts_text)."""
    if category == "camera_occluded":
        return ("CAMERA OCCLUDED - uncover chest lens", "Camera đang bị che. Vui lòng kiểm tra dây đeo ngực.")
    if category == "sos":
        return ("SOS EMERGENCY DISPATCHED", "Đã gửi cảnh báo khẩn cấp SOS.")
    if category == "horn":
        return ("ENV SOUND: VEHICLE HORN DETECTED", "Cảnh báo: nghe thấy tiếng còi xe.")

    d_ascii = _vi_direction(direction)
    d_vi = _vi_speak_direction(direction)
    label_vi = _vi_category(category)
    dist_txt = f"{dist_m:.1f}m" if dist_m is not None else ""
    ttc_txt = f" TTC {ttc_s:.1f}s" if ttc_s is not None else ""
    overlay = f"HAZARD: {category.upper()} {d_ascii} {dist_txt}{ttc_txt}".strip()
    if ttc_s is not None and ttc_s <= 2.5:
        speech = f"Chú ý {label_vi} {d_vi}, sắp tới gần"
    elif dist_m is not None:
        speech = f"{label_vi} {d_vi}, khoảng {dist_m:.1f} mét"
    else:
        speech = f"{label_vi} {d_vi}"
    return (overlay, speech)


class DemoEngine:
    """Reusable pipeline combining YOLO detection, TTC tracking, occlusion check, and AlertArbiter."""

    def __init__(self, weights_path: Path, imgsz: int = 416, conf: float = 0.40) -> None:
        from ultralytics import YOLO

        weights_path.parent.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(str(weights_path))
        self.imgsz = imgsz
        self.conf = conf

        self.arbiter = AlertArbiter(hazard_cooldown_s=2.2, info_cooldown_s=4.0, min_confidence=0.40)
        self.ring_buffer = PrivacySafeRingBuffer(window_seconds=4.0, max_frames=240)
        self.trackers: Dict[Tuple[str, DirectionZone], ObstacleTTCEstimator] = {}

        self.profile: ImpairmentProfile = ImpairmentProfile.BLIND
        self.mobility: MobilityState = MobilityState.WALKING
        self.baseline_alerts: int = 0
        self.ecp_alerts: int = 0
        self.preemptions: int = 0
        self.last_caption: str = "Ready — press 1-6 profile, o OCR, h horn, d dump JSONL"
        self.last_haptic: str = ""
        self.last_modality: str = "tts_audio"
        self.last_alert_time: float = -10.0

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        speaker: Optional[AsyncVietnameseSpeaker] = None,
    ) -> Tuple[List[dict], bool]:
        """Runs occlusion check + YOLO11n + TTC + AlertArbiter on one frame."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        luma_mean = float(gray.mean())
        luma_std = float(gray.std())
        occluded = check_camera_occlusion(luma_mean=luma_mean, luma_std=luma_std)

        detections: List[dict] = []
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
            results = self.model.predict(
                frame_bgr, imgsz=self.imgsz, conf=self.conf, verbose=False
            )
            boxes = results[0].boxes if results else None
            if boxes is not None and len(boxes) > 0:
                names = self.model.names
                for i in range(len(boxes)):
                    cls_id = int(boxes.cls[i].item())
                    raw_name = str(names.get(cls_id, "obstacle"))
                    if raw_name not in OBSTACLE_CLASSES:
                        continue
                    cat = OBSTACLE_CLASSES[raw_name]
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
                        tracker = ObstacleTTCEstimator(ttc_warn_threshold_s=2.5, hard_proximity_m=1.10)
                        self.trackers[key] = tracker
                    kin = tracker.update((x1, y1, x2, y2), timestamp=timestamp, category=cat)

                    # Naive baseline: fire on any box wider than 18% of frame width
                    if (x2 - x1) >= 0.18:
                        self.baseline_alerts += 1

                    det = {
                        "category": cat,
                        "raw_name": raw_name,
                        "confidence": round(conf, 3),
                        "bbox_px": (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)),
                        "distance_m": kin.distance_m,
                        "ttc_s": kin.ttc_s,
                        "direction": kin.direction.value,
                        "imminent": kin.is_imminent,
                    }
                    detections.append(det)

                    if kin.is_imminent:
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

        # 0-pixel privacy-safe telemetry entry (never contains image bytes)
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
                        "direction": d["direction"],
                        "distance_m": d["distance_m"],
                        "ttc_s": d["ttc_s"],
                        "imminent": d["imminent"],
                    }
                    for d in detections
                ],
                "baseline_alerts": self.baseline_alerts,
                "ecp_alerts": self.ecp_alerts,
            },
            has_media_consent=False,
        )
        return detections, occluded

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
    occluded: bool,
    fps: float,
    now: float,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # Bounding boxes + TTC badges
    for d in detections:
        x1, y1, x2, y2 = d["bbox_px"]
        color = (0, 60, 255) if d["imminent"] else (40, 210, 90)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        ttc_str = f" TTC:{d['ttc_s']:.1f}s" if d["ttc_s"] is not None else ""
        label = f"{d['category']} {d['distance_m']:.1f}m{ttc_str}"
        cv2.putText(canvas, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)

    # Top status bar
    cv2.rectangle(canvas, (0, 0), (w, 86), (18, 22, 28), -1)
    tier, target_fps = recommended_sensor_schedule(engine.profile, engine.mobility)
    top_line = f"{PROFILE_LABELS_EN[engine.profile]}  |  {engine.mobility.value.upper()}  |  {tier} ({target_fps}fps)"
    cv2.putText(canvas, top_line, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (235, 240, 245), 2)

    stats = (
        f"FPS:{fps:4.1f}  |  Baseline Alerts: {engine.baseline_alerts}  vs  "
        f"ECP Alerts: {engine.ecp_alerts}  |  Preempts: {engine.preemptions}  |  "
        f"0-px buf: {len(engine.ring_buffer)}"
    )
    cv2.putText(canvas, stats, (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (130, 225, 255), 1)
    cv2.putText(
        canvas,
        "Keys: [1-6] Profile  [w] Mobility  [o] OCR  [h] Horn  [s] SOS  [d] Dump 0-px JSONL  [q] Quit",
        (14, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (170, 180, 190),
        1,
    )

    if occluded:
        cv2.rectangle(canvas, (0, 86), (w, 128), (0, 30, 220), -1)
        cv2.putText(
            canvas,
            "LENS OCCLUDED DETECTED (LUMA FAST-PATH)",
            (16, 114),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
        )

    # Bottom high-contrast caption & haptic bar
    active_flash = (now - engine.last_alert_time) < 2.2
    bar_color = (20, 24, 30) if not active_flash else (20, 50, 95)
    cv2.rectangle(canvas, (0, h - 78), (w, h), bar_color, -1)
    cv2.putText(
        canvas,
        f"[{engine.last_modality.upper()}] {engine.last_caption}"[:96],
        (14, h - 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2,
    )
    if engine.last_haptic:
        cv2.putText(
            canvas,
            f"HAPTIC: {engine.last_haptic}",
            (14, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (80, 220, 255),
            2,
        )
    return canvas


def run_headless_check(weights_path: Path) -> int:
    """Smoke-tests YOLO11n load + occlusion + TTC + preemption + 0-pixel dump + eval metrics."""
    print("[1/4] Loading YOLO11n & ECP engine...")
    engine = DemoEngine(weights_path=weights_path, imgsz=320, conf=0.35)

    print("[2/4] Running real YOLO11n inference on synthetic frame + occluded frame...")
    lit = np.full((360, 640, 3), 130, dtype=np.uint8)
    cv2.rectangle(lit, (120, 80), (520, 290), (200, 180, 150), -1)
    dets, occ_lit = engine.process_frame(lit, timestamp=1.0, speaker=None)
    assert not occ_lit, "Lit textured frame must not trigger occlusion"

    dark = np.full((360, 640, 3), 4, dtype=np.uint8)
    _, occ_dark = engine.process_frame(dark, timestamp=1.5, speaker=None)
    assert occ_dark, "Covered dark frame must trigger occlusion"

    print("[3/4] Testing OCR preemption & blind-deaf haptic-only routing...")
    engine.profile = ImpairmentProfile.BLIND
    assert engine.inject_event("ocr_text", AlertPriority.SCENE_AND_OCR, 4.0, "Tram xe buyt Ben Thanh", "Trạm xe buýt")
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
    print(f"      Dump OK: {dump_path.name} ({len(engine.ring_buffer)} structural records, 0 pixels)")
    print(f"      Sample eval: recall={rep.recall}, miss={rep.miss_rate}, p50={rep.latency_p50_ms}ms")
    print("HEADLESS CHECK PASSED.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ECP Live Webcam Demo (YOLO11n + TTC + 6 Profiles)")
    parser.add_argument("--video", type=str, default=None, help="Optional video file instead of webcam")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--weights", type=str, default=str(ROOT / "weights" / "yolo11n.pt"))
    parser.add_argument("--no-tts", action="store_true", help="Disable macOS Vietnamese voice output")
    parser.add_argument("--headless-check", action="store_true", help="Run non-GUI verification and exit")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if args.headless_check:
        return run_headless_check(weights_path)

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        print(f"ERROR: Could not open video source ({args.video or args.camera}).", file=sys.stderr)
        return 1

    engine = DemoEngine(weights_path=weights_path, imgsz=416, conf=0.40)
    speaker = AsyncVietnameseSpeaker(enabled=not args.no_tts)
    mobility_cycle = [MobilityState.WALKING, MobilityState.STATIONARY, MobilityState.CONVERSING]
    mob_idx = 0
    prev_t = time.monotonic()
    fps = 0.0

    win_name = "ECP Live Demo — YOLO11n + TTC + 6 Profiles"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1080, 640)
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

            dets, occ = engine.process_frame(frame, timestamp=now, speaker=speaker)
            vis = draw_hud(frame, engine, dets, occ, fps, now)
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
                engine.inject_event(
                    "ocr_text",
                    AlertPriority.SCENE_AND_OCR,
                    now,
                    "OCR: Tram xe buyt Ben Thanh - Huong Quan 1",
                    "Trạm xe buýt Bến Thành, hướng Quận 1",
                    utterance_duration_s=3.5,
                    speaker=speaker,
                )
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
        speaker.stop()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
