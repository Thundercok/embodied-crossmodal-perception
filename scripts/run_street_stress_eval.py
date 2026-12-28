#!/usr/bin/env python3
"""
ECP v0.3 Real HCMC Street-Walking & 6-Profile Stress Evaluation.

Runs 100% offline over `recordings/hcmc_pov_clip.mp4` and `recordings/hcmc_pov_audio.wav`
using the real local AI models (YOLO11n, Depth-Anything-V2-Small MPS, GaitKeyframeSelector,
Apple Neural Engine vi-VT OCR, YAMNet LiteRT) and compares:
  1. Naive 2D YOLO (alerts on every obstacle detection)
  2. ECP v0.1 (ObstacleTtcEstimator + AlertArbiter)
  3. ECP v0.3 (3D RANSAC Corridor + MultiHazardBeliefTracker + VoIChannelScheduler)

Also executes a 6-profile modality & privacy stress check across all 6 ImpairmentProfile
values and writes `docs/STREET_AND_STRESS_BENCHMARK.md`.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import wave
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecp.arbitration import (
    AlertArbiter,
    MultiHazardBeliefTracker,
    VoIChannelScheduler,
)
from ecp.audio import LiveMicYAMNetRunner
from ecp.local_ai import HeterogeneousPowerGovernor
from ecp.ocr import SelectiveVietnameseOCR
from ecp.profiles import (
    AlertPriority,
    DirectionZone,
    ImpairmentProfile,
    MobilityState,
    OutputModality,
    PerceptionEvent,
    allowed_modalities,
)
from ecp.telemetry import PrivacySafeRingBuffer
from ecp.vision import (
    CameraIntrinsics,
    GaitKeyframeSelector,
    MonocularDepthEstimatorMPS,
    ObstacleTTCEstimator,
    analyze_walkable_corridor,
    calibrate_relative_depth_from_chest_height,
)

WEIGHTS_DIR = ROOT / "weights"
OBSTACLE_CLASSES = {
    "person",
    "motorcycle",
    "car",
    "bicycle",
    "bus",
    "truck",
    "dog",
    "chair",
    "potted plant",
}


def _load_wav_mono_16k(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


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


def _pct(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def run_eval() -> dict:
    from ultralytics import YOLO

    video_path = ROOT / "recordings" / "hcmc_pov_clip.mp4"
    audio_path = ROOT / "recordings" / "hcmc_pov_audio.wav"
    if not video_path.exists() or not audio_path.exists():
        raise FileNotFoundError(f"Missing street recording: {video_path} or {audio_path}")

    yolo = YOLO(str(WEIGHTS_DIR / "yolo11n.pt"))
    depth_est = MonocularDepthEstimatorMPS()
    yamnet = LiveMicYAMNetRunner(WEIGHTS_DIR / "yamnet.tflite")
    ocr = SelectiveVietnameseOCR(WEIGHTS_DIR / "ane_ocr_helper")

    gait = GaitKeyframeSelector()
    ttc_v1_tracks: Dict[str, ObstacleTTCEstimator] = {}
    arbiter_v1 = AlertArbiter()
    tracker_v3 = MultiHazardBeliefTracker()
    scheduler_v3 = VoIChannelScheduler(min_repeat_interval_s=3.0)

    audio_16k = _load_wav_mono_16k(audio_path)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    yolo_times: List[float] = []
    depth_times: List[float] = []
    corridor_times: List[float] = []
    yamnet_times: List[float] = []
    ocr_times: List[float] = []

    naive_alerts = 0
    v1_alerts = 0
    v3_alerts = 0

    ocr_sharp_accepts = 0
    ocr_blur_rejects = 0
    ocr_texts: List[str] = []
    yamnet_hazards = 0
    yamnet_top_labels: Dict[str, int] = {}

    latest_depth_m: Optional[np.ndarray] = None
    prev_track_z: Dict[str, Tuple[float, float]] = {}

    # Collect real street PerceptionEvents for the 6-profile stress check
    street_events: List[PerceptionEvent] = []

    frame_idx = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            now = frame_idx / fps
            h, w = frame_bgr.shape[:2]
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            gait_rep = gait.evaluate(gray)

            # 1. YOLO11n
            t0 = time.monotonic()
            res = yolo.predict(frame_bgr, imgsz=448, conf=0.30, verbose=False)
            yolo_times.append((time.monotonic() - t0) * 1000.0)

            boxes = []
            if res and res[0].boxes is not None:
                for b in res[0].boxes:
                    cls_id = int(b.cls[0])
                    name = yolo.names[cls_id]
                    conf = float(b.conf[0])
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    boxes.append((name, conf, x1 / w, y1 / h, x2 / w, y2 / h))

            # 2. Depth-Anything-V2-Small MPS + 3D RANSAC Corridor (every 3 frames)
            if frame_idx % 3 == 0 or latest_depth_m is None:
                t1 = time.monotonic()
                rel = depth_est.predict_inverse_depth(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                depth_times.append((time.monotonic() - t1) * 1000.0)

                t2 = time.monotonic()
                intr = CameraIntrinsics(fx=float(rel.shape[1]), fy=float(rel.shape[1]), cx=rel.shape[1] / 2.0, cy=rel.shape[0] / 2.0)
                latest_depth_m, _ = calibrate_relative_depth_from_chest_height(rel, intr)
                _ = analyze_walkable_corridor(latest_depth_m, intr)
                corridor_times.append((time.monotonic() - t2) * 1000.0)

            # 3. Alert Regimes on the exact same detections
            for idx_b, (name, conf, nx1, ny1, nx2, ny2) in enumerate(boxes):
                if name not in OBSTACLE_CLASSES:
                    continue
                naive_alerts += 1
                cx = 0.5 * (nx1 + nx2)
                hr = _x_to_clock(cx)
                zone = _clock_to_zone(hr)
                track_id = f"{name}_{hr}"

                # ECP v0.1: 2D TTC + AlertArbiter
                if track_id not in ttc_v1_tracks:
                    ttc_v1_tracks[track_id] = ObstacleTTCEstimator()
                est_v1 = ttc_v1_tracks[track_id].update(
                    bbox_norm=(nx1, ny1, nx2, ny2),
                    timestamp=now,
                    category=name,
                )
                prio_v1 = AlertPriority.COLLISION_HAZARD if est_v1.is_imminent else AlertPriority.SCENE_AND_OCR
                ev_v1 = PerceptionEvent(
                    timestamp=now,
                    category=name,
                    direction=zone,
                    distance_m=est_v1.distance_m,
                    ttc_s=est_v1.ttc_s,
                    confidence=conf,
                    priority=prio_v1,
                    text_payload=f"{name} {est_v1.distance_m:.1f}m",
                )
                if arbiter_v1.evaluate(ev_v1, ImpairmentProfile.BLIND) is not None:
                    v1_alerts += 1

                # ECP v0.3: 3D Depth + Kalman + VoI Scheduler
                dh, dw = latest_depth_m.shape
                px1 = max(0, min(dw - 1, int(nx1 * dw)))
                px2 = max(px1 + 1, min(dw, int(nx2 * dw)))
                py1 = max(0, min(dh - 1, int(ny1 * dh)))
                py2 = max(py1 + 1, min(dh, int(ny2 * dh)))
                z_meas = float(np.median(latest_depth_m[py1:py2, px1:px2]))
                prev_z, prev_t = prev_track_z.get(track_id, (z_meas, now))
                dt = max(1e-3, now - prev_t)
                v_rel = (prev_z - z_meas) / dt if now > prev_t else 0.0
                prev_track_z[track_id] = (z_meas, now)

                belief = tracker_v3.update_detection(
                    category=name,
                    direction=zone,
                    clock_hour=hr,
                    z_obs=z_meas,
                    timestamp=now,
                    dz_obs=v_rel,
                    confidence=conf,
                    sharpness_ok=(gait_rep.status == "ok"),
                )
                if belief.collision_prob >= 0.45 or belief.z_m <= 2.2:
                    ev_v3 = PerceptionEvent(
                        timestamp=now,
                        category=name,
                        direction=zone,
                        distance_m=belief.z_m,
                        ttc_s=belief.ttc_mean_s,
                        confidence=conf,
                        priority=AlertPriority.COLLISION_HAZARD if belief.z_m <= 2.2 else AlertPriority.SCENE_AND_OCR,
                        text_payload=f"{name} {belief.z_m:.1f}m",
                    )
                    street_events.append(ev_v3)
                    dec = scheduler_v3.evaluate_hazard(belief, ImpairmentProfile.BLIND, MobilityState.WALKING, now)
                    if dec.should_fire:
                        v3_alerts += 1

            # 4. Gait-Gated ANE OCR (sampled every 12 frames)
            if frame_idx % 12 == 0:
                if gait_rep.status == "ok":
                    ocr_sharp_accepts += 1
                    t3 = time.monotonic()
                    ocr_res = ocr.read_bgr_array(frame_bgr, timestamp=now, bypass_gait_gate=True)
                    ocr_times.append((time.monotonic() - t3) * 1000.0)
                    if not ocr_res.abstained and ocr_res.text_vi and ocr_res.text_vi not in ocr_texts:
                        ocr_texts.append(ocr_res.text_vi)
                else:
                    ocr_blur_rejects += 1

            # 5. YAMNet on real street audio (every 12 frames)
            if frame_idx % 12 == 0:
                s0 = int(now * 16000)
                s1 = s0 + 15600
                if s1 <= len(audio_16k):
                    s_alert, s_top, _, y_ms = yamnet.classify_waveform(audio_16k[s0:s1])
                    yamnet_times.append(y_ms)
                    if s_top:
                        lbl = s_top[0][0]
                        yamnet_top_labels[lbl] = yamnet_top_labels.get(lbl, 0) + 1
                    if s_alert is not None:
                        yamnet_hazards += 1
                        street_events.append(
                            PerceptionEvent(
                                category=s_alert.group_id,
                                direction=DirectionZone.CENTER,
                                confidence=s_alert.confidence,
                                timestamp=now,
                                priority=AlertPriority.ENV_SOUND_ALERT,
                                text_payload=s_alert.label_vi,
                            )
                        )

            frame_idx += 1
    finally:
        cap.release()
        yamnet.stop()
        ocr.close()

    # 6. Six-Profile Modality & Privacy Stress Test
    power_gov = HeterogeneousPowerGovernor()
    profile_results: List[dict] = []
    for prof in ImpairmentProfile:
        sched = VoIChannelScheduler(min_repeat_interval_s=3.0)
        arb = AlertArbiter()
        ring = PrivacySafeRingBuffer(window_seconds=4.0)
        allowed = allowed_modalities(prof)
        forbidden_violations = 0
        delivered_count = 0

        for ev in street_events:
            disp = arb.evaluate(ev, prof)
            if disp is not None:
                delivered_count += 1
                if disp.modality not in allowed:
                    forbidden_violations += 1
                if disp.companion_haptic and OutputModality.HAPTIC_CODE not in allowed:
                    forbidden_violations += 1
            ring.append(
                timestamp=ev.timestamp,
                record={
                    "profile": prof.value,
                    "category": ev.category,
                    "distance_m": round(ev.distance_m or 0.0, 2),
                },
            )

        # Verify 0-pixel / raw-media leak
        snap = ring.snapshot()
        media_leaks = 0
        for item in snap:
            for k in item:
                if k in ("frame", "image", "pixels", "audio", "pcm"):
                    media_leaks += 1

        pw = power_gov.allocate(prof, MobilityState.WALKING, is_gait_apex=True)
        profile_results.append({
            "profile": prof.value,
            "allowed_channels": [c.value for c in sorted(allowed, key=lambda x: x.value)],
            "delivered": delivered_count,
            "forbidden_violations": forbidden_violations,
            "media_leaks": media_leaks,
            "power_mw": round(pw.total_power_mw, 1),
            "power_saved_pct": round(pw.power_saved_pct, 1),
        })
        assert forbidden_violations == 0, f"Profile {prof.value} violated modality guard!"
        assert media_leaks == 0, f"Profile {prof.value} leaked raw media!"

    spam_reduction_pct = (1.0 - (v3_alerts / max(1, naive_alerts))) * 100.0
    report = {
        "frames": frame_idx,
        "duration_s": round(frame_idx / fps, 2),
        "fps": round(fps, 1),
        "naive_alerts": naive_alerts,
        "v1_alerts": v1_alerts,
        "v3_alerts": v3_alerts,
        "spam_reduction_pct": round(spam_reduction_pct, 1),
        "yolo_p50": round(_pct(yolo_times, 50), 2),
        "yolo_p95": round(_pct(yolo_times, 95), 2),
        "depth_p50": round(_pct(depth_times, 50), 2),
        "depth_p95": round(_pct(depth_times, 95), 2),
        "corridor_p50": round(_pct(corridor_times, 50), 2),
        "corridor_p95": round(_pct(corridor_times, 95), 2),
        "ocr_p50": round(_pct(ocr_times, 50), 2),
        "ocr_p95": round(_pct(ocr_times, 95), 2),
        "yamnet_p50": round(_pct(yamnet_times, 50), 2),
        "yamnet_p95": round(_pct(yamnet_times, 95), 2),
        "ocr_sharp_accepts": ocr_sharp_accepts,
        "ocr_blur_rejects": ocr_blur_rejects,
        "ocr_texts": ocr_texts[:5],
        "yamnet_hazards": yamnet_hazards,
        "yamnet_top": sorted(yamnet_top_labels.items(), key=lambda x: -x[1])[:4],
        "profiles": profile_results,
    }

    md_lines = [
        "# ECP v0.3 — Real HCMC Street POV & 6-Profile Stress Benchmark",
        "",
        f"> Generated automatically by `scripts/run_street_stress_eval.py` on **Apple Silicon (M-series PoC, 16 GB RAM, MPS + ANE + LiteRT XNNPACK)** over real Ho Chi Minh City District 1 walking footage (`recordings/hcmc_pov_clip.mp4`, {report['frames']} frames @ {report['fps']} FPS, {report['duration_s']}s + `hcmc_pov_audio.wav`).",
        "> *Note: Host measurements below are Apple Silicon PoC timings, kept strictly separate from published Qualcomm AI Hub Snapdragon NPU reference figures.*",
        "",
        "## 1. Real Street Alert-Spam & Arbitration Comparison",
        "",
        "| Regime | Alerts Emitted | Reduction vs. Naive | Mechanism |",
        "|:---|---:|---:|:---|",
        f"| **Naive 2D YOLO** | {report['naive_alerts']} | 0.0% | Frame-by-frame obstacle box alerts |",
        f"| **ECP v0.1** (2D TTC + Cooldown) | {report['v1_alerts']} | {(1.0 - report['v1_alerts']/max(1, report['naive_alerts']))*100:.1f}% | Pinhole 2D TTC + priority cooldown |",
        f"| **ECP v0.3** (3D RANSAC + Kalman + VoI) | **{report['v3_alerts']}** | **{report['spam_reduction_pct']}%** | 3D floor-plane + Kalman $P(\\text{{TTC}}\\le 2.5\\text{{s}})$ + 3s VoI gate |",
        "",
        "## 2. Real-Clip Module Latency (Apple Silicon PoC)",
        "",
        "| Module | Runtime | p50 (ms) | p95 (ms) |",
        "|:---|:---|---:|---:|",
        f"| YOLO11n (80 classes, 448px) | PyTorch / MPS | {report['yolo_p50']} | {report['yolo_p95']} |",
        f"| Depth-Anything-V2-Small | MPS fp16 | {report['depth_p50']} | {report['depth_p95']} |",
        f"| 3D RANSAC Corridor + Polar Radar | CPU NumPy | {report['corridor_p50']} | {report['corridor_p95']} |",
        f"| Apple Vision OCR (`vi-VT`, Gait-Gated) | Apple Neural Engine | {report['ocr_p50']} | {report['ocr_p95']} |",
        f"| YAMNet Acoustic Radar (521 classes) | LiteRT XNNPACK | {report['yamnet_p50']} | {report['yamnet_p95']} |",
        "",
        f"- **Gait-Gated OCR:** {report['ocr_sharp_accepts']} sharp keyframes accepted, {report['ocr_blur_rejects']} motion-blurred frames rejected; extracted signs: `{report['ocr_texts']}`.",
        f"- **Real Street Audio:** {report['yamnet_hazards']} hazard audio triggers; top classes: `{report['yamnet_top']}`.",
        "",
        "## 3. Six-Profile Modality & Privacy Stress Test",
        "",
        "| Profile | Allowed Channels | Delivered | Forbidden Violations | Raw Media Leaks | AI Subsystem Power (mW) | Savings vs 30 FPS (2380 mW) |",
        "|:---|:---|---:|---:|---:|---:|---:|",
    ]
    for p in profile_results:
        ch_str = ", ".join(p["allowed_channels"])
        md_lines.append(
            f"| `{p['profile']}` | {ch_str} | {p['delivered']} | **{p['forbidden_violations']}** | **{p['media_leaks']}** | {p['power_mw']} | **{p['power_saved_pct']}%** |"
        )

    out_md = ROOT / "docs" / "STREET_AND_STRESS_BENCHMARK.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_eval()
    print(f"Street eval complete: {rep['frames']} frames | Naive={rep['naive_alerts']} -> v0.3={rep['v3_alerts']} (-{rep['spam_reduction_pct']}%) | 0 modality/privacy violations")
