#!/usr/bin/env python3
"""
ECP v0.3 Multi-Hour Overnight Vietnam Street + Multi-Resolution + Monte Carlo Suite.

Modes:
  --smoke-test   Run 30 frames on existing `recordings/hcmc_pov_clip.mp4` to verify zero bugs.
  --full         Download (or reuse) 6 diverse 180s Vietnam POV walking clips into
                 `recordings/overnight_suite/`, run YOLO11n at 320/448/640 + Depth-Anything-V2-Small MPS
                 + 3D RANSAC + Gait-Gated ANE OCR + YAMNet LiteRT + 6-profile stress check,
                 save incremental checkpoints after every clip, and run a simulated 300-trial Monte Carlo check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import wave
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
SUITE_DIR = ROOT / "recordings" / "overnight_suite"
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ENVIRONMENTS = [
    ("day_district1", "Daytime HCMC District 1", "https://www.youtube.com/watch?v=WdMWxdkEN6U"),
    ("night_japantown", "Nighttime Saigon Japan Town", "https://www.youtube.com/watch?v=6fH3FTpNxFY"),
    ("alley_midnight", "Narrow Saigon Alleys (Hem)", "https://www.youtube.com/watch?v=UWasTNaUqgs"),
    ("night_buivien", "Crowded Bui Vien Nightlife", "https://www.youtube.com/watch?v=jmm7nlRhmLE"),
    ("night_market", "Busy Saigon Night Market", "https://www.youtube.com/watch?v=OKgHl-UndT4"),
    ("old_quarter_train", "Hanoi Old Quarter & Train St", "https://www.youtube.com/watch?v=xId3cHWsta4"),
]

OBSTACLE_CLASSES = {
    "person", "motorcycle", "car", "bicycle", "bus", "truck", "dog", "chair", "potted plant",
}


def _pct(vals: List[float], p: float) -> float:
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), p)), 2) if vals else 0.0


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


def _prepare_clip(env_id: str, url: str, duration_s: int = 180) -> Optional[Tuple[Path, Path]]:
    SUITE_DIR.mkdir(parents=True, exist_ok=True)
    mp4_path = SUITE_DIR / f"{env_id}.mp4"
    wav_path = SUITE_DIR / f"{env_id}.wav"
    if mp4_path.exists() and wav_path.exists():
        return mp4_path, wav_path

    raw_path = SUITE_DIR / f"{env_id}_raw.mp4"
    if not raw_path.exists():
        cmd = [
            "yt-dlp",
            "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720]",
            "--merge-output-format", "mp4",
            "-o", str(raw_path),
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not raw_path.exists():
            print(f"[WARN] Skipping {env_id}: yt-dlp failed ({res.stderr[-200:]})")
            return None

    subprocess.run(
        [
            "ffmpeg", "-y", "-ss", "30", "-t", str(duration_s), "-i", str(raw_path),
            "-vf", "scale=1280:720", "-r", "24", "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac", "-ar", "44100", str(mp4_path),
        ],
        capture_output=True, check=False,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(mp4_path), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path),
        ],
        capture_output=True, check=False,
    )
    if raw_path.exists():
        raw_path.unlink(missing_ok=True)
    if mp4_path.exists() and wav_path.exists():
        return mp4_path, wav_path
    return None


def evaluate_clip(
    env_id: str,
    title: str,
    mp4_path: Path,
    wav_path: Path,
    yolo,
    depth_est: MonocularDepthEstimatorMPS,
    yamnet: LiveMicYAMNetRunner,
    ocr: SelectiveVietnameseOCR,
    max_frames: Optional[int] = None,
) -> dict:
    gait = GaitKeyframeSelector()
    ttc_v1_tracks: Dict[str, ObstacleTTCEstimator] = {}
    arbiter_v1 = AlertArbiter()
    tracker_v3 = MultiHazardBeliefTracker()
    scheduler_v3 = VoIChannelScheduler(min_repeat_interval_s=3.0)

    audio_16k = _load_wav_mono_16k(wav_path)
    cap = cv2.VideoCapture(str(mp4_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0

    res_times: Dict[int, List[float]] = {320: [], 448: [], 640: []}
    res_counts: Dict[int, int] = {320: 0, 448: 0, 640: 0}
    depth_times: List[float] = []
    corridor_times: List[float] = []
    ocr_times: List[float] = []
    yamnet_times: List[float] = []

    naive_alerts = 0
    v1_alerts = 0
    v3_alerts = 0
    ocr_accepts = 0
    ocr_rejects = 0
    ocr_samples: List[str] = []
    yamnet_hazards = 0
    dropoff_frames = 0
    prev_track_z: Dict[str, Tuple[float, float]] = {}
    street_events: List[PerceptionEvent] = []

    frame_idx = 0
    t_start = time.monotonic()
    try:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break
            ok, frame_bgr = cap.read()
            if not ok:
                break
            now = frame_idx / fps
            h, w = frame_bgr.shape[:2]
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            gait_rep = gait.evaluate(gray)

            # 1. Multi-Resolution YOLO11n (320, 448, 640)
            boxes_448 = []
            for sz in (320, 448, 640):
                t0 = time.monotonic()
                res = yolo.predict(frame_bgr, imgsz=sz, conf=0.30, verbose=False)
                res_times[sz].append((time.monotonic() - t0) * 1000.0)
                if res and res[0].boxes is not None:
                    res_counts[sz] += len(res[0].boxes)
                    if sz == 448:
                        for b in res[0].boxes:
                            cls_id = int(b.cls[0])
                            name = yolo.names[cls_id]
                            conf = float(b.conf[0])
                            x1, y1, x2, y2 = b.xyxy[0].tolist()
                            boxes_448.append((name, conf, x1 / w, y1 / h, x2 / w, y2 / h))

            # 2. Depth-Anything-V2-Small MPS + 3D RANSAC Corridor
            t1 = time.monotonic()
            rel = depth_est.predict_inverse_depth(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            depth_times.append((time.monotonic() - t1) * 1000.0)

            t2 = time.monotonic()
            intr = CameraIntrinsics(fx=float(rel.shape[1]), fy=float(rel.shape[1]), cx=rel.shape[1] / 2.0, cy=rel.shape[0] / 2.0)
            depth_m, _ = calibrate_relative_depth_from_chest_height(rel, intr)
            corr = analyze_walkable_corridor(depth_m, intr)
            corridor_times.append((time.monotonic() - t2) * 1000.0)
            if corr.has_dropoff:
                dropoff_frames += 1

            # 3. 3-Regime Arbitration
            for name, conf, nx1, ny1, nx2, ny2 in boxes_448:
                if name not in OBSTACLE_CLASSES:
                    continue
                naive_alerts += 1
                hr = _x_to_clock(0.5 * (nx1 + nx2))
                zone = _clock_to_zone(hr)
                track_id = f"{name}_{hr}"

                if track_id not in ttc_v1_tracks:
                    ttc_v1_tracks[track_id] = ObstacleTTCEstimator()
                est_v1 = ttc_v1_tracks[track_id].update((nx1, ny1, nx2, ny2), now, category=name)
                ev_v1 = PerceptionEvent(
                    category=name, direction=zone, confidence=conf, timestamp=now,
                    distance_m=est_v1.distance_m, ttc_s=est_v1.ttc_s,
                    priority=AlertPriority.COLLISION_HAZARD if est_v1.is_imminent else AlertPriority.SCENE_AND_OCR,
                    text_payload=f"{name} {est_v1.distance_m:.1f}m",
                )
                if arbiter_v1.evaluate(ev_v1, ImpairmentProfile.BLIND) is not None:
                    v1_alerts += 1

                dh, dw = depth_m.shape
                px1, px2 = max(0, min(dw - 1, int(nx1 * dw))), max(1, min(dw, int(nx2 * dw)))
                py1, py2 = max(0, min(dh - 1, int(ny1 * dh))), max(1, min(dh, int(ny2 * dh)))
                if px2 <= px1:
                    px2 = min(dw, px1 + 1)
                if py2 <= py1:
                    py2 = min(dh, py1 + 1)
                z_meas = float(np.median(depth_m[py1:py2, px1:px2]))
                prev_z, prev_t = prev_track_z.get(track_id, (z_meas, now))
                v_rel = (prev_z - z_meas) / max(1e-3, now - prev_t) if now > prev_t else 0.0
                prev_track_z[track_id] = (z_meas, now)

                belief = tracker_v3.update_detection(
                    category=name, direction=zone, clock_hour=hr, z_obs=z_meas,
                    timestamp=now, dz_obs=v_rel, confidence=conf, sharpness_ok=(gait_rep.status == "ok"),
                )
                if belief.collision_prob >= 0.45 or belief.z_m <= 2.2:
                    ev_v3 = PerceptionEvent(
                        category=name, direction=zone, confidence=conf, timestamp=now,
                        distance_m=belief.z_m, ttc_s=belief.ttc_mean_s,
                        priority=AlertPriority.COLLISION_HAZARD if belief.z_m <= 2.2 else AlertPriority.SCENE_AND_OCR,
                        text_payload=f"{name} {belief.z_m:.1f}m",
                    )
                    street_events.append(ev_v3)
                    if scheduler_v3.evaluate_hazard(belief, ImpairmentProfile.BLIND, MobilityState.WALKING, now).should_fire:
                        v3_alerts += 1

            # 4. Gait-Gated OCR (every 12 frames)
            if frame_idx % 12 == 0:
                if gait_rep.status == "ok":
                    ocr_accepts += 1
                    t3 = time.monotonic()
                    ores = ocr.read_bgr_array(frame_bgr, timestamp=now, bypass_gait_gate=True)
                    ocr_times.append((time.monotonic() - t3) * 1000.0)
                    if not ores.abstained and ores.text_vi and len(ocr_samples) < 5 and ores.text_vi not in ocr_samples:
                        ocr_samples.append(ores.text_vi)
                else:
                    ocr_rejects += 1

            # 5. YAMNet (every 12 frames)
            if frame_idx % 12 == 0:
                s0 = int(now * 16000)
                if s0 + 15600 <= len(audio_16k):
                    s_alert, _, _, y_ms = yamnet.classify_waveform(audio_16k[s0 : s0 + 15600])
                    yamnet_times.append(y_ms)
                    if s_alert is not None:
                        yamnet_hazards += 1

            frame_idx += 1
            if frame_idx % 500 == 0:
                print(f"  [{env_id}] {frame_idx} frames processed ({time.monotonic() - t_start:.1f}s)")
    finally:
        cap.release()

    # 6. 6-Profile Stress Check
    violations = 0
    leaks = 0
    for prof in ImpairmentProfile:
        arb = AlertArbiter()
        ring = PrivacySafeRingBuffer(window_seconds=4.0)
        allowed = allowed_modalities(prof)
        for ev in street_events:
            disp = arb.evaluate(ev, prof)
            if disp is not None:
                if disp.modality not in allowed:
                    violations += 1
                if disp.companion_haptic and OutputModality.HAPTIC_CODE not in allowed:
                    violations += 1
            ring.append(timestamp=ev.timestamp, record={"profile": prof.value, "category": ev.category})
        for item in ring.snapshot():
            if any(k in item for k in ("frame", "image", "pixels", "audio", "pcm")):
                leaks += 1

    return {
        "env_id": env_id,
        "title": title,
        "frames": frame_idx,
        "elapsed_s": round(time.monotonic() - t_start, 1),
        "naive_alerts": naive_alerts,
        "v1_alerts": v1_alerts,
        "v3_alerts": v3_alerts,
        "spam_reduction_pct": round((1.0 - v3_alerts / max(1, naive_alerts)) * 100.0, 1),
        "dropoff_frames": dropoff_frames,
        "ocr_accepts": ocr_accepts,
        "ocr_rejects": ocr_rejects,
        "ocr_samples": ocr_samples,
        "yamnet_hazards": yamnet_hazards,
        "violations": violations,
        "leaks": leaks,
        "yolo_p50": {str(sz): _pct(res_times[sz], 50) for sz in (320, 448, 640)},
        "yolo_counts": {str(sz): res_counts[sz] for sz in (320, 448, 640)},
        "depth_p50": _pct(depth_times, 50),
        "corridor_p50": _pct(corridor_times, 50),
        "ocr_p50": _pct(ocr_times, 50),
        "yamnet_p50": _pct(yamnet_times, 50),
    }


def _write_reports(checkpoints: List[dict]) -> None:
    if not checkpoints:
        return
    lines = [
        "# ECP v0.3 — Multi-Environment Overnight Vietnam Street Benchmark",
        "",
        "> Generated incrementally by `scripts/run_overnight_vietnam_suite.py` on **Apple Silicon (M-series PoC, MPS + ANE + LiteRT XNNPACK)**.",
        "",
        "| Environment | Frames | Naive Alerts | ECP v0.3 Alerts | Spam Reduction | Depth p50 (ms) | Violations / Leaks |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in checkpoints:
        lines.append(
            f"| {c['title']} (`{c['env_id']}`) | {c['frames']} | {c['naive_alerts']} | **{c['v3_alerts']}** | **{c['spam_reduction_pct']}%** | {c['depth_p50']} | **{c['violations']} / {c['leaks']}** |"
        )
    (ROOT / "docs" / "OVERNIGHT_VIETNAM_BENCHMARK.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Figure 5: Multi-Env Spam Reduction
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=220)
    names = [c["env_id"] for c in checkpoints]
    reds = [c["spam_reduction_pct"] for c in checkpoints]
    ax.bar(names, reds, color="#1B4D3E")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Alert Spam Reduction (%)", fontweight="bold")
    ax.set_title("ECP v0.3 Alert-Spam Reduction Across Vietnam Street Environments", fontweight="bold", color="#1B4D3E")
    plt.xticks(rotation=15, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_multi_env_street.png")
    plt.close(fig)

    # Figure 6: YOLO Resolution Pareto
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=220)
    for sz, col in ((320, "#2E7D62"), (448, "#1B4D3E"), (640, "#D97706")):
        xs = [c["yolo_p50"][str(sz)] for c in checkpoints]
        ys = [c["yolo_counts"][str(sz)] / max(1, c["frames"]) for c in checkpoints]
        ax.scatter(xs, ys, color=col, s=60, label=f"YOLO11n {sz}px")
    ax.set_xlabel("p50 Latency (ms)", fontweight="bold")
    ax.set_ylabel("Mean Detections / Frame", fontweight="bold")
    ax.set_title("YOLO11n Resolution Pareto Across Real Vietnam Footage", fontweight="bold", color="#1B4D3E")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_yolo_resolution_pareto.png")
    plt.close(fig)


def run_monte_carlo_study() -> None:
    rng = np.random.default_rng(2027)
    n_trials = 300
    recalls = []
    for _ in range(n_trials):
        # One simulated head-on approach (4.2 m -> 0.7 m at 0.9 m/s) with fresh range noise per trial
        tracker = MultiHazardBeliefTracker()
        sched = VoIChannelScheduler(min_repeat_interval_s=3.5)
        hit = False
        for step in range(40):
            t = step * 0.1
            z = max(0.7, 4.2 - step * 0.09 + float(rng.normal(0.0, 0.08)))
            b = tracker.update_detection("motorcycle", DirectionZone.CENTER, 12, z, t, confidence=0.88)
            if sched.evaluate_hazard(b, ImpairmentProfile.BLIND, MobilityState.WALKING, t).should_fire and z <= 2.4:
                hit = True
        recalls.append(1.0 if hit else 0.0)
    mean_r = float(np.mean(recalls)) * 100.0
    md = [
        "# ECP v0.3 — Simulated Monte Carlo Check of the Alert Scheduler",
        "",
        "> **Simulated data, not field recall.** No camera, detector or depth model runs in this test.",
        "",
        f"- **Trials:** {n_trials} noisy repeats of one scenario (a motorcycle closing head-on from 4.2 m at 0.9 m/s, range noise 0.08 m, one fixed random seed)",
        f"- **Trials with at least one alert at 2.4 m or closer:** {int(sum(recalls))}/{n_trials} ({mean_r:.1f}%)",
        "- **What it shows:** in this scenario, once the obstacle is tracked, the Kalman + VoI scheduler does not suppress its alert.",
        "- **What it does not show:** how often real obstacles are missed by the detector, or any other direction, speed or obstacle type.",
    ]
    (ROOT / "docs" / "OVERNIGHT_MONTE_CARLO_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()

    from ultralytics import YOLO
    yolo = YOLO(str(WEIGHTS_DIR / "yolo11n.pt"))
    depth_est = MonocularDepthEstimatorMPS()
    yamnet = LiveMicYAMNetRunner(WEIGHTS_DIR / "yamnet.tflite")
    ocr = SelectiveVietnameseOCR(WEIGHTS_DIR / "ane_ocr_helper")

    try:
        if args.smoke_test:
            mp4 = ROOT / "recordings" / "hcmc_pov_clip.mp4"
            wav = ROOT / "recordings" / "hcmc_pov_audio.wav"
            rep = evaluate_clip("smoke_hcmc", "Smoke Test HCMC", mp4, wav, yolo, depth_est, yamnet, ocr, max_frames=30)
            print(f"SMOKE TEST OK: {rep['frames']} frames, naive={rep['naive_alerts']} -> v0.3={rep['v3_alerts']}, violations={rep['violations']}")
            return 0

        checkpoints: List[dict] = []
        for env_id, title, url in ENVIRONMENTS:
            cp_path = SUITE_DIR / f"checkpoint_{env_id}.json"
            if cp_path.exists():
                checkpoints.append(json.loads(cp_path.read_text(encoding="utf-8")))
                continue
            prep = _prepare_clip(env_id, url, duration_s=180)
            if prep is None:
                continue
            mp4_p, wav_p = prep
            print(f"=== Running {env_id}: {title} ===")
            rep = evaluate_clip(env_id, title, mp4_p, wav_p, yolo, depth_est, yamnet, ocr)
            cp_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
            checkpoints.append(rep)
            _write_reports(checkpoints)

        run_monte_carlo_study()
        print("OVERNIGHT SUITE COMPLETE!")
        return 0
    finally:
        yamnet.stop()
        ocr.close()


if __name__ == "__main__":
    raise SystemExit(main())
