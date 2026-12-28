#!/usr/bin/env python3
"""
ECP v0.3 Real HCMC Street-Walking Demo Renderer.

Renders a 1280x720 H.264 + AAC demo video matching the TriSense Forest-Green &
Charcoal mockup aesthetic, driven by 100% real ECP v0.3 Local-AI inference:
- YOLO11n (80 classes)
- Depth-Anything-V2-Small (MPS fp16) + 3D RANSAC Corridor + Polar Clearance (10h-2h)
- GaitKeyframeSelector + Apple Neural Engine Vietnamese OCR (vi-VT)
- Real Street Audio YAMNet (LiteRT XNNPACK) + 40-bar live RMS waveform
- KalmanHazardTrack + VoIChannelScheduler + TactileVibrationCodec
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time
import wave
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecp.arbitration import MultiHazardBeliefTracker, VoIChannelScheduler
from ecp.audio import LiveMicYAMNetRunner
from ecp.haptics import encode_spatial_hazard_haptic
from ecp.local_ai import HeterogeneousPowerGovernor
from ecp.ocr import SelectiveVietnameseOCR
from ecp.profiles import DirectionZone, ImpairmentProfile, MobilityState
from ecp.vision import (
    CameraIntrinsics,
    GaitKeyframeSelector,
    MonocularDepthEstimatorMPS,
    analyze_walkable_corridor,
    calibrate_relative_depth_from_chest_height,
)

WEIGHTS_DIR = ROOT / "weights"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_REG = "/System/Library/Fonts/Supplemental/Arial.ttf"

VI_NAMES = {
    "person": "Người đi bộ",
    "motorcycle": "Xe máy",
    "car": "Ô tô",
    "bicycle": "Xe đạp",
    "bus": "Xe buýt",
    "truck": "Xe tải",
    "dog": "Chó",
    "chair": "Ghế",
    "backpack": "Ba lô",
    "umbrella": "Ô dù",
    "potted plant": "Chậu cây",
}


def _load_wav_mono_16k(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm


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


def _draw_reticle(draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int, h: int, color=(235, 242, 238), L: int = 18) -> None:
    x1, y1 = x0 + w, y0 + h
    for (ax, ay, bx, by, cx, cy) in (
        (x0, y0 + L, x0, y0, x0 + L, y0),
        (x1 - L, y0, x1, y0, x1, y0 + L),
        (x0, y1 - L, x0, y1, x0 + L, y1),
        (x1 - L, y1, x1, y1, x1, y1 - L),
    ):
        draw.line([(ax, ay), (bx, by), (cx, cy)], fill=color, width=2)


def render_demo(input_mp4: Path, input_wav: Path, output_mp4: Path, preview_png: Path) -> dict:
    from ultralytics import YOLO

    yolo = YOLO(str(WEIGHTS_DIR / "yolo11n.pt"))
    depth_est = MonocularDepthEstimatorMPS()
    yamnet = LiveMicYAMNetRunner(WEIGHTS_DIR / "yamnet.tflite")
    ocr = SelectiveVietnameseOCR(WEIGHTS_DIR / "ane_ocr_helper")

    gait = GaitKeyframeSelector()
    tracker = MultiHazardBeliefTracker()
    scheduler = VoIChannelScheduler(min_repeat_interval_s=3.0)
    power_gov = HeterogeneousPowerGovernor()

    audio_16k = _load_wav_mono_16k(input_wav)
    cap = cv2.VideoCapture(str(input_mp4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    silent_mp4 = output_mp4.parent / "ecp_silent_render.mp4"
    writer = cv2.VideoWriter(str(silent_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))

    f_hdr = ImageFont.truetype(FONT_BOLD, 18)
    f_sub = ImageFont.truetype(FONT_BOLD, 13)
    f_reg = ImageFont.truetype(FONT_REG, 13)
    f_big = ImageFont.truetype(FONT_BOLD, 20)
    f_sm = ImageFont.truetype(FONT_REG, 11)

    prev_track_z: Dict[str, Tuple[float, float]] = {}
    latest_depth_m: Optional[np.ndarray] = None
    latest_depth_img: Optional[Image.Image] = None
    latest_corridor = None
    latest_ocr_txt = ""
    latest_caption = "Đang phân tích hành lang đi bộ 3D phía trước..."
    latest_haptic_txt = "HAPTIC: Standby"
    latest_sound_top: List[Tuple[str, float]] = [("Street traffic", 0.0)]
    latest_sound_alert: Optional[str] = None

    baseline_alerts = 0
    ecp_alerts = 0
    yolo_ms = 0.0
    depth_ms = 0.0
    yamnet_ms = 0.0
    ocr_ms = 0.0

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
            yolo_ms = round((time.monotonic() - t0) * 1000.0, 1)

            # 2. Depth-Anything-V2-Small MPS (every 3rd frame)
            if frame_idx % 3 == 0:
                td = time.monotonic()
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                inv_d = depth_est.predict_inverse_depth(rgb, target_hw=(196, 252))
                intr = CameraIntrinsics.from_fov(252, 196, hfov_deg=65.0)
                depth_m, plane = calibrate_relative_depth_from_chest_height(inv_d, intr)
                latest_depth_m = depth_m
                latest_corridor = analyze_walkable_corridor(depth_m, intr, ground_plane=plane)
                depth_ms = round((time.monotonic() - td) * 1000.0, 1)

                d_min, d_max = float(inv_d.min()), float(inv_d.max())
                d_norm = ((inv_d - d_min) / max(1e-5, d_max - d_min) * 255.0).astype(np.uint8)
                d_col = cv2.cvtColor(cv2.applyColorMap(d_norm, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
                latest_depth_img = Image.fromarray(d_col).resize((404, 152))

            # 3. Real Street Audio YAMNet (every 6th frame)
            center_sample = int(now * 16000)
            if frame_idx % 6 == 0:
                s0 = max(0, center_sample - 8000)
                s1 = s0 + 16000
                chunk = audio_16k[s0:s1]
                if len(chunk) < 16000:
                    chunk = np.pad(chunk, (0, 16000 - len(chunk)))
                s_alert, s_top, _, yamnet_ms = yamnet.classify_waveform(chunk)
                if s_top:
                    latest_sound_top = s_top[:3]
                latest_sound_alert = s_alert.label_vi if s_alert else None

            # 4. Real ANE Vietnamese OCR on sharp gait frames (every 24th frame)
            if frame_idx % 24 == 12 and gait_rep.status == "ok":
                ocr_res = ocr.read_bgr_array(frame_bgr, timestamp=now, bypass_gait_gate=True)
                ocr_ms = ocr_res.latency_ms
                if not ocr_res.abstained and ocr_res.text_vi:
                    latest_ocr_txt = ocr_res.text_vi[:48]

            # 5. Track beliefs & VoI
            boxes_draw: List[Tuple[int, int, int, int, str, bool]] = []
            boxes = res[0].boxes if res else None
            if boxes is not None and len(boxes) > 0:
                names = yolo.names
                for i in range(len(boxes)):
                    cat = str(names.get(int(boxes.cls[i].item()), "obstacle"))
                    conf = float(boxes.conf[i].item())
                    x1, y1, x2, y2 = [float(v) for v in boxes.xyxyn[i].tolist()]
                    cx = 0.5 * (x1 + x2)
                    hr = _x_to_clock(cx)
                    zone = _clock_to_zone(hr)
                    z_proxy = max(0.4, min(7.0, 0.55 / max(0.08, x2 - x1)))
                    z_est = z_proxy
                    if latest_depth_m is not None:
                        dh, dw = latest_depth_m.shape
                        r0, r1 = max(0, int((y1 + 0.3 * (y2 - y1)) * dh)), min(dh, int((y2 - 0.3 * (y2 - y1)) * dh))
                        c0, c1 = max(0, int((x1 + 0.3 * (x2 - x1)) * dw)), min(dw, int((x2 - 0.3 * (x2 - x1)) * dw))
                        core = latest_depth_m[r0:max(r0 + 1, r1), c0:max(c0 + 1, c1)]
                        if core.size > 0:
                            z_est = float(np.clip(0.70 * float(np.median(core)) + 0.30 * z_proxy, 0.35, 8.0))

                    t_key = f"{cat}:{zone.value}"
                    dz_obs = None
                    if t_key in prev_track_z:
                        pz, pt = prev_track_z[t_key]
                        if 0.02 <= (now - pt) <= 0.6:
                            dz_obs = float(np.clip((z_est - pz) / (now - pt), -4.5, 4.5))
                    prev_track_z[t_key] = (z_est, now)

                    if (x2 - x1) >= 0.14:
                        baseline_alerts += 1
                    belief = tracker.update_detection(cat, zone, hr, z_est, now, dz_obs=dz_obs, confidence=conf, sharpness_ok=(gait_rep.status == "ok"))
                    is_warn = belief.collision_prob >= 0.45
                    vi_lbl = VI_NAMES.get(cat, cat)
                    boxes_draw.append((int(x1 * 816), int(y1 * 459), int(x2 * 816), int(y2 * 459), f"{vi_lbl}: {belief.z_m:.1f}m", is_warn))

                    if cat in ("person", "motorcycle", "car", "bicycle", "bus", "truck"):
                        dec = scheduler.evaluate_hazard(belief, ImpairmentProfile.BLIND, MobilityState.WALKING, now)
                        if dec.should_fire:
                            ecp_alerts += 1
                            latest_caption = dec.spoken_vi
                            if dec.tactile_waveform:
                                latest_haptic_txt = f"HAPTIC [{dec.tactile_waveform.code_label}]: {list(dec.tactile_waveform.pattern_ms)} ms"

            active_tracks = tracker.prune(now)
            pow_rep = power_gov.allocate(ImpairmentProfile.BLIND, MobilityState.WALKING, is_gait_apex=gait_rep.is_gait_apex)

            # --- Compose 1280x720 TriSense-Styled Dashboard ---
            canvas = Image.new("RGB", (1280, 720), (17, 21, 19))
            draw = ImageDraw.Draw(canvas)

            # Header (#1C422B)
            draw.rectangle((0, 0, 1280, 48), fill=(28, 66, 43))
            draw.text((16, 13), "TriSense / ECP v0.3 — Visual & Audio Assist (100% Local Edge AI)", font=f_hdr, fill=(240, 248, 243))
            draw.rounded_rectangle((875, 10, 1130, 38), radius=12, fill=(20, 44, 30), outline=(110, 231, 123))
            draw.text((888, 16), "Target: Snapdragon NPU (INT8)", font=f_sm, fill=(110, 231, 123))
            draw.rounded_rectangle((1142, 10, 1266, 38), radius=12, fill=(20, 44, 30), outline=(110, 231, 123))
            draw.text((1156, 16), "0-Pixel Privacy", font=f_sm, fill=(220, 245, 228))

            # Left Video Preview (14, 58, 830, 517)
            vid_rgb = cv2.cvtColor(cv2.resize(frame_bgr, (816, 459)), cv2.COLOR_BGR2RGB)
            canvas.paste(Image.fromarray(vid_rgb), (14, 58))
            _draw_reticle(draw, 22, 66, 800, 443)
            for bx1, by1, bx2, by2, lbl, is_warn in boxes_draw:
                col = (250, 204, 21) if is_warn else (110, 231, 123)
                ox1, oy1, ox2, oy2 = 14 + bx1, 58 + by1, 14 + bx2, 58 + by2
                draw.rectangle((ox1, oy1, ox2, oy2), outline=col, width=2)
                draw.rounded_rectangle((ox1, max(60, oy1 - 22), min(825, ox1 + len(lbl) * 7 + 14), max(80, oy1 - 2)), radius=6, fill=(17, 21, 19), outline=col)
                draw.text((ox1 + 6, max(63, oy1 - 19)), lbl, font=f_sm, fill=col)

            # Gait Gate pill top-left of video
            g_col = (110, 231, 123) if gait_rep.status == "ok" else (250, 204, 21)
            draw.rounded_rectangle((26, 68, 225, 92), radius=8, fill=(17, 21, 19), outline=g_col)
            draw.text((34, 73), f"GAIT: {gait_rep.status.upper()} | Sharp: {gait_rep.sharpness_score:.0f}", font=f_sm, fill=g_col)

            # Forest-Green Earphone Strip (14, 524, 830, 560)
            safest_hr = latest_corridor.safest_clock_hour if latest_corridor else 12
            clr_map = latest_corridor.polar_clearance_m if latest_corridor else {12: 4.5}
            draw.rounded_rectangle((14, 524, 830, 560), radius=8, fill=(37, 82, 55))
            strip_txt = f"Reading via earphone  |  Safest Path: {safest_hr}h ({clr_map.get(safest_hr, 4.5):.1f}m)"
            if latest_ocr_txt:
                strip_txt += f"  |  OCR: {latest_ocr_txt}"
            draw.text((26, 535), strip_txt[:96], font=f_reg, fill=(235, 250, 240))

            # Bottom Assistive Caption & Haptic Card (14, 568, 830, 706)
            draw.rounded_rectangle((14, 568, 830, 706), radius=10, fill=(25, 32, 28), outline=(42, 59, 49))
            draw.text((28, 580), latest_caption[:64], font=f_big, fill=(245, 250, 247))
            draw.text((28, 618), latest_haptic_txt, font=f_reg, fill=(250, 204, 21))
            spam_pct = (1.0 - ecp_alerts / max(1, baseline_alerts)) * 100.0
            draw.text((28, 650), f"Alert Spam Gate: Naive 2D YOLO = {baseline_alerts}  ->  ECP Kalman+VoI = {ecp_alerts} (-{spam_pct:.1f}%)", font=f_sub, fill=(110, 231, 123))
            draw.text((28, 676), f"Tactile Vibration Codes Ready (6 Profiles)  |  Frame {frame_idx+1}/{total_frames}", font=f_sm, fill=(145, 165, 152))

            # Right Column Card 1: 3D Depth & Polar Clearance (844, 58, 1266, 288)
            draw.rounded_rectangle((844, 58, 1266, 290), radius=10, fill=(25, 32, 28), outline=(42, 59, 49))
            draw.text((856, 66), "3D Depth (MPS) & Polar Clearance (10h-2h)", font=f_sub, fill=(160, 185, 170))
            if latest_depth_img is not None:
                canvas.paste(latest_depth_img, (854, 88))
            for idx_hr, hr in enumerate((10, 11, 12, 1, 2)):
                bx = 854 + idx_hr * 82
                is_s = hr == safest_hr
                draw.rounded_rectangle((bx, 246, bx + 76, 282), radius=6, fill=(37, 82, 55) if is_s else (17, 21, 19), outline=(110, 231, 123) if is_s else (42, 59, 49))
                draw.text((bx + 14, 250), f"{hr}h", font=f_sm, fill=(255, 255, 255))
                draw.text((bx + 14, 265), f"{clr_map.get(hr, 4.5):.1f}m", font=f_sm, fill=(110, 231, 123) if is_s else (180, 195, 185))

            # Right Column Card 2: Real Street Audio YAMNet + Green Waveform (844, 300, 1266, 474)
            draw.rounded_rectangle((844, 300, 1266, 474), radius=10, fill=(25, 32, 28), outline=(42, 59, 49))
            draw.text((856, 310), "Audio Assist — Live Street YAMNet (LiteRT)", font=f_sub, fill=(160, 185, 170))
            # 40-bar green waveform from real WAV
            for bi in range(40):
                ws0 = max(0, center_sample - 4000 + bi * 200)
                seg = audio_16k[ws0 : ws0 + 200]
                amp = float(np.sqrt(np.mean(seg * seg))) if len(seg) > 0 else 0.0
                bar_h = int(min(54, max(4, amp * 420)))
                bx = 860 + bi * 9.8
                draw.rectangle((bx, 370 - bar_h // 2, bx + 6, 370 + bar_h // 2), fill=(110, 231, 123))
            top_name, top_score = latest_sound_top[0]
            snd_line = f"{top_name} — {int(top_score * 100)}% confidence"
            if latest_sound_alert:
                snd_line = f"ALERT: {latest_sound_alert} ({int(top_score * 100)}%)"
            draw.text((858, 412), snd_line[:46], font=f_sub, fill=(250, 204, 21) if latest_sound_alert else (230, 245, 235))
            draw.text((858, 438), f"YAMNet Latency: {yamnet_ms:.2f} ms (XNNPACK)", font=f_sm, fill=(145, 165, 152))

            # Right Column Card 3: Kalman Tracks & Measured Latencies (844, 484, 1266, 706)
            draw.rounded_rectangle((844, 484, 1266, 706), radius=10, fill=(25, 32, 28), outline=(42, 59, 49))
            draw.text((856, 494), "Kalman Beliefs & Measured Edge Latencies", font=f_sub, fill=(160, 185, 170))
            for ti, trk in enumerate(active_tracks[:3]):
                ty = 520 + ti * 24
                draw.text((858, ty), f"{VI_NAMES.get(trk.category, trk.category)} ({trk.clock_hour}h)  Z={trk.z_m:.1f}m  P={trk.collision_prob:.0%}", font=f_reg, fill=(235, 242, 238))
            if not active_tracks:
                draw.text((858, 520), "No active close hazard tracks", font=f_reg, fill=(145, 165, 152))
            draw.line((856, 600, 1254, 600), fill=(42, 59, 49), width=1)
            draw.text((858, 610), f"YOLO11n: {yolo_ms:.1f} ms  |  Depth-3D: {depth_ms:.1f} ms", font=f_reg, fill=(110, 231, 123))
            draw.text((858, 634), f"YAMNet: {yamnet_ms:.2f} ms  |  ANE OCR: {ocr_ms:.1f} ms", font=f_reg, fill=(110, 231, 123))
            draw.text((858, 664), f"AI Subsystem Power: {pow_rep.total_power_mw:.0f} mW vs 2380 mW (-{pow_rep.power_saved_pct:.1f}%)", font=f_sm, fill=(200, 220, 208))

            if frame_idx == min(180, max(10, total_frames // 2)):
                canvas.save(str(preview_png))

            writer.write(cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR))
            frame_idx += 1
    finally:
        cap.release()
        writer.release()
        yamnet.stop()
        ocr.close()

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(silent_mp4),
            "-i", str(input_mp4),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(output_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    silent_mp4.unlink(missing_ok=True)
    return {
        "frames": frame_idx,
        "baseline_alerts": baseline_alerts,
        "ecp_alerts": ecp_alerts,
        "yolo_ms": yolo_ms,
        "depth_ms": depth_ms,
        "yamnet_ms": yamnet_ms,
        "ocr_ms": ocr_ms,
        "ocr_text": latest_ocr_txt,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(ROOT / "recordings" / "hcmc_pov_clip.mp4"))
    parser.add_argument("--audio", default=str(ROOT / "recordings" / "hcmc_pov_audio.wav"))
    parser.add_argument("--output", default="/Users/thundercock2/Desktop/ECP_HCMC_Street_Demo.mp4")
    parser.add_argument("--preview", default=str(ROOT / "recordings" / "preview_frame.png"))
    args = parser.parse_args()
    stats = render_demo(Path(args.input), Path(args.audio), Path(args.output), Path(args.preview))
    print("RENDER COMPLETE:", stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
