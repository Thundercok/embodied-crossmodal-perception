# ECP v0.3 — Real HCMC Street POV & 6-Profile Stress Benchmark

> Generated automatically by `scripts/run_street_stress_eval.py` on **Apple Silicon (M-series PoC, 16 GB RAM, MPS + ANE + LiteRT XNNPACK)** over real Ho Chi Minh City District 1 walking footage (`recordings/hcmc_pov_clip.mp4`, 362 frames @ 24.0 FPS, 15.08s + `hcmc_pov_audio.wav`).
> *Note: Host measurements below are Apple Silicon PoC timings, kept strictly separate from published Qualcomm AI Hub Snapdragon NPU reference figures.*

## 1. Real Street Alert-Spam & Arbitration Comparison

| Regime | Alerts Emitted | Reduction vs. Naive | Mechanism |
|:---|---:|---:|:---|
| **Naive 2D YOLO** | 1268 | 0.0% | Frame-by-frame obstacle box alerts |
| **ECP v0.1** (2D TTC + Cooldown) | 45 | 96.5% | Pinhole 2D TTC + priority cooldown |
| **ECP v0.3** (3D RANSAC + Kalman + VoI) | **22** | **98.3%** | 3D floor-plane + Kalman $P(\text{TTC}\le 2.5\text{s})$ + 3s VoI gate |

## 2. Real-Clip Module Latency (Apple Silicon PoC)

| Module | Runtime | p50 (ms) | p95 (ms) |
|:---|:---|---:|---:|
| YOLO11n (80 classes, 448px) | PyTorch / MPS | 24.1 | 45.44 |
| Depth-Anything-V2-Small | MPS fp16 | 23.45 | 30.14 |
| 3D RANSAC Corridor + Polar Radar | CPU NumPy | 5.96 | 9.37 |
| Apple Vision OCR (`vi-VT`, Gait-Gated) | Apple Neural Engine | 82.04 | 293.12 |
| YAMNet Acoustic Radar (521 classes) | LiteRT XNNPACK | 2.71 | 4.47 |

- **Gait-Gated OCR:** 21 sharp keyframes accepted, 10 motion-blurred frames rejected; extracted signs: `['NGAY — RA BI TEE — (05/6/1911', 'Vikki — Digitol Bonk — NGÀY BẢ — RA DI TIME |', 'Vikki — Digital Bank — LE K — THICH LA', 'AN NINH — E1BGA001D - TPP.AN.1/ — ĐT: 19001122 — aRT', 'aRT — GALLERY']`.
- **Real Street Audio:** 0 hazard audio triggers; top classes: `[('Music', 29)]`.

## 3. Six-Profile Modality & Privacy Stress Test

| Profile | Allowed Channels | Delivered | Forbidden Violations | Raw Media Leaks | AI Subsystem Power (mW) | Savings vs 30 FPS (2380 mW) |
|:---|:---|---:|---:|---:|---:|---:|
| `blind` | haptic_code, tts_audio | 21 | **0** | **0** | 343.5 | **85.6%** |
| `deaf` | haptic_code, sign_avatar, visual_caption | 21 | **0** | **0** | 12.0 | **99.5%** |
| `mute` | tts_audio, visual_caption | 21 | **0** | **0** | 12.0 | **99.5%** |
| `deaf_mute` | haptic_code, sign_avatar, visual_caption | 21 | **0** | **0** | 12.0 | **99.5%** |
| `blind_mute` | haptic_code, tts_audio | 21 | **0** | **0** | 343.5 | **85.6%** |
| `blind_deaf` | haptic_code | 21 | **0** | **0** | 343.5 | **85.6%** |
