# Embodied Cross-Modal Perception

<p align="center">
  <strong>Hands-free chest-mounted sensory perception, Bayesian context arbitration, and cross-modal assistive communication across six visual, auditory, and speech impairment profiles.</strong>
</p>

<p align="center">
  <a href="https://github.com/Thundercok/embodied-crossmodal-perception/actions/workflows/ci.yml"><img src="https://github.com/Thundercok/embodied-crossmodal-perception/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Android%20client-scaffold%20(not%20compiled)-lightgrey.svg?style=flat-square" alt="Android client scaffold" />
  <img src="https://img.shields.io/badge/License-MIT-black.svg?style=flat-square" alt="MIT License" />
</p>

---

> **Development Status: experimental desktop prototype, ECP v0.3, plus a separate spatial-hearing prototype.** What runs today:
> - **Python reference core (`ecp/`):** arbitration, governors, intent keywords, TTC, privacy ring buffer, evaluation metrics. 208 unit tests on synthetic inputs, run in CI on Python 3.10-3.12 (13 skip when `fastapi`/`httpx` are absent). No field data and no phone measurements.
> - **Desktop studio (`server/studio.py`) and benchmark scripts (`scripts/`):** run YOLO11n, Depth-Anything-V2-Small, MediaPipe Face, YAMNet and OCR on a laptop. They need the `studio` extra (below) plus model files under `weights/`, which are not in the repo; the OCR helper and MPS paths are macOS/Apple Silicon only. CI does not run them.
> - **Spatial hearing prototype (`spatial_hearing/`):** laptop camera overlay for deaf and hard-of-hearing users. Replay mode runs without a webcam. Live mode needs a normal webcam and mic. YAMNet, face landmarks, and Vietnamese ASR need the `hearing` extra and local weights. Direction needs at least 3 mic channels; a laptop mic falls back to “no direction”. IMU, mmWave radar, the haptic wristband, and Snapdragon NPU deployment are stubbed or still ahead. See [`docs/SPATIAL_HEARING.md`](docs/SPATIAL_HEARING.md).
> - **Android client: scaffold only.** `android/` holds a few Kotlin core classes and parity tests that have never been compiled; there is no app screen yet.
>
> *Lineage:* Evolved from our desktop hands-free intent inference work (`GestureFlow`), frozen at git tag `gestureflow-macos-final` and preserved under [`archive/gestureflow_macos_202612/`](archive/gestureflow_macos_202612/).

---

## 1. Problem Formulation

Dedicated assistive wearables (e.g., smart glasses) remain cost-prohibitive in developing regions, while free smartphone accessibility apps typically assume a **hand-held aiming posture**—causing arm fatigue, interfering with white-cane usage, and exposing the device to street snatching.

**Embodied Cross-Modal Perception (ECP)** targets a **commodity Android smartphone worn on a chest harness paired with a Bluetooth headset** (and optional BLE haptic band). The system mediates real-time Vietnamese perception and two-way communication ("seeing", "hearing", and "speaking") across **six sensory impairment profiles**:

| Profile ID | Target Group (VI) | Available Input Channels | Permissible Output Modalities |
|:---|:---|:---|:---|
| `blind` | Khiếm thị | Voice (`vi-VN`), Headset buttons | Low-latency TTS audio, Companion haptics |
| `deaf` | Khiếm thính | Touch, Text | Large high-contrast captions, Haptics |
| `mute` | Không nói được | Text, Quick phrases | Synthesized `vi-VN` TTS, Visual display |
| `deaf_mute` | Điếc và câm | Text, Quick phrases | High-contrast captions, Haptics |
| `blind_mute` | Mù và câm | Headset/volume chords, Virtual Braille | Synthesized `vi-VN` TTS (outward & ear), Haptics |
| `blind_deaf` | Mù và điếc | Hardware button chords, Virtual Braille | **Structured tactile/haptic codes only** (phone + wrist band) |

### Hard Operational Constraints
1. **Hands-free & White-Cane Complementary:** On-device obstacle and stair warnings run locally with bounded latency and explicitly **complement** (never replace) a physical white cane.
2. **Torso-Sway & Mis-Touch Resilience:** Must filter walking camera oscillation, detect lens occlusion by clothing/hands, lock accidental screen touches while walking, and suppress repetitive obstacle chatter.
3. **Thermal & Battery Envelope (target):** Cascaded sensor scheduling should avoid burning 30 FPS across YOLO, ML Kit, MediaPipe, and YAMNet simultaneously. The stateless lookup (`recommended_sensor_schedule`) picks a camera FPS from profile, mobility state, and voice intent; `SensorGovernor` (`ecp/arbitration/governor.py`) wraps it with dwell-time hysteresis and battery/thermal throttling. Both are unit-tested on synthetic inputs only; there is no IMU or luma input yet and nothing has been measured on a phone.
4. **Strict Biometric Consent:** Faces, raw images, and raw voice audio are **never** stored or uploaded without explicit prior opt-in consent. Diagnostic telemetry goes through a ring buffer that refuses known raw-media keys and binary blobs unless consent is set (a guard, not a schema: it cannot detect pixels stored under arbitrary numeric fields).

---

## 2. System Architecture

```mermaid
flowchart TD
    Sensors["Chest Smartphone Sensors<br/>(CameraX, Bluetooth Mic, IMU, Hardware Buttons)"]
    Sensors --> Gate["3-Tier Sensor Scheduler + Governor<br/>(profile + mobility + voice intent, dwell + battery/thermal; IMU/luma wake-up planned)"]

    Gate --> Vision["Dev 1: On-Device Vision<br/>(YOLO-Nano / LiteRT, ML Kit OCR, MobileFaceNet)"]
    Gate --> Audio["Dev 2: On-Device Audio & Speech<br/>(YAMNet Env Sound, vi-VN ASR)"]

    Vision --> Math["ECP Algorithmic Core<br/>(1€ Anti-Shake, Projective TTC)"]
    Audio --> Fusion["O(1) Bayesian Embodied Context Fusion<br/>P(Task | X, Profile, Mobility)"]
    Math --> Fusion

    Fusion --> Arbiter["Preemptive Priority Alert Arbiter<br/>(SOS > Collision TTC > Env Sound > Scene/OCR > Chat)"]
    Vision -. "Opt-in Cloud Fallback" .-> VLM["FastAPI Vietnamese VLM Gateway (planned; prompt-preview stub today)"]
    VLM --> Arbiter

    Arbiter --> Out["Profile-Safe Sensory Routing<br/>(vi-VN TTS | High-Contrast Captions | Haptic Codes)"]
```

### Core Technical Mechanisms (`ecp/`)

1. **Monocular Time-to-Collision (TTC) via Optical Divergence (`ecp/vision/ttc.py`):**
   Rather than alerting on raw 2D bounding-box area (which causes continuous false alarms on stationary walls or parked vehicles), ECP fuses 1€-smoothed projective range $Z$ with radial optical expansion $\operatorname{div}\mathbf{v} = -\dot{Z}/Z$ to trigger warnings only on **imminent closing trajectories** ($\text{TTC} \le 2.5\text{s}$) or hard proximity breaches.
2. **$O(1)$ Bayesian Context Fusion & Preemptive Alert Arbiter (`ecp/arbitration/`):**
   Combines raw detector posteriors with `(ImpairmentProfile, MobilityState)` priors in a single pass over at most five tasks (not benchmarked), enforces per-zone anti-repeat cooldowns (with acute TTC-halving breakthrough), preempts ongoing OCR narration when a collision hazard appears, and guarantees profile-valid output channels. Voice requests reach the scheduler through `normalize_intent` (`ecp/arbitration/intent.py`), a fixed English/Vietnamese keyword table (with or without diacritics) for the three interactive intents; it is not a trained NLU model and has not been tested on real ASR transcripts.
3. **0-Pixel Privacy-Safe Flight Recorder & Event Evaluator (`ecp/telemetry/`, `ecp/eval/`):**
   Buffers 4.0 seconds of structural kinematics (refusing known raw-media keys and binary values unless explicitly consented) and computes event-level **Detection Recall** (triggers matched one-to-one to same-category windows as a maximum matching), **Miss Rate**, **95% Wilson Confidence Intervals**, **Idle False-Alarm Rate**, and **p50/p95 Latency (ms)**.

---

## 3. Repository Layout

```text
embodied-crossmodal-perception/
├── ecp/                         # Reference algorithmic core & deterministic parity baseline
│   ├── profiles.py              # 6 impairment profiles & Dev 1 <-> Dev 2 data contracts
│   ├── kinematics/one_euro.py   # Speed-adaptive 1€ anti-shake filter
│   ├── vision/ttc.py            # Optical divergence Time-to-Collision & lens occlusion check
│   ├── arbitration/             # Bayesian context fusion, 3-tier power schedule, voice-intent keywords & AlertArbiter
│   ├── telemetry/ring_buffer.py # 0-pixel / 0-audio consent-enforcing 4s flight recorder
│   └── eval/metrics.py          # Recall, miss rate, Wilson CI, idle FA/min & p50/p95 latency
├── spatial_hearing/             # Laptop spatial-hearing prototype (replay + live overlay)
├── server/
│   ├── app.py                   # FastAPI Vietnamese scene-description gateway (consent-gated stub)
│   └── studio.py                # Desktop real-sensor studio (needs the `studio` extra + weights/)
├── scripts/                     # run_benchmarks.py, render_street_demo.py (need the `studio` extra + weights/)
├── demo/                        # live_demo.py
├── android/
│   └── README.md                # Uncompiled Kotlin scaffold: status and module list
├── docs/
│   └── ARCHITECTURE.md          # Dev 1 <-> Dev 2 interface specification & sprint breakdown
├── tests/
│   └── test_*.py                # 183 deterministic unit tests on synthetic inputs (no field data)
└── archive/
    ├── sign_language_202612/    # Removed hand-sign spotter (not part of the product)
    └── gestureflow_macos_202612/# Frozen macOS Swift/CoreML GestureFlow milestone for reference
```

---

## 4. Quick Start & Verification

Run the deterministic unit tests (core needs only numpy; `.[server]` plus `httpx` runs the endpoint tests too):

```bash
pip install -e ".[server]" httpx
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
```

The benchmark suite and the studio need the heavy model stack and local model files. Install the extra, then put `yolo11n.pt`, `yamnet.tflite`, `face_landmarker.task` and the macOS OCR helper `ane_ocr_helper` in `weights/` (git-ignored, not shipped). `scripts/score_gesture_trial.py` also needs `hand_landmarker.task`:

```bash
pip install -e ".[studio]"
```

Run the reproducible ablation & latency benchmark suite (generates [`docs/OFFLINE_VS_CLOUD_BENCHMARK.md`](docs/OFFLINE_VS_CLOUD_BENCHMARK.md)):

```bash
.venv/bin/python scripts/run_benchmarks.py
```

Launch the ECP v0.3 Real-Sensor FastAPI Studio (`http://127.0.0.1:8000`):

```bash
.venv/bin/python -m server.studio
# Or run the Phase 1 Scene API stub + endpoint tests:
# pip install -e ".[server,dev]" httpx && uvicorn server.app:create_fastapi_app --factory --reload --port 8000
```

Spatial hearing prototype (replay demo, no camera required after the fixture is built):

```bash
pip install -e ".[hearing]"
python scripts/download_spatial_hearing_weights.py
python -m spatial_hearing --demo --ui browser
```

See [`docs/SPATIAL_HEARING.md`](docs/SPATIAL_HEARING.md) for live mode, what is stubbed, and the Snapdragon next steps.

See [`docs/MEETING_PLAYBOOK.md`](docs/MEETING_PLAYBOOK.md) for the 3-minute meeting demo script.

---

## 5. Implementation Roadmap (Two-Developer Split)

| Sprint | Dev 1 — Vision & Haptic Encoding | Dev 2 — Audio, Compose UI & Control |
|:---|:---|:---|
| **1** | CameraX harness, walking touch-lock, lens-occlusion detector, ML Kit text/signage OCR | Jetpack Compose shell, 6-profile selector, TalkBack compatibility, live large-text captions, `vi-VN` TTS |
| **2** | YOLO-Nano LiteRT obstacle/stair fine-tuning, Kotlin port of `ObstacleTTCEstimator`, FastAPI scene narration | `vi-VN` voice commands, preemptive `AlertArbiter` TTS queue, two-way conversation & quick phrases, YAMNet hazard sounds |
| **3** | Opt-in MobileFaceNet familiar-person registry (enroll/match/purge) | Bluetooth headset & volume-chord shortcuts, Virtual Braille input, emergency SOS dispatch |
| **4** | Obstacle haptic patterns & BLE wrist-band bridge (`blind_deaf`) | Environmental-sound & speech-to-haptic tactile encoding, field evaluation (`ecp.eval`) |

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the exact payload schemas between Dev 1 and Dev 2.

---

## License

MIT License. See [`LICENSE`](LICENSE).
