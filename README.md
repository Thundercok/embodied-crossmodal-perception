# Embodied Cross-Modal Perception

<p align="center">
  <strong>Hands-free chest-mounted sensory perception, Bayesian context arbitration, and cross-modal assistive communication across six visual, auditory, and speech impairment profiles.</strong>
</p>

<p align="center">
  <a href="https://github.com/Thundercok/embodied-crossmodal-perception/actions/workflows/ci.yml"><img src="https://github.com/Thundercok/embodied-crossmodal-perception/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Target-Android%20%28Kotlin%20%2F%20Compose%20%2F%20LiteRT%29-3DDC84.svg?style=flat-square" alt="Android Target" />
  <img src="https://img.shields.io/badge/License-MIT-black.svg?style=flat-square" alt="MIT License" />
</p>

---

> **Development Status: Active — ECP v0.3 (3D Corridor, Kalman-VoI, Local AI Systems & Real-Sensor FastAPI Studio).**
> The Python reference core (`ecp/`, including `SensorGovernor`, `normalize_intent`, deferred-queue eviction, and maximum-matching evaluation, covered by 175 unit tests—12 skipped when `httpx` is absent), reproducible benchmark suite (`scripts/run_benchmarks.py`), and live FastAPI Web Cockpit (`server/studio.py` with YOLO11n, Depth-Anything-V2-Small MPS, MediaPipe 21-joint Hands + 478-pt Face, live YAMNet mic, and Apple ANE `vi-VT` OCR) are implemented and verified. The native Android client (`android/`, Kotlin + Jetpack Compose + CameraX + LiteRT) is ready for Sprint 1 porting.
>
> *Lineage:* Evolved from our desktop hands-free intent inference work (`GestureFlow`), frozen at git tag `gestureflow-macos-final` and preserved under [`archive/gestureflow_macos_202612/`](archive/gestureflow_macos_202612/).

---

## 1. Problem Formulation

Dedicated assistive wearables (e.g., smart glasses) remain cost-prohibitive in developing regions, while free smartphone accessibility apps typically assume a **hand-held aiming posture**—causing arm fatigue, interfering with white-cane usage, and exposing the device to street snatching.

**Embodied Cross-Modal Perception (ECP)** targets a **commodity Android smartphone worn on a chest harness paired with a Bluetooth headset** (and optional BLE haptic band). The system mediates real-time Vietnamese perception and two-way communication ("seeing", "hearing", and "speaking") across **six sensory impairment profiles**:

| Profile ID | Target Group (VI) | Available Input Channels | Permissible Output Modalities |
|:---|:---|:---|:---|
| `blind` | Khiếm thị | Voice (`vi-VN`), Headset buttons | Low-latency TTS audio, Companion haptics |
| `deaf` | Khiếm thính | Touch, Basic sign language, Text | Large high-contrast captions, 3D sign avatar, Haptics |
| `mute` | Không nói được | Text, Quick phrases, Basic sign language | Synthesized `vi-VN` TTS, Visual display |
| `deaf_mute` | Điếc và câm | Basic sign language, Text, Quick phrases | High-contrast captions, 3D sign avatar, Haptics |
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

    Gate --> Vision["Dev 1: On-Device Vision & Sign<br/>(YOLO-Nano / LiteRT, ML Kit OCR, MobileFaceNet, MediaPipe 21-Joint)"]
    Gate --> Audio["Dev 2: On-Device Audio & Speech<br/>(YAMNet Env Sound, vi-VN ASR)"]

    Vision --> Math["ECP Algorithmic Core<br/>(1€ Anti-Shake, Projective TTC, 56-D Sign Invariants)"]
    Audio --> Fusion["O(1) Bayesian Embodied Context Fusion<br/>P(Task | X, Profile, Mobility)"]
    Math --> Fusion

    Fusion --> Arbiter["Preemptive Priority Alert Arbiter<br/>(SOS > Collision TTC > Env Sound > Scene/OCR > Chat)"]
    Vision -. "Opt-in Cloud Fallback" .-> VLM["FastAPI Vietnamese VLM Gateway (planned; prompt-preview stub today)"]
    VLM --> Arbiter

    Arbiter --> Out["Profile-Safe Sensory Routing<br/>(vi-VN TTS | High-Contrast Captions | 3D Avatar | Haptic Codes)"]
```

### Core Technical Mechanisms (`ecp/`)

1. **Monocular Time-to-Collision (TTC) via Optical Divergence (`ecp/vision/ttc.py`):**
   Rather than alerting on raw 2D bounding-box area (which causes continuous false alarms on stationary walls or parked vehicles), ECP fuses 1€-smoothed projective range $Z$ with radial optical expansion $\operatorname{div}\mathbf{v} = -\dot{Z}/Z$ to trigger warnings only on **imminent closing trajectories** ($\text{TTC} \le 2.5\text{s}$) or hard proximity breaches.
2. **56-D Canonical Invariant Sign Representation (`ecp/sign/hand_features.py`):**
   Normalizes MediaPipe's 21 hand landmarks for translation, palm-scale, in-plane rotation, and left/right handedness (taken from MediaPipe's handedness label when supplied, so palm-in and palm-out stay distinct; otherwise inferred geometrically, which merges them), guarded by a 25%-extended upper-head proximity gate so scratching the head or adjusting glasses does not misfire as sign language.
3. **$O(1)$ Bayesian Context Fusion & Preemptive Alert Arbiter (`ecp/arbitration/`):**
   Combines raw detector posteriors with `(ImpairmentProfile, MobilityState)` priors in a single pass over at most six tasks (not benchmarked), enforces per-zone anti-repeat cooldowns (with acute TTC-halving breakthrough), preempts ongoing OCR narration when a collision hazard appears, and guarantees profile-valid output channels. Voice requests reach the scheduler through `normalize_intent` (`ecp/arbitration/intent.py`), a fixed English/Vietnamese keyword table (with or without diacritics) for the four interactive intents; it is not a trained NLU model and has not been tested on real ASR transcripts.
4. **0-Pixel Privacy-Safe Flight Recorder & Event Evaluator (`ecp/telemetry/`, `ecp/eval/`):**
   Buffers 4.0 seconds of structural kinematics (refusing known raw-media keys and binary values unless explicitly consented) and computes event-level **Detection Recall** (triggers matched one-to-one to same-category windows as a maximum matching), **Miss Rate**, **95% Wilson Confidence Intervals**, **Idle False-Alarm Rate**, and **p50/p95 Latency (ms)**.

---

## 3. Repository Layout

```text
embodied-crossmodal-perception/
├── ecp/                         # Reference algorithmic core & deterministic parity baseline
│   ├── profiles.py              # 6 impairment profiles & Dev 1 <-> Dev 2 data contracts
│   ├── kinematics/one_euro.py   # Speed-adaptive 1€ anti-shake filter
│   ├── vision/ttc.py            # Optical divergence Time-to-Collision & lens occlusion check
│   ├── sign/hand_features.py    # 56-D invariant MediaPipe hand features & face-proximity gate
│   ├── arbitration/             # Bayesian context fusion, 3-tier power schedule, voice-intent keywords & AlertArbiter
│   ├── telemetry/ring_buffer.py # 0-pixel / 0-audio consent-enforcing 4s flight recorder
│   └── eval/metrics.py          # Recall, miss rate, Wilson CI, idle FA/min & p50/p95 latency
├── server/
│   └── app.py                   # FastAPI Vietnamese scene-description gateway (consent-gated)
├── android/
│   └── README.md                # Android sprint plan only (no Kotlin code yet)
├── docs/
│   └── ARCHITECTURE.md          # Dev 1 <-> Dev 2 interface specification & sprint breakdown
├── tests/
│   └── test_*.py                # 161 deterministic unit tests on synthetic inputs (no field data)
└── archive/
    └── gestureflow_macos_202612/# Frozen macOS Swift/CoreML GestureFlow milestone for reference
```

---

## 4. Quick Start & Verification

Run the deterministic unit tests:

```bash
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
```

Run the reproducible ablation & latency benchmark suite (generates [`docs/OFFLINE_VS_CLOUD_BENCHMARK.md`](docs/OFFLINE_VS_CLOUD_BENCHMARK.md)):

```bash
.venv/bin/python scripts/run_benchmarks.py
```

Launch the ECP v0.2 Real-Sensor FastAPI Studio (`http://127.0.0.1:8000`):

```bash
.venv/bin/python -m server.studio
# Or run the Phase 1 Scene API stub + endpoint tests:
# pip install -e ".[server,dev]" httpx && uvicorn server.app:create_fastapi_app --factory --reload --port 8000
```

See [`docs/MEETING_PLAYBOOK.md`](docs/MEETING_PLAYBOOK.md) for the 3-minute meeting demo script and [`docs/QVIC_2027_APPLICATION_DRAFT.md`](docs/QVIC_2027_APPLICATION_DRAFT.md) for the QVIC 2027 Local-AI application brief.

---

## 5. Implementation Roadmap (Two-Developer Split)

| Sprint | Dev 1 — Vision, Sign & Haptic Encoding | Dev 2 — Audio, Compose UI & Control |
|:---|:---|:---|
| **1** | CameraX harness, walking touch-lock, lens-occlusion detector, ML Kit text/signage OCR | Jetpack Compose shell, 6-profile selector, TalkBack compatibility, live large-text captions, `vi-VN` TTS |
| **2** | YOLO-Nano LiteRT obstacle/stair fine-tuning, Kotlin port of `ObstacleTTCEstimator`, FastAPI scene narration | `vi-VN` voice commands, preemptive `AlertArbiter` TTS queue, two-way conversation & quick phrases, YAMNet hazard sounds |
| **3** | Opt-in MobileFaceNet familiar-person registry (enroll/match/purge), MediaPipe 56-D basic sign recognition | Bluetooth headset & volume-chord shortcuts, Virtual Braille input, emergency SOS dispatch |
| **4** | 3D sign avatar rendering, obstacle haptic patterns & BLE wrist-band bridge (`blind_deaf`) | Environmental-sound & speech-to-haptic tactile encoding, field evaluation (`ecp.eval`) |

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the exact payload schemas between Dev 1 and Dev 2.

---

## License

MIT License. See [`LICENSE`](LICENSE).
