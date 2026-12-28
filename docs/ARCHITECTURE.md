# System Architecture & Dev 1 ↔ Dev 2 Interface Specification

## 1. Cross-Developer Boundary Contracts

To allow **Dev 1 (Camera, Vision, Sign & Obstacle Haptics)** and **Dev 2 (Audio, Compose Shell, Speech & Control)** to build in parallel without blocking each other, all cross-module communication passes through two immutable contracts mirrored from [`ecp/profiles.py`](../ecp/profiles.py):

### Dev 1 → Dev 2: `PerceptionEvent`
```json
{
  "category": "stairs",
  "direction": "center",
  "confidence": 0.91,
  "timestamp": 142.350,
  "distance_m": 1.45,
  "ttc_s": 1.62,
  "priority": 40,
  "text_payload": ""
}
```
- **`priority` tiers:**
  - `50` (`SOS_EMERGENCY`): Highest priority; bypasses all cooldowns (caregiver notification is not implemented).
  - `40` (`COLLISION_HAZARD`): Approaching obstacle (`ttc_s <= 2.5`), stairs/drop-off, or occluded lens while walking; preempts ongoing TTS narration.
  - `30` (`ENV_SOUND_ALERT`): YAMNet vehicle horn, siren, doorbell, or name/call detection.
  - `20` (`SCENE_AND_OCR`): Signage text (filtered for blur/confidence abstention), cloud VLM scene summary, or familiar-face match.
  - `10` (`CONVERSATION`): Two-way dialogue utterances and quick-phrase playback.

### Dev 2 → Dev 1: `ControlDirective`
```json
{
  "profile": "blind",
  "mobility": "walking",
  "voice_command": null,
  "touch_locked": true,
  "active_pipelines": ["obstacle_yolo", "occlusion_guard"]
}
```

---

## 2. Porting Reference Map (Python Core → Android Kotlin)

| Responsibility | Python Reference (`ecp/`) | Target Android Package (`com.ecp.client`) |
|:---|:---|:---|
| 6 Profiles & Modality Guards | `ecp/profiles.py` | `core.model.ImpairmentProfile` |
| Torso-Sway Anti-Shake & Gait Gate | `ecp/kinematics/one_euro.py`, `ecp/vision/gait_keyframe.py` | `vision.kinematics.OneEuroFilter` |
| 3D RANSAC Corridor & TTC | `ecp/vision/corridor3d.py`, `ecp/vision/ttc.py` | `vision.hazard.Corridor3dEstimator` |
| 62-D MediaPipe Sign Spotter | `ecp/sign/hand_features.py`, `ecp/sign/temporal_spotter.py` | `vision.sign.TemporalSignSpotter` |
| Kalman Belief & VoI Scheduler | `ecp/arbitration/kalman_belief.py`, `ecp/arbitration/voi_scheduler.py` | `arbitration.VoIChannelScheduler` |
| Sensor Governor & Voice Intent | `ecp/arbitration/governor.py`, `ecp/arbitration/intent.py` | `arbitration.SensorGovernor` |
| Preemptive Gate & Deferred Queue | `ecp/arbitration/arbiter.py` | `arbitration.AlertArbiter` |
| Live YAMNet & Personal Sound | `ecp/audio/sound_radar.py` | `audio.SoundRadarEngine` |
| Selective OCR & Face Registry | `ecp/ocr/vietnamese_ocr.py`, `ecp/vision/face_registry.py` | `vision.ocr` / `vision.face` |
| Spatial & Dialogue Haptic Codec | `ecp/haptics/tactile_codec.py` | `haptics.TactileCodec` |
| 0-Pixel 4s Incident Ring Buffer | `ecp/telemetry/ring_buffer.py` | `telemetry.PrivacySafeRingBuffer` |
| Offline Recall / Miss / Latency Eval | `ecp/eval/metrics.py`, `scripts/run_benchmarks.py` | Desktop CLI over exported JSONL logs |

---

## 3. Quantitative Evaluation Protocol

Every sprint milestone must export anonymized structural JSONL session logs (via the 0-pixel telemetry schema) and evaluate through `ecp.eval.evaluate_event_stream` to report:
1. **Detection Recall & 95% Wilson CI** (*Tỷ lệ nhận diện đúng*)
2. **Miss Rate** (*Tỷ lệ bỏ sót*)
3. **Idle False-Alarm Rate (events/min)** (*Tỷ lệ báo nhầm / báo lặp*)
4. **End-to-End Trigger Latency (`p50`, `p95` ms)** (*Độ trễ phản hồi*)
