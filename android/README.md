# Android Client Workspace (`android/`)

Target native Android application workspace for **Embodied Cross-Modal Perception**:

- **Language & UI:** Kotlin 2.0+, Jetpack Compose, Material 3 high-contrast accessibility tokens, full TalkBack semantics.
- **Camera & On-Device Vision (Dev 1):**
  - `CameraX` (`ImageAnalysis` YUV_420_888 stream with Luma plane fast-path for lens-occlusion check and tier-0 wake-up).
  - `LiteRT` (TFLite GPU/NNAPI delegate) running fine-tuned **YOLO-Nano** (obstacles & stairs), **MobileFaceNet** (opt-in familiar-person matching), and the **56-D Sign Posture MLP/TCN**.
  - `ML Kit` Text Recognition v2 (Vietnamese Latin signage) & Face Detection (bounding-box crop + upper-head intentionality gate).
  - `MediaPipe Tasks Vision` Hand Landmarker (21 joints → `CanonicalHandExtractor`).
- **Audio, Speech, Storage & Haptics (Dev 2):**
  - `SpeechRecognizer` & `TextToSpeech` (`vi-VN` locale) wrapped by preemptive `AlertArbiter`.
  - `LiteRT Audio` running **YAMNet** for horn, siren, doorbell, and call alerts.
  - `Room` local database (encrypted consent flags, quick-phrase templates, opt-in face embeddings with one-tap purge).
  - `Vibrator` / `VibrationEffect` waveform composer + optional BLE GATT wrist-band bridge for `blind_deaf` tactile codes.

Before implementing any stateful filter or arbitration rule in Kotlin, check [`ecp/`](../ecp/) and [`tests/test_ecp_core.py`](../tests/test_ecp_core.py) to ensure identical numerical thresholds and edge-case behavior.
