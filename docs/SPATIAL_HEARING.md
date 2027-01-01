# Spatial hearing prototype

Laptop prototype for deaf and hard-of-hearing users. The camera view places non-speech sounds where they come from and anchors Vietnamese captions next to the face that is speaking. Low-confidence words and events stay marked instead of being shown as certain.

This sits beside the existing ECP core. It reuses the 1-euro filter, YAMNet hazard label groups, haptic direction codes, and the latency percentile helper. It does not replace `ecp/`, `server/`, or the archive.

## Problem

A deaf user looking at a room or a street needs two things at once:

1. Safety and attention sounds — car horn, doorbell, someone calling, alarm — shown as labeled markers with a direction.
2. Speech shown as live Vietnamese captions next to the person who is actually talking.

A confident wrong caption or a horn drawn on the wrong side is worse than an explicit “not sure”. The prototype therefore fuses voice activity with mouth motion and lowers confidence when those disagree.

The long-term target is on-device Snapdragon NPU inference with a multi-sensor rig: 4-mic array, camera, IMU for world-stable overlays, mmWave radar for silent approaching objects, and a haptic wristband. The laptop code talks to those sensors through a small abstraction so the same pipeline can run on replayed files today.

## Architecture

```mermaid
flowchart LR
    subgraph Sensors
      Cam[Camera or replay video]
      Mic[Mic array or WAV]
      Imu[IMU stub]
      Radar[mmWave stub]
    end

    Cam --> Faces[MediaPipe face landmarks]
    Faces --> Mouth[Mouth-opening activity]
    Mic --> Vad[Energy VAD]
    Mic --> Doa[GCC-PHAT / SRP-PHAT]
    Mic --> Yam[YAMNet events]
    Mic --> Asr[faster-whisper Vietnamese ASR]

    Mouth --> Speak[Active speaker]
    Vad --> Speak
    Yam --> Fuse[Uncertainty fusion]
    Doa --> Fuse
    Asr --> Fuse
    Speak --> Fuse
    Imu --> Overlay[Camera overlay]
    Radar --> Overlay
    Fuse --> Overlay
    Overlay --> Ui[Browser UI or OpenCV window]
    Fuse --> Hap[Haptic stub]
```

Sensor contracts live in `spatial_hearing/sensors.py`:

- `CameraSource`, `MicSource`, `ImuSource`, `RadarSource`, `HapticSink`
- Live laptop implementations for webcam and the built-in mic
- Replay implementations for a video file plus a multichannel WAV
- Stub IMU, radar, and haptic sink with the same call shape the rig will use

Direction uses the reference channel only for YAMNet and ASR. Averaging delayed microphones comb-filters a horn and can hide it. DOA still consumes every channel. With 1–2 channels the live path returns no direction.

## What is real vs stubbed

| Piece | Status |
|---|---|
| Webcam + built-in mic live loop | Implemented. This cloud VM has neither device, so the checked run used replay. |
| Replay of video + multichannel WAV | Implemented. `--demo` builds a local fixture under `recordings/` (git-ignored). |
| GCC-PHAT and SRP-PHAT | Implemented and unit-tested on synthetic delays. |
| 1–2 channel direction fallback | Implemented. |
| YAMNet safety/attention mapping | Implemented when `weights/yamnet.tflite` and the `hearing` extra are present. |
| Vietnamese captions | faster-whisper, default `tiny`, `language=vi`. `--asr-model small` is supported. |
| Active speaker from mouth motion + VAD | Implemented. |
| Uncertainty marks | Implemented for words, events, and cross-modal disagreement. |
| Per-stage latency summary | Implemented. |
| IMU world-stable overlay | Math is implemented; live IMU is a stub that returns identity pose. |
| mmWave radar | Stub returns no detections. Overlay can draw a detection if one is supplied. |
| Haptic wristband | Stub records pulses; direction codes reuse `ecp.haptics`. |
| Snapdragon NPU / Qualcomm AI Hub | Not deployed. See next steps. |
| PhoWhisper | Not wired. faster-whisper multilingual tiny/small is the current ASR. |

## Setup

```bash
pip install -e ".[hearing]"
python scripts/download_spatial_hearing_weights.py
```

Weights stay out of git:

- `weights/yamnet.tflite`
- `weights/face_landmarker.task`
- faster-whisper downloads its CTranslate2 checkpoint on the first ASR run

`--demo` also needs `espeak-ng` for a Vietnamese speech clip and `ffmpeg` to convert the downloaded horn sample. The horn file is fetched at demo time from Wikimedia Commons and is not committed.

## How to run

Replay demo, no camera or mic required:

```bash
python -m spatial_hearing --demo --ui browser
# open http://127.0.0.1:8765
```

Headless replay, prints the latency summary:

```bash
python -m spatial_hearing --demo --ui none
```

Live laptop:

```bash
python -m spatial_hearing --live --ui browser
```

Replay your own files:

```bash
python -m spatial_hearing --replay path/to/video.mp4 path/to/audio.wav --ui browser
```

OpenCV window instead of the browser: `--ui opencv` (press `q` to quit).

Unit tests for DOA, fusion, speaker selection, VAD, and WAV I/O need only numpy:

```bash
python3 -m unittest discover -s tests -p "test_spatial_hearing*.py" -v
```

## Next steps for the Snapdragon rig

1. Export YAMNet, the face landmarker, and a Whisper/PhoWhisper small encoder-decoder to LiteRT or QNN, then profile them on Qualcomm AI Hub the same way `scripts/profile_snapdragon_qaihub.py` already sketches for the ECP studio models. Keep int8 / W8A8 where the accuracy drop is acceptable.
2. Replace `LiveMic` with a 4-mic USB or I2S array and pass the measured geometry into `ArrayGeometry` instead of the default 4.5 cm ring.
3. Replace `StubImu` with the phone or glasses IMU and keep using `stabilize_point` so markers stay world-fixed while the camera moves.
4. Add a real mmWave reader that fills `RadarDetection` for silent approaching objects, and fuse those markers with the existing overlay.
5. Drive the wristband from the haptic stub using the existing left/center/right pulse codes.
6. Swap faster-whisper tiny for a PhoWhisper small checkpoint once a quantizable on-device runtime is chosen.
7. Measure end-to-end latency and false “certain” captions on real Vietnamese conversation, not only the synthetic replay clip.
