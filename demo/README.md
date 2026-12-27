# ECP Live Demo (YOLO11n + TTC + 6 Profiles)

Screen-recordable live prototype wired directly to the `ecp/` reference core.

## Setup
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python ultralytics opencv-python pillow numpy
```

## Run
```bash
# Verify YOLO11n load, occlusion guard, preemption, haptic routing & 0-pixel dump (no GUI)
.venv/bin/python demo/live_demo.py --headless-check

# Live webcam demo with macOS Vietnamese voice ("Linh")
.venv/bin/python demo/live_demo.py

# Recorded street/sidewalk video
.venv/bin/python demo/live_demo.py --video path/to/video.mp4 --no-tts
```

## Controls (for recording a 60-second application video)
- `1`–`6`: switch sensory impairment profile (`6` = `blind_deaf` haptic-only).
- `w`: cycle mobility state (`walking` / `stationary` / `conversing`).
- `o`: trigger Vietnamese OCR narration (walk toward camera to demonstrate hazard **preemption**).
- `h`: simulate `YAMNet` vehicle horn alert (`ENV_SOUND_ALERT`).
- `s`: trigger `SOS_EMERGENCY`.
- `d`: dump trailing 4.0-second **0-pixel** JSONL log to `incidents/`.
- `q` / `ESC`: quit.
