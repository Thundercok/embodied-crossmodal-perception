#!/usr/bin/env python3
"""Download the MediaPipe weights used by the spatial hearing prototype.

faster-whisper downloads its own CTranslate2 checkpoint on first ASR run.
"""

from __future__ import annotations

from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
FILES = {
    "yamnet.tflite": "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}


def main() -> int:
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dest = WEIGHTS / name
        if dest.is_file() and dest.stat().st_size > 0:
            print(f"present {dest}")
            continue
        print(f"download {url}")
        urllib.request.urlretrieve(url, dest)
        print(f"wrote {dest} ({dest.stat().st_size} bytes)")
    print("ASR: first run of python -m spatial_hearing downloads faster-whisper weights into the local cache.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
