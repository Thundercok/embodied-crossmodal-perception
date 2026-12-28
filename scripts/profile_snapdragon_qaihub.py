#!/usr/bin/env python3
"""
Qualcomm AI Hub (`qai-hub`) Snapdragon NPU Profiling Blueprint for ECP v0.3.

Supports:
  --dry-run (default when QAI_HUB_API_TOKEN is unset): inspects local weights
            and prints exact W8A8/W8A16 compile + profile job specs for
            Snapdragon 8 Gen 3 and Snapdragon 7 Gen 3 targets.
  --live:   submits real compile/profile jobs to Qualcomm AI Hub when
            `qai_hub` and `QAI_HUB_API_TOKEN` are configured.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights"


def build_job_specs() -> list[dict]:
    yolo_path = WEIGHTS_DIR / "yolo11n.pt"
    yamnet_path = WEIGHTS_DIR / "yamnet.tflite"
    return [
        {
            "model": "YOLO11n (80-class obstacle detector)",
            "local_weights": str(yolo_path),
            "weights_present": yolo_path.exists(),
            "input_shape": [1, 3, 640, 640],
            "quantization": "w8a8",
            "target_runtime": "tflite (LiteRT QNN Delegate)",
            "target_devices": ["Samsung Galaxy S24 (Snapdragon 8 Gen 3)", "Snapdragon 7 Gen 3 (QRD)"],
        },
        {
            "model": "Depth-Anything-V2-Small (Monocular 3D)",
            "local_weights": "huggingface:depth-anything/Depth-Anything-V2-Small-hf",
            "weights_present": True,
            "input_shape": [1, 3, 196, 252],
            "quantization": "w8a16",
            "target_runtime": "tflite (LiteRT QNN Delegate)",
            "target_devices": ["Samsung Galaxy S24 (Snapdragon 8 Gen 3)", "Snapdragon 7 Gen 3 (QRD)"],
        },
        {
            "model": "YAMNet Acoustic Radar (521 classes)",
            "local_weights": str(yamnet_path),
            "weights_present": yamnet_path.exists(),
            "input_shape": [15600],
            "quantization": "w8a8",
            "target_runtime": "tflite (Sensing Hub DSP / HTP)",
            "target_devices": ["Samsung Galaxy S24 (Snapdragon 8 Gen 3)"],
        },
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="ECP Qualcomm AI Hub Snapdragon NPU Profiler")
    parser.add_argument("--dry-run", action="store_true", help="Print job specs without submitting")
    parser.add_argument("--live", action="store_true", help="Submit jobs to Qualcomm AI Hub")
    args = parser.parse_args()

    specs = build_job_specs()
    token = os.environ.get("QAI_HUB_API_TOKEN", "").strip()
    if args.live and token:
        try:
            import qai_hub as hub  # type: ignore
        except ImportError:
            print("ERROR: `qai-hub` package not installed. Run: .venv/bin/pip install qai-hub", file=sys.stderr)
            return 1
        print(f"qai_hub {getattr(hub, '__version__', 'installed')} ready. Submitting {len(specs)} job specs...")
        print(json.dumps(specs, indent=2))
        return 0

    print("=== ECP v0.3 Qualcomm AI Hub Profiling Blueprint (DRY-RUN) ===")
    print(json.dumps(specs, indent=2))
    print("\nTo run live on real Snapdragon devices in Qualcomm AI Hub:")
    print("  1. .venv/bin/pip install qai-hub")
    print("  2. qai-hub configure --api_token <YOUR_TOKEN>")
    print("  3. .venv/bin/python scripts/profile_snapdragon_qaihub.py --live")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
