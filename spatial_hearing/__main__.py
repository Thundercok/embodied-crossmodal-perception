"""CLI: python -m spatial_hearing --live | --replay VIDEO WAV | --demo"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spatial_hearing.demo_fixture import build_demo_fixture
from spatial_hearing.pipeline import SpatialHearingPipeline
from spatial_hearing.sensors import LiveCamera, LiveMic, ReplayCamera, ReplayMic, SensorHub, StubImu, StubRadar
from spatial_hearing.ui import run_browser, run_opencv_window


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spatial hearing laptop prototype")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="Webcam + built-in mic")
    mode.add_argument("--replay", nargs=2, metavar=("VIDEO", "WAV"), help="Replay a video and WAV")
    mode.add_argument("--demo", action="store_true", help="Build and replay the local synthetic fixture")
    parser.add_argument("--ui", choices=("browser", "opencv", "none"), default="browser")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--asr-model", default="tiny", help="faster-whisper size: tiny, base, small")
    parser.add_argument("--no-asr", action="store_true")
    parser.add_argument("--no-yamnet", action="store_true")
    parser.add_argument("--no-faces", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--camera", type=int, default=0)
    return parser.parse_args()


def build_hub(args: argparse.Namespace) -> SensorHub:
    if args.live:
        camera = LiveCamera(index=args.camera)
        mic = LiveMic(sample_rate=16000)
        hop = 1600
        return SensorHub(camera, mic, StubImu(), StubRadar(), hop_samples=hop, source="live")

    if args.demo:
        video, wav = build_demo_fixture()
    else:
        video, wav = Path(args.replay[0]), Path(args.replay[1])
    camera = ReplayCamera(video, loop=False)
    mic = ReplayMic(wav, loop=False)
    hop = max(1, int(round(mic.sample_rate / max(camera.fps, 1.0))))
    return SensorHub(camera, mic, StubImu(), StubRadar(), hop_samples=hop, source="replay")


def main() -> int:
    args = parse_args()
    hub = build_hub(args)
    pipeline = SpatialHearingPipeline(
        hub,
        asr_model=args.asr_model,
        enable_asr=not args.no_asr,
        enable_yamnet=not args.no_yamnet,
        enable_faces=not args.no_faces,
    )
    try:
        if args.ui == "opencv":
            run_opencv_window(pipeline, max_frames=args.max_frames)
        elif args.ui == "none":
            frames = 0
            while True:
                drawn = pipeline.step()
                if drawn is None:
                    break
                frames += 1
                if args.max_frames is not None and frames >= args.max_frames:
                    break
        else:
            print(f"Open http://{args.host}:{args.port}  (q in terminal: Ctrl+C)")
            run_browser(
                pipeline,
                host=args.host,
                port=args.port,
                max_frames=args.max_frames,
                realtime=True,
            )
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.finish()
        pipeline.close()
        print(pipeline.latency.format_summary())
        if hub.mic.channels < 3:
            print("Direction: fell back to no direction (need >= 3 mic channels).")
        elif pipeline.state.direction is not None:
            print(f"Last direction: {pipeline.state.direction}")
        if pipeline.state.caption is not None:
            cap = pipeline.state.caption
            print(
                f"Last caption: {cap.text!r} conf={cap.confidence} "
                f"uncertain={cap.uncertain} reason={cap.reason} speaker={cap.speaker_face_id}"
            )
        if pipeline.state.events:
            for event in pipeline.state.events:
                print(
                    f"Last event: {event.label_vi} conf={event.confidence} "
                    f"uncertain={event.uncertain} az={event.azimuth_deg} reason={event.reason}"
                )
        print(f"Haptic stub pulses: {len(pipeline.haptic.history)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
