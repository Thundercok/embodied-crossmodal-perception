"""Sensor abstraction for the laptop prototype and the later multi-sensor rig.

Live laptop: webcam + built-in mic.
Replay: recorded video + WAV, so a demo does not need hardware.
Stubs: IMU, mmWave radar, and haptic wristband keep the same interfaces
the Snapdragon rig will fill in later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Protocol
import time

import numpy as np

from spatial_hearing.wavio import read_wav


@dataclass
class ImuSample:
    timestamp: float
    yaw_rad: float = 0.0
    pitch_rad: float = 0.0
    roll_rad: float = 0.0
    stubbed: bool = True


@dataclass
class RadarDetection:
    range_m: float
    azimuth_deg: float
    approaching: bool
    confidence: float


@dataclass
class SensorFrame:
    timestamp: float
    image_bgr: Optional[np.ndarray]
    audio: np.ndarray  # (n_channels, n_samples) for the hop just captured
    sample_rate: int
    imu: ImuSample
    radar: List[RadarDetection] = field(default_factory=list)
    source: str = "live"


class CameraSource(Protocol):
    def read(self) -> Optional[np.ndarray]:
        ...

    def close(self) -> None:
        ...


class MicSource(Protocol):
    channels: int
    sample_rate: int

    def read_hop(self, hop_samples: int) -> np.ndarray:
        ...

    def close(self) -> None:
        ...


class ImuSource(Protocol):
    def read(self, timestamp: float) -> ImuSample:
        ...


class RadarSource(Protocol):
    def read(self, timestamp: float) -> List[RadarDetection]:
        ...


class HapticSink(Protocol):
    def pulse(self, pattern: str, direction: str) -> None:
        ...


class StubImu:
    """Identity pose. Overlay stays in camera pixels until a real IMU is wired."""

    def read(self, timestamp: float) -> ImuSample:
        return ImuSample(timestamp=timestamp, stubbed=True)


class ReplayImu:
    """Optional yaw/pitch track. Missing file keeps the stub identity pose."""

    def __init__(self, yaw_pitch: Optional[np.ndarray] = None) -> None:
        self._track = yaw_pitch
        self._index = 0

    def read(self, timestamp: float) -> ImuSample:
        if self._track is None or len(self._track) == 0:
            return ImuSample(timestamp=timestamp, stubbed=True)
        row = self._track[min(self._index, len(self._track) - 1)]
        self._index += 1
        return ImuSample(
            timestamp=timestamp,
            yaw_rad=float(row[0]),
            pitch_rad=float(row[1]),
            stubbed=False,
        )


class StubRadar:
    def read(self, timestamp: float) -> List[RadarDetection]:
        return []


class StubHaptic:
    def __init__(self) -> None:
        self.history: List[tuple[str, str]] = []

    def pulse(self, pattern: str, direction: str) -> None:
        self.history.append((pattern, direction))


def stabilize_point(
    x: float,
    y: float,
    imu: ImuSample,
    focal_px: float,
) -> tuple[float, float]:
    """Shift a pixel so a world-fixed overlay counter-rotates with head yaw/pitch.

    With the stub IMU (yaw=pitch=0) this is identity.
    """
    if focal_px <= 0:
        raise ValueError("focal_px must be positive")
    return (x - focal_px * imu.yaw_rad, y - focal_px * imu.pitch_rad)


class LiveCamera:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480) -> None:
        import cv2

        self._cv2 = cv2
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open webcam index {index}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self) -> Optional[np.ndarray]:
        ok, frame = self._cap.read()
        if not ok:
            return None
        return frame

    def close(self) -> None:
        self._cap.release()


class ReplayCamera:
    def __init__(self, video_path: Path, loop: bool = False) -> None:
        import cv2

        self._cv2 = cv2
        self.video_path = Path(video_path)
        self.loop = loop
        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open video {video_path}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 15.0)
        if self.fps <= 1e-3:
            self.fps = 15.0

    def read(self) -> Optional[np.ndarray]:
        ok, frame = self._cap.read()
        if ok:
            return frame
        if not self.loop:
            return None
        self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = self._cap.read()
        return frame if ok else None

    def close(self) -> None:
        self._cap.release()


class LiveMic:
    def __init__(self, sample_rate: int = 16000, channels: Optional[int] = None) -> None:
        import sounddevice as sd

        self.sample_rate = sample_rate
        device = sd.query_devices(kind="input")
        max_ch = int(device["max_input_channels"]) if device else 1
        self.channels = int(channels or max(1, min(max_ch, 4)))
        self._sd = sd
        self._buffer = np.zeros((self.channels, 0), dtype=np.float32)
        self._stream = sd.InputStream(
            samplerate=sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=1024,
            callback=self._callback,
        )
        self._stream.start()

    def _callback(self, indata, frames, _time_info, _status) -> None:
        chunk = np.asarray(indata, dtype=np.float32).T
        self._buffer = np.concatenate([self._buffer, chunk], axis=1)
        # Keep at most 3 seconds.
        max_keep = self.sample_rate * 3
        if self._buffer.shape[1] > max_keep:
            self._buffer = self._buffer[:, -max_keep:]

    def read_hop(self, hop_samples: int) -> np.ndarray:
        if self._buffer.shape[1] < hop_samples:
            pad = hop_samples - self._buffer.shape[1]
            hop = np.pad(self._buffer, ((0, 0), (pad, 0)))
        else:
            hop = self._buffer[:, -hop_samples:]
        return hop.astype(np.float64)

    def snapshot(self, n_samples: int) -> np.ndarray:
        return self.read_hop(n_samples)

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


class ReplayMic:
    def __init__(self, wav_path: Path, loop: bool = False) -> None:
        audio, rate = read_wav(Path(wav_path))
        self._audio = audio
        self.sample_rate = rate
        self.channels = int(audio.shape[0])
        self.loop = loop
        self._cursor = 0

    def read_hop(self, hop_samples: int) -> np.ndarray:
        n = self._audio.shape[1]
        if n == 0:
            return np.zeros((self.channels, hop_samples), dtype=np.float64)
        if self._cursor >= n:
            if not self.loop:
                return np.zeros((self.channels, hop_samples), dtype=np.float64)
            self._cursor = 0
        end = self._cursor + hop_samples
        if end <= n:
            hop = self._audio[:, self._cursor:end]
            self._cursor = end
            return hop
        first = self._audio[:, self._cursor:]
        if not self.loop:
            pad = np.zeros((self.channels, hop_samples - first.shape[1]), dtype=np.float64)
            self._cursor = n
            return np.concatenate([first, pad], axis=1)
        need = hop_samples - first.shape[1]
        second = self._audio[:, :need]
        self._cursor = need
        return np.concatenate([first, second], axis=1)

    def snapshot_until_cursor(self, n_samples: int) -> np.ndarray:
        end = self._cursor
        start = max(0, end - n_samples)
        clip = self._audio[:, start:end]
        if clip.shape[1] < n_samples:
            pad = np.zeros((self.channels, n_samples - clip.shape[1]), dtype=np.float64)
            clip = np.concatenate([pad, clip], axis=1)
        return clip

    def close(self) -> None:
        return None


class SensorHub:
    """Pulls one aligned frame from camera, mic, IMU, and radar."""

    def __init__(
        self,
        camera: CameraSource,
        mic: MicSource,
        imu: Optional[ImuSource] = None,
        radar: Optional[RadarSource] = None,
        hop_samples: int = 1600,
        source: str = "live",
    ) -> None:
        self.camera = camera
        self.mic = mic
        self.imu = imu or StubImu()
        self.radar = radar or StubRadar()
        self.hop_samples = hop_samples
        self.source = source
        self._t0 = time.monotonic()
        self._replay_t = 0.0

    def read(self) -> Optional[SensorFrame]:
        image = self.camera.read()
        if image is None:
            return None
        audio = self.mic.read_hop(self.hop_samples)
        if self.source == "replay":
            timestamp = self._replay_t
            self._replay_t += self.hop_samples / float(self.mic.sample_rate)
        else:
            timestamp = time.monotonic() - self._t0
        return SensorFrame(
            timestamp=timestamp,
            image_bgr=image,
            audio=audio,
            sample_rate=self.mic.sample_rate,
            imu=self.imu.read(timestamp),
            radar=self.radar.read(timestamp),
            source=self.source,
        )

    def close(self) -> None:
        self.camera.close()
        self.mic.close()
