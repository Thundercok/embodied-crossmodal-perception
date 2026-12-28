"""
Privacy-Safe 4.0-Second Telemetry Ring Buffer (0-Pixel, 0-Audio Flight Recorder).

Adapts `IncidentRecorder.swift` to satisfy the strict consent constraint:
faces, raw images, and raw voice audio are NEVER buffered or persisted without
explicit prior user opt-in. Diagnostic incident dumps store only structural kinematics
(bounding boxes, 21-joint coordinates, IMU state, and arbiter decisions).
"""

from collections import deque
import copy
import math
from typing import Any, Deque, Dict, Iterable, List, Optional

FORBIDDEN_RAW_MEDIA_KEYS = frozenset(
    {
        "raw_image",
        "jpeg_bytes",
        "png_bytes",
        "frame_pixels",
        "face_crop",
        "face_embedding",
        "raw_audio",
        "pcm_samples",
        "wav_bytes",
        "transcript_raw",
    }
)


class PrivacyViolationError(ValueError):
    """Raised when unconsented PII/biometric media is passed into diagnostic telemetry."""


_RAW_BINARY_TYPES = (bytes, bytearray, memoryview)


def _find_raw_media(value: Any, path: str = "") -> Iterable[str]:
    """Yields paths of forbidden keys (case-insensitive, any depth) and raw binary blobs."""
    if isinstance(value, _RAW_BINARY_TYPES):
        yield path or "<root>"
    elif isinstance(value, dict):
        for key, sub in value.items():
            sub_path = f"{path}.{key}" if path else str(key)
            if str(key).lower() in FORBIDDEN_RAW_MEDIA_KEYS:
                yield sub_path
            else:
                yield from _find_raw_media(sub, sub_path)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for idx, sub in enumerate(value):
            yield from _find_raw_media(sub, f"{path}[{idx}]")


class PrivacySafeRingBuffer:
    """Fixed-horizon FIFO telemetry ring buffer enforcing structural-only schemas."""

    def __init__(self, window_seconds: float = 4.0, max_frames: Optional[int] = 4096) -> None:
        # max_frames is a memory safety cap only; the 4 s horizon is enforced by timestamp.
        # (The previous default of 240 silently shrank the window to 2.4 s at 100 Hz IMU.)
        if not (math.isfinite(window_seconds) and window_seconds > 0.0):
            # NaN made every age-out comparison False, so the buffer grew to max_frames.
            raise ValueError(f"window_seconds must be finite and > 0, got {window_seconds!r}")
        if max_frames is not None and max_frames < 1:
            raise ValueError(f"max_frames must be >= 1 or None, got {max_frames!r}")
        self.window_seconds = window_seconds
        self._buffer: Deque[Dict[str, Any]] = deque(maxlen=max_frames)

    def append(self, timestamp: float, record: Dict[str, Any], has_media_consent: bool = False) -> None:
        if not math.isfinite(timestamp):
            raise ValueError(f"Non-finite telemetry timestamp: {timestamp!r}")
        if not has_media_consent:
            offending = sorted(_find_raw_media(record))
            if offending:
                raise PrivacyViolationError(
                    f"Refusing to buffer raw biometric/media fields without explicit consent: {offending}"
                )

        if self._buffer and timestamp < self._buffer[-1]["timestamp"]:
            # Clock went backwards: older-clock entries would never age out and would be
            # replayed as if they were the most recent seconds. Start a fresh window.
            self._buffer.clear()

        entry = copy.deepcopy(record)  # caller cannot mutate nested data past the privacy check
        entry["timestamp"] = float(timestamp)
        self._buffer.append(entry)

        cutoff = timestamp - self.window_seconds
        while self._buffer and self._buffer[0]["timestamp"] < cutoff:
            self._buffer.popleft()

    def snapshot(self) -> List[Dict[str, Any]]:
        """Returns an immutable copy of the trailing window for offline replay debugging."""
        return [copy.deepcopy(item) for item in self._buffer]

    def __len__(self) -> int:
        return len(self._buffer)
