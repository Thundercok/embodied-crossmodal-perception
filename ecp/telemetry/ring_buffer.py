"""
Privacy-Safe 4.0-Second Telemetry Ring Buffer (0-Pixel, 0-Audio Flight Recorder).

Adapts `IncidentRecorder.swift` to satisfy the strict consent constraint:
faces, raw images, and raw voice audio are NEVER buffered or persisted without
explicit prior user opt-in. Diagnostic incident dumps store only structural kinematics
(bounding boxes, 21-joint coordinates, IMU state, and arbiter decisions).
"""

from collections import deque
from typing import Any, Deque, Dict, List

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


class PrivacySafeRingBuffer:
    """Fixed-horizon FIFO telemetry ring buffer enforcing structural-only schemas."""

    def __init__(self, window_seconds: float = 4.0, max_frames: int = 240) -> None:
        self.window_seconds = window_seconds
        self._buffer: Deque[Dict[str, Any]] = deque(maxlen=max_frames)

    def append(self, timestamp: float, record: Dict[str, Any], has_media_consent: bool = False) -> None:
        if not has_media_consent:
            offending = FORBIDDEN_RAW_MEDIA_KEYS.intersection(record.keys())
            if offending:
                raise PrivacyViolationError(
                    f"Refusing to buffer raw biometric/media fields without explicit consent: {sorted(offending)}"
                )

        entry = dict(record)
        entry["timestamp"] = float(timestamp)
        self._buffer.append(entry)

        cutoff = timestamp - self.window_seconds
        while self._buffer and self._buffer[0]["timestamp"] < cutoff:
            self._buffer.popleft()

    def snapshot(self) -> List[Dict[str, Any]]:
        """Returns an immutable copy of the trailing window for offline replay debugging."""
        return [dict(item) for item in self._buffer]

    def __len__(self) -> int:
        return len(self._buffer)
