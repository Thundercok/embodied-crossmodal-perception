"""Draw direction markers, caption bubbles, and uncertainty on a camera frame."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from spatial_hearing.doa import DirectionEstimate, azimuth_to_image_x
from spatial_hearing.fusion import FusedCaption, FusedEvent
from spatial_hearing.sensors import RadarDetection, stabilize_point
from spatial_hearing.speaker import FaceObservation, SpeakerDecision

_FONT_CANDIDATES = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
)


def _font(size: int):
    from PIL import ImageFont

    for path in _FONT_CANDIDATES:
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _draw_text(draw, xy, text, fill, size=22) -> None:
    draw.text(xy, text, font=_font(size), fill=fill)


def render_overlay(
    image_bgr: np.ndarray,
    faces: Sequence[FaceObservation],
    speaker: SpeakerDecision,
    caption: Optional[FusedCaption],
    events: Sequence[FusedEvent],
    direction: DirectionEstimate,
    radar: Sequence[RadarDetection],
    status_lines: Sequence[str],
    imu_yaw_rad: float = 0.0,
    imu_pitch_rad: float = 0.0,
) -> np.ndarray:
    import cv2
    from PIL import Image, ImageDraw

    frame = image_bgr.copy()
    height, width = frame.shape[:2]
    focal = float(width)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    canvas = Image.fromarray(rgb)
    draw = ImageDraw.Draw(canvas, "RGBA")

    for face in faces:
        x1, y1, x2, y2 = [int(v) for v in face.bbox_xyxy]
        speaking = speaker.face_id == face.face_id
        color = (40, 220, 120, 255) if speaking else (180, 180, 180, 255)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3 if speaking else 1)
        ax, ay = face.anchor_xy
        sx, sy = stabilize_point(ax, ay, _imu(imu_yaw_rad, imu_pitch_rad), focal)
        draw.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=color)

    if caption is not None and caption.text:
        _draw_caption(draw, caption, faces, speaker, width, height, imu_yaw_rad, imu_pitch_rad, focal)

    for event in events:
        _draw_event(draw, event, width, height)

    if not direction.available:
        _draw_text(draw, (12, height - 36), "Hướng: không rõ (cần ≥3 mic)", (255, 210, 80, 255), 18)

    for det in radar:
        rx = azimuth_to_image_x(det.azimuth_deg, width)
        _draw_text(draw, (rx - 40, 48), f"radar {det.range_m:.1f}m", (120, 200, 255, 255), 16)

    y = 10
    for line in status_lines:
        _draw_text(draw, (12, y), line, (240, 240, 240, 255), 18)
        y += 22

    out = cv2.cvtColor(np.asarray(canvas.convert("RGB")), cv2.COLOR_RGB2BGR)
    return out


def _imu(yaw: float, pitch: float):
    from spatial_hearing.sensors import ImuSample

    return ImuSample(timestamp=0.0, yaw_rad=yaw, pitch_rad=pitch, stubbed=False)


def _draw_caption(draw, caption, faces, speaker, width, height, yaw, pitch, focal) -> None:
    anchor = (width * 0.08, height * 0.72)
    if speaker.face_id is not None:
        for face in faces:
            if face.face_id == speaker.face_id:
                anchor = face.anchor_xy
                break
    x, y = stabilize_point(anchor[0], anchor[1], _imu(yaw, pitch), focal)
    x = max(8, min(width - 280, x + 8))
    y = max(40, min(height - 90, y))

    pieces: List[str] = []
    for word, _prob, uncertain in caption.words or ((caption.text, caption.confidence, caption.uncertain),):
        pieces.append(f"{word}?" if uncertain else word)
    text = " ".join(pieces) if pieces else caption.text
    if caption.uncertain:
        header = f"Không chắc ({caption.confidence:.2f})"
        fill = (255, 196, 64, 230)
        box = (90, 60, 10, 200)
    else:
        header = f"Phụ đề ({caption.confidence:.2f})"
        fill = (255, 255, 255, 255)
        box = (10, 10, 10, 200)

    draw.rounded_rectangle([x, y, min(width - 8, x + 360), y + 78], radius=10, fill=box)
    _draw_text(draw, (x + 10, y + 6), header, fill, 16)
    _draw_text(draw, (x + 10, y + 32), text[:48], fill, 22)


def _draw_event(draw, event: FusedEvent, width: int, height: int) -> None:
    if event.direction_available and event.azimuth_deg is not None:
        x = azimuth_to_image_x(event.azimuth_deg, width)
        side = "trái" if event.azimuth_deg < -25 else "phải" if event.azimuth_deg > 25 else "giữa"
    else:
        x = width // 2
        side = "không rõ hướng"
    y = 128
    if event.uncertain:
        label = f"? {event.label_vi} ({event.confidence:.2f}) · {side}"
        color = (255, 196, 64, 255)
    else:
        label = f"{event.label_vi} ({event.confidence:.2f}) · {side}"
        color = (80, 220, 255, 255)
    draw.polygon([(x, y), (x - 10, y + 18), (x + 10, y + 18)], fill=color)
    _draw_text(draw, (max(8, x - 70), y + 22), label, color, 16)
