"""
Domain contracts across the 6 sensory impairment profiles and the Dev 1 <-> Dev 2 boundary.

Maps directly to the Android client architecture:
- Dev 1 (Vision/Haptics) emits `PerceptionEvent`.
- Dev 2 (Audio/UI/Control) emits `ControlDirective` and renders routed alerts.
"""

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import FrozenSet, Optional, Tuple


class ImpairmentProfile(str, Enum):
    """Six target sensory impairment profiles."""

    BLIND = "blind"                # Khiếm thị: nghe + nói bình thường, mất thị giác
    DEAF = "deaf"                  # Khiếm thính: nhìn + nói bình thường, mất thính giác
    MUTE = "mute"                  # Không nói được: nhìn + nghe bình thường, mất giọng nói
    DEAF_MUTE = "deaf_mute"        # Điếc và câm: còn thị giác + xúc giác
    BLIND_MUTE = "blind_mute"      # Mù và câm: còn thính giác + xúc giác
    BLIND_DEAF = "blind_deaf"      # Mù và điếc: chỉ còn xúc giác (mã rung / Braille ảo / vòng tay)


class OutputModality(str, Enum):
    """Sensory output channels available on smartphone + Bluetooth headset + haptic band."""

    TTS_AUDIO = "tts_audio"              # Đọc thành tiếng qua tai nghe / loa
    VISUAL_CAPTION = "visual_caption"    # Phụ đề chữ lớn / UI độ tương phản cao
    SIGN_AVATAR = "sign_avatar"          # Avatar ngôn ngữ ký hiệu 3D
    HAPTIC_CODE = "haptic_code"          # Mã rung phân biệt vật cản / âm thanh / lời nói


class MobilityState(str, Enum):
    """Coarse user activity inferred from smartphone IMU + luma motion energy."""

    STATIONARY = "stationary"
    WALKING = "walking"
    CONVERSING = "conversing"


class DirectionZone(str, Enum):
    """Egocentric horizontal bearing from chest-mounted camera."""

    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"
    AMBIENT = "ambient"


class AlertPriority(IntEnum):
    """Preemptive priority tiers (higher integer preempts lower)."""

    CONVERSATION = 10      # Hội thoại hai chiều / đọc mẫu câu thông thường
    SCENE_AND_OCR = 20     # Mô tả bối cảnh, đọc biển hiệu, nhận diện người quen
    ENV_SOUND_ALERT = 30   # Cảnh báo âm thanh (tiếng gọi, chuông cửa, còi xe xa)
    COLLISION_HAZARD = 40  # Vật cản sắp va chạm, bậc thang, camera bị che khi đang đi
    SOS_EMERGENCY = 50     # Nút khẩn cấp SOS


_PROFILE_MODALITIES = {
    ImpairmentProfile.BLIND: frozenset({OutputModality.TTS_AUDIO, OutputModality.HAPTIC_CODE}),
    ImpairmentProfile.DEAF: frozenset(
        {OutputModality.VISUAL_CAPTION, OutputModality.SIGN_AVATAR, OutputModality.HAPTIC_CODE}
    ),
    ImpairmentProfile.MUTE: frozenset({OutputModality.VISUAL_CAPTION, OutputModality.TTS_AUDIO}),
    ImpairmentProfile.DEAF_MUTE: frozenset(
        {OutputModality.VISUAL_CAPTION, OutputModality.SIGN_AVATAR, OutputModality.HAPTIC_CODE}
    ),
    ImpairmentProfile.BLIND_MUTE: frozenset({OutputModality.TTS_AUDIO, OutputModality.HAPTIC_CODE}),
    ImpairmentProfile.BLIND_DEAF: frozenset({OutputModality.HAPTIC_CODE}),
}


def allowed_modalities(profile: ImpairmentProfile) -> FrozenSet[OutputModality]:
    """Returns sensory channels the user can actually perceive under `profile`."""
    return _PROFILE_MODALITIES[profile]


def primary_modality(profile: ImpairmentProfile, priority: AlertPriority) -> OutputModality:
    """
    Selects the primary output channel for an event given user profile and urgency.
    Collision hazards for blind-deaf users always route to structured haptic codes;
    blind users receive low-latency TTS (plus companion haptics at high urgency).
    """
    allowed = allowed_modalities(profile)
    if profile == ImpairmentProfile.BLIND_DEAF:
        return OutputModality.HAPTIC_CODE
    if priority >= AlertPriority.COLLISION_HAZARD and OutputModality.TTS_AUDIO in allowed:
        return OutputModality.TTS_AUDIO
    if OutputModality.TTS_AUDIO in allowed and profile in (
        ImpairmentProfile.BLIND,
        ImpairmentProfile.BLIND_MUTE,
    ):
        return OutputModality.TTS_AUDIO
    if OutputModality.VISUAL_CAPTION in allowed:
        return OutputModality.VISUAL_CAPTION
    return OutputModality.HAPTIC_CODE


@dataclass(frozen=True)
class PerceptionEvent:
    """Dev 1 -> Dev 2 standardized perception payload."""

    category: str                  # e.g. "obstacle", "stairs", "text", "familiar_face", "sign", "horn"
    direction: DirectionZone
    confidence: float              # [0.0, 1.0]
    timestamp: float               # Monotonic seconds
    distance_m: Optional[float] = None
    ttc_s: Optional[float] = None  # Time-to-collision in seconds (None if stationary/receding)
    priority: AlertPriority = AlertPriority.SCENE_AND_OCR
    text_payload: str = ""


@dataclass(frozen=True)
class ControlDirective:
    """Dev 2 -> Dev 1 control state configuring active perception pipelines."""

    profile: ImpairmentProfile
    mobility: MobilityState = MobilityState.STATIONARY
    voice_command: Optional[str] = None
    touch_locked: bool = False
    active_pipelines: Tuple[str, ...] = field(default_factory=tuple)
