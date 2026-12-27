"""
Structured Spatial & Dialogue Tactile Waveform Codec (Pillar 3).

Designed for `blind_deaf` users (sole output modality) and companion hazard haptics
(for `blind` / `blind_mute` / `deaf`). Encodes both:
- Spatial direction (`10h..2h` -> left / center / right pre-pulses) + collision urgency
- Tactile speech-intent cues (*Có / Không / Dừng lại / Đi tiếp / Cẩn thận / Khẩn cấp*).
"""

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class TactileWaveform:
    pattern_ms: Tuple[int, ...]     # Alternating [vibrate_ms, pause_ms, vibrate_ms, ...]
    amplitudes: Tuple[int, ...]     # 0..255 Android VibrationEffect amplitudes
    code_label: str
    description_vi: str


def encode_spatial_hazard_haptic(
    category: str,
    clock_hour: int,
    collision_prob: float,
) -> TactileWaveform:
    """
    Encodes spatial bearing into distinct pre-pulses:
    - Left (10h, 11h): 1 short pre-pulse
    - Center (12h): 2 sharp simultaneous-feel pre-pulses
    - Right (1h, 2h): 3 rapid ticks
    followed by urgency-scaled sustain pulses.
    """
    if clock_hour in (10, 11):
        pre_pat: Tuple[int, ...] = (35, 55)
        pre_amp: Tuple[int, ...] = (150, 0)
        dir_label = "LEFT"
    elif clock_hour in (1, 2):
        pre_pat = (22, 30, 22, 30, 22, 55)
        pre_amp = (150, 0, 150, 0, 150, 0)
        dir_label = "RIGHT"
    else:
        pre_pat = (35, 25, 35, 55)
        pre_amp = (190, 0, 190, 0)
        dir_label = "CENTER"

    if collision_prob >= 0.75:
        main_pat: Tuple[int, ...] = (140, 50, 140, 50, 180)
        main_amp: Tuple[int, ...] = (255, 0, 255, 0, 255)
        urg = "CRITICAL"
    elif collision_prob >= 0.45:
        main_pat = (100, 65, 100)
        main_amp = (210, 0, 210)
        urg = "WARN"
    else:
        main_pat = (65,)
        main_amp = (140,)
        urg = "NOTICE"

    return TactileWaveform(
        pattern_ms=pre_pat + main_pat,
        amplitudes=pre_amp + main_amp,
        code_label=f"{dir_label}_{urg}",
        description_vi=f"Rung {dir_label.lower()} ({clock_hour}h) — {category} ({collision_prob:.0%})",
    )


_SPEECH_INTENT_CODES: Dict[str, TactileWaveform] = {
    "yes": TactileWaveform((70, 50, 70), (190, 0, 190), "YES", "Có / Đồng ý"),
    "no": TactileWaveform((180,), (220,), "NO", "Không / Từ chối"),
    "stop": TactileWaveform((120, 40, 120, 40, 120), (255, 0, 255, 0, 255), "STOP", "Dừng lại"),
    "go": TactileWaveform((45, 45, 95), (160, 0, 210), "GO", "Đi tiếp"),
    "careful": TactileWaveform((60, 40, 60, 80, 130), (180, 0, 180, 0, 240), "CAREFUL", "Cẩn thận"),
    "sos": TactileWaveform((220, 70, 220, 70, 220), (255, 0, 255, 0, 255), "SOS", "Khẩn cấp SOS"),
}


def encode_speech_intent_haptic(intent_key: str) -> TactileWaveform:
    """Encodes a discrete dialogue cue into a tactile waveform for blind-deaf communication."""
    key = intent_key.strip().lower()
    if key in _SPEECH_INTENT_CODES:
        return _SPEECH_INTENT_CODES[key]
    return TactileWaveform((50, 50, 50), (150, 0, 150), "PING", intent_key)
