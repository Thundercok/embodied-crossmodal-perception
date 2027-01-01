"""Cross-modal uncertainty fusion for captions and sound events."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple


UNCERTAIN_THRESHOLD = 0.55


@dataclass(frozen=True)
class FusedCaption:
    text: str
    confidence: float
    uncertain: bool
    speaker_face_id: Optional[int]
    reason: str
    words: Tuple[Tuple[str, float, bool], ...]


@dataclass(frozen=True)
class FusedEvent:
    key: str
    label_vi: str
    confidence: float
    uncertain: bool
    azimuth_deg: Optional[float]
    direction_available: bool
    reason: str


def _clip01(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return max(0.0, min(1.0, float(value)))


def fuse_caption_confidence(
    asr_confidence: float,
    speaker_confidence: float,
    vad_probability: float,
    mouth_activity: float,
    activity_threshold: float = 0.012,
) -> Tuple[float, bool, str]:
    """Lower caption confidence when voice and mouth motion disagree."""
    asr = _clip01(asr_confidence, "asr_confidence")
    speaker = _clip01(speaker_confidence, "speaker_confidence")
    vad = _clip01(vad_probability, "vad_probability")
    if not math.isfinite(mouth_activity) or mouth_activity < 0:
        raise ValueError("mouth_activity must be finite and >= 0")

    mouth_score = max(0.0, min(1.0, mouth_activity / 0.05))
    agreement = 1.0 - abs(vad - mouth_score)
    fused = asr * (0.40 + 0.60 * speaker) * (0.45 + 0.55 * agreement)

    reason = "ok"
    if vad >= 0.5 and mouth_activity < activity_threshold:
        fused *= 0.45
        reason = "voice_without_mouth"
    elif vad < 0.35 and mouth_activity >= activity_threshold:
        fused *= 0.50
        reason = "mouth_without_voice"
    elif speaker < 0.5:
        fused *= 0.70
        reason = "weak_speaker"

    fused = max(0.0, min(1.0, fused))
    uncertain = fused < UNCERTAIN_THRESHOLD or reason != "ok"
    return round(fused, 4), uncertain, reason


def fuse_word_confidence(
    word_probability: float,
    caption_confidence: float,
) -> Tuple[float, bool]:
    word = _clip01(word_probability, "word_probability")
    caption = _clip01(caption_confidence, "caption_confidence")
    fused = word * (0.5 + 0.5 * caption)
    return round(fused, 4), fused < UNCERTAIN_THRESHOLD


def fuse_event_confidence(
    model_score: float,
    direction_confidence: float,
    direction_available: bool,
    vad_probability: float = 0.0,
    is_speech_like: bool = False,
) -> Tuple[float, bool, str]:
    """Event confidence drops when direction is missing or speech is confused with a call."""
    score = _clip01(model_score, "model_score")
    direction = _clip01(direction_confidence, "direction_confidence")
    vad = _clip01(vad_probability, "vad_probability")

    if direction_available:
        fused = score * (0.70 + 0.30 * direction)
        reason = "ok"
    else:
        fused = score * 0.82
        reason = "no_direction"

    if is_speech_like and vad >= 0.6:
        fused *= 0.75
        reason = "speech_overlap"

    fused = max(0.0, min(1.0, fused))
    uncertain = fused < UNCERTAIN_THRESHOLD or (direction_available and direction < 0.35)
    if direction_available and direction < 0.35 and reason == "ok":
        reason = "weak_direction"
    return round(fused, 4), uncertain, reason


def apply_word_uncertainty(
    words: Sequence[Tuple[str, float]],
    caption_confidence: float,
) -> Tuple[Tuple[str, float, bool], ...]:
    marked = []
    for text, prob in words:
        fused, uncertain = fuse_word_confidence(prob, caption_confidence)
        marked.append((text, fused, uncertain))
    return tuple(marked)
