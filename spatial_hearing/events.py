"""Map YAMNet / AudioSet scores onto deaf-user safety and attention classes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

from ecp.audio.sound_radar import HAZARD_AUDIOSET_GROUPS, SoundRadarEngine

# Extra attention classes on top of the existing ECP hazard table.
ATTENTION_AUDIOSET_GROUPS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    **HAZARD_AUDIOSET_GROUPS,
    "bao_dong": ("Báo động", ("Alarm", "Smoke detector", "Fire alarm", "Civil defense siren")),
    "loi_noi": ("Có người nói", ("Speech", "Conversation", "Narration")),
}

SPEECH_KEYS = frozenset({"loi_noi"})


@dataclass(frozen=True)
class SoundEvent:
    key: str
    label_vi: str
    score: float
    is_speech: bool


class SoundEventMapper:
    """Keep the strongest mapped class above a floor, including low-confidence hits."""

    def __init__(self, show_threshold: float = 0.18, confident_threshold: float = 0.42) -> None:
        if not (0.0 <= show_threshold <= confident_threshold <= 1.0):
            raise ValueError("thresholds must satisfy 0 <= show <= confident <= 1")
        self.show_threshold = show_threshold
        self.confident_threshold = confident_threshold
        self._radar = SoundRadarEngine(hazard_threshold=show_threshold)

    def map_scores(self, class_scores: Mapping[str, float]) -> List[SoundEvent]:
        events: List[SoundEvent] = []
        for key, (label_vi, patterns) in ATTENTION_AUDIOSET_GROUPS.items():
            best = 0.0
            for name, value in class_scores.items():
                if any(pat.lower() in name.lower() for pat in patterns):
                    best = max(best, float(value))
            if best >= self.show_threshold:
                events.append(
                    SoundEvent(
                        key=key,
                        label_vi=label_vi,
                        score=round(best, 4),
                        is_speech=key in SPEECH_KEYS,
                    )
                )
        events.sort(key=lambda e: e.score, reverse=True)
        return events

    def top_non_speech(self, class_scores: Mapping[str, float]) -> Optional[SoundEvent]:
        for event in self.map_scores(class_scores):
            if not event.is_speech:
                return event
        return None
