"""
Preemptive Priority Alert Arbiter & Anti-Repeat Cooldown Engine.

Adapts `IntentArbiter.swift` for assistive sensory feedback:
1. Deduplicates repeated warnings for the same `(category, direction)` within cooldown
   unless a sudden TTC drop indicates acute escalation.
2. Allows higher-priority alerts (`SOS_EMERGENCY`, `COLLISION_HAZARD`) to immediately
   preempt lower-priority narration (`SCENE_AND_OCR`, `CONVERSATION`).
3. Enforces sensory-safe output modality routing per `ImpairmentProfile`.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from ecp.profiles import (
    AlertPriority,
    DirectionZone,
    ImpairmentProfile,
    OutputModality,
    PerceptionEvent,
    allowed_modalities,
    primary_modality,
)


@dataclass(frozen=True)
class DispatchedAlert:
    event: PerceptionEvent
    modality: OutputModality
    companion_haptic: bool
    preempts_current: bool
    sequence_id: int


class AlertArbiter:
    """Deterministic monotonic-clock alert gatekeeper between Dev 1 and Dev 2."""

    def __init__(
        self,
        hazard_cooldown_s: float = 2.5,
        info_cooldown_s: float = 5.0,
        min_confidence: float = 0.50,
    ) -> None:
        self.hazard_cooldown_s = hazard_cooldown_s
        self.info_cooldown_s = info_cooldown_s
        self.min_confidence = min_confidence

        self._last_fired_at: Dict[Tuple[str, DirectionZone], float] = {}
        self._last_ttc: Dict[Tuple[str, DirectionZone], float] = {}
        self._active_priority: AlertPriority = AlertPriority.CONVERSATION
        self._active_until: float = 0.0
        self._sequence_id: int = 0

    @property
    def sequence_id(self) -> int:
        return self._sequence_id

    def evaluate(
        self,
        event: PerceptionEvent,
        profile: ImpairmentProfile,
        utterance_duration_s: float = 1.4,
    ) -> Optional[DispatchedAlert]:
        """
        Decides whether `event` should fire, be suppressed (anti-repeat / low confidence),
        or preempt ongoing lower-priority speech/haptics.
        """
        if event.priority < AlertPriority.SOS_EMERGENCY and event.confidence < self.min_confidence:
            return None

        now = event.timestamp
        if now >= self._active_until:
            self._active_priority = AlertPriority.CONVERSATION

        # Block lower-priority chatter while a higher-priority alert is still being delivered
        if now < self._active_until and event.priority < self._active_priority:
            return None

        key = (event.category, event.direction)
        cooldown = (
            0.0
            if event.priority == AlertPriority.SOS_EMERGENCY
            else (
                self.hazard_cooldown_s
                if event.priority >= AlertPriority.ENV_SOUND_ALERT
                else self.info_cooldown_s
            )
        )

        prev_time = self._last_fired_at.get(key)
        if prev_time is not None and (now - prev_time) < cooldown:
            # Allow early breakthrough ONLY if TTC rapidly halved into critical impact (< 1.2s)
            prev_ttc = self._last_ttc.get(key)
            escalated = (
                event.ttc_s is not None
                and event.ttc_s < 1.2
                and (prev_ttc is None or event.ttc_s <= 0.55 * prev_ttc)
            )
            if not escalated:
                return None

        preempts = now < self._active_until and event.priority > self._active_priority
        modality = primary_modality(profile, event.priority)
        companion_haptic = (
            modality != OutputModality.HAPTIC_CODE
            and OutputModality.HAPTIC_CODE in allowed_modalities(profile)
            and event.priority >= AlertPriority.ENV_SOUND_ALERT
        )

        self._sequence_id += 1
        self._last_fired_at[key] = now
        if event.ttc_s is not None:
            self._last_ttc[key] = event.ttc_s
        self._active_priority = event.priority
        self._active_until = now + utterance_duration_s

        return DispatchedAlert(
            event=event,
            modality=modality,
            companion_haptic=companion_haptic,
            preempts_current=preempts,
            sequence_id=self._sequence_id,
        )

    def reset(self) -> None:
        self._last_fired_at.clear()
        self._last_ttc.clear()
        self._active_priority = AlertPriority.CONVERSATION
        self._active_until = 0.0
        self._sequence_id = 0
