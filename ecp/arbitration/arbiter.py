"""
Preemptive Priority Alert Arbiter & Anti-Repeat Cooldown Engine.

Adapts `IntentArbiter.swift` for assistive sensory feedback:
1. Deduplicates repeated warnings for the same `(category, direction)` within cooldown
   unless a sudden TTC drop indicates acute escalation.
2. Allows higher-priority alerts (`SOS_EMERGENCY`, `COLLISION_HAZARD`) to immediately
   preempt lower-priority narration (`SCENE_AND_OCR`, `CONVERSATION`).
3. Enforces sensory-safe output modality routing per `ImpairmentProfile`.
"""

from collections import deque
from dataclasses import dataclass, replace
import math
from typing import Deque, Dict, List, Optional, Tuple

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
        clock_regression_tolerance_s: float = 0.5,
        deferred_max_age_s: float = 8.0,
        deferred_capacity: int = 16,
    ) -> None:
        self.hazard_cooldown_s = hazard_cooldown_s
        self.info_cooldown_s = info_cooldown_s
        self.min_confidence = min_confidence
        self.clock_regression_tolerance_s = clock_regression_tolerance_s
        self.deferred_max_age_s = deferred_max_age_s

        self._last_fired_at: Dict[Tuple[str, DirectionZone], float] = {}
        self._last_ttc: Dict[Tuple[str, DirectionZone], float] = {}
        self._last_priority: Dict[Tuple[str, DirectionZone], AlertPriority] = {}
        self._last_now: Optional[float] = None
        self._active_priority: AlertPriority = AlertPriority.CONVERSATION
        self._active_until: float = 0.0
        self._sequence_id: int = 0
        # Alerts (ENV_SOUND_ALERT and above) that arrived while a higher-priority alert
        # was playing. They are queued, not dropped, and re-offered by `next_deferred`
        # (e.g. a doorbell for a DEAF user during a collision warning).
        # Bounded by `_defer`, which evicts the lowest-priority (then oldest) entry, so a
        # flood of sound alerts cannot push out a queued collision hazard.
        self._deferred_capacity = max(1, deferred_capacity)
        self._deferred: Deque[PerceptionEvent] = deque()

    @property
    def sequence_id(self) -> int:
        return self._sequence_id

    @property
    def deferred(self) -> List[PerceptionEvent]:
        return list(self._deferred)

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
        # `not (x >= t)` also rejects NaN confidences, which `x < t` lets through.
        if event.priority < AlertPriority.SOS_EMERGENCY and not (
            event.confidence >= self.min_confidence
        ):
            return None

        now = event.timestamp
        if not math.isfinite(now):
            return None
        if self._last_now is not None and now < self._last_now - self.clock_regression_tolerance_s:
            # Clock discontinuity (source reset / mixed clocks): stale cooldowns would
            # otherwise suppress every hazard until the new clock catches up.
            # Small reorderings (< tolerance) between producer threads are tolerated.
            self._last_fired_at.clear()
            self._last_ttc.clear()
            self._last_priority.clear()
            self._active_priority = AlertPriority.CONVERSATION
            self._active_until = 0.0
            self._last_now = None
            self._deferred.clear()
        self._last_now = now if self._last_now is None else max(self._last_now, now)
        ttc = event.ttc_s if (event.ttc_s is not None and math.isfinite(event.ttc_s)) else None
        if now >= self._active_until:
            self._active_priority = AlertPriority.CONVERSATION

        # Block lower-priority chatter while a higher-priority alert is still being delivered
        if now < self._active_until and event.priority < self._active_priority:
            if event.priority >= AlertPriority.ENV_SOUND_ALERT:
                self._defer(event)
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
            # Breakthrough if the same (category, direction) escalated to a higher priority
            # tier (e.g. "obstacle" narrated as scene info, now a collision hazard), or if
            # TTC rapidly halved into critical impact (< 1.2s).
            prev_ttc = self._last_ttc.get(key)
            prev_priority = self._last_priority.get(key, AlertPriority.CONVERSATION)
            escalated = event.priority > prev_priority or (
                ttc is not None
                and ttc < 1.2
                and (prev_ttc is None or ttc <= 0.55 * prev_ttc)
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
        self._last_priority[key] = event.priority
        if ttc is not None:
            self._last_ttc[key] = ttc
        self._active_priority = event.priority
        self._active_until = now + utterance_duration_s
        self._prune(now)

        return DispatchedAlert(
            event=event,
            modality=modality,
            companion_haptic=companion_haptic,
            preempts_current=preempts,
            sequence_id=self._sequence_id,
        )

    def next_deferred(
        self,
        now: float,
        profile: ImpairmentProfile,
        utterance_duration_s: float = 1.4,
    ) -> Optional[DispatchedAlert]:
        """
        Re-offers the highest-priority (then oldest) queued alert once the alert that
        blocked it has finished. Call it after each playback ends or on a periodic tick.
        Entries older than `deferred_max_age_s` are discarded. The event goes through
        `evaluate` again with `timestamp=now`, so anti-repeat cooldowns still apply.
        """
        if not math.isfinite(now) or now < self._active_until:
            return None
        while self._deferred:
            fresh = [e for e in self._deferred if now - e.timestamp <= self.deferred_max_age_s]
            self._deferred.clear()
            if not fresh:
                return None
            best = max(fresh, key=lambda e: (int(e.priority), -e.timestamp))
            fresh.remove(best)
            self._deferred.extend(fresh)
            dispatched = self.evaluate(replace(best, timestamp=now), profile, utterance_duration_s)
            if dispatched is not None:
                return dispatched
        return None

    def _defer(self, event: PerceptionEvent) -> None:
        """
        Queues a blocked alert. A detector re-firing the same (category, direction) every
        frame keeps one entry (the newest, at the highest priority seen). When the queue
        is full the lowest-priority, then oldest, entry is evicted; the new event itself is
        dropped instead if it ranks lowest.
        """
        key = (event.category, event.direction)
        for i, queued in enumerate(self._deferred):
            if (queued.category, queued.direction) == key:
                del self._deferred[i]
                if queued.priority > event.priority:
                    event = replace(event, priority=queued.priority)
                break
        if len(self._deferred) >= self._deferred_capacity:
            victim = min(self._deferred, key=lambda e: (int(e.priority), e.timestamp))
            if (int(event.priority), event.timestamp) < (int(victim.priority), victim.timestamp):
                return
            self._deferred.remove(victim)
        self._deferred.append(event)

    def _prune(self, now: float, max_keys: int = 256) -> None:
        """Bounds memory when categories are open-ended (e.g. per-person face labels)."""
        if len(self._last_fired_at) <= max_keys:
            return
        horizon = max(self.hazard_cooldown_s, self.info_cooldown_s)
        for key in [k for k, t in self._last_fired_at.items() if now - t >= horizon]:
            self._last_fired_at.pop(key, None)
            self._last_ttc.pop(key, None)
            self._last_priority.pop(key, None)

    def reset(self) -> None:
        self._last_fired_at.clear()
        self._last_ttc.clear()
        self._last_priority.clear()
        self._last_now = None
        self._active_priority = AlertPriority.CONVERSATION
        self._active_until = 0.0
        self._sequence_id = 0
        self._deferred.clear()
