"""
Value-of-Information (VoI) Channel Scheduler & Target Visual Homing (Pillar 2).

Replaces ad-hoc fixed cooldowns with expected Value-of-Information utility:
    VoI = w_safety(profile) * P_collision + w_task * R_intent - C_channel(busy) - C_repeat(dt)
so low-risk stationary clutter stays silent, genuine collision threats preempt narration,
and Target Visual Homing guides the user to a requested object using clock-face bearings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from ecp.arbitration.kalman_belief import HazardBeliefState
from ecp.haptics.tactile_codec import TactileWaveform, encode_spatial_hazard_haptic
from ecp.profiles import (
    AlertPriority,
    ImpairmentProfile,
    MobilityState,
    OutputModality,
    allowed_modalities,
    primary_modality,
)

# Bilingual Vietnamese <-> COCO object lookup for Target Visual Homing
HOMING_ALIASES_VI: Dict[str, str] = {
    "bottle": "chai nước",
    "chai nước": "bottle",
    "chai": "bottle",
    "cell phone": "điện thoại",
    "điện thoại": "cell phone",
    "cup": "ly nước",
    "ly": "cup",
    "cốc": "cup",
    "chair": "ghế",
    "ghế": "chair",
    "book": "sách",
    "sách": "book",
    "backpack": "ba lô",
    "ba lô": "backpack",
    "laptop": "laptop",
    "person": "người",
    "người": "person",
}


@dataclass(frozen=True)
class VoIDecision:
    should_fire: bool
    modality: OutputModality
    companion_haptic: bool
    preempts_current: bool
    net_voi: float
    spoken_vi: str
    caption_vi: str
    tactile_waveform: Optional[TactileWaveform]
    belief_snapshot: Optional[HazardBeliefState]


class VoIChannelScheduler:
    """Decision-theoretic channel scheduler over Kalman hazard beliefs and homing targets."""

    def __init__(
        self,
        repeat_half_life_s: float = 2.6,
        min_net_voi: float = 0.15,
        min_repeat_interval_s: float = 4.5,
    ) -> None:
        self.repeat_half_life_s = repeat_half_life_s
        self.min_net_voi = min_net_voi
        self.min_repeat_interval_s = min_repeat_interval_s
        self._last_fired_at: Dict[str, float] = {}
        self._last_fired_z: Dict[str, float] = {}
        self._active_priority: AlertPriority = AlertPriority.CONVERSATION
        self._active_until: float = 0.0
        self._homing_target: Optional[str] = None
        self._last_homing_at: float = -10.0

    @property
    def homing_target(self) -> Optional[str]:
        return self._homing_target

    def set_homing_target(self, target: Optional[str]) -> Optional[str]:
        if target is None or not target.strip():
            self._homing_target = None
            return None
        norm = target.strip().lower()
        # Normalize Vietnamese input -> canonical COCO label if known
        if norm in HOMING_ALIASES_VI and norm not in (
            "bottle", "cell phone", "cup", "chair", "book", "backpack", "laptop", "person"
        ):
            norm = HOMING_ALIASES_VI[norm]
        self._homing_target = norm
        return self._homing_target

    def notify_channel_busy(self, priority: AlertPriority, now: float, duration_s: float) -> None:
        self._active_priority = priority
        self._active_until = now + duration_s

    def evaluate_hazard(
        self,
        belief: HazardBeliefState,
        profile: ImpairmentProfile,
        mobility: MobilityState,
        now: float,
    ) -> VoIDecision:
        if now >= self._active_until:
            self._active_priority = AlertPriority.CONVERSATION

        has_vision_loss = profile in (
            ImpairmentProfile.BLIND,
            ImpairmentProfile.BLIND_MUTE,
            ImpairmentProfile.BLIND_DEAF,
        )
        w_safety = 1.65 if has_vision_loss else 0.45
        if mobility == MobilityState.WALKING and has_vision_loss:
            w_safety *= 1.25

        risk_term = belief.collision_prob
        if belief.is_3d_dropoff:
            risk_term = max(
                risk_term,
                0.78 if belief.z_m <= 1.8 else (0.55 if belief.z_m <= 2.2 else 0.05),
            )

        # Channel occupation cost (high if colliding with equal/higher priority)
        busy = now < self._active_until
        c_channel = 0.0
        if busy:
            c_channel = 0.25 if AlertPriority.COLLISION_HAZARD > self._active_priority else 1.20

        # Hard refractory anti-repeat gate + post-refractory decay
        prev_t = self._last_fired_at.get(belief.track_id)
        if prev_t is not None and (now - prev_t) < self.min_repeat_interval_s:
            prev_z = self._last_fired_z.get(belief.track_id, belief.z_m)
            acute_escalation = (
                belief.z_m <= 0.95
                and belief.z_m <= 0.65 * prev_z
                and belief.collision_prob >= 0.85
            )
            if not acute_escalation:
                waveform = encode_spatial_hazard_haptic(belief.category, belief.clock_hour, belief.collision_prob)
                return VoIDecision(
                    should_fire=False,
                    modality=primary_modality(profile, AlertPriority.COLLISION_HAZARD),
                    companion_haptic=False,
                    preempts_current=False,
                    net_voi=-1.0,
                    spoken_vi="",
                    caption_vi="",
                    tactile_waveform=waveform,
                    belief_snapshot=belief,
                )

        c_repeat = 0.0
        if prev_t is not None:
            dt = max(0.0, now - prev_t)
            if self.min_repeat_interval_s <= dt < (self.min_repeat_interval_s + self.repeat_half_life_s):
                c_repeat = w_safety * 0.75 * (
                    1.0 - (dt - self.min_repeat_interval_s) / self.repeat_half_life_s
                )

        net_voi = round(w_safety * risk_term - c_channel - c_repeat, 4)
        should_fire = net_voi >= self.min_net_voi

        modality = primary_modality(profile, AlertPriority.COLLISION_HAZARD)
        companion_haptic = (
            modality != OutputModality.HAPTIC_CODE
            and OutputModality.HAPTIC_CODE in allowed_modalities(profile)
        )
        preempts = should_fire and busy and (AlertPriority.COLLISION_HAZARD > self._active_priority)

        vi_cat = "bậc thang xuống" if belief.is_3d_dropoff else HOMING_ALIASES_VI.get(belief.category, belief.category)
        spoken_vi = f"Chú ý {vi_cat} hướng {belief.clock_hour} giờ, cách {belief.z_m:.1f} mét"
        caption_vi = f"CẢNH BÁO: {vi_cat.upper()} ({belief.clock_hour}h, {belief.z_m:.1f}m, P={belief.collision_prob:.0%})"
        waveform = encode_spatial_hazard_haptic(belief.category, belief.clock_hour, belief.collision_prob)

        if should_fire:
            self._last_fired_at[belief.track_id] = now
            self._last_fired_z[belief.track_id] = belief.z_m
            self._active_priority = AlertPriority.COLLISION_HAZARD
            self._active_until = now + 1.5

        return VoIDecision(
            should_fire=should_fire,
            modality=modality,
            companion_haptic=companion_haptic,
            preempts_current=preempts,
            net_voi=net_voi,
            spoken_vi=spoken_vi,
            caption_vi=caption_vi,
            tactile_waveform=waveform,
            belief_snapshot=belief,
        )

    def evaluate_homing(
        self,
        category: str,
        clock_hour: int,
        distance_m: float,
        profile: ImpairmentProfile,
        now: float,
    ) -> Optional[VoIDecision]:
        if self._homing_target is None:
            return None
        if category.lower() != self._homing_target:
            return None
        if (now - self._last_homing_at) < 1.8:
            return None

        self._last_homing_at = now
        vi_name = HOMING_ALIASES_VI.get(category.lower(), category)
        modality = primary_modality(profile, AlertPriority.SCENE_AND_OCR)
        spoken_vi = f"Thấy {vi_name} hướng {clock_hour} giờ, cách {distance_m:.1f} mét"
        caption_vi = f"TÌM THẤY: {vi_name} ({clock_hour}h, {distance_m:.1f}m)"
        waveform = encode_spatial_hazard_haptic(category, clock_hour, max(0.2, min(0.9, 1.0 - distance_m / 4.0)))
        return VoIDecision(
            should_fire=True,
            modality=modality,
            companion_haptic=OutputModality.HAPTIC_CODE in allowed_modalities(profile),
            preempts_current=False,
            net_voi=0.80,
            spoken_vi=spoken_vi,
            caption_vi=caption_vi,
            tactile_waveform=waveform,
            belief_snapshot=None,
        )

    def reset(self) -> None:
        self._last_fired_at.clear()
        self._last_fired_z.clear()
        self._active_priority = AlertPriority.CONVERSATION
        self._active_until = 0.0
        self._last_homing_at = -10.0
