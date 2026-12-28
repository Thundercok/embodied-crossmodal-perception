"""
Closed-form O(1) Bayesian Context Fusion & Cascaded Sensor Gating.

Adapts `ContextIntentFusion.swift` from desktop accessibility roles to embodied
chest-mounted mobility states and sensory impairment profiles:
    P(Task | X, Profile, Mobility) = normalize( P(Task | X) * pi(Task | Profile, Mobility) )

Also implements 3-tier power gating so YOLO, OCR, and MediaPipe Hands do not run
concurrently at 30 FPS when unneeded, preserving smartphone battery and thermals.
"""

import math
from typing import Dict, Mapping, Tuple

from ecp.arbitration.intent import INTERACTIVE_VOICE_INTENTS, normalize_intent
from ecp.profiles import ImpairmentProfile, MobilityState

PERCEPTION_TASKS = ("idle", "obstacle", "ocr_text", "familiar_face", "sign_language", "env_sound")


def context_priors(
    profile: ImpairmentProfile,
    mobility: MobilityState,
) -> Dict[str, float]:
    """Computes multiplicative task priors pi(Task | Profile, Mobility)."""
    priors: Dict[str, float] = {t: 1.0 for t in PERCEPTION_TASKS}

    # 1. Sensory Impairment Profile Priors
    has_vision_loss = profile in (
        ImpairmentProfile.BLIND,
        ImpairmentProfile.BLIND_MUTE,
        ImpairmentProfile.BLIND_DEAF,
    )
    has_hearing_loss = profile in (
        ImpairmentProfile.DEAF,
        ImpairmentProfile.DEAF_MUTE,
        ImpairmentProfile.BLIND_DEAF,
    )
    uses_sign = profile in (
        ImpairmentProfile.DEAF,
        ImpairmentProfile.MUTE,
        ImpairmentProfile.DEAF_MUTE,
    )

    if has_vision_loss:
        priors["obstacle"] *= 1.40
        priors["ocr_text"] *= 1.20
        priors["familiar_face"] *= 1.15
    else:
        # Sighted users see obstacles directly; suppress unsolicited obstacle chatter
        priors["obstacle"] *= 0.25
        priors["ocr_text"] *= 0.35

    if has_hearing_loss:
        priors["env_sound"] *= 1.45
    else:
        priors["env_sound"] *= 0.50

    if uses_sign:
        priors["sign_language"] *= 1.35
    else:
        priors["sign_language"] *= 0.30

    # 2. Embodied Mobility Modifiers (from IMU step cadence)
    if mobility == MobilityState.WALKING:
        priors["obstacle"] *= 1.50
        priors["env_sound"] *= 1.25
        # Suppress accidental arm-swing sign detections & blurry walking OCR
        priors["sign_language"] *= 0.25
        priors["ocr_text"] *= 0.40
    elif mobility == MobilityState.CONVERSING:
        priors["sign_language"] *= 1.40
        priors["familiar_face"] *= 1.25
        priors["obstacle"] *= 0.60

    return priors


def fuse_posteriors(
    raw_probabilities: Mapping[str, float],
    profile: ImpairmentProfile,
    mobility: MobilityState,
) -> Dict[str, float]:
    """
    O(1) Bayesian posterior normalization with uniform fallback on degenerate inputs.
    Non-finite detector scores (NaN/inf) are treated as 0 so one bad head cannot turn
    the whole posterior into NaN. Unknown task keys are rejected (a typo such as
    "obstacles" would otherwise silently bypass the obstacle prior).
    """
    unknown = set(raw_probabilities) - set(PERCEPTION_TASKS)
    if unknown:
        raise KeyError(f"Unknown perception task(s): {sorted(unknown)}")
    priors = context_priors(profile, mobility)
    unnorm: Dict[str, float] = {}
    total = 0.0
    for task, prob in raw_probabilities.items():
        prob_f = float(prob)
        if not math.isfinite(prob_f):
            prob_f = 0.0
        p = max(0.0, prob_f) * priors[task]
        unnorm[task] = p
        total += p

    if total <= 1e-9:
        n = max(1, len(raw_probabilities))
        return {task: 1.0 / n for task in raw_probabilities}

    return {task: val / total for task, val in unnorm.items()}


def recommended_sensor_schedule(
    profile: ImpairmentProfile,
    mobility: MobilityState,
    explicit_voice_intent: str = "",
) -> Tuple[str, int]:
    """
    3-Tier battery-saving sensor scheduler (Dev 2 -> Dev 1 camera budget):
    Returns (tier_name, target_camera_fps).

    `explicit_voice_intent` may be an intent key ("read_text") or a raw English or
    Vietnamese utterance ("đọc chữ", "doc chu", "who is ahead"); see `normalize_intent`.
    """
    if normalize_intent(explicit_voice_intent or "") is not None:
        return ("tier2_interactive", 24)

    has_vision_loss = profile in (
        ImpairmentProfile.BLIND,
        ImpairmentProfile.BLIND_MUTE,
        ImpairmentProfile.BLIND_DEAF,
    )
    if has_vision_loss and mobility == MobilityState.WALKING:
        return ("tier2_navigation", 15)

    if mobility == MobilityState.CONVERSING and profile in (
        ImpairmentProfile.DEAF,
        ImpairmentProfile.MUTE,
        ImpairmentProfile.DEAF_MUTE,
    ):
        return ("tier2_sign_tracking", 20)

    if has_vision_loss:
        return ("tier1_standby_watch", 5)

    # Deaf-only walking/idle needs YAMNet audio monitoring, not continuous 30 FPS camera burn
    return ("tier0_audio_imu_only", 0)
