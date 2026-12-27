# Project Guide — Embodied Cross-Modal Perception (`ecp`)

## Scope & Ownership
- **Domain:** Hands-free chest-mounted smartphone assistive perception and cross-modal communication in Vietnamese (`vi-VN`) across 6 sensory impairment profiles (`blind`, `deaf`, `mute`, `deaf_mute`, `blind_mute`, `blind_deaf`).
- **Golden Parity Rule:** Mathematical primitives (1€ anti-shake filtering, monocular TTC optical divergence, 56-D canonical hand normalization, Bayesian context priors, and `AlertArbiter` preemption/cooldowns) live first as clean, zero-dependency Python reference implementations in `ecp/` with deterministic unit tests in `tests/`. Kotlin ports inside `android/` must preserve behavioral parity against `ecp/`.
- **Historical Archive:** `archive/gestureflow_macos_202612/` contains the frozen macOS `GestureFlow` implementation (tagged `gestureflow-macos-final`). Keep it read-only as a reference; do not edit archived Swift files.

## Mandatory Verification Command
Before committing any change to `ecp/`, `server/`, or `tests/`, run:

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

## Non-Negotiable Privacy & Safety Invariants
1. **Explicit Biometric Consent:** Never persist or upload camera frames, face embeddings (`MobileFaceNet`), or voice audio without verifying explicit user opt-in (`has_media_consent` / `user_consented_frame_upload`).
2. **Profile-Safe Routing:** Never route an alert to an inaccessible modality (e.g., `blind_deaf` must route exclusively to `OutputModality.HAPTIC_CODE`).
3. **White-Cane Complementarity:** Obstacle warnings must never claim to replace a physical white cane; suppress stationary background clutter so audio warnings do not mask real-world acoustic cues for blind pedestrians.
