#!/usr/bin/env python3
"""
Export deterministic Golden Cross-Language Parity Vectors from Python `ecp/`
to `android/app/src/test/resources/parity_vectors.json` for Kotlin Sprint 1 JUnit5 tests.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecp.arbitration.kalman_belief import MultiHazardBeliefTracker
from ecp.haptics import encode_spatial_hazard_haptic, encode_speech_intent_haptic
from ecp.kinematics.one_euro import OneEuroFilter
from ecp.local_ai import LocalVietnameseIntentRouter
from ecp.profiles import DirectionZone, ImpairmentProfile, allowed_modalities


def main() -> None:
    out_path = ROOT / "android" / "app" / "src" / "test" / "resources" / "parity_vectors.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Six-Profile Modality Guards
    profiles_vec = {
        p.value: sorted(m.value for m in allowed_modalities(p))
        for p in ImpairmentProfile
    }

    # 2. OneEuroFilter 1D sequence
    f1 = OneEuroFilter(min_cutoff=1.2, beta=0.05, d_cutoff=1.0)
    samples = [
        (0.00, 1.00),
        (0.05, 1.12),
        (0.10, 1.18),
        (0.15, 1.15),
        (0.20, 1.30),
        (0.25, 1.28),
    ]
    one_euro_vec = [
        {"t": t, "x": x, "filtered": round(f1.filter(x, t), 8)}
        for t, x in samples
    ]

    # 3. KalmanHazardTrack 8-step approach sequence
    tracker = MultiHazardBeliefTracker()
    kalman_steps = []
    for i in range(1, 9):
        t = i * 0.2
        z_obs = 6.0 - i * 0.55
        st = tracker.update_detection(
            category="motorcycle",
            direction=DirectionZone.CENTER,
            clock_hour=12,
            z_obs=z_obs,
            timestamp=t,
            confidence=0.9,
        )
        kalman_steps.append({
            "t": round(t, 2),
            "z_obs": round(z_obs, 4),
            "z_m": round(st.z_m, 6),
            "dz_mps": round(st.dz_mps, 6),
            "collision_prob": round(st.collision_prob, 6),
        })

    # 4. Tactile Codec waveforms
    spatial_haptics = []
    for cat, hr, prob in [("motorcycle", 10, 0.85), ("person", 12, 0.55), ("chair", 2, 0.25)]:
        wf = encode_spatial_hazard_haptic(cat, hr, prob)
        spatial_haptics.append({
            "category": cat,
            "clock_hour": hr,
            "collision_prob": prob,
            "pattern_ms": list(wf.pattern_ms),
            "amplitudes": list(wf.amplitudes),
            "code_label": wf.code_label,
        })

    speech_haptics = {}
    for key in ("yes", "no", "stop", "go", "careful", "sos"):
        wf = encode_speech_intent_haptic(key)
        speech_haptics[key] = {
            "pattern_ms": list(wf.pattern_ms),
            "amplitudes": list(wf.amplitudes),
            "code_label": wf.code_label,
        }

    # 5. LocalVietnameseIntentRouter
    router = LocalVietnameseIntentRouter()
    intent_queries = [
        "đi thẳng được không",
        "đọc chữ giúp tôi",
        "tìm giúp chai nước",
        "ai đang đứng trước mặt",
        "có tiếng còi gì không",
        "trước mặt tôi có gì",
        "cứu tôi với",
    ]
    intent_vec = []
    for q in intent_queries:
        res = router.route(q)
        intent_vec.append({
            "query": q,
            "intent": res.intent.value,
            "target_slot": res.target_slot,
            "abstained": res.abstained,
        })

    payload = {
        "schema_version": "ecp-v0.3-parity-1",
        "profiles": profiles_vec,
        "one_euro": one_euro_vec,
        "kalman_approach": kalman_steps,
        "spatial_haptics": spatial_haptics,
        "speech_haptics": speech_haptics,
        "intent_router": intent_vec,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote parity vectors to {out_path}")


if __name__ == "__main__":
    main()
