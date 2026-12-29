"""Hand-feature and sign-spotter tests cut from the active suite."""

import math
import unittest

import numpy as np

from sign import TemporalSignSpotter, extract_canonical_56d, is_hand_near_face


def _make_open_right_hand() -> list[tuple[float, float]]:
    """Synthetic 21-joint MediaPipe right hand facing camera in screen space (Y down)."""
    return [
        (0.50, 0.70),  # 0: Wrist
        (0.45, 0.66), (0.41, 0.61), (0.38, 0.56), (0.35, 0.52),  # 1-4: Thumb
        (0.46, 0.55), (0.45, 0.48), (0.45, 0.43), (0.45, 0.38),  # 5-8: Index
        (0.50, 0.54), (0.50, 0.46), (0.50, 0.40), (0.50, 0.35),  # 9-12: Middle
        (0.54, 0.55), (0.55, 0.48), (0.55, 0.43), (0.55, 0.39),  # 13-16: Ring
        (0.58, 0.58), (0.60, 0.52), (0.61, 0.47), (0.62, 0.43),  # 17-20: Pinky
    ]


def _make_hand(cx: float = 0.5, cy: float = 0.65, open_palm: bool = True) -> list[tuple[float, float]]:
    if open_palm:
        return [
            (cx, cy),
            (cx - 0.05, cy - 0.04), (cx - 0.09, cy - 0.09), (cx - 0.12, cy - 0.14), (cx - 0.15, cy - 0.18),
            (cx - 0.04, cy - 0.15), (cx - 0.05, cy - 0.22), (cx - 0.05, cy - 0.27), (cx - 0.05, cy - 0.32),
            (cx, cy - 0.16), (cx, cy - 0.24), (cx, cy - 0.30), (cx, cy - 0.35),
            (cx + 0.04, cy - 0.15), (cx + 0.05, cy - 0.22), (cx + 0.05, cy - 0.27), (cx + 0.05, cy - 0.31),
            (cx + 0.08, cy - 0.12), (cx + 0.10, cy - 0.18), (cx + 0.11, cy - 0.23), (cx + 0.12, cy - 0.27),
        ]
    return [(cx, cy)] * 21


class TestSignCore(unittest.TestCase):
    def test_56d_hand_features_invariant_to_translation_scale_rotation_and_mirroring(self) -> None:
        base = _make_open_right_hand()
        f_base, _ = extract_canonical_56d(base)
        self.assertEqual(len(f_base), 56)

        # Translate + scale + rotate + mirror (left hand)
        theta = 0.65
        c, s = math.cos(theta), math.sin(theta)
        transformed: list[tuple[float, float]] = []
        for x, y in base:
            mx = 1.0 - x  # Horizontal mirror (left hand)
            rx = 1.7 * (mx * c - y * s) + 0.25
            ry = 1.7 * (mx * s + y * c) - 0.15
            transformed.append((rx, ry))

        f_trans, meta = extract_canonical_56d(transformed)
        self.assertEqual(meta["is_mirrored"], 1.0)
        max_diff = max(abs(a - b) for a, b in zip(f_base, f_trans))
        self.assertLess(max_diff, 1e-4)

    def test_face_proximity_gate_catches_head_scratch(self) -> None:
        hand = [(0.50, 0.18)] * 21  # Above top of face box (fy1=0.22)
        face = (0.40, 0.22, 0.60, 0.46)
        self.assertTrue(is_hand_near_face(hand, face))

    def test_temporal_sign_spotter_rejects_near_face_and_enrolls_few_shot(self) -> None:
        spotter = TemporalSignSpotter(hold_frames=2)
        face = (0.40, 0.25, 0.60, 0.50)
        # Hand near face must be suppressed
        for i in range(8):
            self.assertIsNone(spotter.push_landmarks(_make_hand(0.50, 0.35), timestamp=i * 0.05, face_bbox=face))

        # Enroll custom 2-shot dynamic sign
        clip_a = np.random.default_rng(1).normal(0.0, 0.02, size=(8, 62)).astype(np.float32)
        clip_a[:, 56] = 1.2
        clip_b = clip_a + 0.01
        proto = spotter.enroll_few_shot("custom_wave", "Mở cửa giúp", [clip_a, clip_b])
        self.assertEqual(proto.phrase_vi, "Mở cửa giúp")


if __name__ == "__main__":
    unittest.main()
