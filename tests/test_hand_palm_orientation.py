"""
ECP-18: with a handedness label, palm-in and palm-out of the same hand no longer collapse
to identical 56-D features; without one, the legacy geometric mirroring is unchanged.
"""

import unittest

from ecp.sign import extract_canonical_56d

# Same synthetic right hand as tests/test_ecp_core.py (screen space, Y down), palm facing camera.
RIGHT_PALM_IN = [
    (0.50, 0.70),
    (0.45, 0.66), (0.41, 0.61), (0.38, 0.56), (0.35, 0.52),
    (0.46, 0.55), (0.45, 0.48), (0.45, 0.43), (0.45, 0.38),
    (0.50, 0.54), (0.50, 0.46), (0.50, 0.40), (0.50, 0.35),
    (0.54, 0.55), (0.55, 0.48), (0.55, 0.43), (0.55, 0.39),
    (0.58, 0.58), (0.60, 0.52), (0.61, 0.47), (0.62, 0.43),
]
# Horizontal mirror: a left hand palm-in, or the right hand turned palm-out.
MIRRORED = [(1.0 - x, y) for x, y in RIGHT_PALM_IN]


def _max_diff(a, b) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


class TestPalmOrientation(unittest.TestCase):
    def test_legacy_mode_collapses_palm_in_and_palm_out(self) -> None:
        f_in, m_in = extract_canonical_56d(RIGHT_PALM_IN)
        f_out, m_out = extract_canonical_56d(MIRRORED)
        self.assertLess(_max_diff(f_in, f_out), 1e-6)
        self.assertEqual((m_in["palm_sign"], m_out["palm_sign"]), (1.0, -1.0))

    def test_right_hand_palm_out_differs_from_palm_in(self) -> None:
        f_in, m_in = extract_canonical_56d(RIGHT_PALM_IN, handedness="Right")
        f_out, m_out = extract_canonical_56d(MIRRORED, handedness="Right")
        self.assertEqual(len(f_out), 56)
        self.assertEqual(m_in["is_mirrored"], 0.0)
        self.assertEqual(m_out["is_mirrored"], 0.0)
        self.assertEqual(m_out["palm_sign"], -1.0)
        self.assertGreater(_max_diff(f_in, f_out), 0.05)

    def test_left_hand_palm_in_matches_right_hand_palm_in(self) -> None:
        f_right, _ = extract_canonical_56d(RIGHT_PALM_IN, handedness="right")
        f_left, meta = extract_canonical_56d(MIRRORED, handedness="LEFT")
        self.assertEqual(meta["is_mirrored"], 1.0)
        self.assertLess(_max_diff(f_right, f_left), 1e-6)

    def test_invalid_handedness_rejected(self) -> None:
        for bad in ("", "both", "L"):
            with self.assertRaises(ValueError):
                extract_canonical_56d(RIGHT_PALM_IN, handedness=bad)

    def test_non_finite_landmark_rejected(self) -> None:
        """A NaN/inf landmark used to yield NaN entries in the 56-D vector silently."""
        for bad in (float("nan"), float("inf")):
            pts = list(RIGHT_PALM_IN)
            pts[3] = (bad, pts[3][1])
            with self.assertRaises(ValueError):
                extract_canonical_56d(pts)


if __name__ == "__main__":
    unittest.main()
