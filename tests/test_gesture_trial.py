"""Scoring rules of the chest-worn gesture trial (`scripts/score_gesture_trial.py`)."""

import unittest

from scripts.score_gesture_trial import (
    GESTURES,
    MIN_HAND_FRACTION,
    ClipResult,
    classify_hand,
    find_reps,
    hand_fraction,
    score_gesture_clip,
    verdict,
)

OUT = (-1.0, 0.0, 0.0)   # Thumb pointing away from the palm


def _hand(extended: str, thumb_dir=OUT, pinch: bool = False):
    """Synthetic 21-point hand, wrist at the origin, fingers along -Y. `extended`: letters of t,i,m,r,p."""
    pts = [(0.0, 0.0, 0.0)] * 21
    for name, base, x in (("i", 5, -0.03), ("m", 9, -0.01), ("r", 13, 0.01), ("p", 17, 0.03)):
        pts[base] = (x, -0.09, 0.0)
        pts[base + 1] = (x, -0.13, 0.0)
        if name in extended:
            pts[base + 2], pts[base + 3] = (x, -0.155, 0.0), (x, -0.18, 0.0)
        else:
            pts[base + 2], pts[base + 3] = (x, -0.12, 0.03), (x, -0.09, 0.03)
    pts[1], pts[2] = (-0.02, -0.02, 0.0), (-0.045, -0.05, 0.0)
    if "t" in extended:
        for k, r in ((3, 0.03), (4, 0.06)):
            pts[k] = tuple(pts[2][a] + thumb_dir[a] * r for a in range(3))
    else:
        pts[3], pts[4] = (-0.03, -0.07, 0.02), (0.0, -0.08, 0.03)
    if pinch:
        pts[3], pts[4] = (-0.05, -0.08, 0.02), (-0.03, -0.11, 0.05)
        pts[7], pts[8] = (-0.03, -0.13, 0.04), (-0.03, -0.11, 0.05)
    return pts


def _turned(pts):
    """The same hand turned a quarter so that the thumb points at the sky."""
    return [(-y, x, z) for x, y, z in pts]


def _stream(*segments, fps: float = 10.0):
    """segments: (seconds, label or None) -> [(t, label, hand_seen)]."""
    out, n = [], 0
    for seconds, label in segments:
        for _ in range(int(round(seconds * fps))):
            out.append((n / fps, label, label is not None))
            n += 1
    return out


class TestClassifyHand(unittest.TestCase):
    def test_five_gestures(self) -> None:
        cases = {
            "like": _turned(_hand("t")),
            "hoa_binh": _hand("im"),
            "yeu": _hand("tip"),
            "xoe_tay": _hand("timrp"),
            "ok": _hand("mrp", pinch=True),
        }
        self.assertEqual(set(cases), set(GESTURES))
        for want, pts in cases.items():
            self.assertEqual(classify_hand(pts, pts), want)

    def test_fist_and_sideways_thumb_are_not_gestures(self) -> None:
        self.assertIsNone(classify_hand(_hand(""), _hand("")))
        side = _hand("t")
        self.assertIsNone(classify_hand(side, side))


class TestHandSize(unittest.TestCase):
    def test_own_hand_passes_and_bystander_hand_does_not(self) -> None:
        def box(height):
            return [(100.0, 100.0, 0.0), (130.0, 100.0 + height, 0.0)]

        self.assertGreaterEqual(hand_fraction(box(120), 640), MIN_HAND_FRACTION)
        self.assertLess(hand_fraction(box(50), 640), MIN_HAND_FRACTION)


class TestFindReps(unittest.TestCase):
    def test_ten_clean_reps(self) -> None:
        reps = find_reps(_stream(*[(2, "like"), (2, None)] * 10))
        self.assertEqual([label for _, label in reps], ["like"] * 10)

    def test_short_flash_does_not_fire(self) -> None:
        self.assertEqual(find_reps(_stream((1, None), (0.2, "like"), (1, None))), [])

    def test_flicker_inside_one_rep_is_counted_once(self) -> None:
        reps = find_reps(_stream((0.8, "like"), (0.6, None), (0.8, "like"), (2, None)))
        self.assertEqual(len(reps), 1)

    def test_first_label_wins_because_the_phone_would_already_have_spoken(self) -> None:
        reps = find_reps(_stream((0.8, "ok"), (1.2, "like"), (2, None)))
        self.assertEqual([label for _, label in reps], ["ok"])


class TestScoring(unittest.TestCase):
    def test_wrong_and_missed_reps(self) -> None:
        s = _stream(*[(2, "like"), (2, None)] * 7, *[(2, "ok"), (2, None)] * 2)
        r = score_gesture_clip("like", s)
        self.assertEqual((r.correct, r.wrong, r.seen), (7, 2, 9))

    def test_extra_reps_cannot_buy_back_misses(self) -> None:
        r = score_gesture_clip("like", _stream(*[(2, "like"), (2, None)] * 12))
        self.assertEqual(r.correct, 8)
        self.assertEqual(r.extra, 2)


class TestVerdict(unittest.TestCase):
    def _clips(self, correct):
        return {g: ClipResult(g, correct=c, wrong=0, seen=10, extra=0, reps=[]) for g, c in zip(GESTURES, correct)}

    def test_thresholds(self) -> None:
        self.assertEqual(verdict(self._clips([9] * 5), walk_false=1, walk_minutes=10.0)[0], "ĐẠT")
        self.assertEqual(verdict(self._clips([9, 9, 9, 9, 8]), walk_false=0, walk_minutes=10.0)[0], "KHÔNG ĐẠT")
        self.assertEqual(verdict(self._clips([10] * 5), walk_false=2, walk_minutes=10.0)[0], "KHÔNG ĐẠT")

    def test_incomplete_trial_has_no_verdict(self) -> None:
        clips = self._clips([10] * 5)
        self.assertEqual(verdict(clips, walk_false=None, walk_minutes=0.0)[0], "CHƯA ĐỦ DỮ LIỆU")
        self.assertEqual(verdict(clips, walk_false=0, walk_minutes=4.0)[0], "CHƯA ĐỦ DỮ LIỆU")
        clips.pop("ok")
        self.assertEqual(verdict(clips, walk_false=0, walk_minutes=10.0)[0], "CHƯA ĐỦ DỮ LIỆU")


if __name__ == "__main__":
    unittest.main()
