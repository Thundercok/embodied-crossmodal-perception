"""
Event matching in `evaluate_event_stream` must be a maximum matching of triggers to
same-category ground-truth windows, and malformed inputs must be rejected instead of
silently counted as misses.
"""

import itertools
import math
import random
import unittest

from ecp.eval import GroundTruthWindow, PredictedTrigger, evaluate_event_stream, wilson_ci_95

GRACE = 0.35


def _brute_force_max_matching(gt, preds, grace=GRACE) -> int:
    """Exhaustive maximum bipartite matching size (tiny instances only)."""
    best = 0
    n = len(preds)
    for assignment in itertools.product(range(-1, len(gt)), repeat=n):
        used = [a for a in assignment if a >= 0]
        if len(used) != len(set(used)):
            continue
        ok = True
        for p, a in zip(preds, assignment):
            if a < 0:
                continue
            w = gt[a]
            if w.category != p.category or not (w.start_s <= p.timestamp_s <= w.end_s + grace):
                ok = False
                break
        if ok:
            best = max(best, len(used))
    return best


class TestMaximumMatching(unittest.TestCase):
    def test_short_window_listed_after_long_one_is_not_missed(self) -> None:
        # Trigger at 2.5 falls in both windows. Taking the long window A (listed first)
        # leaves B [2, 3] unmatched and the trigger at 8 lands only in the matched A.
        gt = [GroundTruthWindow("obstacle", 0.0, 10.0), GroundTruthWindow("obstacle", 2.0, 3.0)]
        preds = [PredictedTrigger("obstacle", 2.5), PredictedTrigger("obstacle", 8.0)]
        rep = evaluate_event_stream(gt, preds, 60.0)
        self.assertEqual((rep.detected_events, rep.missed_events, rep.false_alarms), (2, 0, 0))

    def test_detected_count_equals_brute_force_maximum(self) -> None:
        rng = random.Random(20261228)
        cats = ("obstacle", "horn")
        for _ in range(400):
            gt = []
            for _ in range(rng.randint(0, 4)):
                s = round(rng.uniform(0.0, 10.0), 2)
                gt.append(GroundTruthWindow(rng.choice(cats), s, round(s + rng.uniform(0.1, 5.0), 2)))
            preds = [
                PredictedTrigger(rng.choice(cats), round(rng.uniform(0.0, 15.0), 2))
                for _ in range(rng.randint(0, 4))
            ]
            rep = evaluate_event_stream(gt, preds, 20.0)
            self.assertEqual(
                rep.detected_events, _brute_force_max_matching(gt, preds), msg=f"{gt} {preds}"
            )
            self.assertEqual(rep.detected_events + rep.missed_events, len(gt))

    def test_result_does_not_depend_on_input_order(self) -> None:
        rng = random.Random(7)
        gt = [GroundTruthWindow("obstacle", 0.0, 10.0), GroundTruthWindow("obstacle", 2.0, 3.0),
              GroundTruthWindow("obstacle", 6.0, 9.0)]
        preds = [PredictedTrigger("obstacle", t) for t in (2.5, 8.0, 9.2, 12.0)]
        ref = evaluate_event_stream(gt, preds, 60.0)
        for _ in range(20):
            g, p = gt[:], preds[:]
            rng.shuffle(g)
            rng.shuffle(p)
            rep = evaluate_event_stream(g, p, 60.0)
            self.assertEqual(
                (rep.detected_events, rep.false_alarms), (ref.detected_events, ref.false_alarms)
            )


class TestInputValidation(unittest.TestCase):
    def test_inverted_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_event_stream([GroundTruthWindow("horn", 5.0, 4.0)], [], 60.0)

    def test_non_finite_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_event_stream([GroundTruthWindow("horn", 1.0, math.nan)], [], 60.0)

    def test_non_finite_trigger_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_event_stream([], [PredictedTrigger("horn", math.nan)], 60.0)

    def test_bad_session_duration_rejected(self) -> None:
        for bad in (-1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                evaluate_event_stream([], [], bad)

    def test_zero_length_window_is_still_an_event(self) -> None:
        rep = evaluate_event_stream(
            [GroundTruthWindow("horn", 2.0, 2.0)], [PredictedTrigger("horn", 2.1)], 60.0
        )
        self.assertEqual((rep.total_events, rep.detected_events), (1, 1))

    def test_wilson_rejects_impossible_counts(self) -> None:
        for s, n in ((11, 10), (-1, 10)):
            with self.assertRaises(ValueError):
                wilson_ci_95(s, n)

    def test_wilson_interval_contains_point_estimate(self) -> None:
        rng = random.Random(3)
        for _ in range(300):
            n = rng.randint(1, 500)
            s = rng.randint(0, n)
            lo, hi = wilson_ci_95(s, n)
            self.assertLessEqual(0.0, lo)
            self.assertLessEqual(hi, 1.0)
            self.assertLessEqual(lo, round(s / n, 4) + 1e-4)
            self.assertGreaterEqual(hi, round(s / n, 4) - 1e-4)


if __name__ == "__main__":
    unittest.main()
