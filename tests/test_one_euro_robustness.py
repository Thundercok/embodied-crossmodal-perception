"""1€ filter robustness: non-finite samples and clock regressions must not poison the state."""

import math
import unittest

from ecp.kinematics import OneEuroFilter
from ecp.kinematics.one_euro import Point2DFilter


def _warm(f: OneEuroFilter, value: float = 1.0, n: int = 10) -> None:
    for i in range(n):
        f.filter(value, i / 30.0)


class TestOneEuroRobustness(unittest.TestCase):
    def test_nan_value_is_rejected_and_state_survives(self) -> None:
        f = OneEuroFilter()
        _warm(f)
        with self.assertRaises(ValueError):
            f.filter(float("nan"), 10 / 30.0)
        out = f.filter(1.0, 11 / 30.0)
        self.assertTrue(math.isfinite(out))
        self.assertAlmostEqual(out, 1.0, places=6)

    def test_inf_value_and_nan_timestamp_are_rejected(self) -> None:
        f = OneEuroFilter()
        _warm(f)
        for value, ts in ((float("inf"), 1.0), (-float("inf"), 1.0), (1.0, float("nan")), (1.0, float("inf"))):
            with self.assertRaises(ValueError):
                f.filter(value, ts)
        self.assertAlmostEqual(f.filter(1.0, 11 / 30.0), 1.0, places=6)

    def test_clock_regression_restarts_instead_of_jumping(self) -> None:
        f = OneEuroFilter()
        _warm(f, value=0.0)
        # Clock jumps back: restart at the new sample instead of a 1e-4 s derivative
        self.assertEqual(f.filter(1.0, 0.1), 1.0)
        # Following sample is filtered against t=0.1, not the old clock
        fresh = OneEuroFilter()
        fresh.filter(1.0, 0.1)
        self.assertEqual(f.filter(1.2, 0.2), fresh.filter(1.2, 0.2))

    def test_point_filter_rejects_nan(self) -> None:
        p = Point2DFilter()
        p.filter(0.5, 0.5, 0.0)
        with self.assertRaises(ValueError):
            p.filter(float("nan"), 0.5, 1 / 30.0)


if __name__ == "__main__":
    unittest.main()
