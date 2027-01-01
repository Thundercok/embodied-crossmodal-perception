"""Deterministic DOA tests on synthetic delays. No model weights."""

import math
import unittest

import numpy as np

from spatial_hearing.doa import (
    ArrayGeometry,
    azimuth_to_image_x,
    circular_array,
    estimate_direction,
    gcc_phat,
    srp_phat,
)
from spatial_hearing.synth import chirp, fractional_delay, render_far_field, tone_burst


class TestGccPhat(unittest.TestCase):
    def test_recovers_known_integer_delay(self) -> None:
        fs = 16000
        rng = np.random.default_rng(0)
        ref = rng.normal(0.0, 1.0, size=2048)
        delay = 7
        sig = np.concatenate([np.zeros(delay), ref[:-delay]])
        tau, _cc = gcc_phat(sig, ref, fs, max_tau=0.002, interp=8)
        self.assertAlmostEqual(tau, delay / fs, delta=1.0 / fs)

    def test_zero_delay_for_identical_signals(self) -> None:
        fs = 16000
        wav = chirp(fs, 0.12)
        tau, _cc = gcc_phat(wav, wav, fs, max_tau=0.001, interp=8)
        self.assertAlmostEqual(tau, 0.0, delta=1.0 / fs)

    def test_rejects_non_finite(self) -> None:
        wav = np.ones(64)
        bad = wav.copy()
        bad[3] = np.nan
        with self.assertRaises(ValueError):
            gcc_phat(bad, wav, 16000)


class TestSrpPhat(unittest.TestCase):
    def test_four_mic_recovers_right_and_left_azimuth(self) -> None:
        fs = 16000
        geom = circular_array(n_mics=4, radius_m=0.045, sample_rate=fs)
        mono = chirp(fs, 0.25)
        for truth in (-40.0, 0.0, 35.0):
            multi = render_far_field(mono, geom, azimuth_deg=truth, noise_rms=0.01, seed=3)
            est = srp_phat(multi, geom, azimuth_step_deg=2.0, interp=8)
            self.assertTrue(est.available)
            self.assertIsNotNone(est.azimuth_deg)
            assert est.azimuth_deg is not None
            err = abs(est.azimuth_deg - truth)
            self.assertLessEqual(err, 8.0, msg=f"truth={truth} got={est.azimuth_deg}")
            self.assertGreater(est.confidence, 0.2)

    def test_live_fallback_for_one_or_two_channels(self) -> None:
        fs = 16000
        mono = tone_burst(fs, 0.2)
        one = estimate_direction(mono, sample_rate=fs)
        self.assertFalse(one.available)
        self.assertIsNone(one.azimuth_deg)
        self.assertEqual(one.zone, "unknown")
        two = estimate_direction(np.stack([mono, fractional_delay(mono, 2.0)]), sample_rate=fs)
        self.assertFalse(two.available)
        self.assertIn("2_channel", two.reason)

    def test_three_channels_enable_direction(self) -> None:
        fs = 16000
        geom = circular_array(n_mics=3, radius_m=0.04, sample_rate=fs)
        mono = chirp(fs, 0.2)
        multi = render_far_field(mono, geom, azimuth_deg=30.0, noise_rms=0.005, seed=4)
        est = estimate_direction(multi, geometry=geom, sample_rate=fs)
        self.assertTrue(est.available)
        assert est.azimuth_deg is not None
        self.assertLessEqual(abs(est.azimuth_deg - 30.0), 12.0)

    def test_geometry_rejects_bad_shape(self) -> None:
        with self.assertRaises(ValueError):
            ArrayGeometry(positions_xy=np.array([0.0, 1.0]))

    def test_azimuth_maps_left_center_right(self) -> None:
        self.assertEqual(azimuth_to_image_x(-90.0, 641), 0)
        self.assertEqual(azimuth_to_image_x(90.0, 641), 640)
        self.assertEqual(azimuth_to_image_x(0.0, 641), 320)


class TestFractionalDelay(unittest.TestCase):
    def test_integer_delay_moves_impulse(self) -> None:
        impulse = np.zeros(64)
        impulse[10] = 1.0
        delayed = fractional_delay(impulse, 5.0)
        self.assertEqual(int(np.argmax(np.abs(delayed))), 15)
