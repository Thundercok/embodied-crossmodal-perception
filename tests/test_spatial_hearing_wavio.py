"""WAV round-trip used by replay. Stdlib + numpy only."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from spatial_hearing.wavio import read_wav, write_wav


class TestWavIo(unittest.TestCase):
    def test_round_trip_multichannel(self) -> None:
        audio = np.stack(
            [
                np.linspace(-0.5, 0.5, 320),
                np.linspace(0.5, -0.5, 320),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.wav"
            write_wav(path, audio, 16000)
            loaded, rate = read_wav(path)
        self.assertEqual(rate, 16000)
        self.assertEqual(loaded.shape, (2, 320))
        self.assertLess(float(np.max(np.abs(loaded - audio))), 2e-4)
