"""Lightweight energy voice-activity detector. Numpy only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VadResult:
    active: bool
    probability: float
    rms: float


class EnergyVad:
    """Adaptive RMS gate. Speech probability rises with energy above the noise floor."""

    def __init__(
        self,
        sample_rate: int = 16000,
        hangover_frames: int = 6,
        speech_ratio: float = 3.2,
        min_rms: float = 0.012,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.sample_rate = sample_rate
        self.hangover_frames = hangover_frames
        self.speech_ratio = speech_ratio
        self.min_rms = min_rms
        self._noise_rms = min_rms
        self._hangover = 0

    def reset(self) -> None:
        self._noise_rms = self.min_rms
        self._hangover = 0

    def update(self, samples: np.ndarray) -> VadResult:
        wav = np.asarray(samples, dtype=np.float64).reshape(-1)
        if wav.size == 0:
            return VadResult(active=False, probability=0.0, rms=0.0)
        if not np.all(np.isfinite(wav)):
            raise ValueError("VAD samples must be finite")
        rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
        # Track the noise floor only while the frame looks quiet.
        if rms < self._noise_rms * 1.4:
            self._noise_rms = 0.95 * self._noise_rms + 0.05 * rms
        threshold = max(self.min_rms, self._noise_rms * self.speech_ratio)
        ratio = rms / max(threshold, 1e-9)
        probability = float(np.clip((ratio - 0.6) / 1.4, 0.0, 1.0))
        speaking = rms >= threshold
        if speaking:
            self._hangover = self.hangover_frames
        elif self._hangover > 0:
            self._hangover -= 1
            speaking = True
            probability = max(probability, 0.45)
        return VadResult(active=speaking, probability=round(probability, 4), rms=round(rms, 6))
