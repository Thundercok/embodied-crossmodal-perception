"""Synthetic multichannel scenes with known delays, used by tests and the demo fixture."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from spatial_hearing.doa import SPEED_OF_SOUND_M_S, ArrayGeometry


def fractional_delay(signal: np.ndarray, delay_samples: float) -> np.ndarray:
    """Delay a 1-D signal by a possibly fractional number of samples via FFT phase shift."""
    wav = np.asarray(signal, dtype=np.float64).reshape(-1)
    n = wav.size
    spectrum = np.fft.rfft(wav)
    freqs = np.fft.rfftfreq(n, d=1.0)
    spectrum = spectrum * np.exp(-2.0j * math.pi * freqs * delay_samples)
    delayed = np.fft.irfft(spectrum, n=n)
    return delayed.astype(np.float64)


def render_far_field(
    mono: np.ndarray,
    geometry: ArrayGeometry,
    azimuth_deg: float,
    noise_rms: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Place a mono source at `azimuth_deg` onto the array. Returns (n_mics, n_samples)."""
    wav = np.asarray(mono, dtype=np.float64).reshape(-1)
    az = math.radians(float(azimuth_deg))
    direction = np.array([math.sin(az), math.cos(az)], dtype=np.float64)
    taus = -(geometry.positions_xy @ direction) / SPEED_OF_SOUND_M_S
    taus = taus - float(np.min(taus))
    channels = []
    rng = np.random.default_rng(seed)
    for tau in taus:
        delayed = fractional_delay(wav, tau * geometry.sample_rate)
        if noise_rms > 0:
            delayed = delayed + rng.normal(0.0, noise_rms, size=delayed.shape)
        channels.append(delayed)
    return np.stack(channels, axis=0)


def tone_burst(
    sample_rate: int,
    duration_s: float,
    freq_hz: float = 880.0,
    burst_start_s: float = 0.15,
    burst_dur_s: float = 0.35,
) -> np.ndarray:
    n = int(round(sample_rate * duration_s))
    t = np.arange(n, dtype=np.float64) / sample_rate
    wav = np.zeros(n, dtype=np.float64)
    start = int(burst_start_s * sample_rate)
    end = min(n, int((burst_start_s + burst_dur_s) * sample_rate))
    burst_t = t[start:end]
    envelope = np.hanning(max(1, end - start))
    wav[start:end] = 0.6 * envelope * np.sin(2.0 * math.pi * freq_hz * burst_t)
    return wav


def chirp(
    sample_rate: int,
    duration_s: float,
    f0: float = 400.0,
    f1: float = 2400.0,
) -> np.ndarray:
    n = int(round(sample_rate * duration_s))
    t = np.arange(n, dtype=np.float64) / sample_rate
    phase = 2.0 * math.pi * (f0 * t + 0.5 * (f1 - f0) / duration_s * t * t)
    return 0.5 * np.sin(phase)


def mix_at(base: np.ndarray, insert: np.ndarray, start_sample: int) -> np.ndarray:
    out = np.array(base, dtype=np.float64, copy=True)
    end = min(out.shape[-1], start_sample + insert.shape[-1])
    sl = end - start_sample
    if sl <= 0:
        return out
    if out.ndim == 1:
        out[start_sample:end] += insert[:sl]
    else:
        out[:, start_sample:end] += insert[:, :sl]
    peak = float(np.max(np.abs(out)))
    if peak > 1.0:
        out /= peak
    return out
