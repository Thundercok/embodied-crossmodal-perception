"""Minimal PCM WAV reader/writer so tests and replay stay numpy-only."""

from __future__ import annotations

from pathlib import Path
import wave

import numpy as np


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write float audio in [-1, 1] as 16-bit PCM. Shape (n,) or (n_channels, n)."""
    data = np.asarray(audio, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.ndim != 2:
        raise ValueError("audio must be mono or (n_channels, n_samples)")
    clipped = np.clip(data, -1.0, 1.0)
    pcm = (clipped.T * 32767.0).astype(np.int16)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(int(data.shape[0]))
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Return float audio shaped (n_channels, n_samples) and the sample rate."""
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError(f"only 16-bit PCM WAV is supported, got sample width {width}")
    pcm = np.frombuffer(frames, dtype=np.int16)
    if channels > 1:
        pcm = pcm.reshape(-1, channels).T
    else:
        pcm = pcm.reshape(1, -1)
    audio = pcm.astype(np.float64) / 32768.0
    return audio, int(rate)
