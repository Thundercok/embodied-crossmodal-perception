"""Build a local replay clip: portrait video + 4-channel WAV with known directions."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import urllib.request

import numpy as np

from spatial_hearing.doa import circular_array
from spatial_hearing.synth import mix_at, render_far_field, tone_burst
from spatial_hearing.wavio import read_wav, write_wav

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "recordings" / "spatial_hearing_demo"
PORTRAIT_URL = "https://storage.googleapis.com/mediapipe-assets/portrait.jpg"
# Public Wikimedia Commons clip; downloaded at demo time, not committed.
HORN_URL = "https://commons.wikimedia.org/wiki/Special:FilePath/Car_Horn.wav"


def _download(url: str, path: Path) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 0:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "spatial-hearing-demo/0.1"})
        with urllib.request.urlopen(req, timeout=30) as resp, open(path, "wb") as out:
            shutil.copyfileobj(resp, out)
        return path.is_file() and path.stat().st_size > 0
    except Exception:
        if path.exists():
            path.unlink()
        return False


def _ffmpeg_mono_16k(src: Path, dst: Path) -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(dst)],
            check=True,
            capture_output=True,
        )
        return dst.is_file()
    except Exception:
        return False


def _load_horn(sample_rate: int, duration_s: float) -> np.ndarray:
    raw = FIXTURE_DIR / "horn_src.wav"
    converted = FIXTURE_DIR / "horn16.wav"
    mono = None
    if _download(HORN_URL, raw) and _ffmpeg_mono_16k(raw, converted):
        audio, rate = read_wav(converted)
        mono = audio[0]
        if rate != sample_rate:
            n_dst = int(round(mono.size * sample_rate / rate))
            mono = np.interp(
                np.linspace(0.0, 1.0, n_dst, endpoint=False),
                np.linspace(0.0, 1.0, mono.size, endpoint=False),
                mono,
            )
    if mono is None:
        mono = tone_burst(sample_rate, duration_s=0.7, freq_hz=420.0, burst_start_s=0.05, burst_dur_s=0.45)
    n = int(duration_s * sample_rate)
    out = np.zeros(n, dtype=np.float64)
    # Keep the loudest second of the horn clip.
    if mono.size > sample_rate:
        win = sample_rate
        energy = np.convolve(mono * mono, np.ones(win), mode="valid")
        start = int(np.argmax(energy))
        mono = mono[start : start + win]
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 1e-6:
        mono = mono / peak * 0.85
    end = min(n, mono.size)
    out[:end] = mono[:end]
    return out


def _speech_mono(sample_rate: int, duration_s: float) -> np.ndarray:
    wav_path = FIXTURE_DIR / "speech_vi.wav"
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    if shutil.which("espeak-ng") is None:
        raise RuntimeError("espeak-ng is required to build the demo speech clip")
    subprocess.run(
        [
            "espeak-ng",
            "-v",
            "vi",
            "-s",
            "135",
            "-w",
            str(wav_path),
            "Xin chào, có ai ở nhà không?",
        ],
        check=True,
        capture_output=True,
    )
    audio, rate = read_wav(wav_path)
    mono = audio[0]
    if rate != sample_rate:
        n_dst = int(round(mono.size * sample_rate / rate))
        mono = np.interp(
            np.linspace(0.0, 1.0, n_dst, endpoint=False),
            np.linspace(0.0, 1.0, mono.size, endpoint=False),
            mono,
        )
    n = int(duration_s * sample_rate)
    out = np.zeros(n, dtype=np.float64)
    start = int(0.9 * sample_rate)
    end = min(n, start + mono.size)
    out[start:end] = mono[: end - start] * 0.9
    return out


def _mouth_box(image_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    try:
        from spatial_hearing.models import FaceBackend
    except Exception:
        return None
    backend = FaceBackend(max_faces=1)
    if not backend.available:
        return None
    faces, _lat, reason = backend.detect(image_bgr)
    backend.close()
    if reason != "ok" or not faces:
        return None
    pts = faces[0].landmarks_xy
    xs = [pts[i][0] for i in (61, 291, 13, 14)]
    ys = [pts[i][1] for i in (61, 291, 13, 14)]
    pad = 10
    height, width = image_bgr.shape[:2]
    x1 = max(0, int(min(xs) - pad))
    y1 = max(0, int(min(ys) - pad))
    x2 = min(width - 1, int(max(xs) + pad))
    y2 = min(height - 1, int(max(ys) + pad))
    if x2 - x1 < 8 or y2 - y1 < 6:
        return None
    return (x1, y1, x2, y2)


def _warp_mouth(image_bgr: np.ndarray, box: tuple[int, int, int, int], t: float) -> np.ndarray:
    import cv2

    x1, y1, x2, y2 = box
    band = image_bgr[y1:y2, x1:x2]
    scale = 1.0 + 0.35 * (0.5 + 0.5 * np.sin(2 * np.pi * 4.5 * t))
    new_h = max(6, int(band.shape[0] * scale))
    stretched = cv2.resize(band, (band.shape[1], new_h))
    out = image_bgr.copy()
    dest_y = y1 - (new_h - band.shape[0]) // 2
    dest_y = max(0, min(out.shape[0] - new_h, dest_y))
    out[dest_y : dest_y + new_h, x1:x2] = stretched
    return out


def build_demo_fixture(
    out_dir: Path = FIXTURE_DIR,
    duration_s: float = 6.0,
    sample_rate: int = 16000,
    fps: int = 15,
) -> tuple[Path, Path]:
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    portrait_path = out_dir / "portrait.jpg"
    if not _download(PORTRAIT_URL, portrait_path):
        raise RuntimeError("could not download portrait fixture")
    face = cv2.imread(str(portrait_path))
    if face is None:
        raise RuntimeError("could not read portrait fixture")

    width, height = 640, 480
    video_path = out_dir / "demo.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    n_frames = int(duration_s * fps)
    face_resized = cv2.resize(face, (360, 450))
    paste_x, paste_y = 140, 20
    still = np.full((height, width, 3), 36, dtype=np.uint8)
    still[paste_y : paste_y + face_resized.shape[0], paste_x : paste_x + face_resized.shape[1]] = face_resized
    mouth_box = _mouth_box(still)
    for i in range(n_frames):
        canvas = still.copy()
        t = i / fps
        speaking = 0.9 <= t <= 3.8
        if speaking and mouth_box is not None:
            canvas = _warp_mouth(canvas, mouth_box, t)
        writer.write(canvas)
    writer.release()

    geometry = circular_array(n_mics=4, radius_m=0.045, sample_rate=sample_rate)
    n = int(duration_s * sample_rate)
    mix = np.zeros((4, n), dtype=np.float64)
    speech = _speech_mono(sample_rate, duration_s)
    speech_mc = render_far_field(speech, geometry, azimuth_deg=-20.0, noise_rms=0.003, seed=2)
    mix = mix_at(mix, speech_mc, 0)
    horn = _load_horn(sample_rate, duration_s=1.0)
    horn_mc = render_far_field(horn, geometry, azimuth_deg=40.0, noise_rms=0.002, seed=1)
    mix = mix_at(mix, horn_mc, int(4.3 * sample_rate))
    wav_path = out_dir / "demo_4ch.wav"
    write_wav(wav_path, mix, sample_rate)
    return video_path, wav_path
