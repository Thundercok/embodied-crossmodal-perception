"""Optional model backends. Heavy imports stay inside methods so CI can skip them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights"


@dataclass
class AsrWord:
    text: str
    probability: float


@dataclass
class AsrResult:
    text: str
    words: List[AsrWord]
    confidence: float
    latency_ms: float
    available: bool
    reason: str


@dataclass
class FaceMesh:
    landmarks_xy: List[Tuple[float, float]]


class YamnetBackend:
    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = Path(model_path or (WEIGHTS_DIR / "yamnet.tflite"))
        self.available = self.model_path.is_file()
        self.reason = "ok" if self.available else f"missing {self.model_path.name}"
        self._runner = None

    def _ensure(self) -> None:
        if self._runner is not None or not self.available:
            return
        from ecp.audio.sound_radar import LiveMicYAMNetRunner

        self._runner = LiveMicYAMNetRunner(self.model_path)

    def classify(self, mono_16k: np.ndarray) -> Tuple[Dict[str, float], float, str]:
        if not self.available:
            return {}, 0.0, self.reason
        try:
            self._ensure()
        except Exception as exc:
            self.available = False
            self.reason = f"yamnet_init_failed: {exc}"
            return {}, 0.0, self.reason
        assert self._runner is not None
        wav = np.asarray(mono_16k, dtype=np.float32).reshape(-1)
        target = 15600
        if wav.size < target:
            wav = np.pad(wav, (target - wav.size, 0))
        else:
            wav = wav[-target:]
        named = self._named_scores(wav)
        if named:
            return named, 0.0, "ok"
        _alert, top, _vec, latency_ms = self._runner.classify_waveform(wav)
        scores = {name: float(score) for name, score in top}
        return scores, float(latency_ms), "ok"

    def _named_scores(self, wav: np.ndarray) -> Dict[str, float]:
        runner = self._runner
        if runner is None:
            return {}
        try:
            runner._ensure_classifier()
            audio_data = runner._audio_data_cls.create_from_array(wav.astype(np.float32), 16000.0)
            results = runner._classifier.classify(audio_data)
        except Exception:
            return {}
        scores: Dict[str, float] = {}
        if results and results[0].classifications:
            for cat in results[0].classifications[0].categories:
                name = cat.category_name or f"cls_{cat.index}"
                scores[name] = float(cat.score)
        return scores

    def close(self) -> None:
        if self._runner is not None:
            self._runner.stop()


class FaceBackend:
    def __init__(self, model_path: Optional[Path] = None, max_faces: int = 4) -> None:
        self.model_path = Path(model_path or (WEIGHTS_DIR / "face_landmarker.task"))
        self.available = self.model_path.is_file()
        self.reason = "ok" if self.available else f"missing {self.model_path.name}"
        self.max_faces = max_faces
        self._landmarker = None
        self._mp_image_cls = None
        self._srgb = None

    def _ensure(self) -> None:
        if self._landmarker is not None or not self.available:
            return
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp_image_cls = mp.Image
        self._srgb = mp.ImageFormat.SRGB
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.model_path)),
                num_faces=self.max_faces,
                min_face_detection_confidence=0.55,
                min_face_presence_confidence=0.55,
                min_tracking_confidence=0.5,
            )
        )

    def detect(self, image_bgr: np.ndarray) -> Tuple[List[FaceMesh], float, str]:
        if not self.available:
            return [], 0.0, self.reason
        try:
            self._ensure()
        except Exception as exc:
            self.available = False
            self.reason = f"face_init_failed: {exc}"
            return [], 0.0, self.reason
        import cv2

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp_image_cls(image_format=self._srgb, data=rgb)
        result = self._landmarker.detect(mp_image)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        height, width = image_bgr.shape[:2]
        faces: List[FaceMesh] = []
        if result.face_landmarks:
            for mesh in result.face_landmarks:
                pts = [(float(lm.x) * width, float(lm.y) * height) for lm in mesh]
                faces.append(FaceMesh(landmarks_xy=pts))
        return faces, latency_ms, "ok"

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


class WhisperBackend:
    """faster-whisper small/tiny, CPU int8. Vietnamese is requested explicitly."""

    def __init__(
        self,
        model_size: str = "tiny",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "vi",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.available = True
        self.reason = "ok"
        self._model = None

    def _ensure(self) -> None:
        if self._model is not None or not self.available:
            return
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )

    def transcribe(self, mono_16k: np.ndarray) -> AsrResult:
        wav = np.asarray(mono_16k, dtype=np.float32).reshape(-1)
        if wav.size < 1600:
            return AsrResult("", [], 0.0, 0.0, self.available, "too_short")
        try:
            self._ensure()
        except Exception as exc:
            self.available = False
            self.reason = f"asr_init_failed: {exc}"
            return AsrResult("", [], 0.0, 0.0, False, self.reason)
        assert self._model is not None
        t0 = time.perf_counter()
        segments, _info = self._model.transcribe(
            wav,
            language=self.language,
            beam_size=1,
            vad_filter=False,
            word_timestamps=True,
            without_timestamps=False,
        )
        words: List[AsrWord] = []
        texts: List[str] = []
        for segment in segments:
            texts.append(segment.text.strip())
            if segment.words:
                for word in segment.words:
                    prob = float(getattr(word, "probability", 0.0) or 0.0)
                    token = (word.word or "").strip()
                    if token:
                        words.append(AsrWord(text=token, probability=prob))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = " ".join(t for t in texts if t).strip()
        if words:
            confidence = float(sum(w.probability for w in words) / len(words))
        elif text:
            confidence = 0.45
        else:
            confidence = 0.0
        return AsrResult(
            text=text,
            words=words,
            confidence=round(confidence, 4),
            latency_ms=round(latency_ms, 2),
            available=True,
            reason="ok" if text else "empty",
        )
