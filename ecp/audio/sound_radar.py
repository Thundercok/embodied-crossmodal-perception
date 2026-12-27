"""
Live Microphone YAMNet Acoustic Radar & Few-Shot Personal Sound Registry (Pillar 3).

Maps AudioSet 521-class probabilities into 7 actionable Vietnamese safety/daily alerts
and supports 3-second few-shot personal sound enrollment (doorbell, whistle, name call)
using background-subtracted L2-normalized 521-D prototype cosine similarity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Substring patterns matching official AudioSet 521 display names
HAZARD_AUDIOSET_GROUPS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "coi_xe": ("Còi xe", ("Vehicle horn", "Car horn", "Air horn", "Truck horn", "Honking")),
    "coi_uu_tien": ("Còi ưu tiên", ("Siren", "Emergency vehicle", "Police car", "Ambulance")),
    "chuong_cua": ("Chuông cửa", ("Doorbell", "Ding-dong")),
    "tieng_go_cua": ("Tiếng gõ cửa", ("Knock",)),
    "tieng_goi": ("Tiếng gọi / hét", ("Screaming", "Shout", "Yell")),
    "cho_sua": ("Chó sủa", ("Bark", "Dog")),
    "kinh_vo": ("Tiếng kính vỡ", ("Shatter", "Breaking")),
}


@dataclass(frozen=True)
class SoundAlert:
    key: str
    label_vi: str
    score: float
    is_personal: bool = False


class PersonalSoundRegistry:
    """Few-shot personal sound prototype matcher over 521-D YAMNet score vectors."""

    def __init__(self, cosine_threshold: float = 0.78) -> None:
        self.cosine_threshold = cosine_threshold
        self._prototypes: Dict[str, np.ndarray] = {}

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        return (vec / norm) if norm > 1e-8 else vec

    def enroll_sound(
        self,
        name_vi: str,
        score_vectors_521d: Sequence[np.ndarray],
        ambient_baseline_521d: Optional[np.ndarray] = None,
    ) -> None:
        if not score_vectors_521d:
            raise ValueError("Need at least one 521-D YAMNet score vector to enroll.")
        mean_vec = np.mean(np.stack(score_vectors_521d, axis=0), axis=0).astype(np.float32)
        if ambient_baseline_521d is not None:
            mean_vec = np.maximum(0.0, mean_vec - ambient_baseline_521d.astype(np.float32))
        self._prototypes[name_vi] = self._normalize(mean_vec)

    def match(self, score_vector_521d: np.ndarray) -> Optional[Tuple[str, float]]:
        if not self._prototypes:
            return None
        q = self._normalize(score_vector_521d.astype(np.float32))
        best_name: Optional[str] = None
        best_sim = -1.0
        for name, proto in self._prototypes.items():
            sim = float(np.dot(q, proto))
            if sim > best_sim:
                best_sim = sim
                best_name = name
        if best_name is not None and best_sim >= self.cosine_threshold:
            return (best_name, round(best_sim, 3))
        return None

    def list_names(self) -> List[str]:
        return list(self._prototypes.keys())


class SoundRadarEngine:
    """Aggregates 521-D AudioSet scores into safety alerts + personal sound matches."""

    def __init__(self, hazard_threshold: float = 0.22) -> None:
        self.hazard_threshold = hazard_threshold
        self.personal = PersonalSoundRegistry()

    def evaluate_scores(
        self,
        class_scores: Dict[str, float],
        raw_vector_521d: Optional[np.ndarray] = None,
    ) -> Optional[SoundAlert]:
        if raw_vector_521d is not None:
            p_match = self.personal.match(raw_vector_521d)
            if p_match is not None:
                return SoundAlert(key="personal", label_vi=p_match[0], score=p_match[1], is_personal=True)

        best_alert: Optional[SoundAlert] = None
        best_score = 0.0
        for key, (label_vi, patterns) in HAZARD_AUDIOSET_GROUPS.items():
            agg = 0.0
            for cname, val in class_scores.items():
                if any(pat.lower() in cname.lower() for pat in patterns):
                    agg = max(agg, float(val))
            if agg >= self.hazard_threshold and agg > best_score:
                best_score = agg
                best_alert = SoundAlert(key=key, label_vi=label_vi, score=round(agg, 3), is_personal=False)
        return best_alert


class LiveMicYAMNetRunner:
    """Background 16 kHz live microphone classifier using MediaPipe AudioClassifier (`yamnet.tflite`)."""

    def __init__(self, model_path: Path, sample_rate: int = 16000) -> None:
        self.model_path = model_path
        self.sample_rate = sample_rate
        self.radar = SoundRadarEngine()

        self._classifier = None
        self._audio_data_cls = None
        self._ring = np.zeros(int(sample_rate * 1.0), dtype=np.float32)
        self._lock = threading.Lock()
        self._running = False
        self._stream = None
        self._worker: Optional[threading.Thread] = None

        self.last_alert: Optional[SoundAlert] = None
        self.last_top_classes: List[Tuple[str, float]] = []
        self.last_vector: Optional[np.ndarray] = None
        self.last_latency_ms: float = 0.0
        self.mic_error: Optional[str] = None

    def _ensure_classifier(self) -> None:
        if self._classifier is not None:
            return
        from mediapipe.tasks.python import BaseOptions, audio
        from mediapipe.tasks.python.components import containers

        self._audio_data_cls = containers.AudioData
        options = audio.AudioClassifierOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            max_results=521,
            score_threshold=0.0,
        )
        self._classifier = audio.AudioClassifier.create_from_options(options)

    def classify_waveform(self, samples_16k: np.ndarray) -> Tuple[Optional[SoundAlert], List[Tuple[str, float]], np.ndarray, float]:
        self._ensure_classifier()
        assert self._classifier is not None and self._audio_data_cls is not None

        t0 = time.monotonic()
        audio_data = self._audio_data_cls.create_from_array(
            samples_16k.astype(np.float32), float(self.sample_rate)
        )
        results = self._classifier.classify(audio_data)
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)

        class_scores: Dict[str, float] = {}
        vec = np.zeros(521, dtype=np.float32)
        if results and results[0].classifications:
            cats = results[0].classifications[0].categories
            for c in cats:
                name = c.category_name or f"cls_{c.index}"
                class_scores[name] = float(c.score)
                if 0 <= c.index < 521:
                    vec[c.index] = float(c.score)

        top = sorted(class_scores.items(), key=lambda kv: kv[1], reverse=True)[:4]
        alert = self.radar.evaluate_scores(class_scores, raw_vector_521d=vec)
        return alert, [(k, round(v, 3)) for k, v in top], vec, latency_ms

    def start_live_mic(self) -> None:
        if self._running:
            return
        try:
            import sounddevice as sd

            self._ensure_classifier()
            self._running = True

            def _cb(indata, frames, _time_info, _status) -> None:
                mono = indata[:, 0].astype(np.float32)
                with self._lock:
                    n = len(mono)
                    if n >= len(self._ring):
                        self._ring[:] = mono[-len(self._ring) :]
                    else:
                        self._ring = np.roll(self._ring, -n)
                        self._ring[-n:] = mono

            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=2048,
                callback=_cb,
            )
            self._stream.start()

            def _loop() -> None:
                while self._running:
                    time.sleep(0.35)
                    with self._lock:
                        buf = self._ring.copy()
                    try:
                        alert, top, vec, ms = self.classify_waveform(buf)
                        self.last_alert = alert
                        self.last_top_classes = top
                        self.last_vector = vec
                        self.last_latency_ms = ms
                    except Exception as exc:
                        self.mic_error = str(exc)

            self._worker = threading.Thread(target=_loop, daemon=True)
            self._worker.start()
        except Exception as exc:
            self.mic_error = str(exc)
            self._running = False

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
        if self._classifier is not None:
            try:
                self._classifier.close()
            except Exception:
                pass
