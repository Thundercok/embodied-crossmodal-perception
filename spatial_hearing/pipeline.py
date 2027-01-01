"""Real-time spatial hearing pipeline: sensors -> models -> fusion -> overlay."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
import threading
import time

import numpy as np

from ecp.haptics.tactile_codec import encode_spatial_hazard_haptic
from spatial_hearing.doa import ArrayGeometry, DirectionEstimate, circular_array, estimate_direction
from spatial_hearing.events import SoundEventMapper
from spatial_hearing.fusion import (
    FusedCaption,
    FusedEvent,
    apply_word_uncertainty,
    fuse_caption_confidence,
    fuse_event_confidence,
)
from spatial_hearing.latency import LatencyLog
from spatial_hearing.models import FaceBackend, WhisperBackend, YamnetBackend
from spatial_hearing.overlay import render_overlay
from spatial_hearing.sensors import SensorHub, StubHaptic
from spatial_hearing.speaker import (
    FaceObservation,
    MouthActivityTracker,
    SpeakerDecision,
    face_anchor,
    face_bbox,
    mouth_aspect_ratio,
    select_active_speaker,
    suppress_overlapping_faces,
)
from spatial_hearing.vad import EnergyVad


def _mono(audio: np.ndarray) -> np.ndarray:
    """Reference-channel mono. Averaging delayed array channels comb-filters events."""
    wav = np.asarray(audio, dtype=np.float64)
    if wav.ndim == 1:
        return wav
    return wav[0]


def _resample_mono(wav: np.ndarray, src_rate: int, dst_rate: int = 16000) -> np.ndarray:
    if src_rate == dst_rate:
        return wav.astype(np.float32)
    duration = wav.size / float(src_rate)
    n_dst = max(1, int(round(duration * dst_rate)))
    x_old = np.linspace(0.0, 1.0, wav.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_dst, endpoint=False)
    return np.interp(x_new, x_old, wav).astype(np.float32)


@dataclass
class PipelineState:
    frame_bgr: Optional[np.ndarray] = None
    caption: Optional[FusedCaption] = None
    events: List[FusedEvent] = field(default_factory=list)
    direction: Optional[DirectionEstimate] = None
    speaker: Optional[SpeakerDecision] = None
    status: List[str] = field(default_factory=list)
    running: bool = False


class SpatialHearingPipeline:
    def __init__(
        self,
        hub: SensorHub,
        asr_model: str = "tiny",
        enable_asr: bool = True,
        enable_yamnet: bool = True,
        enable_faces: bool = True,
        geometry: Optional[ArrayGeometry] = None,
    ) -> None:
        self.hub = hub
        self.latency = LatencyLog()
        self.vad = EnergyVad(sample_rate=hub.mic.sample_rate)
        self.mapper = SoundEventMapper()
        self.mouths = MouthActivityTracker()
        self.haptic = StubHaptic()
        self.yamnet = YamnetBackend() if enable_yamnet else None
        self.faces = FaceBackend() if enable_faces else None
        self.asr = WhisperBackend(model_size=asr_model) if enable_asr else None
        self.geometry = geometry
        self.state = PipelineState()
        self._audio_ring = np.zeros((hub.mic.channels, 0), dtype=np.float64)
        self._asr_lock = threading.Lock()
        self._asr_busy = False
        self._last_caption: Optional[FusedCaption] = None
        self._last_events: List[FusedEvent] = []
        self._last_yamnet = 0.0
        self._last_asr = 0.0
        self._events_hold_until = 0.0
        self._caption_hold_until = 0.0
        self._speech_hold_until = 0.0
        self._last_direction: Optional[DirectionEstimate] = None
        self._last_voiced_speaker: Optional[SpeakerDecision] = None
        self._speech_snapshot = np.zeros(0, dtype=np.float64)
        self._frame_index = 0
        self._asr_thread: Optional[threading.Thread] = None

    def _append_audio(self, hop: np.ndarray) -> None:
        self._audio_ring = np.concatenate([self._audio_ring, hop], axis=1)
        max_keep = self.hub.mic.sample_rate * 6
        if self._audio_ring.shape[1] > max_keep:
            self._audio_ring = self._audio_ring[:, -max_keep:]

    def _direction(self) -> DirectionEstimate:
        window = min(self._audio_ring.shape[1], self.hub.mic.sample_rate // 2)
        clip = self._audio_ring[:, -window:]
        rms = float(np.sqrt(np.mean(clip * clip) + 1e-12)) if clip.size else 0.0
        if rms < 0.012:
            if self._last_direction is not None:
                return self._last_direction
            return DirectionEstimate(
                azimuth_deg=None,
                confidence=0.0,
                available=False,
                reason="too_quiet",
                method="none",
            )
        geom = self.geometry
        if geom is None and clip.shape[0] >= 3:
            geom = circular_array(n_mics=clip.shape[0], sample_rate=self.hub.mic.sample_rate)
        estimate = estimate_direction(clip, geometry=geom, sample_rate=self.hub.mic.sample_rate)
        if estimate.available:
            self._last_direction = estimate
        return estimate

    def _faces(self, image: np.ndarray, timestamp: float) -> List[FaceObservation]:
        if self.faces is None:
            return []
        meshes, _ms, _reason = self.faces.detect(image)
        observations: List[FaceObservation] = []
        live_ids: List[int] = []
        for idx, mesh in enumerate(meshes):
            mouth = mouth_aspect_ratio(mesh.landmarks_xy)
            activity = self.mouths.update(idx, mouth, timestamp)
            observations.append(
                FaceObservation(
                    face_id=idx,
                    bbox_xyxy=face_bbox(mesh.landmarks_xy),
                    mouth_open=mouth,
                    mouth_activity=activity,
                    anchor_xy=face_anchor(mesh.landmarks_xy),
                )
            )
            live_ids.append(idx)
        observations = suppress_overlapping_faces(observations)
        self.mouths.forget_missing([f.face_id for f in observations])
        return observations

    def _maybe_yamnet(self, now: float, direction: DirectionEstimate, vad_p: float) -> List[FusedEvent]:
        if self.yamnet is None or (now - self._last_yamnet) < 0.40:
            return self._last_events
        self._last_yamnet = now
        mono = _resample_mono(_mono(self._audio_ring), self.hub.mic.sample_rate, 16000)
        with self.latency.time_block("yamnet"):
            scores, _ms, reason = self.yamnet.classify(mono)
        if reason != "ok" and not scores:
            return self._last_events
        mapped = self.mapper.map_scores(scores)
        fused: List[FusedEvent] = []
        for event in mapped:
            if event.is_speech:
                continue
            conf, uncertain, why = fuse_event_confidence(
                event.score,
                direction.confidence,
                direction.available,
                vad_probability=vad_p,
                is_speech_like=False,
            )
            fused.append(
                FusedEvent(
                    key=event.key,
                    label_vi=event.label_vi,
                    confidence=conf,
                    uncertain=uncertain,
                    azimuth_deg=direction.azimuth_deg,
                    direction_available=direction.available,
                    reason=why,
                )
            )
        if fused:
            top = fused[0]
            clock = 12
            if top.azimuth_deg is not None:
                clock = 10 if top.azimuth_deg < -25 else 2 if top.azimuth_deg > 25 else 12
            encode_spatial_hazard_haptic(top.key, clock, top.confidence)
            self.haptic.pulse(top.key, top.reason)
            self._last_events = fused[:3]
            self._events_hold_until = now + 1.2
        elif now >= self._events_hold_until:
            self._last_events = []
        return self._last_events

    def _maybe_asr(
        self,
        now: float,
        speaker: SpeakerDecision,
        vad_p: float,
        mouth_activity: float,
    ) -> Optional[FusedCaption]:
        if self.asr is None:
            return self._last_caption
        if vad_p >= 0.35:
            self._speech_hold_until = now + 1.0
            self._speech_snapshot = _mono(self._audio_ring).copy()
        if self._asr_busy or (now - self._last_asr) < 1.2:
            return self._last_caption
        # Keep trying while speech was heard recently. A quiet tail must not
        # cancel the first successful decode.
        if now > self._speech_hold_until:
            return self._last_caption
        mono = _resample_mono(_mono(self._audio_ring), self.hub.mic.sample_rate, 16000)
        # Wait for about 1.5 s so the first chunk is not a half syllable.
        if mono.size < 24000:
            return self._last_caption
        self._asr_busy = True
        self._last_asr = now

        def _job() -> None:
            try:
                with self.latency.time_block("asr"):
                    clip = mono[-32000:] if mono.size > 32000 else mono
                    result = self.asr.transcribe(clip)
                if not result.text:
                    return
                if self._last_caption is not None and len(result.text) < len(self._last_caption.text):
                    return
                cap_conf, uncertain, reason = fuse_caption_confidence(
                    result.confidence,
                    speaker.confidence,
                    vad_p,
                    mouth_activity,
                )
                words = apply_word_uncertainty(
                    [(w.text, w.probability) for w in result.words] or [(result.text, result.confidence)],
                    cap_conf,
                )
                caption = FusedCaption(
                    text=result.text,
                    confidence=cap_conf,
                    uncertain=uncertain or speaker.uncertain,
                    speaker_face_id=speaker.face_id,
                    reason=reason if reason != "ok" else speaker.reason,
                    words=words,
                )
                with self._asr_lock:
                    self._last_caption = caption
            except Exception as exc:
                self.state.status = list(self.state.status) + [f"ASR lỗi: {exc}"]
            finally:
                self._asr_busy = False

        self._asr_thread = threading.Thread(target=_job, daemon=True)
        self._asr_thread.start()
        return self._last_caption

    def step(self) -> Optional[np.ndarray]:
        with self.latency.time_block("capture"):
            packet = self.hub.read()
        if packet is None or packet.image_bgr is None:
            return None
        self._frame_index += 1
        self._append_audio(packet.audio)

        with self.latency.time_block("vad"):
            vad = self.vad.update(_mono(packet.audio))

        with self.latency.time_block("doa"):
            direction = self._direction()

        with self.latency.time_block("faces"):
            faces = self._faces(packet.image_bgr, packet.timestamp)

        speaker = select_active_speaker(faces, vad.active, vad.probability)
        if speaker.face_id is not None:
            self._last_voiced_speaker = speaker
        mouth_activity = 0.0
        if speaker.face_id is not None:
            for face in faces:
                if face.face_id == speaker.face_id:
                    mouth_activity = face.mouth_activity
                    break
        elif faces:
            mouth_activity = max(f.mouth_activity for f in faces)

        events = self._maybe_yamnet(packet.timestamp, direction, vad.probability)
        caption = self._maybe_asr(packet.timestamp, speaker, vad.probability, mouth_activity)
        with self._asr_lock:
            caption = self._last_caption

        status = [
            f"Nguồn: {packet.source} | mic {self.hub.mic.channels} kênh",
            f"VAD {vad.probability:.2f} | người nói: {speaker.reason}",
        ]
        if self.yamnet is not None and not self.yamnet.available:
            status.append("YAMNet: chưa có weights/yamnet.tflite")
        if self.faces is not None and not self.faces.available:
            status.append("Face: chưa có weights/face_landmarker.task")
        if self.asr is not None and not self.asr.available:
            status.append(f"ASR: {self.asr.reason}")
        if packet.imu.stubbed:
            status.append("IMU: stub (overlay chưa khóa thế giới)")

        draw_speaker = speaker
        if (
            caption is not None
            and caption.speaker_face_id is not None
            and speaker.face_id is None
        ):
            draw_speaker = SpeakerDecision(
                caption.speaker_face_id,
                caption.confidence,
                caption.reason,
                caption.uncertain,
            )

        with self.latency.time_block("overlay"):
            drawn = render_overlay(
                packet.image_bgr,
                faces,
                draw_speaker,
                caption,
                events,
                direction,
                packet.radar,
                status,
                imu_yaw_rad=packet.imu.yaw_rad,
                imu_pitch_rad=packet.imu.pitch_rad,
            )

        self.state = PipelineState(
            frame_bgr=drawn,
            caption=caption,
            events=events,
            direction=direction,
            speaker=speaker,
            status=status,
            running=True,
        )
        return drawn

    def finish(self) -> None:
        """Blocking last ASR pass so a fast replay still produces a caption."""
        if self._asr_thread is not None:
            self._asr_thread.join(timeout=8.0)
        if self.asr is None or self._last_caption is not None:
            return
        if self._speech_hold_until <= 0.0 and self._last_asr <= 0.0 and not self._speech_snapshot.size:
            return
        source = self._speech_snapshot if self._speech_snapshot.size else _mono(self._audio_ring)
        mono = _resample_mono(source, self.hub.mic.sample_rate, 16000)
        if mono.size < 8000:
            return
        with self.latency.time_block("asr"):
            result = self.asr.transcribe(mono[-48000:] if mono.size > 48000 else mono)
        if not result.text:
            return
        speaker = self._last_voiced_speaker or self.state.speaker or SpeakerDecision(None, 0.2, "finish", True)
        mouth_activity = 0.03 if speaker.face_id is not None else 0.0
        cap_conf, uncertain, reason = fuse_caption_confidence(
            result.confidence,
            speaker.confidence,
            0.8,
            mouth_activity,
        )
        words = apply_word_uncertainty(
            [(w.text, w.probability) for w in result.words] or [(result.text, result.confidence)],
            cap_conf,
        )
        self._last_caption = FusedCaption(
            text=result.text,
            confidence=cap_conf,
            uncertain=True if speaker.uncertain or uncertain else False,
            speaker_face_id=speaker.face_id,
            reason=reason,
            words=words,
        )
        self.state.caption = self._last_caption

    def close(self) -> None:
        self.finish()
        self.hub.close()
        if self.yamnet is not None:
            self.yamnet.close()
        if self.faces is not None:
            self.faces.close()
        self.state.running = False
