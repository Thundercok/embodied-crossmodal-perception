"""Uncertainty fusion and sound-event mapping. Numpy/stdlib only."""

import unittest

from spatial_hearing.events import SoundEventMapper
from spatial_hearing.fusion import (
    fuse_caption_confidence,
    fuse_event_confidence,
    fuse_word_confidence,
)
from spatial_hearing.latency import LatencyLog
from spatial_hearing.vad import EnergyVad
import numpy as np


class TestCaptionFusion(unittest.TestCase):
    def test_agreement_keeps_confidence_higher_than_disagreement(self) -> None:
        agreed, agreed_uncertain, agreed_reason = fuse_caption_confidence(
            asr_confidence=0.86,
            speaker_confidence=0.84,
            vad_probability=0.90,
            mouth_activity=0.045,
        )
        disagreed, disagreed_uncertain, disagreed_reason = fuse_caption_confidence(
            asr_confidence=0.86,
            speaker_confidence=0.20,
            vad_probability=0.90,
            mouth_activity=0.002,
        )
        self.assertEqual(agreed_reason, "ok")
        self.assertFalse(agreed_uncertain)
        self.assertGreater(agreed, disagreed)
        self.assertTrue(disagreed_uncertain)
        self.assertEqual(disagreed_reason, "voice_without_mouth")

    def test_low_word_probability_is_marked_uncertain(self) -> None:
        fused, uncertain = fuse_word_confidence(0.31, caption_confidence=0.80)
        self.assertTrue(uncertain)
        self.assertLess(fused, 0.55)
        fused_ok, uncertain_ok = fuse_word_confidence(0.92, caption_confidence=0.88)
        self.assertFalse(uncertain_ok)
        self.assertGreater(fused_ok, 0.55)


class TestEventFusion(unittest.TestCase):
    def test_missing_direction_lowers_confidence(self) -> None:
        with_dir, _, _ = fuse_event_confidence(0.80, 0.90, True)
        no_dir, uncertain, reason = fuse_event_confidence(0.80, 0.0, False)
        self.assertGreater(with_dir, no_dir)
        self.assertEqual(reason, "no_direction")
        self.assertFalse(uncertain)

    def test_weak_direction_marks_uncertain(self) -> None:
        _fused, uncertain, reason = fuse_event_confidence(0.80, 0.20, True)
        self.assertTrue(uncertain)
        self.assertEqual(reason, "weak_direction")


class TestSoundEventMapper(unittest.TestCase):
    def test_maps_horn_and_alarm_and_skips_quiet_classes(self) -> None:
        mapper = SoundEventMapper(show_threshold=0.18, confident_threshold=0.42)
        events = mapper.map_scores(
            {
                "Vehicle horn": 0.61,
                "Doorbell": 0.11,
                "Alarm": 0.44,
                "Speech": 0.70,
            }
        )
        keys = [e.key for e in events]
        self.assertIn("coi_xe", keys)
        self.assertIn("bao_dong", keys)
        self.assertIn("loi_noi", keys)
        self.assertNotIn("chuong_cua", keys)
        top = mapper.top_non_speech(
            {"Vehicle horn": 0.61, "Speech": 0.90, "Alarm": 0.20}
        )
        self.assertIsNotNone(top)
        assert top is not None
        self.assertEqual(top.key, "coi_xe")


class TestVadAndLatency(unittest.TestCase):
    def test_energy_vad_detects_loud_burst_after_quiet(self) -> None:
        vad = EnergyVad(sample_rate=16000, hangover_frames=0, min_rms=0.01)
        quiet = np.zeros(1600)
        loud = 0.2 * np.sin(np.linspace(0, 40, 1600))
        for _ in range(8):
            vad.update(quiet)
        silent = vad.update(quiet)
        spoken = vad.update(loud)
        self.assertFalse(silent.active)
        self.assertTrue(spoken.active)
        self.assertGreater(spoken.probability, 0.5)

    def test_latency_summary_reports_percentiles(self) -> None:
        log = LatencyLog()
        for value in (10.0, 20.0, 30.0, 40.0):
            log.add("doa", value)
        summary = log.summary()["doa"]
        self.assertEqual(summary["count"], 4.0)
        self.assertEqual(summary["p50_ms"], 25.0)
        text = log.format_summary()
        self.assertIn("doa", text)
