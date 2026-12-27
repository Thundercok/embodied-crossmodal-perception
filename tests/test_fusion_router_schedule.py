"""
Intent/task routing in the reference core: Bayesian context fusion (`fuse_posteriors`),
the voice-intent sensor scheduler (`recommended_sensor_schedule`, the repo's only
"power governor"), and profile-safe output routing (`primary_modality`).

There is no "v0.3 local AI intent router" in this repository (see ECP-00); these are
the code paths that do the routing today. Finding IDs refer to the notes (ECP-xx).
"""

import itertools
import math
import unittest

from ecp.arbitration import context_priors, fuse_posteriors, recommended_sensor_schedule
from ecp.profiles import (
    AlertPriority,
    ImpairmentProfile,
    MobilityState,
    OutputModality,
    allowed_modalities,
    primary_modality,
)

P = ImpairmentProfile
M = MobilityState
INTERACTIVE = ("read_text", "describe_scene", "who_is_ahead", "sign_translate")


class TestFusePosteriors(unittest.TestCase):
    def test_every_profile_and_mobility_normalizes(self) -> None:
        raw = {"idle": 0.2, "obstacle": 0.2, "ocr_text": 0.2, "familiar_face": 0.1,
               "sign_language": 0.2, "env_sound": 0.1}
        for prof, mob in itertools.product(P, M):
            fused = fuse_posteriors(raw, prof, mob)
            self.assertEqual(set(fused), set(raw))
            self.assertAlmostEqual(sum(fused.values()), 1.0, places=9)
            self.assertTrue(all(0.0 <= v <= 1.0 for v in fused.values()))

    def test_priors_are_strictly_positive(self) -> None:
        for prof, mob in itertools.product(P, M):
            self.assertTrue(all(v > 0.0 for v in context_priors(prof, mob).values()))

    def test_empty_input_returns_empty(self) -> None:
        self.assertEqual(fuse_posteriors({}, P.BLIND, M.WALKING), {})

    def test_all_zero_falls_back_to_uniform(self) -> None:
        fused = fuse_posteriors({"obstacle": 0.0, "idle": 0.0}, P.BLIND, M.WALKING)
        self.assertEqual(fused, {"obstacle": 0.5, "idle": 0.5})

    def test_negative_scores_clip_to_zero(self) -> None:
        fused = fuse_posteriors({"obstacle": -3.0, "idle": 0.4}, P.BLIND, M.STATIONARY)
        self.assertEqual(fused["obstacle"], 0.0)
        self.assertAlmostEqual(fused["idle"], 1.0)

    def test_ambiguous_tie_is_broken_only_by_context(self) -> None:
        tie = {"obstacle": 0.5, "sign_language": 0.5}
        walking_blind = fuse_posteriors(tie, P.BLIND, M.WALKING)
        conversing_deaf = fuse_posteriors(tie, P.DEAF, M.CONVERSING)
        self.assertGreater(walking_blind["obstacle"], walking_blind["sign_language"])
        self.assertGreater(conversing_deaf["sign_language"], conversing_deaf["obstacle"])

    def test_tie_with_neutral_context_stays_tied(self) -> None:
        fused = fuse_posteriors({"idle": 0.3, "familiar_face": 0.3}, P.DEAF, M.STATIONARY)
        self.assertAlmostEqual(fused["idle"], fused["familiar_face"])

    def test_non_finite_scores_do_not_produce_nan(self) -> None:
        """ECP-09: an `inf` detector score made the posterior NaN."""
        for bad in (float("inf"), float("nan")):
            fused = fuse_posteriors({"obstacle": bad, "idle": 0.1}, P.BLIND, M.WALKING)
            self.assertTrue(all(math.isfinite(v) for v in fused.values()), fused)
            self.assertAlmostEqual(sum(fused.values()), 1.0)

    def test_unknown_task_key_is_rejected(self) -> None:
        """ECP-09: a typo ('obstacles') silently got a neutral prior of 1.0."""
        with self.assertRaises(KeyError):
            fuse_posteriors({"obstacles": 0.5, "idle": 0.5}, P.BLIND, M.WALKING)


class TestVoiceIntentScheduler(unittest.TestCase):
    def test_each_interactive_intent_for_every_context(self) -> None:
        for intent, prof, mob in itertools.product(INTERACTIVE, P, M):
            self.assertEqual(
                recommended_sensor_schedule(prof, mob, intent), ("tier2_interactive", 24)
            )

    def test_empty_and_unknown_intent_fall_through_to_context(self) -> None:
        for intent in ("", "dance", "readtext", "đường dốc"):
            self.assertEqual(
                recommended_sensor_schedule(P.BLIND, M.WALKING, intent), ("tier2_navigation", 15)
            )

    def test_full_context_matrix_without_intent(self) -> None:
        expected = {
            (P.BLIND, M.WALKING): ("tier2_navigation", 15),
            (P.BLIND_MUTE, M.WALKING): ("tier2_navigation", 15),
            (P.BLIND_DEAF, M.WALKING): ("tier2_navigation", 15),
            (P.BLIND, M.STATIONARY): ("tier1_standby_watch", 5),
            (P.BLIND, M.CONVERSING): ("tier1_standby_watch", 5),
            (P.DEAF, M.CONVERSING): ("tier2_sign_tracking", 20),
            (P.MUTE, M.CONVERSING): ("tier2_sign_tracking", 20),
            (P.DEAF_MUTE, M.CONVERSING): ("tier2_sign_tracking", 20),
            (P.DEAF, M.WALKING): ("tier0_audio_imu_only", 0),
            (P.MUTE, M.STATIONARY): ("tier0_audio_imu_only", 0),
        }
        for (prof, mob), want in expected.items():
            self.assertEqual(recommended_sensor_schedule(prof, mob), want, (prof, mob))

    def test_intent_matching_tolerates_case_and_whitespace(self) -> None:
        """ECP-11: ASR/NLU output like 'READ_TEXT' or ' read_text\\n' was silently ignored."""
        for intent in ("READ_TEXT", " read_text\n", "Describe_Scene"):
            self.assertEqual(
                recommended_sensor_schedule(P.DEAF, M.STATIONARY, intent), ("tier2_interactive", 24)
            )

    def test_vietnamese_utterance_selects_interactive_tier_deterministically(self) -> None:
        """ECP-11: vi-VN utterances (NFC, NFD, no diacritics) now reach the interactive tier."""
        for utterance in ("đọc chữ", "Trước mặt tôi có gì?", "đọc biển hiệu", "\u0111o\u0323c chu\u0303", "doc chu"):
            first = recommended_sensor_schedule(P.DEAF, M.STATIONARY, utterance)
            self.assertEqual(first, ("tier2_interactive", 24), utterance)
            self.assertEqual(first, recommended_sensor_schedule(P.DEAF, M.STATIONARY, utterance))

    def test_stateless_scheduler_signature_is_unchanged(self) -> None:
        """ECP-12: the lookup keeps its signature; battery/thermal/dwell live in SensorGovernor."""
        import inspect

        params = set(inspect.signature(recommended_sensor_schedule).parameters)
        self.assertEqual(params, {"profile", "mobility", "explicit_voice_intent"})


class TestProfileSafeRouting(unittest.TestCase):
    def test_primary_modality_is_always_perceivable(self) -> None:
        for prof, prio in itertools.product(P, AlertPriority):
            self.assertIn(primary_modality(prof, prio), allowed_modalities(prof), (prof, prio))

    def test_blind_deaf_is_haptic_only_at_every_priority(self) -> None:
        for prio in AlertPriority:
            self.assertEqual(primary_modality(P.BLIND_DEAF, prio), OutputModality.HAPTIC_CODE)

    def test_no_audio_to_deaf_and_no_visual_to_blind(self) -> None:
        for prio in AlertPriority:
            for prof in (P.DEAF, P.DEAF_MUTE, P.BLIND_DEAF):
                self.assertNotEqual(primary_modality(prof, prio), OutputModality.TTS_AUDIO)
            for prof in (P.BLIND, P.BLIND_MUTE, P.BLIND_DEAF):
                self.assertNotIn(
                    primary_modality(prof, prio),
                    (OutputModality.VISUAL_CAPTION, OutputModality.SIGN_AVATAR),
                )


if __name__ == "__main__":
    unittest.main()
