"""
ECP-11: deterministic utterance -> voice-intent normaliser (`ecp.arbitration.intent`).

Covers exact intent keys, English phrases, Vietnamese with and without diacritics,
NFC vs NFD input, mixed case, empty/unknown input, ambiguity and determinism.
"""

import itertools
import unicodedata
import unittest

from ecp.arbitration import normalize_intent, recommended_sensor_schedule
from ecp.arbitration.intent import INTERACTIVE_VOICE_INTENTS, fold_vietnamese
from ecp.profiles import ImpairmentProfile as P
from ecp.profiles import MobilityState as M

CASES = {
    "read_text": (
        "đọc chữ",
        "Đọc giúp tôi biển này",
        "đọc biển hiệu",
        "biển ghi gì vậy?",
        "doc chu",
        "Doc bien hieu",
        "read the sign",
        "What does it say?",
    ),
    "describe_scene": (
        "Trước mặt tôi có gì?",
        "mô tả xung quanh",
        "xung quanh có gì",
        "truoc mat toi co gi",
        "mo ta canh",
        "Describe the scene",
        "what's around me",
        "What do you see?",
    ),
    "who_is_ahead": (
        "Ai ở phía trước?",
        "người trước mặt là ai",
        "trước mặt có ai không",
        "ai o phia truoc",
        "nguoi do la ai",
        "Who is ahead?",
        "who's in front of me",
    ),
    "sign_translate": (
        "dịch ngôn ngữ ký hiệu",
        "dịch thủ ngữ giúp tôi",
        "ngôn ngữ kí hiệu",
        "dich ngon ngu ky hieu",
        "thu ngu",
        "translate sign language",
        "Sign language please",
    ),
}


class TestExactKeys(unittest.TestCase):
    def test_every_known_key_maps_to_itself(self) -> None:
        for key in INTERACTIVE_VOICE_INTENTS:
            self.assertEqual(normalize_intent(key), key)

    def test_keys_tolerate_case_and_whitespace(self) -> None:
        for key in INTERACTIVE_VOICE_INTENTS:
            for variant in (key.upper(), f"  {key}\n", key.title(), f"\t{key.capitalize()} "):
                self.assertEqual(normalize_intent(variant), key, variant)

    def test_near_miss_keys_are_not_exact(self) -> None:
        for s in ("readtext", "who_is_behind", "sign_translator", "describescene"):
            self.assertIsNone(normalize_intent(s), s)


class TestEmptyAndUnknown(unittest.TestCase):
    def test_empty_inputs_are_none(self) -> None:
        for s in (None, "", " ", "\n\t", "?!", "...", "\u00a0", "\u200b"):
            self.assertIsNone(normalize_intent(s), repr(s))

    def test_unknown_utterances_are_none(self) -> None:
        for s in ("dance", "turn up the volume", "xin chào", "hôm nay trời đẹp", "12345", "ready"):
            self.assertIsNone(normalize_intent(s), s)

    def test_non_string_is_rejected(self) -> None:
        for bad in (3, b"read_text", ["read_text"]):
            with self.assertRaises(TypeError):
                normalize_intent(bad)  # type: ignore[arg-type]


class TestPhrases(unittest.TestCase):
    def test_table_cases(self) -> None:
        for intent, utterances in CASES.items():
            for u in utterances:
                self.assertEqual(normalize_intent(u), intent, u)

    def test_mixed_case_vietnamese(self) -> None:
        for u in ("ĐỌC CHỮ", "đỌc ChỮ", "DOC CHU", "MÔ TẢ XUNG QUANH", "AI Ở PHÍA TRƯỚC"):
            self.assertIsNotNone(normalize_intent(u), u)
        self.assertEqual(normalize_intent("ĐỌC CHỮ"), normalize_intent("đọc chữ"))

    def test_nfc_and_nfd_agree(self) -> None:
        for intent, utterances in CASES.items():
            for u in utterances:
                nfc = unicodedata.normalize("NFC", u)
                nfd = unicodedata.normalize("NFD", u)
                self.assertEqual(normalize_intent(nfc), intent, u)
                self.assertEqual(normalize_intent(nfd), intent, u)

    def test_partial_diacritics(self) -> None:
        self.assertEqual(normalize_intent("doc chữ"), "read_text")
        self.assertEqual(normalize_intent("trước mặt co gi"), "describe_scene")

    def test_single_folded_syllable_is_not_read(self) -> None:
        """'doc' without diacritics may be dốc (slope), dọc (along) or độc (poison)."""
        for u in ("đường dốc", "đi dọc phố", "độc", "duong doc", "doc"):
            self.assertIsNone(normalize_intent(u), u)
        self.assertEqual(normalize_intent("đọc"), "read_text")

    def test_whole_words_only(self) -> None:
        self.assertIsNone(normalize_intent("already"))
        self.assertIsNone(normalize_intent("described"))
        self.assertIsNone(normalize_intent("lại"))  # folds to "lai", not "la ai"

    def test_longest_phrase_wins(self) -> None:
        # "sign language" (2 words) beats the bare "read"/"đọc" (1 word)
        self.assertEqual(normalize_intent("đọc sign language"), "sign_translate")
        self.assertEqual(normalize_intent("read the sign"), "read_text")

    def test_tie_between_intents_is_none(self) -> None:
        self.assertIsNone(normalize_intent("describe and read"))
        self.assertIsNone(normalize_intent("là ai, mô tả"))


class TestFolding(unittest.TestCase):
    def test_fold_vietnamese(self) -> None:
        self.assertEqual(fold_vietnamese("Đọc CHỮ!"), "doc chu")
        self.assertEqual(fold_vietnamese("Trước mặt tôi có gì?"), "truoc mat toi co gi")
        self.assertEqual(fold_vietnamese("ngôn ngữ ký hiệu"), "ngon ngu ky hieu")
        self.assertEqual(fold_vietnamese(unicodedata.normalize("NFD", "ưởng đường")), "uong duong")


class TestDeterminismAndScheduler(unittest.TestCase):
    def test_repeatable(self) -> None:
        for u in itertools.chain.from_iterable(CASES.values()):
            self.assertEqual({normalize_intent(u) for _ in range(5)}, {normalize_intent(u)})

    def test_scheduler_uses_normaliser(self) -> None:
        for prof, mob in itertools.product(P, M):
            for u in ("đọc chữ", "doc chu", "who is ahead", "READ_TEXT"):
                self.assertEqual(recommended_sensor_schedule(prof, mob, u), ("tier2_interactive", 24))
        self.assertEqual(recommended_sensor_schedule(P.BLIND, M.WALKING, "đường dốc"), ("tier2_navigation", 15))


if __name__ == "__main__":
    unittest.main()
