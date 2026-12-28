"""
Deterministic utterance -> voice-intent normaliser (English + Vietnamese).

Maps an ASR transcript or an NLU intent label to one of the interactive voice intents
the sensor scheduler switches on (`INTERACTIVE_VOICE_INTENTS`), or None.
It is a fixed keyword table, not a model: same input, same output, no state.

Matching, in order:
  1. Exact intent key after `strip().lower()` (e.g. "READ_TEXT", " read_text\\n").
  2. Vietnamese phrases with diacritics, on the NFC-normalised, case-folded text.
  3. English phrases and diacritic-free Vietnamese phrases, on the text folded to
     ASCII (NFD, combining marks dropped, "đ" -> "d"). Only Vietnamese phrases of two
     or more words are used here: one folded syllable is too ambiguous ("doc" is
     "đọc" = read, but also "dốc" = slope, "dọc" = along, "độc" = poison).

Phrases match on whole words. Among all matching phrases the longest one (in words)
wins; if the longest matches point at different intents the result is None, so an
ambiguous request never switches the camera into an interactive tier by accident.
"""

import re
import unicodedata
from typing import Dict, Iterable, List, Optional, Tuple

_INTENT_ORDER: Tuple[str, ...] = ("read_text", "describe_scene", "who_is_ahead", "sign_translate")
INTERACTIVE_VOICE_INTENTS = frozenset(_INTENT_ORDER)

# Vietnamese phrases are written with diacritics; their folded forms are derived below.
_VI_PHRASES: Dict[str, Tuple[str, ...]] = {
    "read_text": (
        "đọc",
        "đọc chữ",
        "đọc giúp",
        "đọc hộ",
        "đọc biển",
        "đọc biển hiệu",
        "đọc văn bản",
        "đọc cái này",
        "biển ghi gì",
        "chữ gì",
        "ghi gì",
    ),
    "describe_scene": (
        "mô tả",
        "mô tả cảnh",
        "mô tả xung quanh",
        "xung quanh có gì",
        "trước mặt có gì",
        "trước mặt tôi có gì",
        "phía trước có gì",
        "có gì trước mặt",
        "có gì phía trước",
        "nhìn xung quanh",
        "khung cảnh",
    ),
    "who_is_ahead": (
        "là ai",
        "ai vậy",
        "ai đấy",
        "ai thế",
        "ai trước mặt",
        "ai ở trước mặt",
        "ai ở phía trước",
        "ai đứng trước",
        "ai đang đứng trước",
        "có ai trước mặt",
        "có ai phía trước",
        "trước mặt có ai",
        "phía trước có ai",
    ),
    "sign_translate": (
        "thủ ngữ",
        "dịch thủ ngữ",
        "ngôn ngữ ký hiệu",
        "ngôn ngữ kí hiệu",
        "dịch ký hiệu",
        "dịch kí hiệu",
        "dịch ngôn ngữ ký hiệu",
        "dịch ngôn ngữ kí hiệu",
    ),
}

# English phrases, written already folded (lower-case ASCII, apostrophes removed).
_EN_PHRASES: Dict[str, Tuple[str, ...]] = {
    "read_text": (
        "read",
        "read text",
        "read the text",
        "read this",
        "read it",
        "read the sign",
        "what does it say",
        "what does the sign say",
        "what does this say",
    ),
    "describe_scene": (
        "describe",
        "describe the scene",
        "describe scene",
        "describe the surroundings",
        "whats around",
        "what is around",
        "whats around me",
        "what is around me",
        "whats in front",
        "what is in front",
        "whats ahead",
        "what is ahead",
        "what do you see",
        "look around",
    ),
    "who_is_ahead": (
        "who is ahead",
        "whos ahead",
        "who is in front",
        "whos in front",
        "who is there",
        "whos there",
        "who is that",
        "whos that",
        "who is it",
    ),
    "sign_translate": (
        "sign language",
        "translate sign language",
        "translate signing",
        "translate the signing",
        "interpret sign language",
    ),
}


_NON_WORD = re.compile(r"[\W_]+")
_APOSTROPHES = re.compile(r"['\u2019\u02bc]")


def _nfc_words(text: str) -> str:
    """NFC, case-folded, apostrophes dropped, punctuation -> single spaces."""
    s = unicodedata.normalize("NFC", text).casefold()
    s = unicodedata.normalize("NFC", s)
    s = _APOSTROPHES.sub("", s)
    return _NON_WORD.sub(" ", s).strip()


def fold_vietnamese(text: str) -> str:
    """Folds to diacritic-free lower-case ASCII words: "Đọc CHỮ!" -> "doc chu"."""
    s = unicodedata.normalize("NFD", text.casefold())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.replace("đ", "d").replace("Đ", "d")
    s = _APOSTROPHES.sub("", s)
    s = unicodedata.normalize("NFC", s)
    return _NON_WORD.sub(" ", s).strip()


def _build_table() -> Tuple[List[Tuple[str, int, str]], List[Tuple[str, int, str]]]:
    diacritic: List[Tuple[str, int, str]] = []
    folded: List[Tuple[str, int, str]] = []
    for intent in _INTENT_ORDER:
        for phrase in _VI_PHRASES[intent]:
            p = _nfc_words(phrase)
            n = len(p.split())
            diacritic.append((p, n, intent))
            if n >= 2:
                folded.append((fold_vietnamese(phrase), n, intent))
        for phrase in _EN_PHRASES[intent]:
            p = fold_vietnamese(phrase)
            folded.append((p, len(p.split()), intent))
    return diacritic, folded


_DIACRITIC_TABLE, _FOLDED_TABLE = _build_table()


def _matches(words: str, table: Iterable[Tuple[str, int, str]]) -> List[Tuple[int, str]]:
    padded = f" {words} "
    return [(n, intent) for phrase, n, intent in table if f" {phrase} " in padded]


def normalize_intent(utterance: Optional[str]) -> Optional[str]:
    """
    Returns the interactive voice intent an utterance asks for, or None.

    >>> normalize_intent("READ_TEXT"), normalize_intent("Đọc giúp tôi"), normalize_intent("doc chu")
    ('read_text', 'read_text', 'read_text')
    >>> normalize_intent("Who's in front of me?"), normalize_intent(""), normalize_intent("dance")
    ('who_is_ahead', None, None)
    """
    if utterance is None:
        return None
    if not isinstance(utterance, str):
        raise TypeError(f"utterance must be str or None, not {type(utterance).__name__}")
    key = unicodedata.normalize("NFC", utterance).strip().lower()
    if not key:
        return None
    if key in INTERACTIVE_VOICE_INTENTS:
        return key

    hits = _matches(_nfc_words(utterance), _DIACRITIC_TABLE)
    hits += _matches(fold_vietnamese(utterance), _FOLDED_TABLE)
    if not hits:
        return None
    longest = max(n for n, _ in hits)
    winners = {intent for n, intent in hits if n == longest}
    if len(winners) != 1:
        return None
    return winners.pop()
