"""
Sub-Millisecond On-Device Vietnamese Intent Router with Selective Abstention (ecp/local_ai).

Uses pure-NumPy L2-normalized character 3-gram + word token hashing (`dim=512`)
over curated Vietnamese assistive exemplars, plus longest-match object slot extraction
and margin-based selective abstention — zero cloud API, zero LLM latency.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
import time
from typing import Dict, List, Optional, Tuple
import zlib

import numpy as np

from ecp.arbitration.voi_scheduler import HOMING_ALIASES_VI


class IntentType(str, Enum):
    NAVIGATE_PATH = "navigate_path"
    READ_TEXT_OCR = "read_text_ocr"
    FIND_OBJECT = "find_object"
    WHO_IS_AHEAD = "who_is_ahead"
    CHECK_SOUNDS = "check_sounds"
    SCENE_SUMMARY = "scene_summary"
    EMERGENCY_SOS = "emergency_sos"
    ABSTAIN = "abstain"


@dataclass(frozen=True)
class ParsedLocalIntent:
    intent: IntentType
    target_slot: Optional[str]
    confidence: float
    margin: float
    abstained: bool
    latency_ms: float


_INTENT_EXEMPLARS: Dict[IntentType, Tuple[str, ...]] = {
    IntentType.NAVIGATE_PATH: (
        "đi thẳng được không",
        "hướng nào thoáng",
        "cầu thang ở đâu",
        "có bậc thang xuống không",
        "tránh vật cản hướng nào",
        "đường đi phía trước an toàn không",
        "lối đi bên trái hay bên phải",
        "có chướng ngại vật phía trước không",
    ),
    IntentType.READ_TEXT_OCR: (
        "đọc chữ giúp tôi",
        "biển hiệu ghi gì",
        "tờ giấy này viết gì",
        "đọc giúp bảng tên",
        "xe buýt số mấy",
        "đọc văn bản trước mặt",
        "nội dung chữ là gì",
        "đọc nhãn hộp thuốc",
    ),
    IntentType.FIND_OBJECT: (
        "tìm giúp chai nước",
        "điện thoại tôi để đâu",
        "cái ly ở hướng nào",
        "tìm giúp quyển sách",
        "cái ghế ở đâu",
        "ba lô của tôi đâu rồi",
        "tìm đồ vật giúp tôi",
        "laptop đang ở hướng mấy giờ",
    ),
    IntentType.WHO_IS_AHEAD: (
        "ai đang đứng trước mặt",
        "người quen nào đây",
        "có ai trước mặt không",
        "nhận diện người đối diện",
        "đây là ai vậy",
        "có người quen ở gần không",
        "ai vừa tới gần",
        "người trước mặt là ai",
    ),
    IntentType.CHECK_SOUNDS: (
        "có tiếng còi gì không",
        "âm thanh gì vừa kêu",
        "tiếng gì ngoài đường vậy",
        "có ai gọi tôi không",
        "chuông cửa có kêu không",
        "nghe thấy tiếng động gì không",
        "có còi xe cứu thương không",
        "âm thanh xung quanh là gì",
    ),
    IntentType.SCENE_SUMMARY: (
        "trước mặt tôi có gì",
        "mô tả xung quanh",
        "bối cảnh hiện tại thế nào",
        "xung quanh có đồ vật gì",
        "kể tên những thứ trước mặt",
        "tình hình phía trước ra sao",
        "có những gì trong phòng",
        "mô tả cảnh trước camera",
    ),
    IntentType.EMERGENCY_SOS: (
        "cứu tôi với",
        "gọi cấp cứu khẩn cấp",
        "gửi tín hiệu SOS",
        "báo người thân giúp tôi",
        "tôi đang gặp nguy hiểm",
        "khẩn cấp gọi hỗ trợ",
        "bấm nút SOS ngay",
        "tôi bị lạc cần cứu trợ",
    ),
}


def _featurize_vi(text: str, dim: int = 512) -> np.ndarray:
    """Deterministic L2-normalized word + character 3-gram hashed vector."""
    clean = re.sub(r"\s+", " ", text.lower().strip())
    vec = np.zeros(dim, dtype=np.float32)
    if not clean:
        return vec

    words = clean.split(" ")
    for w in words:
        idx = zlib.crc32(f"w:{w}".encode("utf-8")) % dim
        vec[idx] += 2.0

    padded = f" {clean} "
    for i in range(max(0, len(padded) - 2)):
        tri = padded[i : i + 3]
        idx = zlib.crc32(f"c:{tri}".encode("utf-8")) % dim
        vec[idx] += 1.0

    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else vec


def _extract_object_slot(text: str) -> Optional[str]:
    low = text.lower()
    # Longest alias match first (e.g. "chai nước" before "chai")
    for alias in sorted(HOMING_ALIASES_VI.keys(), key=len, reverse=True):
        if alias in low:
            mapped = HOMING_ALIASES_VI[alias]
            return mapped if alias not in ("bottle", "cell phone", "cup", "chair", "book", "backpack", "laptop", "person") else alias
    return None


class LocalVietnameseIntentRouter:
    """Zero-cloud neuro-symbolic Vietnamese command router (<1 ms on Kryo CPU)."""

    def __init__(
        self,
        min_similarity: float = 0.28,
        min_margin: float = 0.05,
        dim: int = 512,
    ) -> None:
        self.min_similarity = min_similarity
        self.min_margin = min_margin
        self.dim = dim

        self._intents: List[IntentType] = []
        mat_rows: List[np.ndarray] = []
        for intent, phrases in _INTENT_EXEMPLARS.items():
            for p in phrases:
                self._intents.append(intent)
                mat_rows.append(_featurize_vi(p, dim=dim))
        self._matrix = np.stack(mat_rows, axis=0)  # (N_ex, dim)

    def route(self, query_vi: str) -> ParsedLocalIntent:
        t0 = time.monotonic()
        q = _featurize_vi(query_vi, dim=self.dim)
        slot = _extract_object_slot(query_vi)

        if float(np.linalg.norm(q)) < 1e-6:
            return ParsedLocalIntent(IntentType.ABSTAIN, slot, 0.0, 0.0, True, 0.0)

        sims = self._matrix @ q
        # Max-pool similarity per intent class
        best_per_intent: Dict[IntentType, float] = {}
        for idx, intent in enumerate(self._intents):
            val = float(sims[idx])
            if intent not in best_per_intent or val > best_per_intent[intent]:
                best_per_intent[intent] = val

        ranked = sorted(best_per_intent.items(), key=lambda kv: kv[1], reverse=True)
        top_intent, s1 = ranked[0]
        s2 = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = round(s1 - s2, 4)

        abstained = (s1 < self.min_similarity) or (s1 < 0.42 and margin < self.min_margin)
        final_intent = IntentType.ABSTAIN if abstained else top_intent
        lat_ms = round((time.monotonic() - t0) * 1000.0, 3)

        return ParsedLocalIntent(
            intent=final_intent,
            target_slot=slot,
            confidence=round(s1, 4),
            margin=margin,
            abstained=abstained,
            latency_ms=lat_ms,
        )
