"""
Selective Apple Neural Engine Vietnamese OCR (`vi-VT`) with Gait Blur Gate (Pillar 3).

Combines `GaitKeyframeSelector` (never wastes OCR compute or reads gibberish on
motion-blurred frames) with the persistent compiled Swift Vision helper (`weights/ane_ocr_helper`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import tempfile
import threading
from typing import List, Optional, Set

import numpy as np

from ecp.vision.gait_keyframe import FrameQualityReport, GaitKeyframeSelector


@dataclass(frozen=True)
class OCROutcome:
    abstained: bool
    reason_vi: Optional[str]
    text_vi: str
    confidence: float
    latency_ms: float
    is_duplicate: bool = False


class SelectiveVietnameseOCR:
    """Confidence-filtered, blur-gated, deduplicated Vietnamese OCR via Apple Vision."""

    def __init__(
        self,
        helper_path: Path,
        min_confidence: float = 0.52,
        dedup_cooldown_s: float = 6.0,
    ) -> None:
        self.helper_path = helper_path
        self.min_confidence = min_confidence
        self.dedup_cooldown_s = dedup_cooldown_s
        self.gait_gate = GaitKeyframeSelector()

        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._last_tokens: Set[str] = set()
        self._last_read_time: float = -100.0

    def _ensure_helper(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not self.helper_path.is_file():
            raise FileNotFoundError(f"ANE OCR helper not found at {self.helper_path}")
        self._proc = subprocess.Popen(
            [str(self.helper_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )

    def read_image_file(
        self,
        image_path: Path,
        gray_for_gate: Optional[np.ndarray] = None,
        timestamp: float = 0.0,
        bypass_gait_gate: bool = False,
    ) -> OCROutcome:
        if gray_for_gate is not None and not bypass_gait_gate:
            qual: FrameQualityReport = self.gait_gate.evaluate(gray_for_gate)
            if qual.status != "ok":
                return OCROutcome(
                    abstained=True,
                    reason_vi=qual.message_vi or "Ảnh chưa đủ nét để đọc chữ.",
                    text_vi="",
                    confidence=0.0,
                    latency_ms=0.0,
                )

        with self._lock:
            self._ensure_helper()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(str(image_path) + "\n")
            self._proc.stdin.flush()
            raw = self._proc.stdout.readline().strip()

        if not raw:
            return OCROutcome(True, "Không nhận được phản hồi OCR.", "", 0.0, 0.0)

        data = json.loads(raw)
        if not data.get("ok"):
            return OCROutcome(True, "Không đọc được ảnh.", "", 0.0, float(data.get("latency_ms", 0.0)))

        lines = [
            ln for ln in data.get("lines", [])
            if float(ln.get("confidence", 0.0)) >= self.min_confidence and len(ln.get("text", "").strip()) >= 2
        ]
        latency_ms = float(data.get("latency_ms", 0.0))
        if not lines:
            return OCROutcome(
                abstained=True,
                reason_vi="Không thấy chữ rõ ràng trước mặt.",
                text_vi="",
                confidence=0.0,
                latency_ms=latency_ms,
            )

        text_vi = " — ".join(ln["text"].strip() for ln in lines[:4])
        avg_conf = sum(float(ln["confidence"]) for ln in lines[:4]) / len(lines[:4])

        tokens = set(text_vi.lower().split())
        union = len(tokens | self._last_tokens)
        jaccard = (len(tokens & self._last_tokens) / union) if union > 0 else 0.0
        is_dup = jaccard > 0.80 and (timestamp - self._last_read_time) < self.dedup_cooldown_s
        if not is_dup:
            self._last_tokens = tokens
            self._last_read_time = timestamp

        return OCROutcome(
            abstained=False,
            reason_vi=None,
            text_vi=text_vi,
            confidence=round(avg_conf, 3),
            latency_ms=latency_ms,
            is_duplicate=is_dup,
        )

    def read_bgr_array(self, frame_bgr: np.ndarray, timestamp: float = 0.0, bypass_gait_gate: bool = False) -> OCROutcome:
        import cv2

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            cv2.imwrite(str(tmp_path), frame_bgr)
            return self.read_image_file(tmp_path, gray_for_gate=gray, timestamp=timestamp, bypass_gait_gate=bypass_gait_gate)
        finally:
            tmp_path.unlink(missing_ok=True)

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.write("__QUIT__\n")
                self._proc.stdin.flush()
                self._proc.terminate()
            except Exception:
                pass
