"""
Consent-Gated Familiar Face Registry (Pillar 3).

Extracts a compact scale- and translation-invariant geometric descriptor from
MediaPipe's 478-point FaceLandmarker mesh, strictly enforces explicit user consent
before storing any biometric template, and supports 1-tap purge.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ecp.telemetry.ring_buffer import PrivacyViolationError

# Key facial landmarks (eyes, nose bridge/tip, mouth corners, jaw, brow)
_FACE_ANCHOR_INDICES = (
    1, 4, 33, 61, 105, 133, 152, 199, 263, 291, 334, 362, 10, 234, 454, 168
)


def extract_face_descriptor(landmarks_xyz: Sequence[Tuple[float, float, float]]) -> np.ndarray:
    """Computes a 48-D scale/translation-invariant geometric descriptor from 478-point mesh."""
    if len(landmarks_xyz) < 460:
        raise ValueError(f"Expected >= 460 face landmarks, got {len(landmarks_xyz)}")

    pts = np.asarray([landmarks_xyz[i] for i in _FACE_ANCHOR_INDICES], dtype=np.float32)
    nose = pts[0]  # Landmark 1
    centered = pts - nose[None, :]
    # Inter-ocular outer distance (33 <-> 263) as scale invariant
    left_eye = np.asarray(landmarks_xyz[33], dtype=np.float32)
    right_eye = np.asarray(landmarks_xyz[263], dtype=np.float32)
    scale = max(1e-4, float(np.linalg.norm(right_eye[:2] - left_eye[:2])))
    normed = (centered / scale).reshape(-1)
    n = float(np.linalg.norm(normed))
    return (normed / n) if n > 1e-8 else normed


class FamiliarFaceRegistry:
    """Opt-in local familiar-person registry with open-set cosine threshold."""

    def __init__(self, cosine_threshold: float = 0.88) -> None:
        self.cosine_threshold = cosine_threshold
        self._templates: Dict[str, np.ndarray] = {}

    def enroll(
        self,
        name_vi: str,
        landmarks_list: Sequence[Sequence[Tuple[float, float, float]]],
        has_consent: bool = False,
    ) -> None:
        if not has_consent:
            raise PrivacyViolationError(
                "Refusing to enroll familiar face template without explicit user consent."
            )
        if not name_vi.strip():
            raise ValueError("Person name cannot be empty.")
        if not landmarks_list:
            raise ValueError("At least one face landmark frame is required.")

        descs = [extract_face_descriptor(lms) for lms in landmarks_list]
        mean_desc = np.mean(np.stack(descs, axis=0), axis=0)
        n = float(np.linalg.norm(mean_desc))
        self._templates[name_vi.strip()] = (mean_desc / n) if n > 1e-8 else mean_desc

    def identify(
        self,
        landmarks_xyz: Sequence[Tuple[float, float, float]],
    ) -> Optional[Tuple[str, float]]:
        if not self._templates:
            return None
        q = extract_face_descriptor(landmarks_xyz)
        best_name: Optional[str] = None
        best_sim = -1.0
        for name, tpl in self._templates.items():
            sim = float(np.dot(q, tpl))
            if sim > best_sim:
                best_sim = sim
                best_name = name
        if best_name is not None and best_sim >= self.cosine_threshold:
            return (best_name, round(best_sim, 3))
        return None

    def list_names(self) -> List[str]:
        return list(self._templates.keys())

    def purge_all(self) -> int:
        count = len(self._templates)
        self._templates.clear()
        return count
