"""
Egocentric 3D Spatial World Memory & Deterministic Hallucination Verifier (ecp/local_ai).

Maintains an 8-second short-term world map over tracked entities so objects that
briefly leave the chest camera's field of view remain queryable with growing
uncertainty, and verifies any optional local SLM output against grounded facts.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from ecp.arbitration.kalman_belief import HazardBeliefState
from ecp.arbitration.voi_scheduler import HOMING_ALIASES_VI
from ecp.local_ai.intent_router import IntentType, ParsedLocalIntent


@dataclass(frozen=True)
class RememberedEntity:
    key: str
    category: str
    clock_hour: int
    distance_m: float
    dz_mps: float
    last_seen_t: float
    sigma_m: float
    is_dropoff: bool = False
    # sigma when last seen; sigma_m grows from it linearly with the time unseen
    seen_sigma_m: Optional[float] = None


class SpatialWorldMemory:
    """Short-term egocentric 3D world memory + grounded Vietnamese answer composer."""

    def __init__(self, memory_horizon_s: float = 8.0) -> None:
        self.memory_horizon_s = memory_horizon_s
        self._entities: Dict[str, RememberedEntity] = {}
        self._safest_clock_hour: int = 12
        self._polar_clearance_m: Dict[int, float] = {10: 4.5, 11: 4.5, 12: 4.5, 1: 4.5, 2: 4.5}
        self._last_ocr_vi: str = ""
        self._last_faces: List[str] = []
        self._last_sound_vi: str = ""

    def ingest_frame(
        self,
        now: float,
        beliefs: Sequence[HazardBeliefState],
        safest_clock_hour: int,
        polar_clearance_m: Mapping[int, float],
        ocr_text_vi: str = "",
        familiar_faces: Sequence[str] = (),
        sound_alert_vi: str = "",
    ) -> None:
        self._safest_clock_hour = int(safest_clock_hour)
        for k, v in polar_clearance_m.items():
            self._polar_clearance_m[int(k)] = float(v)

        if ocr_text_vi.strip():
            self._last_ocr_vi = ocr_text_vi.strip()
        if familiar_faces:
            self._last_faces = list(familiar_faces)
        if sound_alert_vi.strip():
            self._last_sound_vi = sound_alert_vi.strip()

        for b in beliefs:
            self._entities[b.track_id] = RememberedEntity(
                key=b.track_id,
                category=b.category,
                clock_hour=b.clock_hour,
                distance_m=b.z_m,
                dz_mps=b.dz_mps,
                last_seen_t=now,
                sigma_m=b.sigma_z,
                is_dropoff=b.is_3d_dropoff,
                seen_sigma_m=b.sigma_z,
            )

        # Prune expired entities & grow uncertainty for temporarily occluded entities
        expired: List[str] = []
        for key, ent in self._entities.items():
            age = now - ent.last_seen_t
            if age > self.memory_horizon_s:
                expired.append(key)
            elif age > 0.25:
                base = ent.seen_sigma_m if ent.seen_sigma_m is not None else ent.sigma_m
                self._entities[key] = RememberedEntity(
                    key=ent.key,
                    category=ent.category,
                    clock_hour=ent.clock_hour,
                    distance_m=ent.distance_m,
                    dz_mps=ent.dz_mps,
                    last_seen_t=ent.last_seen_t,
                    sigma_m=round(base + 0.22 * age, 3),
                    is_dropoff=ent.is_dropoff,
                    seen_sigma_m=base,
                )
        for k in expired:
            del self._entities[k]

    def active_entities(self, now: float) -> List[RememberedEntity]:
        return [e for e in self._entities.values() if (now - e.last_seen_t) <= self.memory_horizon_s]

    def find_entity(self, target_category: str, now: float) -> Optional[Tuple[RememberedEntity, float]]:
        target = target_category.lower().strip()
        matches = [
            (e, max(0.0, now - e.last_seen_t))
            for e in self.active_entities(now)
            if e.category.lower() == target
        ]
        if not matches:
            return None
        matches.sort(key=lambda pair: (pair[1], pair[0].distance_m))
        return matches[0]

    def compose_grounded_answer_vi(self, parsed: ParsedLocalIntent, now: float) -> str:
        if parsed.abstained or parsed.intent == IntentType.ABSTAIN:
            return "Tôi chưa nghe rõ yêu cầu. Bạn có thể hỏi đường đi, đọc chữ, tìm đồ hoặc hỏi xung quanh."

        if parsed.intent == IntentType.EMERGENCY_SOS:
            return "Đã sẵn sàng kích hoạt khẩn cấp SOS cho người thân."

        if parsed.intent == IntentType.READ_TEXT_OCR:
            return f"Chữ đọc được gần nhất: {self._last_ocr_vi}." if self._last_ocr_vi else "Chưa đọc được chữ rõ ràng trước mặt."

        if parsed.intent == IntentType.WHO_IS_AHEAD:
            if self._last_faces:
                return f"Trước mặt có người quen: {', '.join(self._last_faces)}."
            p = self.find_entity("person", now)
            if p is not None:
                ent, age = p
                return f"Có một người ở hướng {ent.clock_hour} giờ, cách {ent.distance_m:.1f} mét (chưa khớp người quen)."
            return "Không thấy ai ở gần trước mặt."

        if parsed.intent == IntentType.CHECK_SOUNDS:
            return f"Âm thanh vừa phát hiện: {self._last_sound_vi}." if self._last_sound_vi else "Môi trường xung quanh đang yên tĩnh, chưa có tiếng còi hay chuông."

        if parsed.intent == IntentType.FIND_OBJECT and parsed.target_slot:
            vi_name = HOMING_ALIASES_VI.get(parsed.target_slot, parsed.target_slot)
            found = self.find_entity(parsed.target_slot, now)
            if found is not None:
                ent, age = found
                if age >= 1.0:
                    return f"Cách đây {age:.0f} giây thấy {vi_name} ở hướng {ent.clock_hour} giờ, khoảng {ent.distance_m:.1f} mét."
                return f"Đang thấy {vi_name} ở hướng {ent.clock_hour} giờ, cách {ent.distance_m:.1f} mét."
            return f"Chưa thấy {vi_name} trong tầm nhìn 8 giây qua."

        if parsed.intent == IntentType.NAVIGATE_PATH:
            clr = self._polar_clearance_m.get(self._safest_clock_hour, 4.5)
            drops = [e for e in self.active_entities(now) if e.is_dropoff]
            if drops:
                d = drops[0]
                return f"Cẩn thận bậc thang xuống hướng {d.clock_hour} giờ cách {d.distance_m:.1f} mét. Hướng thoáng nhất là {self._safest_clock_hour} giờ ({clr:.1f} mét)."
            return f"Hướng đi thoáng nhất là {self._safest_clock_hour} giờ, trống khoảng {clr:.1f} mét."

        # SCENE_SUMMARY
        ents = sorted(self.active_entities(now), key=lambda e: e.distance_m)[:3]
        parts = [f"Hướng thoáng nhất {self._safest_clock_hour} giờ."]
        if ents:
            desc = ", ".join(
                f"{HOMING_ALIASES_VI.get(e.category, e.category)} ({e.clock_hour} giờ, {e.distance_m:.1f} mét)"
                for e in ents
            )
            parts.append(f"Xung quanh có {desc}.")
        else:
            parts.append("Không có vật cản gần.")
        if self._last_ocr_vi:
            parts.append(f"Biển hiệu: {self._last_ocr_vi}.")
        return " ".join(parts)

    def verify_slm_response(self, candidate_vi: str, now: float) -> bool:
        """
        Deterministic hallucination guard: rejects any SLM text that invents
        ungrounded clock-hour bearings or meter distances not present in world memory.
        """
        if not candidate_vi or len(candidate_vi.strip()) < 4:
            return False

        valid_hours = {10, 11, 12, 1, 2}
        allowed_hours = {self._safest_clock_hour} | {e.clock_hour for e in self.active_entities(now)}
        for m in re.finditer(r"\b(\d{1,2})\s*(?:h|giờ)\b", candidate_vi.lower()):
            hr = int(m.group(1))
            if hr not in valid_hours or hr not in allowed_hours:
                return False

        allowed_dists = list(self._polar_clearance_m.values()) + [e.distance_m for e in self.active_entities(now)]
        for m in re.finditer(r"\b(\d+(?:\.\d+)?)\s*(?:m|mét)\b", candidate_vi.lower()):
            val = float(m.group(1))
            if not any(abs(val - d) <= 0.35 for d in allowed_dists):
                return False

        return True
