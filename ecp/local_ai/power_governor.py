"""
Sub-Watt Heterogeneous Compute & Thermal Power Governor (ecp/local_ai).

Models real-time Snapdragon silicon scheduling across:
- Low-Power Audio DSP (always-on YAMNet)
- Kryo CPU SIMD (Luma occlusion + Gait blur gate + Neuro-symbolic Intent/VoI)
- Hexagon HTP INT8 NPU (YOLO11n + Depth-Anything-V2-Small + MediaPipe + OCR burst)
comparing duty-cycled power (mW) and battery life against a naive 30 FPS always-on baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Tuple

from ecp.profiles import ImpairmentProfile, MobilityState


class ComputeUnit(str, Enum):
    LOW_POWER_AUDIO_DSP = "low_power_audio_dsp"
    KRYO_CPU_SIMD = "kryo_cpu_simd"
    HEXAGON_HTP_INT8 = "hexagon_htp_int8"
    IDLE_GATED = "idle_gated"


@dataclass(frozen=True)
class OperatorAllocation:
    name: str
    unit: ComputeUnit
    target_hz: float
    power_mw: float


@dataclass(frozen=True)
class PowerGovernorReport:
    total_power_mw: float
    naive_always_on_mw: float
    power_saved_pct: float
    estimated_battery_hours: float
    thermal_throttled: bool
    allocations: Tuple[OperatorAllocation, ...]


class HeterogeneousPowerGovernor:
    """Profile-, gait-, and thermal-aware compute scheduler for Snapdragon edge devices."""

    NAIVE_ALWAYS_ON_MW = 2380.0  # 30 FPS YOLO + Depth + Hand/Face + 10Hz OCR + Audio

    def __init__(self, battery_wh: float = 19.25, max_chest_temp_c: float = 38.5) -> None:
        self.battery_wh = battery_wh
        self.max_chest_temp_c = max_chest_temp_c

    def allocate(
        self,
        profile: ImpairmentProfile,
        mobility: MobilityState,
        is_gait_apex: bool = False,
        device_temp_c: float = 34.0,
    ) -> PowerGovernorReport:
        thermal_throttled = device_temp_c >= self.max_chest_temp_c
        scale = 0.5 if thermal_throttled else 1.0

        has_vision_loss = profile in (
            ImpairmentProfile.BLIND,
            ImpairmentProfile.BLIND_MUTE,
            ImpairmentProfile.BLIND_DEAF,
        )
        uses_sign = profile in (
            ImpairmentProfile.DEAF,
            ImpairmentProfile.MUTE,
            ImpairmentProfile.DEAF_MUTE,
        )
        needs_audio = profile in (
            ImpairmentProfile.DEAF,
            ImpairmentProfile.DEAF_MUTE,
            ImpairmentProfile.BLIND_DEAF,
        )

        allocs: List[OperatorAllocation] = []

        # 1. YAMNet on Low-Power Audio DSP
        if needs_audio or mobility == MobilityState.WALKING:
            allocs.append(OperatorAllocation("YAMNet Acoustic", ComputeUnit.LOW_POWER_AUDIO_DSP, 2.8, 12.0))
        else:
            allocs.append(OperatorAllocation("YAMNet Acoustic", ComputeUnit.IDLE_GATED, 0.0, 0.0))

        # 2. Luma + Gait Gate on Kryo CPU
        if has_vision_loss or (uses_sign and mobility == MobilityState.CONVERSING):
            luma_hz = (15.0 if mobility == MobilityState.WALKING else 6.0) * scale
            allocs.append(OperatorAllocation("Gait & Luma Gate", ComputeUnit.KRYO_CPU_SIMD, luma_hz, round(1.4 * luma_hz, 1)))
        else:
            allocs.append(OperatorAllocation("Gait & Luma Gate", ComputeUnit.IDLE_GATED, 0.0, 0.0))

        # 3. YOLO11n + Depth-Anything-V2-Small on Hexagon HTP INT8
        if has_vision_loss:
            yolo_hz = (15.0 if mobility == MobilityState.WALKING else 4.0) * scale
            depth_hz = (5.0 if mobility == MobilityState.WALKING else 1.5) * scale
            allocs.append(OperatorAllocation("YOLO11n INT8", ComputeUnit.HEXAGON_HTP_INT8, yolo_hz, round(11.5 * yolo_hz, 1)))
            allocs.append(OperatorAllocation("Depth-V2-Small INT8", ComputeUnit.HEXAGON_HTP_INT8, depth_hz, round(24.0 * depth_hz, 1)))
        else:
            allocs.append(OperatorAllocation("YOLO11n INT8", ComputeUnit.IDLE_GATED, 0.0, 0.0))
            allocs.append(OperatorAllocation("Depth-V2-Small INT8", ComputeUnit.IDLE_GATED, 0.0, 0.0))

        # 4. MediaPipe Sign / Face on Hexagon HTP
        if uses_sign and mobility == MobilityState.CONVERSING:
            sign_hz = 15.0 * scale
            allocs.append(OperatorAllocation("MediaPipe Sign/Face", ComputeUnit.HEXAGON_HTP_INT8, sign_hz, round(9.0 * sign_hz, 1)))
        else:
            allocs.append(OperatorAllocation("MediaPipe Sign/Face", ComputeUnit.IDLE_GATED, 0.0, 0.0))

        # 5. OCR Burst ONLY on gait apex
        if has_vision_loss and is_gait_apex:
            ocr_hz = 1.0 * scale
            allocs.append(OperatorAllocation("OCR Apex Burst", ComputeUnit.HEXAGON_HTP_INT8, ocr_hz, round(18.0 * ocr_hz, 1)))
        else:
            allocs.append(OperatorAllocation("OCR Apex Burst", ComputeUnit.IDLE_GATED, 0.0, 0.0))

        total_mw = round(max(12.0, sum(a.power_mw for a in allocs)), 1)
        saved_pct = round((1.0 - total_mw / self.NAIVE_ALWAYS_ON_MW) * 100.0, 1)
        battery_h = round((self.battery_wh * 1000.0) / total_mw, 1)

        return PowerGovernorReport(
            total_power_mw=total_mw,
            naive_always_on_mw=self.NAIVE_ALWAYS_ON_MW,
            power_saved_pct=saved_pct,
            estimated_battery_hours=battery_h,
            thermal_throttled=thermal_throttled,
            allocations=tuple(allocs),
        )
