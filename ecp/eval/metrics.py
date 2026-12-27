"""
Quantitative Event-Level Benchmark Evaluator (Detection Rate, Miss Rate, False Alarms, Latency).

Adapts `tools/eval_gestures.py` for the mandatory system evaluation rubric:
- Detection Recall (Tỷ lệ nhận diện đúng) + 95% Wilson Confidence Interval
- Miss Rate (Tỷ lệ bỏ sót = 1 - Recall)
- False Alarm Rate per Idle Minute (Tỷ lệ báo nhầm khi không có sự kiện)
- End-to-End Detection Latency p50 & p95 in milliseconds (Độ trễ phản hồi)
"""

from dataclasses import dataclass
import math
from typing import Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class GroundTruthWindow:
    category: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class PredictedTrigger:
    category: str
    timestamp_s: float


@dataclass(frozen=True)
class EvaluationReport:
    total_events: int
    detected_events: int
    missed_events: int
    false_alarms: int
    recall: float
    miss_rate: float
    recall_wilson_95: Tuple[float, float]
    false_alarms_per_min: float
    latency_p50_ms: Optional[float]
    latency_p95_ms: Optional[float]


def wilson_ci_95(successes: int, total: int, z: float = 1.959964) -> Tuple[float, float]:
    """95% Wilson score interval for binomial proportions (accurate at small sample sizes)."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _percentile(sorted_vals: Sequence[float], q: float) -> Optional[float]:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    frac = idx - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 2)


def evaluate_event_stream(
    ground_truth: Sequence[GroundTruthWindow],
    predictions: Iterable[PredictedTrigger],
    session_duration_s: float,
    grace_after_end_s: float = 0.35,
) -> EvaluationReport:
    """
    Matches discrete predicted triggers against ground-truth hazard/sign/sound windows.
    - First matching trigger inside `[start_s, end_s + grace_after_end_s]` counts as a True Positive
      with latency `(trigger.timestamp_s - window.start_s) * 1000` ms.
    - Triggers falling outside any matching ground-truth window count as False Alarms.
    """
    preds = sorted(predictions, key=lambda p: p.timestamp_s)
    matched_windows = [False] * len(ground_truth)
    latencies_ms: List[float] = []
    false_alarms = 0

    for trig in preds:
        matched_idx: Optional[int] = None
        for idx, win in enumerate(ground_truth):
            if win.category != trig.category:
                continue
            if win.start_s <= trig.timestamp_s <= (win.end_s + grace_after_end_s):
                matched_idx = idx
                break

        if matched_idx is None:
            false_alarms += 1
        elif not matched_windows[matched_idx]:
            matched_windows[matched_idx] = True
            lat_ms = max(0.0, (trig.timestamp_s - ground_truth[matched_idx].start_s) * 1000.0)
            latencies_ms.append(lat_ms)
        # Subsequent duplicate triggers inside the same window are neither new TPs nor idle FAs

    detected = sum(1 for m in matched_windows if m)
    total = len(ground_truth)
    missed = total - detected
    recall = (detected / total) if total > 0 else 0.0
    miss_rate = (missed / total) if total > 0 else 0.0

    active_gt_s = sum(max(0.0, w.end_s - w.start_s) for w in ground_truth)
    idle_minutes = max(1e-3, (session_duration_s - active_gt_s) / 60.0)
    fa_per_min = false_alarms / idle_minutes

    latencies_ms.sort()
    return EvaluationReport(
        total_events=total,
        detected_events=detected,
        missed_events=missed,
        false_alarms=false_alarms,
        recall=round(recall, 4),
        miss_rate=round(miss_rate, 4),
        recall_wilson_95=wilson_ci_95(detected, total),
        false_alarms_per_min=round(fa_per_min, 3),
        latency_p50_ms=_percentile(latencies_ms, 0.50),
        latency_p95_ms=_percentile(latencies_ms, 0.95),
    )
