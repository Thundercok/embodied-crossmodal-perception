"""Per-stage latency recorder. Summaries reuse ECP percentile helpers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import time
from typing import Dict, Iterable, List, Optional

from ecp.eval.metrics import _percentile


@dataclass
class LatencyLog:
    samples_ms: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))

    def add(self, stage: str, latency_ms: float) -> None:
        if latency_ms < 0:
            raise ValueError("latency_ms must be >= 0")
        self.samples_ms[stage].append(float(latency_ms))

    def time_block(self, stage: str) -> "_StageTimer":
        return _StageTimer(self, stage)

    def summary(self) -> Dict[str, Dict[str, Optional[float]]]:
        out: Dict[str, Dict[str, Optional[float]]] = {}
        for stage, values in self.samples_ms.items():
            ordered = sorted(values)
            out[stage] = {
                "count": float(len(ordered)),
                "p50_ms": _percentile(ordered, 0.50),
                "p95_ms": _percentile(ordered, 0.95),
                "mean_ms": round(sum(ordered) / len(ordered), 2) if ordered else None,
            }
        return out

    def format_summary(self) -> str:
        lines = ["Spatial hearing latency summary (ms):"]
        summary = self.summary()
        if not summary:
            lines.append("  (no samples)")
            return "\n".join(lines)
        for stage in sorted(summary):
            row = summary[stage]
            lines.append(
                f"  {stage:16s}  n={int(row['count'] or 0):4d}  "
                f"p50={row['p50_ms']}  p95={row['p95_ms']}  mean={row['mean_ms']}"
            )
        return "\n".join(lines)


class _StageTimer:
    def __init__(self, log: LatencyLog, stage: str) -> None:
        self.log = log
        self.stage = stage
        self._t0 = 0.0

    def __enter__(self) -> "_StageTimer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        elapsed_ms = (time.perf_counter() - self._t0) * 1000.0
        self.log.add(self.stage, elapsed_ms)
