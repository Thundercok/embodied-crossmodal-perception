# ECP v0.3 — Multi-Environment Overnight Vietnam Street Benchmark

> Generated incrementally by `scripts/run_overnight_vietnam_suite.py` on **Apple Silicon (M-series PoC, MPS + ANE + LiteRT XNNPACK)**.

| Environment | Frames | Naive Alerts | ECP v0.3 Alerts | Spam Reduction | Depth p50 (ms) | Violations / Leaks |
|:---|---:|---:|---:|---:|---:|---:|
| Daytime HCMC District 1 (`day_district1`) | 4322 | 22911 | **279** | **98.8%** | 22.53 | **0 / 0** |
| Nighttime Saigon Japan Town (`night_japantown`) | 4321 | 24975 | **217** | **99.1%** | 22.58 | **0 / 0** |
| Narrow Saigon Alleys (Hem) (`alley_midnight`) | 4323 | 12559 | **95** | **99.2%** | 22.35 | **0 / 0** |
| Crowded Bui Vien Nightlife (`night_buivien`) | 4322 | 32596 | **154** | **99.5%** | 21.89 | **0 / 0** |
| Busy Saigon Night Market (`night_market`) | 4322 | 15104 | **229** | **98.5%** | 22.05 | **0 / 0** |
| Hanoi Old Quarter & Train St (`old_quarter_train`) | 4322 | 13504 | **177** | **98.7%** | 22.26 | **0 / 0** |
