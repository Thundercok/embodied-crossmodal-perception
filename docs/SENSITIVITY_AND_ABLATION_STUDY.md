# ECP v0.3 — Multi-Seed Sensitivity & Ablation Study

> Generated automatically by `scripts/run_ablation_sweep.py`. All sweeps use deterministic seeded synthetic inputs to stress-test operating envelopes and failure boundaries.

## 1. 3D RANSAC Corridor & Stair Drop-Off Robustness
![Corridor Robustness](figures/fig1_corridor_robustness.png)

- **Operating Envelope:** Across chest pitches `14°–26°` and multiplicative depth noise `0%–6%`, downward stair drop-off recall remains high; extreme shallow pitch (`8°`) or high noise (`10%`) degrades floor-plane RANSAC support.
- **Chest-Height Inlier Stability:** `0.95m`: 98.9% inliers, `1.18m`: 91.9% inliers, `1.40m`: 97.1% inliers.

## 2. VoI Scheduler Pareto (Recall vs. Alert Spam)
![VoI Pareto](figures/fig2_voi_pareto.png)

- **Sweet Spot:** `min_repeat_interval_s = 3.0s–4.5s` preserves imminent-hazard recall while capping alert rate even at `10` concurrent tracks.

## 3. 62-D sDTW Sign Spotter Robustness
![Sign sDTW Robustness](figures/fig3_sign_sdtw_robustness.png)

- **Operating Envelope:** Sakoe-Chiba banded sDTW handles moderate speed warps (`0.8x–1.25x`) and low landmark jitter (`<=0.02`); severe jitter (`0.035`) + extreme warp (`0.6x`/`1.5x`) marks the boundary where re-enrollment or smoothing is required.

## 4. Heterogeneous Power & Thermal Governor Matrix
![Power Thermal Matrix](figures/fig4_power_thermal_matrix.png)

| Profile | Stationary (34°C) | Walking (34°C) | Fast Moving (34°C) | Walking Throttled (43°C) |
|:---|---:|---:|---:|---:|
| `blind` | 90.4 mW | 325.5 mW | 90.4 mW | 168.7 mW |
| `deaf` | 12.0 mW | 12.0 mW | 155.4 mW | 12.0 mW |
| `mute` | 12.0 mW | 12.0 mW | 143.4 mW | 12.0 mW |
| `deaf_mute` | 12.0 mW | 12.0 mW | 155.4 mW | 12.0 mW |
| `blind_mute` | 90.4 mW | 325.5 mW | 90.4 mW | 168.7 mW |
| `blind_deaf` | 102.4 mW | 325.5 mW | 102.4 mW | 168.7 mW |
