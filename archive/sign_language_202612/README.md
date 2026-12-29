# Hand-sign spotter (archived 2026-12-29)

Removed from `ecp/`. It recognised 6 hand-written gesture templates with one hand, not Vietnamese
Sign Language, and was only ever evaluated on synthetic motion.

- `sign/`: 56-D hand features and the 62-D DTW spotter (formerly `ecp/sign/`).
- `tests/`: run from this folder with `python -m unittest discover -s tests`.
- `sweep3_sign_sdtw.py`, `figures/`: the synthetic robustness sweep (reference only).
