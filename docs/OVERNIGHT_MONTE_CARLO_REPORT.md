# ECP v0.3 — Simulated Monte Carlo Check of the Alert Scheduler

> **Simulated data, not field recall.** No camera, detector or depth model runs in this test.

- **Trials:** 300 noisy repeats of one scenario (a motorcycle closing head-on from 4.2 m at 0.9 m/s, range noise 0.08 m, one fixed random seed)
- **Trials with at least one alert at 2.4 m or closer:** 300/300 (100.0%)
- **What it shows:** in this scenario, once the obstacle is tracked, the Kalman + VoI scheduler does not suppress its alert.
- **What it does not show:** how often real obstacles are missed by the detector, or any other direction, speed or obstacle type.
