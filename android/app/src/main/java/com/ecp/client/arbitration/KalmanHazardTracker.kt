package com.ecp.client.arbitration

import kotlin.math.max

/**
 * 2-state [z_m, dz_mps] Kalman hazard tracker (Sprint 1 Kotlin port).
 */
class KalmanHazardTracker(
    zInit: Double,
    private var lastTimestamp: Double
) {
    var zM: Double = zInit
        private set
    var dzMps: Double = 0.0
        private set

    private var p00 = 0.25
    private var p01 = 0.0
    private var p10 = 0.0
    private var p11 = 1.0

    fun update(zObs: Double, timestamp: Double, confidence: Double = 0.85) {
        val dt = max(1e-3, timestamp - lastTimestamp)
        lastTimestamp = timestamp

        // Predict
        val zPred = zM + dzMps * dt
        val vPred = dzMps
        val q = 0.65
        val np00 = p00 + dt * (p10 + p01) + dt * dt * p11 + 0.25 * q * dt * dt * dt * dt
        val np01 = p01 + dt * p11 + 0.5 * q * dt * dt * dt
        val np10 = p10 + dt * p11 + 0.5 * q * dt * dt * dt
        val np11 = p11 + q * dt * dt

        // Update
        val r = 0.08 / max(0.2, confidence)
        val s = np00 + r
        val k0 = np00 / s
        val k1 = np10 / s
        val innov = zObs - zPred

        zM = max(0.2, zPred + k0 * innov)
        dzMps = vPred + k1 * innov

        p00 = (1.0 - k0) * np00
        p01 = (1.0 - k0) * np01
        p10 = np10 - k1 * np00
        p11 = np11 - k1 * np01
    }
}
