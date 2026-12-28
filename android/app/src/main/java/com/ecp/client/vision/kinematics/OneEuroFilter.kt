package com.ecp.client.vision.kinematics

import kotlin.math.PI
import kotlin.math.abs

/**
 * 1-Euro adaptive low-pass filter (1:1 port of `ecp/kinematics/one_euro.py`).
 * Rejects non-finite samples and restarts cleanly on clock regression.
 */
class OneEuroFilter(
    private val minCutoff: Double = 1.2,
    private val beta: Double = 0.05,
    private val dCutoff: Double = 1.0
) {
    private var xPrev: Double? = null
    private var dxPrev: Double = 0.0
    private var tPrev: Double? = null

    private fun alpha(cutoff: Double, dt: Double): Double {
        val tau = 1.0 / (2.0 * PI * cutoff)
        return 1.0 / (1.0 + tau / dt)
    }

    fun filter(x: Double, t: Double): Double {
        require(x.isFinite() && t.isFinite()) { "Non-finite sample or timestamp" }
        val prevT = tPrev
        val prevX = xPrev
        if (prevT == null || prevX == null || t <= prevT) {
            xPrev = x
            dxPrev = 0.0
            tPrev = t
            return x
        }
        val dt = t - prevT
        val aD = alpha(dCutoff, dt)
        val dx = (x - prevX) / dt
        val dxHat = aD * dx + (1.0 - aD) * dxPrev
        val cutoff = minCutoff + beta * abs(dxHat)
        val a = alpha(cutoff, dt)
        val xHat = a * x + (1.0 - a) * prevX

        xPrev = xHat
        dxPrev = dxHat
        tPrev = t
        return xHat
    }
}
