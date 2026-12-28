package com.ecp.client.haptics

data class TactileWaveform(
    val patternMs: List<Long>,
    val amplitudes: List<Int>,
    val codeLabel: String
)

/**
 * Structured Spatial & Dialogue Tactile Waveform Codec (1:1 port of `ecp/haptics/tactile_codec.py`).
 */
object TactileCodec {
    fun encodeSpatialHazard(clockHour: Int, collisionProb: Double): TactileWaveform {
        val (prePat, preAmp, dirLabel) = when (clockHour) {
            10, 11 -> Triple(listOf(35L, 55L), listOf(150, 0), "LEFT")
            1, 2 -> Triple(listOf(22L, 30L, 22L, 30L, 22L, 55L), listOf(150, 0, 150, 0, 150, 0), "RIGHT")
            else -> Triple(listOf(35L, 25L, 35L, 55L), listOf(190, 0, 190, 0), "CENTER")
        }
        val (mainPat, mainAmp, urg) = when {
            collisionProb >= 0.75 -> Triple(listOf(140L, 50L, 140L, 50L, 180L), listOf(255, 0, 255, 0, 255), "CRITICAL")
            collisionProb >= 0.45 -> Triple(listOf(100L, 65L, 100L), listOf(210, 0, 210), "WARN")
            else -> Triple(listOf(65L), listOf(140), "NOTICE")
        }
        return TactileWaveform(prePat + mainPat, preAmp + mainAmp, "${dirLabel}_${urg}")
    }

    fun encodeSpeechIntent(intentKey: String): TactileWaveform = when (intentKey.trim().lowercase()) {
        "yes" -> TactileWaveform(listOf(70L, 50L, 70L), listOf(190, 0, 190), "YES")
        "no" -> TactileWaveform(listOf(180L), listOf(220), "NO")
        "stop" -> TactileWaveform(listOf(120L, 40L, 120L, 40L, 120L), listOf(255, 0, 255, 0, 255), "STOP")
        "go" -> TactileWaveform(listOf(45L, 45L, 95L), listOf(160, 0, 210), "GO")
        "careful" -> TactileWaveform(listOf(60L, 40L, 60L, 80L, 130L), listOf(180, 0, 180, 0, 240), "CAREFUL")
        "sos" -> TactileWaveform(listOf(220L, 70L, 220L, 70L, 220L), listOf(255, 0, 255, 0, 255), "SOS")
        else -> TactileWaveform(listOf(50L, 50L, 50L), listOf(150, 0, 150), "PING")
    }
}
