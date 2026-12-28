package com.ecp.client

import com.ecp.client.core.model.ImpairmentProfile
import com.ecp.client.haptics.TactileCodec
import com.ecp.client.vision.kinematics.OneEuroFilter
import org.json.JSONObject
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class ParityVerificationTest {
    private fun loadVectors(): JSONObject {
        val stream = javaClass.classLoader!!.getResourceAsStream("parity_vectors.json")!!
        return JSONObject(stream.bufferedReader().readText())
    }

    @Test
    fun `six-profile modality guards match Python reference`() {
        val root = loadVectors().getJSONObject("profiles")
        for (prof in ImpairmentProfile.entries) {
            val expected = (0 until root.getJSONArray(prof.id).length())
                .map { root.getJSONArray(prof.id).getString(it) }
                .toSet()
            val actual = prof.allowedModalities().map { it.id }.toSet()
            assertEquals(expected, actual, "Mismatch for profile ${prof.id}")
        }
    }

    @Test
    fun `one-euro filter matches Python golden sequence`() {
        val arr = loadVectors().getJSONArray("one_euro")
        val filter = OneEuroFilter(minCutoff = 1.2, beta = 0.05, dCutoff = 1.0)
        for (i in 0 until arr.length()) {
            val item = arr.getJSONObject(i)
            val actual = filter.filter(item.getDouble("x"), item.getDouble("t"))
            assertEquals(item.getDouble("filtered"), actual, 1e-6)
        }
    }

    @Test
    fun `tactile codec waveforms match Python golden vectors`() {
        val spatial = loadVectors().getJSONArray("spatial_haptics")
        for (i in 0 until spatial.length()) {
            val item = spatial.getJSONObject(i)
            val wf = TactileCodec.encodeSpatialHazard(
                item.getInt("clock_hour"),
                item.getDouble("collision_prob")
            )
            assertEquals(item.getString("code_label"), wf.codeLabel)
        }
    }
}
