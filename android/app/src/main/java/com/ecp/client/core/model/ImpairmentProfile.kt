package com.ecp.client.core.model

enum class ImpairmentProfile(val id: String) {
    BLIND("blind"),
    DEAF("deaf"),
    MUTE("mute"),
    DEAF_MUTE("deaf_mute"),
    BLIND_MUTE("blind_mute"),
    BLIND_DEAF("blind_deaf");

    fun allowedModalities(): Set<OutputModality> = when (this) {
        BLIND, BLIND_MUTE -> setOf(OutputModality.TTS_AUDIO, OutputModality.HAPTIC_CODE)
        DEAF, DEAF_MUTE -> setOf(OutputModality.VISUAL_CAPTION, OutputModality.SIGN_AVATAR, OutputModality.HAPTIC_CODE)
        MUTE -> setOf(OutputModality.TTS_AUDIO, OutputModality.VISUAL_CAPTION)
        BLIND_DEAF -> setOf(OutputModality.HAPTIC_CODE)
    }
}

enum class OutputModality(val id: String) {
    TTS_AUDIO("tts_audio"),
    VISUAL_CAPTION("visual_caption"),
    SIGN_AVATAR("sign_avatar"),
    HAPTIC_CODE("haptic_code")
}
