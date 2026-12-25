package com.stormvr.app.vrroom

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import kotlin.random.Random

/** Som de chuva e trovoes gerado no aparelho, num ciclo de 20 s sincronizado com os raios. */
object StormSound {
    const val CYCLE_MS = 20000L
    val STRIKES = floatArrayOf(2f, 9.5f, 15f)          // segundos do ciclo em que cai um raio
    private const val RATE = 22050
    private var track: AudioTrack? = null
    private var loading = false
    @Volatile private var wanted = false

    @Synchronized fun play() {
        wanted = true
        val t = track
        if (t != null) {
            if (t.playState != AudioTrack.PLAYSTATE_PLAYING) t.play()
            return
        }
        if (loading) return
        loading = true
        Thread { build() }.start()
    }

    @Synchronized fun stop() {
        wanted = false
        track?.let { if (it.playState == AudioTrack.PLAYSTATE_PLAYING) it.pause() }
    }

    private fun build() {
        val n = (RATE * CYCLE_MS / 1000).toInt()
        val pcm = ShortArray(n)
        val r = Random(7)
        var soft = 0f
        var low = 0f
        for (i in 0 until n) {
            val white = r.nextFloat() * 2f - 1f
            soft += 0.35f * (white - soft)
            low = (low + 0.02f * (r.nextFloat() * 2f - 1f)) / 1.02f
            var v = soft * 0.045f           // chuva baixa, para nao cobrir o video
            val sec = i.toFloat() / RATE
            for (s in STRIKES) {
                val d = sec - s - 0.5f                  // o trovao chega um pouco depois do clarao
                if (d > 0f && d < 4f) {
                    val env = minOf(d / 0.08f, 1f) * (1f - d / 4f) * (1f - d / 4f)
                    v += low * env * 3f
                }
            }
            pcm[i] = (v.coerceIn(-1f, 1f) * 30000f).toInt().toShort()
        }
        try {
            val t = AudioTrack.Builder()
                .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_GAME)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION).build())
                .setAudioFormat(AudioFormat.Builder().setSampleRate(RATE).setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
                .setTransferMode(AudioTrack.MODE_STATIC).setBufferSizeInBytes(n * 2).build()
            t.write(pcm, 0, n)
            t.setLoopPoints(0, n, -1)
            t.playbackHeadPosition = ((android.os.SystemClock.elapsedRealtime() % CYCLE_MS) * RATE / 1000).toInt()
            synchronized(this) { track = t; loading = false; if (wanted) t.play() }
        } catch (_: Exception) {
            synchronized(this) { loading = false }
        }
    }
}
