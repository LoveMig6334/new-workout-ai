package ai.klaisen.client.audio

import ai.klaisen.client.net.AudioClip
import android.content.Context
import android.media.AudioAttributes
import android.media.MediaPlayer
import android.util.Log
import java.io.File
import kotlin.coroutines.resume
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withTimeoutOrNull

/**
 * Plays the coach's voice clips (downlink binary type 0x02) one at a time, in
 * arrival order — the server already paces them by duration, so the queue is
 * normally empty; if the phone falls behind, the oldest pending clip is
 * dropped (stale speech is worse than none, like the server's TTSWorker).
 */
class CoachVoice(private val context: Context, scope: CoroutineScope) {
    private val queue = Channel<AudioClip>(capacity = 3, onBufferOverflow = BufferOverflow.DROP_OLDEST)

    init {
        scope.launch(Dispatchers.IO) {
            for (clip in queue) play(clip)
        }
    }

    fun enqueue(clip: AudioClip) {
        queue.trySend(clip)
    }

    private suspend fun play(clip: AudioClip) {
        val file = File(context.cacheDir, "coach_${clip.header.seq}.wav")
        try {
            file.writeBytes(clip.data)
            // Never wedge the queue on a player that does not call back.
            withTimeoutOrNull(clip.header.durationMs + 3_000) {
                suspendCancellableCoroutine { cont ->
                    val mp = MediaPlayer()
                    fun done() {
                        runCatching { mp.release() }
                        if (cont.isActive) cont.resume(Unit)
                    }
                    try {
                        mp.setAudioAttributes(
                            AudioAttributes.Builder()
                                .setUsage(AudioAttributes.USAGE_MEDIA)
                                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                                .build(),
                        )
                        mp.setDataSource(file.path)
                        mp.setOnCompletionListener { done() }
                        mp.setOnErrorListener { _, what, extra ->
                            Log.w(TAG, "clip ${clip.header.seq} failed ($what/$extra)")
                            done()
                            true
                        }
                        mp.prepare()
                        mp.start()
                    } catch (e: Exception) {
                        Log.w(TAG, "clip ${clip.header.seq}: ${e.message}")
                        done()
                    }
                    cont.invokeOnCancellation { runCatching { mp.release() } }
                }
            }
        } finally {
            file.delete()
        }
    }

    companion object {
        private const val TAG = "KlaiSen/voice"
    }
}
