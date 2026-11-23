package ai.klaisen.client.audio

import android.content.Context
import android.media.AudioAttributes
import android.media.MediaPlayer
import java.io.File
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Coach-voice auditions copied onto the phone for listening on its own speaker
 * (where the coach now talks). Dev tool: the clips are pushed with adb into
 * the app's external files dir, never bundled in the APK —
 *
 *     adb push voices/auditions/<name>.wav /sdcard/Android/data/ai.klaisen.client/files/auditions/
 *
 * An optional `order.txt` there (one clip name per line, best first) sets the
 * listening order; `current_coach.wav` is always listed first for comparison.
 */
object Auditions {
    const val DIR = "auditions"
    const val CURRENT = "current_coach.wav"
    const val RANKING = "order.txt"

    fun label(fileName: String): String {
        if (fileName == CURRENT) return "Current coach voice"
        val stem = fileName.removeSuffix(".wav")
        val m = Regex("^(.*)_take(\\d+)$").matchEntire(stem)
        return if (m != null) {
            "${m.groupValues[1].replace('_', ' ')} · take ${m.groupValues[2]}"
        } else {
            stem.replace('_', ' ')
        }
    }

    fun parseRanking(text: String): List<String> = text.lines()
        .map { it.trim().removeSuffix(".wav") }
        .filter { it.isNotEmpty() && !it.startsWith("#") }

    /** WAV files only: current first, then the ranking, then the rest alphabetically. */
    fun order(files: List<String>, ranking: List<String>): List<String> {
        val wavs = files.filter { it.endsWith(".wav") }.toSet()
        val head = listOfNotNull(CURRENT.takeIf { it in wavs })
        val ranked = ranking.map { "$it.wav" }.filter { it in wavs && it !in head }
        val rest = (wavs - head.toSet() - ranked.toSet()).sorted()
        return head + ranked + rest
    }

    fun dir(context: Context): File? = context.getExternalFilesDir(DIR)

    fun list(context: Context): List<File> {
        val dir = dir(context) ?: return emptyList()
        val names = dir.list()?.toList() ?: return emptyList()
        val ranking = File(dir, RANKING).takeIf { it.exists() }?.readText()?.let(::parseRanking).orEmpty()
        return order(names, ranking).map { File(dir, it) }
    }
}

/** One clip at a time; tapping another stops the current one. Main thread. */
class AuditionPlayer {
    private var player: MediaPlayer? = null
    private val _playing = MutableStateFlow<String?>(null)
    val playing: StateFlow<String?> = _playing.asStateFlow()

    fun toggle(file: File) {
        val wasPlaying = _playing.value == file.name
        stop()
        if (wasPlaying) return
        val mp = MediaPlayer()
        try {
            mp.setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build(),
            )
            mp.setDataSource(file.path)
            mp.setOnCompletionListener { stop() }
            mp.prepare()
            mp.start()
            player = mp
            _playing.value = file.name
        } catch (e: Exception) {
            runCatching { mp.release() }
        }
    }

    fun stop() {
        player?.let { runCatching { it.stop() }; runCatching { it.release() } }
        player = null
        _playing.value = null
    }
}
