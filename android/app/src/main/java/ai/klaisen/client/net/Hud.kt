package ai.klaisen.client.net

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.roundToInt
import kotlin.math.sign

/** The one transport button, with the dashboard's rules (`webui/components/timeline.py`). */
enum class HudControl(val action: ControlAction) {
    START(ControlAction.START),
    PAUSE(ControlAction.PAUSE),
    RESUME(ControlAction.RESUME);

    fun label(t: HudText): String = when (this) {
        START -> t.start
        PAUSE -> t.pause
        RESUME -> t.resume
    }
}

enum class HudTone { NEUTRAL, GOOD, OFF }

/**
 * Accuracy of the neck-stretch pose against the guide, graded by the server on
 * its smoothstep scoring curve (rig.py `guide_bands`): GOOD = inside the dead
 * zone, scoring x1.0 (green), NEAR = still scoring >= x0.5 (yellow), OFF = below
 * x0.5 or unmeasured (red), NEUTRAL = not graded (the countdown: drawn white,
 * no hint).
 * The server grades it; an older server without `level` falls back to its
 * in-target flag.
 */
enum class GuideLevel {
    GOOD, NEAR, OFF, NEUTRAL;

    companion object {
        fun of(g: Guide): GuideLevel = when (g.level) {
            "good" -> GOOD
            "near" -> NEAR
            "off" -> OFF
            "neutral" -> NEUTRAL
            else -> if (g.inTarget) GOOD else OFF
        }

        /**
         * How far the head is from the line: "ตรงเป้า" on it, else "เอียงอีก N°"
         * (short of the target) or "ผ่อนกลับ N°" (tilted past it). Null on an
         * ungraded guide or with no measurement.
         */
        fun hint(g: Guide, t: HudText = ThaiText): String? {
            if (of(g) == NEUTRAL) return null
            val err = g.errorDeg ?: return null
            val target = g.targetDeg ?: return null
            val deg = abs(err).roundToInt()
            if (of(g) == GOOD || deg == 0) return t.onTarget
            // error = measured − target, and the target's sign is the tilt direction.
            return if (err * sign(target) > 0) t.easeBack(deg) else t.tiltMore(deg)
        }
    }
}

data class HudSummary(val setScores: List<Int>, val average: Int, val text: String?)

/**
 * What the phone HUD shows, derived from the latest downlink `state` — a pure
 * function so the whole HUD logic is JVM-tested and the Compose layer only lays
 * it out. Both the dashboard and the phone read the same engine snapshot, so
 * whichever one pressed ▶/⏸, both show the same thing.
 */
data class Hud(
    val phaseLabel: String,
    val setLabel: String? = null,
    val bigCountdown: Int? = null,
    val progress: Float? = null,
    val progressLabel: String? = null,
    val tone: HudTone = HudTone.NEUTRAL,
    val score: Int? = null,
    val angleLabel: String? = null,
    val rotateBanner: Boolean = false,
    val coachText: String? = null,
    val summary: HudSummary? = null,
    val paused: Boolean = false,
    val control: HudControl? = null,
    val lang: Lang = Lang.TH,
    /** False on an older server that cannot switch the coach's language. */
    val canSwitchLang: Boolean = false,
) {
    companion object {
        private val SET_PHASES = setOf("countdown", "hold", "transition")
        private val VIEW_PHASES = setOf("positioning", "hold")

        /** `fallback` is the last known language, used until the server says. */
        fun from(s: StateMessage?, fallback: Lang = Lang.TH): Hud {
            val lang = Lang.of(s?.language) ?: fallback
            val t = lang.text
            if (s == null) return Hud(phaseLabel = t.waitingForLink, lang = lang)
            val running = s.status == "running"
            val holding = running && s.phase == "hold"
            return Hud(
                lang = lang,
                canSwitchLang = Lang.of(s.language) != null,
                phaseLabel = phaseLabel(s, t),
                setLabel = if (running) setLabel(s, t) else null,
                bigCountdown = s.countdown.takeIf { running && s.phase == "countdown" && it > 0 },
                progress = progress(s, running),
                progressLabel = progressLabel(s, running),
                tone = when {
                    !holding || s.paused -> HudTone.NEUTRAL
                    s.inTarget -> HudTone.GOOD
                    else -> HudTone.OFF
                },
                score = s.liveScore.takeIf { holding },
                angleLabel = if (holding) angleLabel(s, t) else null,
                rotateBanner = running && s.phase in VIEW_PHASES && !s.viewOk,
                // Only while holding: the last line is about the side just finished.
                coachText = s.coachText.trim().ifEmpty { null }?.takeIf { holding },
                summary = summary(s),
                paused = running && s.paused,
                control = when {
                    s.status == "ready" -> HudControl.START
                    running -> if (s.paused) HudControl.RESUME else HudControl.PAUSE
                    else -> null
                },
            )
        }

        private fun phaseLabel(s: StateMessage, t: HudText) = when (s.status) {
            "idle", "loading" -> t.loading
            "ready" -> t.ready
            "finished" -> t.finished
            "error" -> t.error(s.error ?: t.unknownCause)
            else -> t.phases[s.phase] ?: s.phase
        }

        private fun setLabel(s: StateMessage, t: HudText): String? {
            if (s.setsTotal <= 0 || s.phase !in SET_PHASES) return null
            val head = "${t.set(s.setIndex + 1)}/${s.setsTotal}"
            val side = if (s.phase == "transition" && s.nextSide != null) {
                t.next(t.sides[s.nextSide] ?: s.nextSide)
            } else {
                s.side?.let { t.sides[it] ?: it }
            }
            return if (side == null) head else "$head · $side"
        }

        private fun holdParts(s: StateMessage): Pair<Double, Double>? {
            val elapsed = s.holdElapsedS ?: return null
            val remaining = s.holdRemainingS ?: return null
            return if (elapsed + remaining > 0) elapsed to remaining else null
        }

        private fun progress(s: StateMessage, running: Boolean): Float? = when {
            !running -> null
            s.phase == "hold" -> holdParts(s)?.let { (e, r) -> (e / (e + r)).toFloat().coerceIn(0f, 1f) }
            s.phase == "positioning" -> s.positionProgress?.toFloat()?.coerceIn(0f, 1f)
            else -> null
        }

        private fun progressLabel(s: StateMessage, running: Boolean): String? = when {
            !running -> null
            s.phase == "hold" -> holdParts(s)?.let { (_, r) -> ceil(r - 1e-9).toInt().coerceAtLeast(0).toString() }
            s.phase == "positioning" -> s.positionProgress?.let { "${(it * 100).roundToInt()}%" }
            else -> null
        }

        private fun angleLabel(s: StateMessage, t: HudText): String? {
            val target = s.targetDeg ?: return null
            val measured = s.measuredDeg?.let { "${it.roundToInt()}°" } ?: "—"
            val tol = s.toleranceDeg?.let { " ±${it.roundToInt()}°" } ?: ""
            return "$measured · ${t.target(target.roundToInt())}$tol"
        }

        private fun summary(s: StateMessage): HudSummary? {
            val over = s.status == "finished" || s.phase == "summary" || s.phase == "done"
            if (!over || s.setScores.isEmpty()) return null
            return HudSummary(
                setScores = s.setScores,
                average = s.setScores.average().roundToInt(),
                text = s.summaryText.trim().ifEmpty { null },
            )
        }
    }
}

/** A short toast for the forwarded engine events worth a glance; null = no toast. */
fun cueFor(e: EventMessage, t: HudText = ThaiText): String? = when (e.kind) {
    "set_complete" -> e.message.trim().ifEmpty { null } // written by the engine, in its language
    "calibrated" -> t.calibrated
    "calibration_failed" -> t.calibrationFailed
    else -> null
}

/**
 * Glass-to-score latency (plan 4.3): each `state` echoes the uplink header's
 * `capture_ts_us` of the frame the engine last read, so `now - capture_ts` on
 * the PHONE's clock is camera-to-HUD time with no clock sync. CameraX stamps
 * frames on either the REALTIME or the UPTIME clock depending on the HAL, so
 * both are passed and whichever gives a plausible delta is used. A timestamp is
 * counted once — the first state that carries it.
 */
class GlassToScore(private val window: Int = 30, private val maxMs: Long = 5_000) {
    private val samples = ArrayDeque<Long>()
    private var lastTs: Long? = null

    @Synchronized fun onState(captureTsUs: Long?, realtimeUs: Long, uptimeUs: Long) {
        if (captureTsUs == null || captureTsUs == lastTs) return
        val ms = listOf(realtimeUs - captureTsUs, uptimeUs - captureTsUs)
            .map { it / 1000 }
            .firstOrNull { it in 0..maxMs } ?: return
        lastTs = captureTsUs
        samples.addLast(ms)
        while (samples.size > window) samples.removeFirst()
    }

    @Synchronized fun p50Ms(): Long? {
        if (samples.isEmpty()) return null
        val sorted = samples.sorted()
        return sorted[sorted.size / 2]
    }

    @Synchronized fun reset() {
        samples.clear()
        lastTs = null
    }
}
