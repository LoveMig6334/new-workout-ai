package ai.klaisen.client.net

import kotlin.math.ceil
import kotlin.math.roundToInt

/** The one transport button, with the dashboard's rules (`webui/components/timeline.py`). */
enum class HudControl(val action: ControlAction, val label: String) {
    START(ControlAction.START, "▶ เริ่ม"),
    PAUSE(ControlAction.PAUSE, "⏸ พัก"),
    RESUME(ControlAction.RESUME, "▶ ต่อ"),
}

enum class HudTone { NEUTRAL, GOOD, OFF }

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
) {
    companion object {
        private val PHASES = mapOf(
            "setup" to "รอเริ่ม…",
            "positioning" to "จัดท่าให้พร้อม",
            "countdown" to "เตรียมตัว",
            "hold" to "ค้างไว้",
            "transition" to "พัก · เปลี่ยนข้าง",
            "summary" to "สรุปผล",
            "done" to "เสร็จแล้ว",
        )
        private val SIDES = mapOf("left" to "ซ้าย", "right" to "ขวา")
        private val SET_PHASES = setOf("countdown", "hold", "transition")
        private val VIEW_PHASES = setOf("positioning", "hold")

        fun from(s: StateMessage?): Hud {
            if (s == null) return Hud(phaseLabel = "รอการเชื่อมต่อ…")
            val running = s.status == "running"
            val holding = running && s.phase == "hold"
            return Hud(
                phaseLabel = phaseLabel(s),
                setLabel = if (running) setLabel(s) else null,
                bigCountdown = s.countdown.takeIf { running && s.phase == "countdown" && it > 0 },
                progress = progress(s, running),
                progressLabel = progressLabel(s, running),
                tone = when {
                    !holding || s.paused -> HudTone.NEUTRAL
                    s.inTarget -> HudTone.GOOD
                    else -> HudTone.OFF
                },
                score = s.liveScore.takeIf { holding },
                angleLabel = if (holding) angleLabel(s) else null,
                rotateBanner = running && s.phase in VIEW_PHASES && !s.viewOk,
                coachText = s.coachText.trim().ifEmpty { null }?.takeIf { running },
                summary = summary(s),
                paused = running && s.paused,
                control = when {
                    s.status == "ready" -> HudControl.START
                    running -> if (s.paused) HudControl.RESUME else HudControl.PAUSE
                    else -> null
                },
            )
        }

        private fun phaseLabel(s: StateMessage) = when (s.status) {
            "idle", "loading" -> "กำลังโหลดโมเดล…"
            "ready" -> "พร้อมเริ่ม — กด ▶"
            "finished" -> "เสร็จแล้ว"
            "error" -> "ผิดพลาด: ${s.error ?: "ไม่ทราบสาเหตุ"}"
            else -> PHASES[s.phase] ?: s.phase
        }

        private fun setLabel(s: StateMessage): String? {
            if (s.setsTotal <= 0 || s.phase !in SET_PHASES) return null
            val head = "เซ็ต ${s.setIndex + 1}/${s.setsTotal}"
            val side = if (s.phase == "transition" && s.nextSide != null) {
                "ถัดไป ${SIDES[s.nextSide] ?: s.nextSide}"
            } else {
                s.side?.let { SIDES[it] ?: it }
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

        private fun angleLabel(s: StateMessage): String? {
            val target = s.targetDeg ?: return null
            val measured = s.measuredDeg?.let { "${it.roundToInt()}°" } ?: "—"
            val tol = s.toleranceDeg?.let { " ±${it.roundToInt()}°" } ?: ""
            return "$measured · เป้า ${target.roundToInt()}°$tol"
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
fun cueFor(e: EventMessage): String? = when (e.kind) {
    "set_complete" -> e.message.trim().ifEmpty { null } // engine writes "เซ็ตที่ N ได้ X/100"
    "calibrated" -> "ปรับเทียบท่าตั้งต้นแล้ว"
    "calibration_failed" -> "ปรับเทียบไม่สำเร็จ — ใช้มุมสัมบูรณ์"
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
