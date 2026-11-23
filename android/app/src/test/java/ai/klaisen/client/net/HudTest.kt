package ai.klaisen.client.net

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class HudTest {
    private val running = StateMessage(status = "running", setsTotal = 4, viewOk = true)

    // ── ▶ / ⏸ — same rules as the dashboard's timeline transport ───────────

    @Test fun startOnlyWhenTheEngineIsReady() {
        assertEquals(HudControl.START, Hud.from(StateMessage(status = "ready", phase = "setup")).control)
        assertNull(Hud.from(StateMessage(status = "loading")).control)
        assertNull(Hud.from(StateMessage(status = "finished", phase = "done")).control)
        assertNull(Hud.from(StateMessage(status = "error")).control)
        assertNull(Hud.from(null).control)
    }

    @Test fun pauseAndResumeWhileRunning() {
        assertEquals(HudControl.PAUSE, Hud.from(running.copy(phase = "hold")).control)
        assertEquals(HudControl.RESUME, Hud.from(running.copy(phase = "hold", paused = true)).control)
        assertEquals(ControlAction.START, HudControl.START.action)
        assertEquals(ControlAction.PAUSE, HudControl.PAUSE.action)
        assertEquals(ControlAction.RESUME, HudControl.RESUME.action)
    }

    // ── phase / set line ───────────────────────────────────────────────────

    @Test fun setLineNamesSetAndSideInThai() {
        val hud = Hud.from(running.copy(phase = "hold", setIndex = 1, side = "right"))
        assertEquals("ค้างไว้", hud.phaseLabel)
        assertEquals("เซ็ต 2/4 · ขวา", hud.setLabel)
        assertEquals("เซ็ต 1/4 · ซ้าย", Hud.from(running.copy(phase = "countdown", side = "left")).setLabel)
        assertNull(Hud.from(StateMessage(status = "ready", phase = "setup")).setLabel)
    }

    @Test fun transitionAnnouncesTheNextSide() {
        val hud = Hud.from(running.copy(phase = "transition", setIndex = 0, side = "left", nextSide = "right"))
        assertEquals("เซ็ต 1/4 · ถัดไป ขวา", hud.setLabel)
    }

    @Test fun statusLabelsBeforeTheRoutine() {
        assertEquals("กำลังโหลดโมเดล…", Hud.from(StateMessage(status = "loading")).phaseLabel)
        assertEquals("พร้อมเริ่ม — กด ▶", Hud.from(StateMessage(status = "ready", phase = "setup")).phaseLabel)
        assertEquals("รอการเชื่อมต่อ…", Hud.from(null).phaseLabel)
        assertEquals("ผิดพลาด: no camera", Hud.from(StateMessage(status = "error", error = "no camera")).phaseLabel)
    }

    // ── countdown / progress ───────────────────────────────────────────────

    @Test fun bigCountdownOnlyDuringCountdown() {
        assertEquals(2, Hud.from(running.copy(phase = "countdown", countdown = 2)).bigCountdown)
        assertNull(Hud.from(running.copy(phase = "hold", countdown = 2)).bigCountdown)
        assertNull(Hud.from(running.copy(phase = "countdown", countdown = 0)).bigCountdown)
    }

    @Test fun holdProgressIsElapsedOverTotal() {
        val hud = Hud.from(running.copy(phase = "hold", holdElapsedS = 5.0, holdRemainingS = 20.0))
        assertEquals(0.2f, hud.progress!!, 1e-6f)
        assertEquals("20", hud.progressLabel)
        assertEquals(1f, Hud.from(running.copy(phase = "hold", holdElapsedS = 25.0, holdRemainingS = 0.0)).progress!!, 1e-6f)
        assertEquals("1", Hud.from(running.copy(phase = "hold", holdElapsedS = 24.2, holdRemainingS = 0.8)).progressLabel)
    }

    @Test fun positioningProgressUsesTheCalibrationWindow() {
        val hud = Hud.from(running.copy(phase = "positioning", positionProgress = 0.5))
        assertEquals(0.5f, hud.progress!!, 1e-6f)
        assertEquals("50%", hud.progressLabel)
        assertNull(Hud.from(running.copy(phase = "transition")).progress)
    }

    // ── form ────────────────────────────────────────────────────────────────

    @Test fun toneFollowsInTargetOnlyWhileHolding() {
        assertEquals(HudTone.GOOD, Hud.from(running.copy(phase = "hold", inTarget = true)).tone)
        assertEquals(HudTone.OFF, Hud.from(running.copy(phase = "hold", inTarget = false)).tone)
        assertEquals(HudTone.NEUTRAL, Hud.from(running.copy(phase = "countdown", inTarget = true)).tone)
        assertEquals(HudTone.NEUTRAL, Hud.from(running.copy(phase = "hold", inTarget = true, paused = true)).tone)
    }

    @Test fun angleLineShowsMeasuredAgainstTarget() {
        val hud = Hud.from(
            running.copy(phase = "hold", measuredDeg = -31.6, targetDeg = -35.0, toleranceDeg = 8.0, liveScore = 72),
        )
        assertEquals("-32° · เป้า -35° ±8°", hud.angleLabel)
        assertEquals(72, hud.score)
        assertEquals("— · เป้า -35° ±8°", Hud.from(running.copy(phase = "hold", targetDeg = -35.0, toleranceDeg = 8.0)).angleLabel)
        assertNull(Hud.from(running.copy(phase = "hold")).angleLabel)
        assertNull(Hud.from(running.copy(phase = "countdown", liveScore = 72)).score)
    }

    @Test fun rotateBannerWhenTheViewIsInvalidDuringTheRoutine() {
        assertTrue(Hud.from(running.copy(phase = "hold", viewOk = false)).rotateBanner)
        assertTrue(Hud.from(running.copy(phase = "positioning", viewOk = false)).rotateBanner)
        assertFalse(Hud.from(running.copy(phase = "hold", viewOk = true)).rotateBanner)
        assertFalse(Hud.from(running.copy(phase = "transition", viewOk = false)).rotateBanner)
        assertFalse(Hud.from(StateMessage(status = "ready", phase = "setup")).rotateBanner)
    }

    @Test fun coachTextAndSummary() {
        assertEquals("ดีมากค่ะ", Hud.from(running.copy(phase = "hold", coachText = " ดีมากค่ะ ")).coachText)
        assertNull(Hud.from(running.copy(phase = "hold", coachText = "  ")).coachText)
        // stale text from a previous run is not shown before ▶ / after the end
        assertNull(Hud.from(StateMessage(status = "ready", phase = "setup", coachText = "เก่า")).coachText)
        assertNull(Hud.from(StateMessage(status = "finished", phase = "done", coachText = "เก่า")).coachText)
        val done = Hud.from(
            StateMessage(status = "finished", phase = "done", setScores = listOf(80, 75, 90, 85), summaryText = "เยี่ยม"),
        )
        assertEquals(listOf(80, 75, 90, 85), done.summary!!.setScores)
        assertEquals(83, done.summary.average)
        assertEquals("เยี่ยม", done.summary.text)
        assertNull(Hud.from(running.copy(phase = "hold", setScores = listOf(80))).summary)
    }

    @Test fun pausedFlag() {
        assertTrue(Hud.from(running.copy(phase = "hold", paused = true)).paused)
        assertFalse(Hud.from(StateMessage(status = "ready", paused = true)).paused)
    }

    // ── cue toasts from forwarded events ───────────────────────────────────

    @Test fun cueOnlyForUserFacingEvents() {
        assertEquals("เซ็ตที่ 1 ได้ 82/100", cueFor(EventMessage(kind = "set_complete", message = "เซ็ตที่ 1 ได้ 82/100")))
        assertEquals("ปรับเทียบไม่สำเร็จ — ใช้มุมสัมบูรณ์", cueFor(EventMessage(kind = "calibration_failed", message = "x")))
        assertEquals("ปรับเทียบท่าตั้งต้นแล้ว", cueFor(EventMessage(kind = "calibrated", message = "x")))
        assertNull(cueFor(EventMessage(kind = "countdown", message = "3")))
        assertNull(cueFor(EventMessage(kind = "phase_change", message = "hold")))
        assertNull(cueFor(EventMessage(kind = "set_complete", message = " ")))
    }

    // ── glass-to-score latency (phase 4.3) ─────────────────────────────────

    @Test fun latencyPicksTheClockTheCameraUses() {
        val l = GlassToScore()
        // Camera timestamps on the REALTIME clock (most phones).
        l.onState(captureTsUs = 1_000_000_000, realtimeUs = 1_000_090_000, uptimeUs = 400_000_000)
        assertEquals(90L, l.p50Ms())
        // Camera on the UPTIME clock: realtime is way off, uptime fits.
        val u = GlassToScore()
        u.onState(captureTsUs = 400_000_000, realtimeUs = 1_000_000_000, uptimeUs = 400_120_000)
        assertEquals(120L, u.p50Ms())
    }

    @Test fun latencyIsTheMedianOfRecentSamplesAndIgnoresJunk() {
        val l = GlassToScore(window = 5)
        listOf(100L, 80, 120, 90, 300, 110).forEachIndexed { i, ms -> l.onState(i.toLong(), i + ms * 1000, -1) }
        assertEquals(110L, l.p50Ms()) // last 5: 80 120 90 300 110
        l.onState(null, 50_000_000, 0) // no timestamp yet
        l.onState(10_000_000, 0, 0) // timestamp from the future on both clocks
        assertEquals(110L, l.p50Ms())
        assertNull(GlassToScore().p50Ms())
    }

    @Test fun repeatedTimestampIsCountedOnce() {
        val l = GlassToScore()
        l.onState(1_000, 101_000, 0)
        l.onState(1_000, 400_000, 0) // same frame echoed again in a later state
        assertEquals(100L, l.p50Ms())
    }
}
