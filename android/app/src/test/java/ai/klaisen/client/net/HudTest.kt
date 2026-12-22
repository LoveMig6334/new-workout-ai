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
        // the finished side's advice must not stay up while switching sides
        assertNull(Hud.from(running.copy(phase = "transition", coachText = "เอียงซ้ายอีกนิดนะคะ")).coachText)
        assertNull(Hud.from(running.copy(phase = "countdown", coachText = "เอียงซ้ายอีกนิดนะคะ")).coachText)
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
        assertEquals("จับท่าเริ่มต้นไม่ได้ ใช้ค่ามาตรฐานแทนนะคะ", cueFor(EventMessage(kind = "calibration_failed", message = "x")))
        assertEquals("จับท่าเริ่มต้นได้แล้วค่ะ", cueFor(EventMessage(kind = "calibrated", message = "x")))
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

    // ── neck guide accuracy: green on the line, yellow in tolerance, red out ─

    private fun guide(level: String?, err: Double? = null, target: Double? = -35.0, inTarget: Boolean = false) = Guide(
        origin = listOf(0.5, 0.4), tip = listOf(0.4, 0.25), lo = listOf(0.42, 0.24), hi = listOf(0.38, 0.27),
        level = level, errorDeg = err, targetDeg = target, toleranceDeg = 10.0, inTarget = inTarget,
    )

    @Test fun guideLevelFollowsTheServerGrade() {
        assertEquals(GuideLevel.GOOD, GuideLevel.of(guide("good")))
        assertEquals(GuideLevel.NEAR, GuideLevel.of(guide("near")))
        assertEquals(GuideLevel.OFF, GuideLevel.of(guide("off", inTarget = true)))
        // an older server without `level`: in-target or not
        assertEquals(GuideLevel.GOOD, GuideLevel.of(guide(null, inTarget = true)))
        assertEquals(GuideLevel.OFF, GuideLevel.of(guide(null)))
        assertEquals(GuideLevel.OFF, GuideLevel.of(guide("weird")))
        assertEquals(GuideLevel.NEUTRAL, GuideLevel.of(guide("neutral", inTarget = true)))
    }

    @Test fun guideHintSaysWhichWayAndHowFar() {
        // left stretch, target −35°: measured −28° is 7° short; −41° is 6° past
        assertEquals("เอียงอีก 7°", GuideLevel.hint(guide("near", err = 7.0)))
        assertEquals("ผ่อนกลับ 6°", GuideLevel.hint(guide("near", err = -6.0)))
        assertEquals("เอียงอีก 18°", GuideLevel.hint(guide("off", err = 18.0)))
        // right stretch, target +35°: measured +22° is 13° short
        assertEquals("เอียงอีก 13°", GuideLevel.hint(guide("off", err = -13.0, target = 35.0)))
        assertEquals("ผ่อนกลับ 12°", GuideLevel.hint(guide("off", err = 12.0, target = 35.0)))
        assertEquals("ตรงเป้า", GuideLevel.hint(guide("good", err = 3.0)))
        assertNull(GuideLevel.hint(guide("off")))
        assertNull(GuideLevel.hint(guide("neutral", err = 20.0))) // countdown: no verdict
        assertNull(GuideLevel.hint(guide("near", err = 7.0, target = null)))
    }

    // ── coach language: the server's choice drives every word on screen ────

    @Test fun englishHudFollowsTheServerLanguage() {
        val en = running.copy(language = "en")
        val hold = Hud.from(en.copy(phase = "hold", setIndex = 1, side = "right", measuredDeg = 30.0, targetDeg = 35.0))
        assertEquals(Lang.EN, hold.lang)
        assertTrue(hold.canSwitchLang)
        assertEquals("Hold", hold.phaseLabel)
        assertEquals("Set 2/4 · right", hold.setLabel)
        assertEquals("30° · target 35°", hold.angleLabel)
        assertEquals("⏸ Pause", hold.control!!.label(hold.lang.text))
        assertEquals("Set 1/4 · next: right", Hud.from(en.copy(phase = "transition", nextSide = "right")).setLabel)
        assertEquals("Ready — press ▶", Hud.from(StateMessage(status = "ready", language = "en")).phaseLabel)
        assertEquals("Ease back 6°", GuideLevel.hint(guide("near", err = -6.0), EnglishText))
        assertEquals("Tilt 7° more", GuideLevel.hint(guide("near", err = 7.0), EnglishText))
        assertEquals("Starting pose captured", cueFor(EventMessage(kind = "calibrated"), EnglishText))
    }

    @Test fun lastKnownLanguageIsUsedUntilTheServerReports() {
        assertEquals("Waiting for connection…", Hud.from(null, Lang.EN).phaseLabel)
        assertEquals(Lang.TH, Hud.from(StateMessage(status = "ready", language = "th"), Lang.EN).lang)
        // an older server sends no language: keep the text, hide the switch
        val old = Hud.from(StateMessage(status = "ready"), Lang.EN)
        assertEquals(Lang.EN, old.lang)
        assertFalse(old.canSwitchLang)
        assertNull(Lang.of("fr"))
    }

    @Test fun bothLanguagesCoverEveryPhaseAndHaveNoThaiInEnglish() {
        assertEquals(ThaiText.phases.keys, EnglishText.phases.keys)
        assertEquals(ThaiText.sides.keys, EnglishText.sides.keys)
        assertTrue(EnglishText.phases.values.none { v -> v.any { it in '\u0E00'..'\u0E7F' } })
    }
}
