package ai.klaisen.client.net

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class LinkLogicTest {
    @Test fun gateSkipsInsteadOfQueueing() {
        val gate = SendGate(maxInFlight = 2)
        assertTrue(gate.tryAcquire(1, now = 0))
        assertTrue(gate.tryAcquire(2, now = 10))
        assertFalse(gate.tryAcquire(3, now = 20)) // link busy -> skip frame 3
        assertEquals(15L, gate.ack(1, now = 15))
        assertTrue(gate.tryAcquire(4, now = 30))
        assertNull(gate.ack(3, now = 31)) // never sent
    }

    @Test fun lostAcksExpireSoTheStreamCannotStall() {
        val gate = SendGate(maxInFlight = 1, ackTimeoutMs = 2000)
        assertTrue(gate.tryAcquire(1, now = 0))
        assertFalse(gate.tryAcquire(2, now = 1000))
        assertTrue(gate.tryAcquire(3, now = 2500)) // seq 1 expired
        assertNull(gate.ack(1, now = 2600))
    }

    @Test fun releaseFreesAFailedSend() {
        val gate = SendGate(maxInFlight = 1)
        assertTrue(gate.tryAcquire(1, 0))
        gate.release(1)
        assertTrue(gate.tryAcquire(2, 1))
    }

    @Test fun backoffDoublesToTheCapAndResets() {
        val b = Backoff(initialMs = 500, maxMs = 8000)
        assertEquals(listOf(500L, 1000, 2000, 4000, 8000, 8000), List(6) { b.next() })
        b.reset()
        assertEquals(500L, b.next())
    }

    @Test fun throttlePassesAJitteryCameraAtTheCap() {
        val t = FpsThrottle(30)
        // 30 fps camera with +-3 ms jitter: every frame passes
        val times = listOf(0L, 31, 67, 98, 134, 166, 200)
        assertTrue(times.all { t.allow(it) })
    }

    @Test fun throttlePassesABurstyCameraAtTheCap() {
        // HyperOS delivers analysis frames unevenly (avg ~30 fps, gaps 10..57 ms):
        // a min-gap rule dropped ~10 % of them; the cap is on the AVERAGE rate.
        val t = FpsThrottle(30)
        var now = 0L
        var passed = 0
        repeat(60) { i ->
            now += if (i % 2 == 0) 10L else 57L
            if (t.allow(now)) passed++
        }
        assertEquals(60, passed)
    }

    @Test fun throttleStillCapsAFastCamera() {
        val t = FpsThrottle(30)
        val passed = (0 until 120).count { t.allow(it * 1000L / 60) } // 60 fps for 2 s
        assertTrue("passed=$passed", passed in 59..63) // 30 fps x 2 s + the burst allowance
    }

    @Test fun throttleHalvesA30FpsCameraAt15() {
        val t = FpsThrottle(15)
        val passed = (0 until 30).count { t.allow(it * 33L) }
        assertTrue("passed=$passed", passed in 15..16) // + the burst allowance
    }

    @Test fun closePolicy() {
        assertTrue(ClosePolicy.decide(null, null, 401) is CloseDecision.Fail)
        assertTrue(ClosePolicy.decide(null, null, 404) is CloseDecision.Fail)
        assertTrue(ClosePolicy.decide(4409, "replaced", null) is CloseDecision.Fail)
        val proto = ClosePolicy.decide(4400, "bad magic", null) as CloseDecision.Fail
        assertTrue("bad magic" in proto.message)
        assertEquals(CloseDecision.Retry, ClosePolicy.decide(1001, "going away", null))
        assertEquals(CloseDecision.Retry, ClosePolicy.decide(null, "timeout", null))
    }

    @Test fun statsWindow() {
        val s = LinkStats(windowMs = 1000)
        repeat(30) { s.onSent(now = it * 33L, bytes = 10_000) }
        assertEquals(30.0, s.fps(now = 990), 0.01)
        assertEquals(2.4, s.mbps(now = 990), 0.01)
        assertEquals(0.0, s.fps(now = 3000), 0.01)
        listOf(5L, 50, 7, 6, 8).forEach(s::onAck)
        assertEquals(7L, s.rttMedianMs())
    }

    @Test fun pairingUrlParsesTheDashboardQr() {
        val token = "ab".repeat(16)
        val p = PairingUrl.parse("ws://192.168.0.106:8765/v1/stream?token=$token").getOrThrow()
        assertEquals("192.168.0.106", p.host)
        assertEquals(8765, p.port)
        assertEquals(token, p.token)
        assertFalse(p.isUsb)
        val usb = p.viaUsb()
        assertTrue(usb.isUsb)
        assertEquals("ws://127.0.0.1:8765/v1/stream?token=$token", usb.toString())
    }

    @Test fun pairingUrlRejectsJunk() {
        val token = "ab".repeat(16)
        listOf(
            "http://192.168.0.106:8765/v1/stream?token=$token",
            "ws://192.168.0.106:8765/other?token=$token",
            "ws://192.168.0.106:8765/v1/stream?token=short",
            "ws://192.168.0.106:8765/v1/stream",
            "not a url",
        ).forEach { assertTrue(it, PairingUrl.parse(it).isFailure) }
    }

    @Test fun encodeTimingsAverageAndResetPerWindow() {
        val t = EncodeTimings()
        repeat(4) { t.onSeen() }
        t.onEncoded(packNs = 4_000_000, jpegNs = 20_000_000)
        t.onEncoded(packNs = 6_000_000, jpegNs = 30_000_000)
        val w = t.drain(windowMs = 2000)
        assertEquals(2.0, w.cameraFps, 1e-9) // 4 frames seen in 2 s
        assertEquals(2, w.encoded)
        assertEquals(5.0, w.packMs, 1e-9)
        assertEquals(25.0, w.jpegMs, 1e-9)
        val empty = t.drain(windowMs = 1000)
        assertEquals(0, empty.encoded)
        assertEquals(0.0, empty.packMs, 1e-9)
    }

    @Test fun statsLineFormatsLinkAndEncodeNumbers() {
        val link = LinkState(LinkStatus.STREAMING, fps = 29.84, mbps = 5.42, rttMs = 6, skipped = 3, sent = 1790)
        val w = EncodeTimings.Window(cameraFps = 30.04, encoded = 150, packMs = 3.26, jpegMs = 7.24)
        assertEquals(
            "fps=29.8 mbps=5.4 rtt=6 skipped=3 sent=1790 cam_fps=30.0 pack_ms=3.3 jpeg_ms=7.2 size=960x540 rot=90",
            statsLine(link, w, width = 960, height = 540, rotation = 90),
        )
        assertEquals(
            "fps=0.0 mbps=0.0 rtt=- skipped=0 sent=0 cam_fps=0.0 pack_ms=0.0 jpeg_ms=0.0 size=0x0 rot=0",
            statsLine(LinkState(), EncodeTimings.Window(0.0, 0, 0.0, 0.0), 0, 0, 0),
        )
    }
}
