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

    @Test fun throttleHalvesA30FpsCameraAt15() {
        val t = FpsThrottle(15)
        val passed = (0 until 30).count { t.allow(it * 33L) }
        assertEquals(15, passed)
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
}
