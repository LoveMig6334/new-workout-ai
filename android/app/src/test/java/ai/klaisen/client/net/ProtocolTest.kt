package ai.klaisen.client.net

import java.io.File
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The SAME golden bytes the Python tests check (tests/mobile/test_protocol.py):
 * if either side drifts from protocol v1, one of the two suites fails.
 */
class ProtocolTest {
    // Unit tests run with the module dir (android/app) as the working directory.
    private val fixtures = File("../../tests/fixtures/mobile_protocol")

    private fun golden(): Pair<Map<String, Any>, ByteArray> {
        val spec = Protocol.json.parseToJsonElement(File(fixtures, "frame_header_v1.json").readText())
        val obj = spec as kotlinx.serialization.json.JsonObject
        fun num(key: String) = obj[key].toString().toLong()
        val fields = mapOf(
            "seq" to num("seq"),
            "capture_ts_us" to num("capture_ts_us"),
            "width" to num("width").toInt(),
            "height" to num("height").toInt(),
            "rotation" to num("rotation").toInt(),
            "flags" to num("flags").toInt(),
            "size" to num("size").toInt(),
        )
        return fields to File(fixtures, "frame_header_v1.bin").readBytes()
    }

    @Test fun goldenBytesUnpackToTheDocumentedFields() {
        val (spec, blob) = golden()
        assertEquals(spec["size"], blob.size)
        val h = FrameHeader.unpack(blob)
        assertEquals(spec["seq"], h.seq)
        assertEquals(spec["capture_ts_us"], h.captureTsUs)
        assertEquals(spec["width"], h.width)
        assertEquals(spec["height"], h.height)
        assertEquals(spec["rotation"], h.rotation)
        assertEquals(spec["flags"], h.flags)
        assertTrue(h.frontCamera)
    }

    @Test fun packReproducesTheGoldenBytes() {
        val (spec, blob) = golden()
        val h = FrameHeader(
            seq = spec["seq"] as Long,
            captureTsUs = spec["capture_ts_us"] as Long,
            width = spec["width"] as Int,
            height = spec["height"] as Int,
            rotation = spec["rotation"] as Int,
            flags = spec["flags"] as Int,
        )
        assertArrayEquals(blob, h.pack())
    }

    @Test fun unsignedFieldsSurviveTheRoundTrip() {
        val h = FrameHeader(seq = 0xFFFF_FFFFL, captureTsUs = 1, width = 65535, height = 1, rotation = 270)
        assertEquals(h, FrameHeader.unpack(h.pack()))
    }

    @Test(expected = ProtocolException::class) fun badRotationRejected() {
        FrameHeader(1, 0, 8, 8, rotation = 45).pack()
    }

    @Test(expected = ProtocolException::class) fun shortHeaderRejected() {
        FrameHeader.unpack(ByteArray(23))
    }

    @Test fun encodeFrameIsHeaderThenJpeg() {
        val h = FrameHeader(3, 99, 8, 8, 90)
        val jpeg = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 1, 2, 0xFF.toByte(), 0xD9.toByte(), 0, 0)
        val msg = encodeFrame(h, jpeg, jpegLength = 6)
        assertEquals(Protocol.HEADER_SIZE + 6, msg.size)
        assertEquals(h, FrameHeader.unpack(msg))
        assertArrayEquals(jpeg.copyOf(6), msg.copyOfRange(Protocol.HEADER_SIZE, msg.size))
    }

    @Test fun helloMatchesWhatTheServerParses() {
        val hello = HelloMessage(device = "Xiaomi 13T Pro", app = "0.1.0", camera = CameraInfo("back", 960, 540, 30))
        val text = Protocol.json.encodeToString(HelloMessage.serializer(), hello)
        assertEquals(
            """{"t":"hello","v":1,"device":"Xiaomi 13T Pro","app":"0.1.0","camera":{"facing":"back","w":960,"h":540,"fps":30}}""",
            text,
        )
    }

    @Test fun parsesDownlinkMessages() {
        assertEquals(ServerMessage.Welcome("abc"), ServerMessage.parse("""{"t":"welcome","v":1,"server":"klaisen","session":"abc"}"""))
        assertEquals(ServerMessage.Ack(7), ServerMessage.parse("""{"t":"ack","seq":7}"""))
        assertEquals(ServerMessage.Error("no engine"), ServerMessage.parse("""{"t":"error","message":"no engine"}"""))
        assertEquals(ServerMessage.Unknown("future"), ServerMessage.parse("""{"t":"future","x":1}"""))
        assertEquals(ServerMessage.Unknown(null), ServerMessage.parse("not json"))
    }

    @Test fun parsesAStateMessageWithNullsAndThai() {
        // Shape produced by `state_message()` in src/mobile/protocol.py (NaN -> null).
        val text = """{"t":"state","seq":41,"status":"running","error":null,"phase":"hold",
            "paused":false,"set_index":2,"sets_total":4,"side":"left","next_side":"right",
            "countdown":3,"position_progress":1.0,"hold_elapsed_s":12.5,"hold_remaining_s":12.5,
            "view":"front","view_ok":true,"exercise_th":"ยืดคอ","in_target":true,
            "measured_deg":null,"target_deg":-35.0,"tolerance_deg":8.0,"live_score":87,
            "set_scores":[90,85],"coach_text":"เอียงคออีกนิดค่ะ","summary_text":"",
            "frame_seq":900,"capture_ts_us":null,"brand_new_field":42}"""
        val msg = ServerMessage.parse(text) as ServerMessage.State
        val s = msg.state
        assertEquals("hold", s.phase)
        assertEquals(2, s.setIndex)
        assertNull(s.measuredDeg)
        assertEquals(-35.0, s.targetDeg!!, 0.0)
        assertEquals(listOf(90, 85), s.setScores)
        assertEquals("เอียงคออีกนิดค่ะ", s.coachText)
        assertTrue(s.viewOk && s.inTarget)
    }
}
