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
        val hello = HelloMessage(device = "Xiaomi 13T Pro", app = "0.1.0", camera = CameraInfo("back", 960, 540, 30), audio = true)
        val text = Protocol.json.encodeToString(HelloMessage.serializer(), hello)
        assertEquals(
            """{"t":"hello","v":1,"device":"Xiaomi 13T Pro","app":"0.1.0","camera":{"facing":"back","w":960,"h":540,"fps":30},"audio":true}""",
            text,
        )
    }

    // ── downlink audio clip: the SAME golden bytes as tests/mobile/test_protocol.py ──

    @Test fun audioGoldenBytesUnpackToTheDocumentedFields() {
        val spec = Protocol.json.parseToJsonElement(File(fixtures, "audio_header_v1.json").readText())
            as kotlinx.serialization.json.JsonObject
        fun num(key: String) = spec[key].toString().toLong()
        val blob = File(fixtures, "audio_header_v1.bin").readBytes()
        assertEquals(num("size").toInt(), blob.size)
        assertEquals(Protocol.AUDIO_HEADER_SIZE, blob.size)
        val h = AudioHeader.unpack(blob)
        assertEquals(num("seq"), h.seq)
        assertEquals(num("duration_ms"), h.durationMs)
        assertEquals(num("format").toInt(), h.format)
        assertEquals(num("kind").toInt(), h.kind)
    }

    @Test fun audioClipSplitsHeaderAndPayload() {
        val blob = File(fixtures, "audio_header_v1.bin").readBytes() + byteArrayOf(1, 2, 3)
        val clip = AudioClip.parse(blob)
        assertEquals(1234L, clip.header.durationMs)
        assertArrayEquals(byteArrayOf(1, 2, 3), clip.data)
    }

    @Test(expected = ProtocolException::class) fun audioRejectsAVideoTypeByte() {
        val blob = File(fixtures, "audio_header_v1.bin").readBytes()
        blob[3] = 1
        AudioHeader.unpack(blob)
    }

    @Test(expected = ProtocolException::class) fun audioRejectsAnEmptyClip() {
        AudioClip.parse(File(fixtures, "audio_header_v1.bin").readBytes())
    }

    @Test fun parsesAPoseMessageWithAGuide() {
        // Shape produced by `pose_message()` in src/mobile/rig.py.
        val text = """{"t":"pose","seq":7,"space":"upright_norm",
            "kps":[[0.5,0.2],null,[0.25,0.75]],"scores":[0.9,null,0.4],
            "guide":{"origin":[0.5,0.4],"tip":[0.38,0.24],"lo":[0.41,0.22],"hi":[0.36,0.27],
                     "tolerance_deg":8.0,"in_target":true}}"""
        val p = (ServerMessage.parse(text) as ServerMessage.Pose).pose
        assertEquals("upright_norm", p.space)
        assertEquals(listOf(0.5, 0.2), p.kps[0])
        assertNull(p.kps[1])
        assertNull(p.scores[1])
        assertEquals(listOf(0.38, 0.24), p.guide!!.tip)
        assertTrue(p.guide.inTarget)
        assertNull(p.guide.level) // an older server: no grade fields
        assertNull(p.guide.current)
        val graded = ServerMessage.parse(
            """{"t":"pose","seq":8,"space":"upright_norm","kps":[],"scores":[],
            "guide":{"origin":[0.5,0.4],"tip":[0.38,0.24],"lo":[0.41,0.22],"hi":[0.36,0.27],
                     "good_lo":[0.4,0.23],"good_hi":[0.37,0.25],"current":[0.45,0.22],
                     "level":"near","error_deg":7.0,"target_deg":-35.0,
                     "tolerance_deg":10.0,"good_deg":5.0,"in_target":true}}""",
        ) as ServerMessage.Pose
        val g = graded.pose.guide!!
        assertEquals("near", g.level)
        assertEquals(listOf(0.45, 0.22), g.current)
        assertEquals(listOf(0.4, 0.23), g.goodLo)
        assertEquals(7.0, g.errorDeg!!, 1e-9)
        assertEquals(-35.0, g.targetDeg!!, 1e-9)
        assertEquals(5.0, g.goodDeg!!, 1e-9)
        val noGuide = ServerMessage.parse("""{"t":"pose","seq":1,"space":"upright_norm","kps":[],"scores":[],"guide":null}""")
        assertNull((noGuide as ServerMessage.Pose).pose.guide)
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

    @Test fun languageControlCarriesTheLanguageAndOthersDoNot() {
        fun wire(m: ControlMessage) = Protocol.json.encodeToString(ControlMessage.serializer(), m)
        assertEquals(
            """{"t":"control","action":"language","language":"en"}""",
            wire(ControlMessage(action = ControlAction.LANGUAGE.wire, language = Lang.EN.wire)),
        )
        assertEquals("""{"t":"control","action":"start"}""", wire(ControlMessage(action = "start")))
        val state = ServerMessage.parse("""{"t":"state","seq":1,"language":"en"}""") as ServerMessage.State
        assertEquals("en", state.state.language)
    }
}
