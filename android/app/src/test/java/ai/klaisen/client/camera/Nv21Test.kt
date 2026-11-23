package ai.klaisen.client.camera

import java.nio.ByteBuffer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class Nv21Test {
    private val w = 4
    private val h = 2

    // Y values 0..7 (row-major); U = 100+i, V = 200+i over the 2x1 chroma grid.
    private val expected = byteArrayOf(
        0, 1, 2, 3, 4, 5, 6, 7, // Y
        200.toByte(), 100, 201.toByte(), 101, // V,U interleaved
    )

    @Test fun tightlyPackedPlanar() {
        // I420-style: row stride == width, chroma pixel stride 1
        val y = ByteBuffer.wrap(ByteArray(8) { it.toByte() })
        val u = ByteBuffer.wrap(byteArrayOf(100, 101))
        val v = ByteBuffer.wrap(byteArrayOf(200.toByte(), 201.toByte()))
        val out = ByteArray(Nv21.size(w, h))
        Nv21.pack(w, h, y, 4, 1, u, v, 2, 1, out)
        assertArrayEquals(expected, out)
    }

    @Test fun paddedRowsAndInterleavedChroma() {
        // What most phones deliver: Y rows padded to a stride of 8, U/V as
        // views into one interleaved buffer (pixel stride 2) with padded rows.
        val yRaw = ByteArray(16) { 99 }
        for (r in 0 until h) for (c in 0 until w) yRaw[r * 8 + c] = (r * w + c).toByte()
        val uvRaw = byteArrayOf(100, 200.toByte(), 101, 201.toByte(), 9, 9, 9, 9) // U V U V + padding
        val u = ByteBuffer.wrap(uvRaw)
        val v = ByteBuffer.wrap(uvRaw, 1, uvRaw.size - 1).slice()
        val out = ByteArray(Nv21.size(w, h))
        Nv21.pack(w, h, ByteBuffer.wrap(yRaw), 8, 1, u, v, 8, 2, out)
        assertArrayEquals(expected, out)
    }

    @Test fun vuInterleavedFastPathCopiesRows() {
        // NV21 memory (CameraX OUTPUT_IMAGE_FORMAT_NV21): V first, U = V + 1,
        // padded chroma rows. The fast path bulk-copies each V,U row.
        val vuRaw = byteArrayOf(200.toByte(), 100, 201.toByte(), 101, 9, 9, 9, 9)
        val v = ByteBuffer.wrap(vuRaw)
        val u = ByteBuffer.wrap(vuRaw, 1, vuRaw.size - 1).slice()
        val out = ByteArray(Nv21.size(w, h))
        Nv21.pack(w, h, ByteBuffer.wrap(ByteArray(8) { it.toByte() }), 4, 1, u, v, 8, 2, out, vuInterleaved = true)
        assertArrayEquals(expected, out)
        assertEquals(0, v.position())
    }

    @Test fun vuInterleavedFastPathMatchesGenericPath() {
        val fw = 8
        val fh = 6
        val rnd = java.util.Random(7)
        val yRaw = ByteArray(10 * fh).also(rnd::nextBytes) // row stride 10
        val vuRaw = ByteArray(12 * (fh / 2) - 1).also(rnd::nextBytes) // row stride 12, U ends 1 byte later
        fun v() = ByteBuffer.wrap(vuRaw, 0, vuRaw.size - 1).slice() // V plane: one byte short of U's tail
        fun u() = ByteBuffer.wrap(vuRaw, 1, vuRaw.size - 1).slice()
        val generic = ByteArray(Nv21.size(fw, fh))
        val fast = ByteArray(Nv21.size(fw, fh))
        Nv21.pack(fw, fh, ByteBuffer.wrap(yRaw), 10, 1, u(), v(), 12, 2, generic)
        Nv21.pack(fw, fh, ByteBuffer.wrap(yRaw), 10, 1, u(), v(), 12, 2, fast, vuInterleaved = true)
        assertArrayEquals(generic, fast)
    }

    @Test(expected = IllegalArgumentException::class) fun vuInterleavedNeedsPixelStrideTwo() {
        Nv21.pack(w, h, ByteBuffer.allocate(8), 4, 1, ByteBuffer.allocate(2), ByteBuffer.allocate(2), 2, 1, ByteArray(12), vuInterleaved = true)
    }

    @Test fun lumaPixelStrideGreaterThanOne() {
        val yRaw = ByteArray(16) { 99 }
        for (i in 0 until 8) yRaw[i * 2] = i.toByte()
        val u = ByteBuffer.wrap(byteArrayOf(100, 101))
        val v = ByteBuffer.wrap(byteArrayOf(200.toByte(), 201.toByte()))
        val out = ByteArray(Nv21.size(w, h))
        Nv21.pack(w, h, ByteBuffer.wrap(yRaw), 8, 2, u, v, 2, 1, out)
        assertArrayEquals(expected, out)
    }

    @Test fun packDoesNotMoveTheCallersBufferPosition() {
        val y = ByteBuffer.wrap(ByteArray(8) { it.toByte() })
        Nv21.pack(w, h, y, 4, 1, ByteBuffer.wrap(byteArrayOf(1, 2)), ByteBuffer.wrap(byteArrayOf(3, 4)), 2, 1, ByteArray(12))
        assertEquals(0, y.position())
    }

    @Test(expected = IllegalArgumentException::class) fun oddSizeRejected() {
        Nv21.pack(3, 2, ByteBuffer.allocate(6), 3, 1, ByteBuffer.allocate(2), ByteBuffer.allocate(2), 1, 1, ByteArray(12))
    }

    @Test fun physicalRotationMapping() {
        // Surface.ROTATION_* are 0..3; unit tests see the real constants.
        assertEquals(null, PhysicalRotation.fromDegrees(-1))
        assertEquals(0, PhysicalRotation.fromDegrees(10))
        assertEquals(3, PhysicalRotation.fromDegrees(90)) // ROTATION_270
        assertEquals(2, PhysicalRotation.fromDegrees(180))
        assertEquals(1, PhysicalRotation.fromDegrees(270)) // ROTATION_90
        assertEquals(0, PhysicalRotation.fromDegrees(350))
    }
}
