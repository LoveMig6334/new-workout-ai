package ai.klaisen.client.camera

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.ImageProxy
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer

/**
 * YUV_420_888 -> NV21, honouring row and pixel strides. Pure (no Android
 * types) so the stride handling — the classic source of garbled frames on some
 * phones — is unit-tested on the JVM.
 *
 * NV21 = full-resolution Y plane, then interleaved V,U at half resolution.
 */
object Nv21 {
    fun size(width: Int, height: Int) = width * height + 2 * (width / 2) * (height / 2)

    fun pack(
        width: Int,
        height: Int,
        y: ByteBuffer,
        yRowStride: Int,
        yPixelStride: Int,
        u: ByteBuffer,
        v: ByteBuffer,
        uvRowStride: Int,
        uvPixelStride: Int,
        out: ByteArray,
    ) {
        require(width % 2 == 0 && height % 2 == 0) { "odd frame size ${width}x$height" }
        require(out.size >= size(width, height)) { "output buffer too small" }
        var o = 0
        if (yPixelStride == 1) {
            val yb = y.duplicate()
            for (row in 0 until height) {
                yb.position(row * yRowStride)
                yb.get(out, o, width)
                o += width
            }
        } else {
            for (row in 0 until height) {
                val base = row * yRowStride
                for (col in 0 until width) out[o++] = y.get(base + col * yPixelStride)
            }
        }
        val cw = width / 2
        val ch = height / 2
        for (row in 0 until ch) {
            val base = row * uvRowStride
            for (col in 0 until cw) {
                val i = base + col * uvPixelStride
                out[o++] = v.get(i)
                out[o++] = u.get(i)
            }
        }
    }
}

/** ByteArrayOutputStream whose buffer can be read without a copy. */
private class ExposedStream(size: Int) : ByteArrayOutputStream(size) {
    fun buffer(): ByteArray = buf
}

class EncodedFrame(val jpeg: ByteArray, val length: Int, val width: Int, val height: Int)

/**
 * Encodes CameraX analysis frames to JPEG. Reuses its NV21 and output buffers,
 * so it must be called from ONE thread (the analyzer's executor). The returned
 * [EncodedFrame.jpeg] is only valid until the next [encode] call.
 */
class FrameEncoder {
    private var nv21 = ByteArray(0)
    private val out = ExposedStream(256 * 1024)

    fun encode(image: ImageProxy, quality: Int): EncodedFrame {
        val w = image.width and 1.inv() // NV21/JPEG need even sizes
        val h = image.height and 1.inv()
        val needed = Nv21.size(w, h)
        if (nv21.size < needed) nv21 = ByteArray(needed)
        val (yp, up, vp) = image.planes
        Nv21.pack(
            w, h,
            yp.buffer, yp.rowStride, yp.pixelStride,
            up.buffer, vp.buffer, up.rowStride, up.pixelStride,
            nv21,
        )
        out.reset()
        YuvImage(nv21, ImageFormat.NV21, w, h, null).compressToJpeg(Rect(0, 0, w, h), quality, out)
        return EncodedFrame(out.buffer(), out.size(), w, h)
    }
}
