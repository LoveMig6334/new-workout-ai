package ai.klaisen.client.camera

import android.content.Context
import android.hardware.display.DisplayManager
import android.os.Handler
import android.os.Looper
import android.util.Size
import android.view.Display
import android.view.OrientationEventListener
import android.view.Surface
import androidx.camera.core.CameraInfo
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

enum class Facing { BACK, FRONT }

enum class StreamResolution(val width: Int, val height: Int, val label: String) {
    SD(640, 480, "640×480"),
    QHD(960, 540, "960×540"),
    HD(1280, 720, "1280×720"),
}

data class StreamSettings(
    val facing: Facing = Facing.BACK,
    val resolution: StreamResolution = StreamResolution.QHD,
    val fps: Int = 30,
    val jpegQuality: Int = 70,
    /** Play the coach's voice on the phone (the Mac stays quiet). */
    val coachAudio: Boolean = true,
    /** Draw the server's skeleton + neck-stretch guide over the preview. */
    val showRig: Boolean = true,
    /** Last coach language the server reported ("th" / "en"); shown until it reports again. */
    val language: String = "th",
)

/**
 * Maps OrientationEventListener degrees to a Surface rotation, the pattern the
 * CameraX docs recommend so analysis frames report the phone's PHYSICAL
 * orientation even though the UI is locked to portrait.
 */
object PhysicalRotation {
    fun fromDegrees(degrees: Int): Int? = when (degrees) {
        OrientationEventListener.ORIENTATION_UNKNOWN -> null
        in 45 until 135 -> Surface.ROTATION_270
        in 135 until 225 -> Surface.ROTATION_180
        in 225 until 315 -> Surface.ROTATION_90
        else -> Surface.ROTATION_0
    }
}

/**
 * Binds CameraX Preview (on screen, mirrored by PreviewView for the front
 * camera) + ImageAnalysis (KEEP_ONLY_LATEST, YUV_420_888, never mirrored) to a
 * lifecycle. Frames go to [analyzer] on a single background thread; the
 * analyzer MUST close every ImageProxy.
 */
class CameraController(private val context: Context) {
    private val executor: ExecutorService = Executors.newSingleThreadExecutor { r ->
        Thread(r, "klaisen-analyzer")
    }
    private var provider: ProcessCameraProvider? = null
    private var analysis: ImageAnalysis? = null
    private var preview: Preview? = null
    private var cameraInfo: CameraInfo? = null
    private val displays = context.getSystemService(DisplayManager::class.java)

    /**
     * The UI is `userPortrait`: a phone standing upside down (USB cable out of
     * the top) with the user rotation locked to 180° flips the display. That flip does not recreate the activity,
     * so follow it here — re-aim the Preview and recompute [previewRotation] so
     * the skeleton overlay keeps matching the (now upright) preview.
     */
    private val displayListener = object : DisplayManager.DisplayListener {
        override fun onDisplayAdded(displayId: Int) = Unit
        override fun onDisplayRemoved(displayId: Int) = Unit
        override fun onDisplayChanged(displayId: Int) {
            if (displayId == Display.DEFAULT_DISPLAY) applyDisplayRotation()
        }
    }

    private fun displayRotation(): Int =
        displays?.getDisplay(Display.DEFAULT_DISPLAY)?.rotation ?: Surface.ROTATION_0

    private fun applyDisplayRotation() {
        val info = cameraInfo ?: return
        val rotation = displayRotation()
        preview?.targetRotation = rotation
        val degrees = info.getSensorRotationDegrees(rotation)
        if (degrees != previewRotation) {
            previewRotation = degrees
            android.util.Log.i("KlaiSen/camera", "display rotation=$rotation previewRotation=$degrees")
        }
    }

    /** Rotation PreviewView applies to the sensor image (display rotation); set once bound. */
    @Volatile var previewRotation: Int = 90
        private set

    /** The camera actually bound (PreviewView mirrors the front one). */
    @Volatile var boundFacing: Facing = Facing.BACK
        private set
    private val orientation = object : OrientationEventListener(context) {
        override fun onOrientationChanged(degrees: Int) {
            PhysicalRotation.fromDegrees(degrees)?.let { analysis?.targetRotation = it }
        }
    }

    fun bind(
        owner: LifecycleOwner,
        previewView: PreviewView,
        settings: StreamSettings,
        onError: (String) -> Unit,
        analyzer: (ImageProxy) -> Unit,
    ) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            try {
                val cameraProvider = future.get()
                provider = cameraProvider
                val aspect = if (settings.resolution == StreamResolution.SD) {
                    AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY
                } else {
                    AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY
                }
                val selector = ResolutionSelector.Builder()
                    .setAspectRatioStrategy(aspect)
                    .setResolutionStrategy(
                        ResolutionStrategy(
                            Size(settings.resolution.width, settings.resolution.height),
                            ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                        ),
                    )
                    .build()
                // Same aspect as the analysis stream, so the preview shows the
                // same field of view the server sees (the rig overlay lines up;
                // CameraX's default 4:3 preview showed more than the 16:9 uplink).
                val preview = Preview.Builder()
                    .setResolutionSelector(ResolutionSelector.Builder().setAspectRatioStrategy(aspect).build())
                    .setTargetRotation(displayRotation())
                    .build().also {
                    it.setSurfaceProvider(previewView.surfaceProvider)
                }
                this.preview = preview
                val imageAnalysis = ImageAnalysis.Builder()
                    .setResolutionSelector(selector)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(
                        if (NV21_ANALYSIS) ImageAnalysis.OUTPUT_IMAGE_FORMAT_NV21 else ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888,
                    )
                    .build()
                imageAnalysis.setAnalyzer(executor, analyzer)
                analysis = imageAnalysis
                val camera = if (settings.facing == Facing.FRONT) {
                    CameraSelector.DEFAULT_FRONT_CAMERA
                } else {
                    CameraSelector.DEFAULT_BACK_CAMERA
                }
                cameraProvider.unbindAll()
                val bound = cameraProvider.bindToLifecycle(owner, camera, preview, imageAnalysis)
                cameraInfo = bound.cameraInfo
                previewRotation = bound.cameraInfo.getSensorRotationDegrees(displayRotation())
                boundFacing = settings.facing
                android.util.Log.i("KlaiSen/camera", "bound ${settings.facing} previewRotation=$previewRotation")
                orientation.enable()
                displays?.registerDisplayListener(displayListener, Handler(Looper.getMainLooper()))
            } catch (e: Exception) {
                onError("camera: ${e.message}")
            }
        }, ContextCompat.getMainExecutor(context))
    }

    fun unbind() {
        orientation.disable()
        displays?.unregisterDisplayListener(displayListener)
        preview = null
        cameraInfo = null
        analysis?.clearAnalyzer()
        analysis = null
        provider?.unbindAll()
    }

    fun shutdown() {
        unbind()
        executor.shutdown()
    }

    companion object {
        /**
         * Ask CameraX for NV21 analysis frames (converted natively) so the
         * encoder can bulk-copy the interleaved V,U rows — see [Nv21.pack].
         */
        const val NV21_ANALYSIS = true
    }
}
