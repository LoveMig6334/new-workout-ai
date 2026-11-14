package ai.klaisen.client.camera

import android.content.Context
import android.util.Size
import android.view.OrientationEventListener
import android.view.Surface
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
                val selector = ResolutionSelector.Builder()
                    .setAspectRatioStrategy(
                        if (settings.resolution == StreamResolution.SD) {
                            AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY
                        } else {
                            AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY
                        },
                    )
                    .setResolutionStrategy(
                        ResolutionStrategy(
                            Size(settings.resolution.width, settings.resolution.height),
                            ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                        ),
                    )
                    .build()
                val preview = Preview.Builder().build().also {
                    it.setSurfaceProvider(previewView.surfaceProvider)
                }
                val imageAnalysis = ImageAnalysis.Builder()
                    .setResolutionSelector(selector)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                    .build()
                imageAnalysis.setAnalyzer(executor, analyzer)
                analysis = imageAnalysis
                val camera = if (settings.facing == Facing.FRONT) {
                    CameraSelector.DEFAULT_FRONT_CAMERA
                } else {
                    CameraSelector.DEFAULT_BACK_CAMERA
                }
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(owner, camera, preview, imageAnalysis)
                orientation.enable()
            } catch (e: Exception) {
                onError("camera: ${e.message}")
            }
        }, ContextCompat.getMainExecutor(context))
    }

    fun unbind() {
        orientation.disable()
        analysis?.clearAnalyzer()
        analysis = null
        provider?.unbindAll()
    }

    fun shutdown() {
        unbind()
        executor.shutdown()
    }
}
