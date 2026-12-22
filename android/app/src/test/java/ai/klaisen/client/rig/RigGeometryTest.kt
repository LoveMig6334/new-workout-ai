package ai.klaisen.client.rig

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class RigGeometryTest {
    private fun assertPt(ex: Float, ey: Float, p: Pt?) {
        requireNotNull(p)
        assertEquals(ex, p.x, 1e-3f)
        assertEquals(ey, p.y, 1e-3f)
    }

    @Test fun quarterTurnsBetweenTheAnalysisAndThePreview() {
        assertEquals(0, RigGeometry.previewTurns(analysisRotation = 90, previewRotation = 90))
        assertEquals(90, RigGeometry.previewTurns(analysisRotation = 0, previewRotation = 90)) // phone in landscape
        assertEquals(270, RigGeometry.previewTurns(analysisRotation = 180, previewRotation = 90))
        assertEquals(0, RigGeometry.previewTurns(analysisRotation = 270, previewRotation = 270)) // front camera
    }

    @Test fun rotatesNormalizedPointsClockwise() {
        assertPt(0.25f, 0.5f, RigGeometry.rotate(Pt(0.25f, 0.5f), 0))
        assertPt(0.5f, 0.25f, RigGeometry.rotate(Pt(0.25f, 0.5f), 90)) // (1-v, u)
        assertPt(0.75f, 0.5f, RigGeometry.rotate(Pt(0.25f, 0.5f), 180))
        assertPt(0.5f, 0.75f, RigGeometry.rotate(Pt(0.25f, 0.5f), 270)) // (v, 1-u)
        // top-left of a W×H image lands top-right after a clockwise quarter turn
        assertPt(1f, 0f, RigGeometry.rotate(Pt(0f, 0f), 90))
    }

    @Test fun fitCenterLetterboxesTheContent() {
        val r = RigGeometry.fitCenter(viewW = 1000f, viewH = 2000f, contentAspect = 9f / 16f)
        assertEquals(0f, r.left, 1e-3f)
        assertEquals(1000f, r.width, 1e-3f)
        assertEquals(1000f * 16f / 9f, r.height, 1e-2f)
        assertEquals((2000f - 1000f * 16f / 9f) / 2f, r.top, 1e-2f)
        val wide = RigGeometry.fitCenter(viewW = 1000f, viewH = 500f, contentAspect = 1f)
        assertEquals(250f, wide.left, 1e-3f)
        assertEquals(500f, wide.width, 1e-3f)
    }

    @Test fun portraitBackCameraMapsStraightIntoTheFitRect() {
        // 1280x720 sensor frame, rotation 90 -> 720x1280 upright, preview the same.
        val m = PreviewMapping.of(frameW = 1280, frameH = 720, analysisRotation = 90, previewRotation = 90, mirror = false)
        assertEquals(720f / 1280f, m.contentAspect, 1e-6f)
        assertPt(500f, 1000f, m.toView(Pt(0.5f, 0.5f), 1000f, 2000f))
        val top = (2000f - 1000f * 1280f / 720f) / 2f
        assertPt(250f, top, m.toView(Pt(0.25f, 0f), 1000f, 2000f))
    }

    @Test fun frontCameraIsMirroredLikeThePreview() {
        val m = PreviewMapping.of(1280, 720, analysisRotation = 270, previewRotation = 270, mirror = true)
        assertPt(750f, 1000f, m.toView(Pt(0.25f, 0.5f), 1000f, 2000f))
    }

    @Test fun landscapePhoneRotatesTheRigOntoThePortraitPreview() {
        // Phone turned so the analysis frame is upright as 1280x720 (rotation 0)
        // while the portrait-locked preview still shows it rotated 90°.
        val m = PreviewMapping.of(1280, 720, analysisRotation = 0, previewRotation = 90, mirror = false)
        assertEquals(720f / 1280f, m.contentAspect, 1e-6f)
        val p = m.toView(Pt(0f, 0f), 720f, 1280f)
        assertPt(720f, 0f, p)
    }

    @Test fun upsideDownPhoneKeepsTheRigUprightOnTheFlippedPreview() {
        // Front camera (sensor 270) on a phone standing upside down: the uplink
        // is rotation 90 and the sensorPortrait display is ROTATION_180, so the
        // preview's sensor rotation is also 90 -> no turn, just the mirror.
        val m = PreviewMapping.of(1280, 720, analysisRotation = 90, previewRotation = 90, mirror = true)
        assertEquals(0, m.turnsCw)
        assertPt(750f, 1000f, m.toView(Pt(0.25f, 0.5f), 1000f, 2000f))
    }

    @Test fun missingPointsStayMissing() {
        val m = PreviewMapping.of(1280, 720, 90, 90, false)
        assertNull(m.toView(null, 100f, 100f))
        assertNull(RigGeometry.pt(listOf(0.1)))
        assertNull(RigGeometry.pt(null))
        assertPt(0.1f, 0.2f, RigGeometry.pt(listOf(0.1, 0.2)))
    }

    @Test fun bonesAreDrawnOnlyBetweenConfidentJoints() {
        val scores = List<Double?>(17) { 0.9 }.toMutableList()
        scores[7] = 0.1 // left elbow
        val bones = RigGeometry.visibleBones(scores, threshold = 0.3)
        assertEquals(false, bones.any { (a, b) -> a == 7 || b == 7 })
        assertEquals(true, bones.contains(5 to 6)) // shoulders
    }
}
