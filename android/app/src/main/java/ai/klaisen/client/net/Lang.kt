package ai.klaisen.client.net

/**
 * The language the coach speaks and the HUD is written in. The server owns the
 * choice (`state.language`); the dashboard and the phone can both change it.
 */
enum class Lang(val wire: String, val label: String, val text: HudText) {
    TH("th", "ไทย", ThaiText),
    EN("en", "English", EnglishText);

    companion object {
        /** Null for an older server that sends no language. */
        fun of(wire: String?): Lang? = entries.firstOrNull { it.wire == wire }
    }
}

/** Every word the user reads during the routine, in one language. */
interface HudText {
    val phases: Map<String, String>
    val sides: Map<String, String>
    val waitingForLink: String
    val loading: String
    val ready: String
    val finished: String
    val unknownCause: String
    val start: String
    val pause: String
    val resume: String
    val faceCamera: String
    val score: String
    val paused: String
    val summary: String
    val averageScore: String
    val onTarget: String
    val calibrated: String
    val calibrationFailed: String
    fun error(cause: String): String
    fun set(n: Int): String
    fun next(side: String): String
    fun target(deg: Int): String
    fun tiltMore(deg: Int): String
    fun easeBack(deg: Int): String
}

object ThaiText : HudText {
    override val phases = mapOf(
        "setup" to "รอเริ่ม…",
        "positioning" to "นั่งตัวตรง มองกล้อง",
        "countdown" to "เตรียมตัว",
        "hold" to "ค้างไว้",
        "transition" to "พัก · เปลี่ยนข้าง",
        "summary" to "สรุปผล",
        "done" to "เสร็จแล้ว",
    )
    override val sides = mapOf("left" to "ซ้าย", "right" to "ขวา")
    override val waitingForLink = "รอการเชื่อมต่อ…"
    override val loading = "กำลังโหลดโมเดล…"
    override val ready = "พร้อมเริ่ม — กด ▶"
    override val finished = "เสร็จแล้ว"
    override val unknownCause = "ไม่ทราบสาเหตุ"
    override val start = "▶ เริ่ม"
    override val pause = "⏸ พัก"
    override val resume = "▶ ต่อ"
    override val faceCamera = "หันหน้าเข้าหากล้องนะคะ"
    override val score = "คะแนน"
    override val paused = "หยุดชั่วคราว"
    override val summary = "สรุปผล"
    override val averageScore = "คะแนนเฉลี่ย"
    override val onTarget = "ตรงเป้า"
    override val calibrated = "จับท่าเริ่มต้นได้แล้วค่ะ"
    override val calibrationFailed = "จับท่าเริ่มต้นไม่ได้ ใช้ค่ามาตรฐานแทนนะคะ"
    override fun error(cause: String) = "ผิดพลาด: $cause"
    override fun set(n: Int) = "เซ็ต $n"
    override fun next(side: String) = "ถัดไป $side"
    override fun target(deg: Int) = "เป้า $deg°"
    override fun tiltMore(deg: Int) = "เอียงอีก $deg°"
    override fun easeBack(deg: Int) = "ผ่อนกลับ $deg°"
}

object EnglishText : HudText {
    override val phases = mapOf(
        "setup" to "Waiting to start…",
        "positioning" to "Sit up, face the camera",
        "countdown" to "Get ready",
        "hold" to "Hold",
        "transition" to "Rest · switch sides",
        "summary" to "Results",
        "done" to "Finished",
    )
    override val sides = mapOf("left" to "left", "right" to "right")
    override val waitingForLink = "Waiting for connection…"
    override val loading = "Loading models…"
    override val ready = "Ready — press ▶"
    override val finished = "Finished"
    override val unknownCause = "unknown cause"
    override val start = "▶ Start"
    override val pause = "⏸ Pause"
    override val resume = "▶ Resume"
    override val faceCamera = "Please face the camera"
    override val score = "score"
    override val paused = "Paused"
    override val summary = "Results"
    override val averageScore = "average score"
    override val onTarget = "On target"
    override val calibrated = "Starting pose captured"
    override val calibrationFailed = "Couldn't capture your starting pose — using defaults"
    override fun error(cause: String) = "Error: $cause"
    override fun set(n: Int) = "Set $n"
    override fun next(side: String) = "next: $side"
    override fun target(deg: Int) = "target $deg°"
    override fun tiltMore(deg: Int) = "Tilt $deg° more"
    override fun easeBack(deg: Int) = "Ease back $deg°"
}
