from analysis.types import HoldAnalysis, LiveSnapshot, RuleViolation
from exercises.base import Exercise

SYSTEM_TH_HOLD = (
    "คุณเป็นโค้ชยืดเหยียดที่ให้คำแนะนำกระชับและสุภาพ "
    "ตอบเป็นภาษาไทย 1-2 ประโยคเท่านั้น ไม่ใช้ Markdown ไม่ใช้บุลเล็ต ไม่ใช้ภาษาอังกฤษ"
)


def _format_violations(vs: list[RuleViolation]) -> str:
    if not vs:
        return "(ไม่มี)"
    return "; ".join(f"{v.detail_th} (ระดับ {v.severity:.2f})" for v in vs)


def build_live_prompt(snapshot: LiveSnapshot, exercise: Exercise) -> str:
    return exercise.prompt.live.format(
        exercise_th=exercise.display_th,
        state=snapshot.state.value,
        progress_pct=int(round(snapshot.progress_ratio * 100)),
        violations=_format_violations(snapshot.current_violations),
    )


def build_hold_summary_prompt(analysis: HoldAnalysis, exercise: Exercise) -> str:
    return exercise.prompt.summary.format(
        exercise_th=exercise.display_th,
        score=analysis.score,
        duration=analysis.components.get("duration", 0),
        precision=analysis.components.get("precision", 0),
        stability=analysis.components.get("stability", 0),
        violations=_format_violations(analysis.violations),
    )
