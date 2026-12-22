import re

from analysis.types import HoldAnalysis, LiveSnapshot, RuleViolation
from exercises.base import Exercise
from feedback.coach_rules import fallback_line, live_instruction

# The coach speaks with a young female voice (voices/coach.wav), so the text must
# use female polite particles. Without this the model defaulted to a male coach
# and ended lines with ครับ under a female voice.
SYSTEM_TH_HOLD = (
    "คุณเป็นโค้ชยืดเหยียดผู้หญิง พูดจาสดใส เป็นกันเอง ให้คำแนะนำกระชับและสุภาพ "
    "ลงท้ายประโยคด้วย ค่ะ หรือ นะคะ (ประโยคคำถามใช้ คะ) ห้ามใช้คำว่าครับ "
    "ตอบเป็นภาษาไทย 1-2 ประโยคเท่านั้น ไม่ใช้ Markdown ไม่ใช้บุลเล็ต ไม่ใช้ภาษาอังกฤษ"
)

_QUESTION_KRAP = re.compile(r"(ไหม|มั้ย|หรือยัง|หรือเปล่า|หรือไม่)\s*ครับ")


def to_female_particles(text: str) -> str:
    """Safety net behind SYSTEM_TH_HOLD: rewrite any male polite particle the
    model still emits into the female form the coach's voice needs —
    นะครับ→นะคะ, question ครับ→คะ, ครับผม/ครับ→ค่ะ. The pronoun ผม is left
    alone on purpose: it also means "hair"."""
    text = text.replace("ครับผม", "ค่ะ")
    text = text.replace("นะครับ", "นะคะ")
    text = _QUESTION_KRAP.sub(r"\1คะ", text)
    return text.replace("ครับ", "ค่ะ")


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
        instruction=live_instruction(snapshot, exercise),
    )


def build_hold_summary_prompt(analysis: HoldAnalysis, exercise: Exercise) -> str:
    return exercise.prompt.summary.format(
        exercise_th=analysis.title_th or exercise.display_th,
        score=analysis.score,
        measure_note=(
            ""
            if analysis.measurable
            else f" (วัดได้เพียง {int(round(analysis.valid_ratio * 100))}% ของเวลา "
            "คะแนนอาจคลาดเคลื่อน)"
        ),
        in_target_s=f"{analysis.in_target_ms / 1000:.1f}",
        drift_count=analysis.drift_count,
        violations=_format_violations(analysis.violations),
        draft=fallback_line(analysis, exercise),
    )
