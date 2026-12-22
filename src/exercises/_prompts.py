"""Generic Thai LIVE/SUMMARY prompt templates shared by the office-syndrome
stretch modules. Exercise-agnostic: rendered with LiveSnapshot / HoldAnalysis
fields by the LLM prompt builders. `neck_stretch.py` keeps its own equivalent
copy and is intentionally left untouched."""

LIVE_TH = (
    "ผู้ใช้กำลังทำท่า {exercise_th} (สถานะ: {state}, ความคืบหน้า {progress_pct}%) "
    "ข้อสังเกตล่าสุด: {violations} "
    "ให้คำแนะนำสั้น ๆ 1 ประโยคเป็นภาษาไทยเพื่อช่วยให้ผู้ใช้ปรับท่าให้ถูกต้อง"
)

SUMMARY_TH = (
    "ผลการทำท่า {exercise_th}: คะแนนรวม {score}/100 "
    "(คะแนนมาจากความใกล้เคียงมุมเป้าหมายตลอดช่วงค้างท่า){measure_note}\n"
    "  อยู่ในช่วงเป้าหมาย: {in_target_s} วินาที\n"
    "  หลุดจากช่วงเป้าหมาย: {drift_count} ครั้ง\n"
    "ข้อสังเกต: {violations}\n"
    "ช่วยสรุปสั้น ๆ เป็นภาษาไทยว่าทำดีตรงไหน ควรปรับตรงไหน"
)
