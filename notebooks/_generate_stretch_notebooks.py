"""Generate the single-frame end-to-end demo notebooks for the office-syndrome
stretches that were added after the neck stretch.

One notebook per exercise family, each a sibling of
``neck_stretch_test_pipeline/neck_stretch_single_frame_endtoend.ipynb``:

    load image -> 2D pose (RTMPose) -> 3D rig (MotionBERT, viz-only)
                -> <Exercise>.measure (2D-direct) -> rules_hold.score_frame
                -> Thai coaching (Qwen, concise + few-shot) -> Gemini TTS.

The five notebooks are ~95% identical, so they live behind one template here to
keep them consistent. Re-run after editing the template/config:

    uv run python notebooks/_generate_stretch_notebooks.py

This script only writes notebook JSON; it never loads a model or runs a cell.
The notebooks themselves are user-run (they need ./models + a still image under
./data/<exercise>/).
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NOTEBOOKS_DIR = Path(__file__).resolve().parent

# --- per-exercise config -----------------------------------------------------
# Each family uses its LEFT variant where left/right applies (mirrors how the
# neck notebook picks NeckStretchLeft). detail_hint matches the module's real
# detail_th so the few-shot "needs work" example reads naturally.
CONFIGS = [
    dict(
        key="shoulder_stretch",
        module="exercises.shoulder_stretch",
        cls="ShoulderStretchLeft",
        en="Shoulder cross-body stretch (left)",
        display_th="ยืดไหล่ด้านซ้าย",
        measure_desc=(
            "the cross-body adduction angle (small = the arm is pulled well "
            "across the chest; target ≤ ~40°)"
        ),
        image_rel="shoulder_stretch/shoulder_stretch_01.jpg",
        image_shipped=True,
        needs_baseline=False,
        style="ทำได้ดีมาก ดึงแขนเข้าหาลำตัวให้สุด ค้างไว้ให้นิ่ง",
        detail_hint="ดึงแขนซ้ายเข้าหาลำตัวให้มากขึ้นอีกนิด",
        assist_good="ทำได้ดีมาก ดึงแขนเข้าหาลำตัวได้เต็มที่ ทรงนิ่งจนครบเวลา",
        assist_needs="ตั้งใจดี ดึงแขนซ้ายเข้าหาลำตัวให้มากขึ้นอีกนิด ค้างไว้ให้นิ่ง",
    ),
    dict(
        key="chest_shoulder_stretch",
        module="exercises.chest_shoulder_stretch",
        cls="ChestShoulderStretch",
        en="Chest & shoulder stretch",
        display_th="ยืดอกและไหล่",
        measure_desc=(
            "the shoulder-protraction ratio vs your neutral width (chest opening "
            "widens apparent shoulder width; target ratio ≥ ~1.06)"
        ),
        image_rel="chest_shoulder_stretch/chest_shoulder_stretch_01.jpg",
        image_shipped=False,
        needs_baseline=True,
        style="ทำได้ดีมาก เปิดอกให้กว้าง ดึงไหล่ไปด้านหลังค้างไว้",
        detail_hint="เปิดอกและดึงไหล่ไปด้านหลังให้มากขึ้น",
        assist_good="ทำได้ดีมาก เปิดอกได้กว้าง ดึงไหล่ไปด้านหลังนิ่งจนครบเวลา",
        assist_needs="ตั้งใจดี เปิดอกและดึงไหล่ไปด้านหลังให้มากขึ้นอีกนิด",
    ),
    dict(
        key="front_hand_stretch",
        module="exercises.front_hand_stretch",
        cls="FrontHandStretchLeft",
        en="Front-hand (forearm) stretch (left)",
        display_th="ยืดข้อมือด้านหน้า (ซ้าย)",
        measure_desc=(
            "elbow extension (arm straight, ~165°) AND arm elevation "
            "(raised to ~shoulder height, ~90°). COCO-17 has no hand "
            "keypoints, so the wrist-direction difference vs the back-hand "
            "stretch is coaching text only"
        ),
        image_rel="front_hand_stretch/front_hand_stretch_01.jpg",
        image_shipped=False,
        needs_baseline=False,
        style="ทำได้ดีมาก เหยียดแขนให้ตรง ยกระดับไหล่ค้างไว้",
        detail_hint="เหยียดแขนซ้ายให้ตรง",
        assist_good="ทำได้ดีมาก เหยียดแขนตรงและยกได้ระดับไหล่ ค้างไว้นิ่ง",
        assist_needs="ตั้งใจดี เหยียดแขนซ้ายให้ตรงและยกขึ้นระดับไหล่",
    ),
    dict(
        key="back_hand_stretch",
        module="exercises.back_hand_stretch",
        cls="BackHandStretchLeft",
        en="Back-hand (forearm) stretch (left)",
        display_th="ยืดข้อมือด้านหลัง (ซ้าย)",
        measure_desc=(
            "elbow extension (arm straight, ~165°) AND arm elevation "
            "(raised to ~shoulder height, ~90°) — same arm geometry as "
            "the front-hand stretch; the palm-down difference is coaching text only"
        ),
        image_rel="back_hand_stretch/back_hand_stretch_01.jpg",
        image_shipped=False,
        needs_baseline=False,
        style="ทำได้ดีมาก เหยียดแขนคว่ำมือลง ยกระดับไหล่ค้างไว้",
        detail_hint="เหยียดแขนซ้ายให้ตรง คว่ำมือลง",
        assist_good="ทำได้ดีมาก เหยียดแขนตรงคว่ำมือลงได้นิ่ง ค้างจนครบเวลา",
        assist_needs="ตั้งใจดี เหยียดแขนซ้ายให้ตรงและคว่ำมือลง ยกระดับไหล่",
    ),
    dict(
        key="neck_flexion_stretch",
        module="exercises.neck_flexion_stretch",
        cls="NeckFlexionStretch",
        en="Neck flexion stretch",
        display_th="ก้มคอไปด้านหน้า",
        measure_desc=(
            "forward neck flexion, chin toward chest (target ~35°). Needs a "
            "three-quarter / side view — pure front collapses the ear-shoulder "
            "signal (same as the CVA metric)"
        ),
        image_rel="neck_flexion_stretch/neck_flexion_stretch_01.jpg",
        image_shipped=False,
        needs_baseline=False,
        style="ทำได้ดีมาก ก้มคางลงหาอก ค้างไว้ให้นิ่ง",
        detail_hint="ก้มคางลงหาอกอีกนิด",
        assist_good="ทำได้ดีมาก ก้มคางลงหาอกได้ลึก ทรงนิ่งจนครบเวลา",
        assist_needs="ตั้งใจดี ก้มคางลงหาอกอีกนิด ค้างไว้ให้นิ่ง",
    ),
]


# --- static cell bodies (shared by every notebook) ---------------------------
CELL_IMPORTS = '''import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path.cwd().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Point this at your own __DISPLAY_TH__ still (PNG/JPG, upper body fully visible).
# __IMAGE_NOTE__
IMAGE_PATH = PROJECT_ROOT / "data" / "__IMAGE_REL__"
assert IMAGE_PATH.exists(), f"missing image: {IMAGE_PATH} — drop a photo there first"'''

CELL_LOAD = """%matplotlib inline

frame_bgr = cv2.imread(str(IMAGE_PATH))
assert frame_bgr is not None, "cv2.imread returned None"
frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
H, W = frame_bgr.shape[:2]
print(f"image: {W}x{H}")

plt.figure(figsize=(8, 6))
plt.imshow(frame_rgb)
plt.axis("off")
plt.show()"""

CELL_POSE2D = """from pose2d import Pose2D
from engine.overlay import SKELETON  # COCO-17 bones

# lightweight+CPU keeps the notebook dependency-light and matches the neck demo.
# Swap to Pose2D(mode="balanced", accelerator="coreml") for the app's accuracy.
pose2d = Pose2D(device="cpu", mode="lightweight")
kps_2d, scores = pose2d.infer(frame_bgr)
print("kps:", kps_2d.shape, "scores:", scores.shape)
print("mean score:", float(scores.mean()))"""

CELL_OVERLAY = """fig, ax = plt.subplots(figsize=(8, 6))
ax.imshow(frame_rgb)

THRESH = 0.3
for a, b in SKELETON:
    if scores[a] < THRESH or scores[b] < THRESH:
        continue
    ax.plot(
        [kps_2d[a, 0], kps_2d[b, 0]],
        [kps_2d[a, 1], kps_2d[b, 1]],
        color="orange",
        linewidth=2,
    )

visible = scores >= THRESH
ax.scatter(
    kps_2d[visible, 0],
    kps_2d[visible, 1],
    s=30,
    c="lime",
    edgecolors="black",
    linewidths=0.5,
)
ax.set_title("RTMPose 2D keypoints (COCO-17)")
ax.axis("off")
plt.show()"""

CELL_LIFT3D = """from pose3d import Pose3D, coco17_to_h36m17

pose3d = Pose3D()  # auto-selects MPS on Apple Silicon

h36m = coco17_to_h36m17(kps_2d, scores)  # (17, 3) [x, y, score]
window = np.stack([h36m] * pose3d.window_size, axis=0)  # (27, 17, 3)
kps_3d = pose3d.infer(window, frame_h=H, frame_w=W)  # (17, 3)
print("3D kps shape:", kps_3d.shape)
print("(reminder: the 3D rig is VISUALIZATION ONLY; the score below uses 2D-direct)")"""

CELL_PLOT3D = """%matplotlib widget

# H36M-17 bones (pelvis-rooted).
H36M_SKELETON = [
    (0, 1), (1, 2), (2, 3),       # right leg
    (0, 4), (4, 5), (5, 6),       # left leg
    (0, 7), (7, 8), (8, 9), (9, 10),   # spine + head
    (8, 11), (11, 12), (12, 13),  # left arm
    (8, 14), (14, 15), (15, 16),  # right arm
]

X = kps_3d[:, 0]
Y = kps_3d[:, 2]   # depth -> matplotlib Y
Z = -kps_3d[:, 1]  # flip image-down to up

fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(111, projection="3d")

for a, b in H36M_SKELETON:
    ax.plot([X[a], X[b]], [Y[a], Y[b]], [Z[a], Z[b]], color="royalblue", linewidth=2)
ax.scatter(X, Y, Z, c="crimson", s=30)

max_range = np.array([np.ptp(X), np.ptp(Y), np.ptp(Z)]).max() / 2.0
mid = [X.mean(), Y.mean(), Z.mean()]
ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
ax.set_xlabel("X (left-right)")
ax.set_ylabel("Z (depth)")
ax.set_zlabel("Y (up)")
ax.view_init(elev=15, azim=-70)
ax.set_title("MotionBERT-Lite 3D pose (H36M-17) — visualization only")
plt.show()"""

CELL_MEASURE = """import time

from analysis.types import PoseFrame
from analysis.rules_hold import score_frame
from __MODULE__ import __CLS__

exercise = __CLS__()

frame = PoseFrame(
    timestamp=time.time(),
    keypoints_2d=kps_2d,
    scores=scores,
    frame_shape=(H, W),
    keypoints_3d=kps_3d,
)

__BASELINE_BLOCK__measured = exercise.measure(frame__BASELINE_ARG__)
in_target, violations = score_frame(exercise.target, measured)

print(f"exercise: {exercise.name}  ({exercise.display_th})")
print(f"target.hold_seconds: {exercise.target.hold_seconds}")
for j in exercise.target.joints:
    m = measured[j.name]
    print(f"  {j.name}: measured {m:+.2f}   target {j.target_deg:+.2f} +/- {j.tolerance_deg:.2f}")
print(f"\\nin_target: {in_target}")
print(f"violations ({len(violations)}):")
for v in violations:
    print(f"  - {v.name} (sev {v.severity:.2f}): {v.detail_th}")"""

BASELINE_BLOCK = """from calibration import BaselinePose

# Chest & shoulder scoring needs a NEUTRAL shoulder width to compare against
# (opening the chest widens apparent shoulder width). A single still has no
# separate neutral frame, so set BASELINE_SHOULDER_WIDTH_PX to the shoulder pixel
# width you measured in a relaxed photo. As a stand-in for the demo we derive a
# plausible neutral from the current width so a well-opened chest lands in-target
# — replace with your real measured value.
_cur_w = float(abs(kps_2d[6, 0] - kps_2d[5, 0]))  # R_shoulder.x - L_shoulder.x
BASELINE_SHOULDER_WIDTH_PX = _cur_w / 1.10
baseline = BaselinePose(
    shoulder_width_px=BASELINE_SHOULDER_WIDTH_PX,
    head_lateral_tilt_deg=0.0,
    shoulder_y_delta_norm=0.0,
    sample_count=1,
    captured_ts=0.0,
)
"""

CELL_LLM = '''import math
import re

from analysis.types import HoldAnalysis
from feedback.llm import ThaiCoachLLM
from feedback.prompt_th import build_hold_summary_prompt

QWEN_DIR = PROJECT_ROOT / "models" / "qwen3_5_4b_mxfp4"
assert QWEN_DIR.exists(), (
    f"missing Qwen weights: {QWEN_DIR} — run scripts/download_models.py"
)

# Stub a HoldAnalysis as if the user held the target pose for the full hold,
# inheriting the violations this static frame exhibits. Mirrors how
# rules_hold.score_hold builds the payload at COMPLETE.
TARGET_MS = int(exercise.target.hold_seconds * 1000)
max_sev = {v.name: v.severity for v in violations}
duration_pts = 50
mean_sev = (
    sum(s for s in max_sev.values() if not math.isnan(s)) / max(len(max_sev), 1)
    if max_sev else 0.0
)
precision_pts = int(round(30 * (1.0 - min(1.0, mean_sev))))
stability_pts = 20
components = {"duration": duration_pts, "precision": precision_pts, "stability": stability_pts}
analysis = HoldAnalysis(
    exercise_name=exercise.name,
    score=sum(components.values()),
    components=components,
    violations=violations,
    in_target_ms=TARGET_MS,
    drift_count=0,
)
print(f"stub score: {analysis.score}/100   components: {analysis.components}")

# ---- Tighter coach voice: custom system prompt + few-shot priming ----
SYSTEM_TH_HOLD_CONCISE = (
    "คุณเป็นโค้ชยืดเหยียดที่พูดสั้น กระชับ เป็นภาษาไทย "
    "ตอบเป็นวลีสั้น ๆ 2-3 วลีในประโยคเดียว เริ่มด้วยคำชม แล้วบอกสิ่งที่ต้องปรับให้ชัด "
    'เลียนสไตล์ตัวอย่างนี้: "__STYLE__" '
    'ห้ามใช้ Markdown หัวข้อ หรือบุลเล็ต ห้ามใช้ภาษาอังกฤษ ห้ามตอบเกิน 3 วลี ห้ามขึ้นต้นด้วย "ผล" หรือคำนำใด ๆ'
)


def _summary(score, dur, prec, stab, obs):
    return (
        f"ผลการทำท่า {exercise.display_th}: คะแนนรวม {score}/100\\n"
        f"  ระยะเวลา: {dur}/50\\n"
        f"  ความแม่นยำ: {prec}/30\\n"
        f"  ความนิ่ง: {stab}/20\\n"
        f"ข้อสังเกต: {obs}\\n"
        "ช่วยสรุปสั้น ๆ เป็นภาษาไทยว่าทำดีตรงไหน ควรปรับตรงไหน"
    )


FEW_SHOTS = [
    {"user": _summary(95, 50, 28, 17, "(ไม่มี)"), "assistant": "__ASSIST_GOOD__"},
    {"user": _summary(68, 35, 18, 15, "__DETAIL_HINT__ (ระดับ 0.60)"), "assistant": "__ASSIST_NEEDS__"},
]


def generate_concise(coach, analysis, exercise, max_tokens=96):
    """Bypass ThaiCoachLLM.generate to inject the system prompt + few-shot pairs.
    Reuses the model objects already loaded inside `coach`."""
    from mlx_vlm import generate as mlx_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    user = build_hold_summary_prompt(analysis, exercise)
    messages = [{"role": "system", "content": SYSTEM_TH_HOLD_CONCISE}]
    for ex in FEW_SHOTS:
        messages.append({"role": "user", "content": ex["user"]})
        messages.append({"role": "assistant", "content": ex["assistant"]})
    messages.append({"role": "user", "content": user})

    prompt = apply_chat_template(
        coach._processor, coach._config, messages, num_images=0, enable_thinking=False
    )
    result = mlx_generate(
        coach._model, coach._processor, prompt=prompt, max_tokens=max_tokens, verbose=False
    )
    text = getattr(result, "text", str(result))
    return re.sub(r"<think>.*?</think>\\s*", "", text, flags=re.DOTALL).strip()


t0 = time.time()
coach = ThaiCoachLLM(model_dir=QWEN_DIR)
print(f"loaded in {time.time() - t0:.1f}s")

t0 = time.time()
coach.warmup()
print(f"warmup in {time.time() - t0:.1f}s")

t0 = time.time()
coach_text = generate_concise(coach, analysis, exercise)
print(f"generated in {time.time() - t0:.1f}s\\n")
print(coach_text)'''

CELL_TTS = """import os
import wave

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(PROJECT_ROOT / ".env")
tts_client = genai.Client(api_key=os.environ["google_ai_studio_api_key"])

# Speak only the concise coach line so the audio matches the on-screen text 1:1.
tts_script = coach_text
print(f"--- tts_script ({len(tts_script)} chars) ---")
print(repr(tts_script))

tts_response = tts_client.models.generate_content(
    model="gemini-2.5-flash-preview-tts",
    contents=tts_script,
    config=types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Charon")
            )
        ),
    ),
)

if not tts_response.candidates:
    raise RuntimeError("TTS returned no candidates")
cand = tts_response.candidates[0]
if cand.content is None or not getattr(cand.content, "parts", None):
    raise RuntimeError(
        f"TTS produced no audio content. "
        f"finish_reason={getattr(cand, 'finish_reason', None)} "
        f"safety_ratings={getattr(cand, 'safety_ratings', None)}"
    )
part = cand.content.parts[0]
if part.inline_data is None:
    raise RuntimeError("TTS part has no inline_data")

pcm = part.inline_data.data
wav_path = PROJECT_ROOT / "notebooks" / "data" / "__WAV__"
wav_path.parent.mkdir(parents=True, exist_ok=True)
with wave.open(str(wav_path), "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(24000)
    wf.writeframes(pcm)
print(f"\\nwrote {len(pcm)} bytes of PCM -> {wav_path}")"""

CELL_PLAY = """from IPython.display import Audio

Audio(str(wav_path), autoplay=False)"""


def build_notebook(cfg: dict) -> nbformat.NotebookNode:
    image_note = (
        "(this folder's data dir already ships sample images)"
        if cfg["image_shipped"]
        else "(no sample shipped yet — add one image at this path before running)"
    )
    imports = (
        CELL_IMPORTS.replace("__DISPLAY_TH__", cfg["display_th"])
        .replace("__IMAGE_NOTE__", image_note)
        .replace("__IMAGE_REL__", cfg["image_rel"])
    )

    baseline_block = BASELINE_BLOCK if cfg["needs_baseline"] else ""
    baseline_arg = ", baseline" if cfg["needs_baseline"] else ""
    measure = (
        CELL_MEASURE.replace("__MODULE__", cfg["module"])
        .replace("__CLS__", cfg["cls"])
        .replace("__BASELINE_BLOCK__", baseline_block)
        .replace("__BASELINE_ARG__", baseline_arg)
    )

    llm = (
        CELL_LLM.replace("__STYLE__", cfg["style"])
        .replace("__ASSIST_GOOD__", cfg["assist_good"])
        .replace("__ASSIST_NEEDS__", cfg["assist_needs"])
        .replace("__DETAIL_HINT__", cfg["detail_hint"])
    )

    tts = CELL_TTS.replace("__WAV__", f"{cfg['key']}_coach.wav")

    title_md = (
        f"# {cfg['en']} — 2D demo\n\n"
        f"Run a single still image of the **{cfg['display_th']}** stretch through the project's pose stack:\n\n"
        "1. Load image\n"
        "2. RTMPose (via `Pose2D`) → 17 COCO-2D keypoints + skeleton overlay\n"
        "3. MotionBERT-Lite (via `Pose3D`) → rotatable 3D rig — **visualization only** "
        "(the score does NOT use 3D; see CLAUDE.md “2D-direct measurement”)\n"
        f"4. `{cfg['cls']}.measure` → {cfg['measure_desc']}\n"
        "5. `analysis.rules_hold.score_frame` → in-target check + per-joint violations "
        "(what the live `HoldFSM` consumes every frame)\n"
        "6. `ThaiCoachLLM.generate(HoldAnalysis, exercise=...)` → Thai summary text\n"
        "7. Gemini TTS → speak the feedback\n\n"
        "Sibling of `neck_stretch_test_pipeline/neck_stretch_single_frame_endtoend.ipynb`. "
        "For the rotatable 3D plot install the `ipympl` widget backend "
        "(`uv add --dev jupyter ipympl`), then run `uv run jupyter lab`."
    )

    cells = [
        new_markdown_cell(title_md),
        new_code_cell(imports),
        new_markdown_cell("## 1. Load and display the image"),
        new_code_cell(CELL_LOAD),
        new_markdown_cell(
            "## 2. 2D pose with RTMPose\n\n"
            "Project `Pose2D` wrapper (YOLOX + RTMPose, ONNX). Returns 17 COCO-format "
            "keypoints + per-joint confidences."
        ),
        new_code_cell(CELL_POSE2D),
        new_code_cell(CELL_OVERLAY),
        new_markdown_cell(
            "## 3. Lift to 3D with MotionBERT-Lite (visualization only)\n\n"
            "MotionBERT expects a 27-frame H36M-17 window; for a still we tile the same "
            "pose across the window. **This 3D rig does not feed the score** — the "
            "exercise is measured 2D-direct below. For seated / upper-body framing the "
            "lift is often structurally off (crossed/elongated lower body); that's expected."
        ),
        new_code_cell(CELL_LIFT3D),
        new_markdown_cell(
            "## 4. Rotatable 3D plot\n\n"
            "Switches to the `ipympl` backend so the figure becomes a draggable widget."
        ),
        new_code_cell(CELL_PLOT3D),
        new_markdown_cell(
            "## 5. 2D-direct measurement + frame scoring\n\n"
            "Wrap the arrays into a `PoseFrame`, instantiate the exercise, and call "
            "`.measure(frame)` — the same call the live loop makes every frame. Then "
            "`analysis.rules_hold.score_frame(target, measured)` returns the **in-target** "
            "boolean (consumed by `HoldFSM`) and the per-joint **violations** (consumed by "
            "the live LLM). This is what actually drives the score."
        ),
        new_code_cell(measure),
        new_markdown_cell(
            "## 6. Thai coaching text from on-device LLM (Qwen3.5-4B mxfp4)\n\n"
            "A single still has no temporal context, so we **stub** a `HoldAnalysis` "
            "simulating a clean full hold and let the score reflect only the posture. We "
            "override the system prompt with a tighter coach voice + two few-shot examples "
            "(adapted to this exercise) and feed a custom `messages` list directly to "
            "`mlx_vlm.generate`, reusing the already-loaded model on `coach._model`. The "
            "**first** call triggers MLX compilation (~10–30 s on Apple Silicon)."
        ),
        new_code_cell(llm),
        new_markdown_cell(
            "## 7. Speak the feedback — Gemini TTS\n\n"
            "Gemini 2.5 Flash TTS, `Charon` voice, 24 kHz mono PCM in a WAV container. "
            "Reads `google_ai_studio_api_key` from `.env`. Writes to "
            f"`notebooks/data/{cfg['key']}_coach.wav`."
        ),
        new_code_cell(tts),
        new_markdown_cell("## 8. Play the result inline"),
        new_code_cell(CELL_PLAY),
    ]

    nb = new_notebook(cells=cells)
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "new-workout-ai (3.12.13)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12.13"},
    }
    return nb


def main() -> None:
    for cfg in CONFIGS:
        folder = NOTEBOOKS_DIR / f"{cfg['key']}_test_pipeline"
        folder.mkdir(parents=True, exist_ok=True)
        nb = build_notebook(cfg)
        nbformat.validate(nb)
        out = folder / f"{cfg['key']}_single_frame_endtoend.ipynb"
        nbformat.write(nb, str(out))
        print(f"wrote {out.relative_to(NOTEBOOKS_DIR.parent)}")

        # Create the data dir + a note so the user knows where to drop a still.
        data_dir = NOTEBOOKS_DIR.parent / "data" / cfg["key"]
        data_dir.mkdir(parents=True, exist_ok=True)
        if not cfg["image_shipped"]:
            readme = data_dir / "README.md"
            if not readme.exists():
                readme.write_text(
                    f"# {cfg['en']} sample\n\n"
                    f"Drop one still image here named `{Path(cfg['image_rel']).name}` "
                    f"(PNG/JPG, upper body fully visible) to run "
                    f"`notebooks/{cfg['key']}_test_pipeline/"
                    f"{cfg['key']}_single_frame_endtoend.ipynb`.\n"
                )


if __name__ == "__main__":
    main()
