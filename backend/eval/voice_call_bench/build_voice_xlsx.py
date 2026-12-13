"""Build voice_call_emotion_test.xlsx from the VM's results (same layout as angry_calls_emotion_test.xlsx).

Inputs (data/): lines_with_text_results.json (the 309 text-benchmark lines, their labels and text-model
answers), matches.json (where each line was found in its recording) and voice_preds.json (each voice
model's answer per line), the last two copied back from the VM.

Besides each voice model alone, the sheet shows the app's blend ("voice + words", emotions.fuse) of each
voice model with RoBERTa-large ONNX reading the words, computed here with the app's own code.

Run from backend/ with the backend venv:
    .venv/bin/python -I eval/voice_call_bench/build_voice_xlsx.py <out.xlsx>
openpyxl must be importable (set PYTHONPATH to a folder that has it if the venv does not).
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # backend/, for app.*

from openpyxl import Workbook  # noqa: E402
from openpyxl.comments import Comment  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side  # noqa: E402
from openpyxl.utils import get_column_letter as col  # noqa: E402

from app.config import settings  # noqa: E402
from app.emotions import EmotionResult, fuse  # noqa: E402
from app.recognition import OnnxEmotionAnalyzer  # noqa: E402

OUT = Path(sys.argv[1])
DATA = Path(os.environ.get("VB_DATA", HERE / "data"))  # VB_DATA: another folder with the same files (tests)
lines = json.load(open(DATA / "lines_with_text_results.json"))
matches = {m["id"]: m for m in json.load(open(DATA / "matches.json"))}
voice = json.load(open(DATA / "voice_preds.json"))

TABS = ["sadness", "anger", "fear", "disgust", "joy", "surprise", "neutral"]
NEG = ["anger", "disgust", "fear", "sadness"]
GROUP = {e: "Negative" for e in NEG} | {"joy": "Positive", "surprise": "Other", "neutral": "Neutral"}
VOICE_KEYS = [k for k in ("e2v-base", "e2v-large", "sensevoice", "wavlm-msp") if k in voice["models"]]
TEXT_LABEL = "RoBERTa-large · ONNX int8 (fast)"

# --- the words: RoBERTa-large ONNX scores for each line, with the app's own analyzer ---------------------
reader = OnnxEmotionAnalyzer(settings, "j-hartmann/emotion-english-roberta-large")
reader.warmup()
if not reader.state.ready:
    sys.exit(f"text model failed to load: {reader.state.error}")
text_reading = {ln["id"]: reader.classify(ln["text"]) for ln in lines}

# --- one row per line that was found in its recording ---------------------------------------------------
columns = [("Text", None)]
columns += [(voice["models"][k]["label"], ("voice", k)) for k in VOICE_KEYS]
columns += [(f"{voice['models'][k]['label']} + words", ("fused", k)) for k in VOICE_KEYS]
columns += [(f"Words only ({TEXT_LABEL})", ("text", None)), ("How clear", None), ("Clip (s)", None),
            ("Match score", None)]
MODEL_COLS = [i for i, (_, kind) in enumerate(columns) if kind]  # 0-based positions of answer columns

rows = {e: [] for e in TABS}
missing = {e: 0 for e in TABS}
for ln in lines:
    m = matches.get(ln["id"])
    have = m and m.get("found") and all(str(ln["id"]) in voice["models"][k]["preds"] for k in VOICE_KEYS)
    if not have:
        missing[ln["emotion"]] += 1
        continue
    row = [ln["text"]]
    for k in VOICE_KEYS:
        row.append(voice["models"][k]["preds"][str(ln["id"])]["label"])
    for k in VOICE_KEYS:
        p = voice["models"][k]["preds"][str(ln["id"])]
        v = EmotionResult(p["label"], p["confidence"], p["scores"], source="voice")
        row.append(fuse(v, text_reading[ln["id"]]).label)
    row += [text_reading[ln["id"]].label, ln["strength"], m["seconds"], m["score"]]
    rows[ln["emotion"]].append(row)

# --- styles ------------------------------------------------------------------------------------------------
F = "Arial"
H_FONT, B_FONT, T_FONT = Font(name=F, bold=True, color="FFFFFF"), Font(name=F, bold=True), Font(name=F, bold=True, size=13)
N_FONT, BLUE, GREY = Font(name=F), Font(name=F, color="0000FF"), Font(name=F, italic=True, color="666666")
H_FILL, SUB_FILL = PatternFill("solid", fgColor="2F4F6F"), PatternFill("solid", fgColor="E8EEF4")
THIN = Border(bottom=Side(style="thin", color="BBBBBB"))
WRAP = Alignment(wrap_text=True, vertical="top")
PCT = "0%"

wb = Workbook()
S = wb.active
S.title = "Summary"

# --- one tab per emotion -----------------------------------------------------------------------------------
last_row = {}
for e in TABS:
    ws = wb.create_sheet(e.capitalize())
    for j, (name, _) in enumerate(columns, 1):
        c = ws.cell(1, j, name)
        c.font, c.fill, c.alignment = H_FONT, H_FILL, Alignment(wrap_text=True, vertical="center")
    for i, row in enumerate(rows[e], 2):
        for j, v in enumerate(row, 1):
            c = ws.cell(i, j, v)
            c.font = N_FONT
            if j == 1:
                c.alignment = WRAP
    last_row[e] = max(2, len(rows[e]) + 1)
    ws.column_dimensions["A"].width = 60
    for j in range(2, len(columns) + 1):
        ws.column_dimensions[col(j)].width = 16
    ws.row_dimensions[1].height = 45
    ws.freeze_panes = "B2"


def rng(e, j):  # the answers of the model in column j (1-based) on tab e
    return f"'{e.capitalize()}'!{col(j)}$2:{col(j)}${last_row[e]}"


# --- Summary -----------------------------------------------------------------------------------------------
n_models = len(MODEL_COLS)
S.cell(1, 1, "Voice emotion benchmark on real US calls: 4 voice models, alone and blended with the words").font = T_FONT
hdr = ["Emotion", "Group", "Lines", "Clear"] + [columns[i][0] for i in MODEL_COLS]
for j, h in enumerate(hdr, 1):
    c = S.cell(3, j, h)
    c.font, c.fill, c.alignment = H_FONT, H_FILL, Alignment(wrap_text=True, vertical="center")
S.row_dimensions[3].height = 60
S.cell(4, 1, "Accuracy: share of lines where the model named the line's emotion").font = GREY
r0 = 5
for i, e in enumerate(TABS):
    r = r0 + i
    S.cell(r, 1, e.capitalize()).font = B_FONT
    S.cell(r, 2, GROUP[e]).font = N_FONT
    S.cell(r, 3, f"=COUNTA('{e.capitalize()}'!A$2:A${last_row[e]})").font = N_FONT
    clear_col = col(len(columns) - 2)
    S.cell(r, 4, f"=COUNTIF('{e.capitalize()}'!{clear_col}$2:{clear_col}${last_row[e]},\"clear\")").font = N_FONT
    for k, mc in enumerate(MODEL_COLS):
        c = S.cell(r, 5 + k, f'=IF($C{r}=0,"",COUNTIF({rng(e, mc + 1)},"{e}")/$C{r})')
        c.number_format, c.font = PCT, N_FONT
r_last = r0 + len(TABS) - 1
r = r_last + 1
S.cell(r, 1, "Average over the 7 emotions").font = B_FONT
for k in range(n_models):
    L = col(5 + k)
    c = S.cell(r, 5 + k, f"=AVERAGE({L}{r0}:{L}{r_last})")
    c.number_format, c.font = PCT, B_FONT
r_avg = r
r = r_avg + 1
S.cell(r, 1, "Overall accuracy (all lines)").font = B_FONT
for k, mc in enumerate(MODEL_COLS):
    hits = "+".join(f'COUNTIF({rng(e, mc + 1)},"{e}")' for e in TABS)
    c = S.cell(r, 5 + k, f"=IF(SUM($C${r0}:$C${r_last})=0,\"\",({hits})/SUM($C${r0}:$C${r_last}))")
    c.number_format, c.font = PCT, B_FONT

r += 2
S.cell(r, 1, "Tough mode (negative = sadness, anger, fear, disgust)").font = GREY
neg_rows = [r0 + TABS.index(e) for e in TABS if e in NEG]
calm_rows = [r0 + TABS.index(e) for e in TABS if e not in NEG]
NEG_SET = '{"anger","disgust","fear","sadness"}'
r += 1
S.cell(r, 1, "Negative lines caught (said any negative emotion)").font = N_FONT
for k, mc in enumerate(MODEL_COLS):
    caught = "+".join(f"SUMPRODUCT(COUNTIF({rng(e, mc + 1)},{NEG_SET}))" for e in TABS if e in NEG)
    total = "+".join(f"$C${x}" for x in neg_rows)
    c = S.cell(r, 5 + k, f'=IF(({total})=0,"",({caught})/({total}))')
    c.number_format, c.font = PCT, N_FONT
r += 1
S.cell(r, 1, "Calm lines flagged negative (false alarm)").font = N_FONT
for k, mc in enumerate(MODEL_COLS):
    flagged = "+".join(f"SUMPRODUCT(COUNTIF({rng(e, mc + 1)},{NEG_SET}))" for e in TABS if e not in NEG)
    total = "+".join(f"$C${x}" for x in calm_rows)
    c = S.cell(r, 5 + k, f'=IF(({total})=0,"",({flagged})/({total}))')
    c.number_format, c.font = PCT, N_FONT
r += 1
S.cell(r, 1, "Answered neutral (share of all lines)").font = N_FONT
for k, mc in enumerate(MODEL_COLS):
    neutral = "+".join(f'COUNTIF({rng(e, mc + 1)},"neutral")' for e in TABS)
    c = S.cell(r, 5 + k, f"=IF(SUM($C${r0}:$C${r_last})=0,\"\",({neutral})/SUM($C${r0}:$C${r_last}))")
    c.number_format, c.font = PCT, N_FONT

r += 2
S.cell(r, 1, "Time per line (ms)").font = B_FONT
for k, mc in enumerate(MODEL_COLS):
    kind, key = columns[mc][1]
    if kind == "voice":
        c = S.cell(r, 5 + k, voice["models"][key]["median_ms"])
        c.font, c.number_format = BLUE, "0"
        c.comment = Comment(f"Measured on the VM ({voice.get('cpu')} CPUs), 1 thread, median over all clips; "
                            f"p90 {voice['models'][key]['p90_ms']} ms.", "benchmark")
r_ms = r

r += 2
S.cell(r, 1, "Lines not found in their recording (left out above)").font = N_FONT
S.cell(r, 3, sum(missing.values())).font = BLUE
r += 2
notes = [
    "How to read this",
    "Each line is a real caller's turn from the text benchmark (angry_calls_emotion_test.xlsx), cut out of the "
    "call's own recording on the VM. The emotion of each tab is the line's label from that benchmark.",
    "Important: those labels were given by reading the words, not by listening. So this measures how often a "
    "voice model agrees with what the words say. A caller can say angry words calmly; the voice model is then "
    "right to hear neutral but counts as wrong here.",
    "'+ words' columns: the app's blend of that voice model with RoBERTa-large ONNX reading the words "
    "(backend/app/emotions.py fuse: the voice leads when it sounds emotional, the words decide when it sounds neutral).",
    "Time per line (blue): typical (median) time for one line on the VM, 1 CPU thread per model. "
    "Blue numbers are measured inputs; everything else is a formula over the tabs.",
    "Each clip is the caller's channel from 0.15 s before the first matched word to 0.25 s after the last; the "
    "recordings are 8 kHz phone audio, resampled to 16 kHz as the app does.",
]
for i, t in enumerate(notes):
    c = S.cell(r + i, 1, t)
    c.font = B_FONT if i == 0 else N_FONT
    c.alignment = Alignment(wrap_text=True, vertical="top")
    S.merge_cells(start_row=r + i, start_column=1, end_row=r + i, end_column=4 + n_models)
    S.row_dimensions[r + i].height = 15 if i == 0 else 32
S.column_dimensions["A"].width = 44
S.column_dimensions["B"].width = 11
for j in range(3, 5 + n_models):
    S.column_dimensions[col(j)].width = 9 if j < 5 else 15
for j in range(1, 5 + n_models):
    S.cell(r_avg, j).border = Border(top=Side(style="thin", color="888888"))
S.freeze_panes = "E4"

# --- Confusion -------------------------------------------------------------------------------------------
C = wb.create_sheet("Confusion")
C.cell(1, 1, "What each model said (columns) for lines whose emotion is the row").font = T_FONT
said = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
r = 3
for mc in MODEL_COLS:
    C.cell(r, 1, columns[mc][0]).font = B_FONT
    r += 1
    C.cell(r, 1, "Line's emotion \\ model said").font = H_FONT
    C.cell(r, 1).fill = H_FILL
    for j, s in enumerate(said, 2):
        c = C.cell(r, j, s)
        c.font, c.fill = H_FONT, H_FILL
    C.cell(r, len(said) + 2, "Lines").font = H_FONT
    C.cell(r, len(said) + 2).fill = H_FILL
    for e in TABS:
        r += 1
        C.cell(r, 1, e.capitalize()).font = N_FONT
        for j, s in enumerate(said, 2):
            C.cell(r, j, f'=COUNTIF({rng(e, mc + 1)},"{s}")').font = N_FONT
        C.cell(r, len(said) + 2, f"=SUM(B{r}:{col(len(said) + 1)}{r})").font = B_FONT
    r += 2
C.column_dimensions["A"].width = 30
for j in range(2, len(said) + 3):
    C.column_dimensions[col(j)].width = 10

wb.save(OUT)
found = sum(len(v) for v in rows.values())
print(f"wrote {OUT}: {found} lines with clips ({sum(missing.values())} not found); models: {VOICE_KEYS}")
