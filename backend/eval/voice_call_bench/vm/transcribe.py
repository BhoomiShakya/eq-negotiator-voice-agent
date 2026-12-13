"""Word timings for every downloaded recording (faster-whisper), so each benchmark line can be found in it.

Each channel is transcribed on its own: if the recording is stereo (bot and caller on separate channels),
the caller's words then come with the caller's channel, and clips are cut from that channel only.
Writes words/<call>.json = {"sr", "channels", "seconds", "words": [[channel, start, end, word], ...]}.
Usage: transcribe.py [whisper model, default small.en] [cpu threads, default all]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from scipy.signal import resample_poly

ROOT = Path(os.environ.get("VB_ROOT", "/skit/voicebench"))
MODEL = sys.argv[1] if len(sys.argv) > 1 else "small.en"
THREADS = int(sys.argv[2]) if len(sys.argv) > 2 else os.cpu_count()

model = WhisperModel(MODEL, device="cpu", compute_type="int8", cpu_threads=THREADS, download_root=str(ROOT / "hf" / "whisper"))
files = sorted((ROOT / "audio").iterdir())
t_all, audio_all = time.perf_counter(), 0.0
for n, f in enumerate(files, 1):
    out = ROOT / "words" / f"{f.stem}.json"
    if out.exists():
        continue
    x, sr = sf.read(str(f), dtype="float32", always_2d=True)
    res = {"sr": sr, "channels": int(x.shape[1]), "seconds": round(len(x) / sr, 2), "words": []}
    for ch in range(x.shape[1]):
        y = x[:, ch]
        if sr != 16000:
            y = resample_poly(y, 16000, sr).astype(np.float32)
        if np.abs(y).max() < 1e-4:  # a silent channel
            continue
        segments, _ = model.transcribe(y, language="en", beam_size=1, word_timestamps=True, vad_filter=True,
                                       condition_on_previous_text=False)
        for seg in segments:
            for w in seg.words or []:
                res["words"].append([ch, round(w.start, 2), round(w.end, 2), w.word])
    json.dump(res, open(out, "w"))
    audio_all += res["seconds"]
    if n % 10 == 0 or n == len(files):
        took = time.perf_counter() - t_all
        print(f"{n}/{len(files)} files | {audio_all / 60:.0f} min of audio in {took / 60:.1f} min "
              f"({audio_all / max(took, 1e-6):.1f}x real time)", flush=True)
print("transcribe done")
