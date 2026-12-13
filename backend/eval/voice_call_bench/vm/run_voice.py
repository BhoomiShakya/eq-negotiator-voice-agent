"""Run every voice model in the app's catalogue on every cut clip, exactly as the app runs it.

Uses the app's own code (app/recognition.py readers, app/voice_models.py catalogue), copied next to this
script, so the benchmark and the UI cannot drift apart. One CPU thread per model, as on a busy bot server.
Writes out/voice_preds.json: per model, per line id: label, confidence, the 7 scores, ms; plus timings.
No text is involved.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
ROOT = Path(os.environ.get("VB_ROOT", "/skit/voicebench"))
sys.path.insert(0, str(ROOT / "app_code"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

from app.config import settings  # noqa: E402
from app.recognition import VOICE_READERS  # noqa: E402
from app.voice_models import CATALOG  # noqa: E402

clips = {int(p.stem): sf.read(str(p), dtype="float32")[0] for p in sorted((ROOT / "clips").glob("*.wav"))}
print(f"{len(clips)} clips, {sum(len(x) for x in clips.values()) / 16000 / 60:.1f} min of audio", flush=True)
keys = sys.argv[1:] or [m.key for m in CATALOG]
out_file = ROOT / "out" / "voice_preds.json"
out = json.load(open(out_file)) if out_file.exists() else {"models": {}, "cpu": os.cpu_count()}
for spec in CATALOG:
    if spec.key not in keys:
        continue
    reader = VOICE_READERS[spec.kind](settings, spec.repo)
    t0 = time.perf_counter()
    reader.warmup()
    if not reader.state.ready:
        print(f"{spec.key}: failed to load: {reader.state.error}", flush=True)
        continue
    preds, times = {}, []
    for lid, x in clips.items():
        t = time.perf_counter()
        r = reader.classify(np.asarray(x, dtype=np.float32))
        ms = (time.perf_counter() - t) * 1000
        times.append((len(x) / 16000, ms))
        preds[lid] = {"label": r.label, "confidence": round(r.confidence, 4),
                      "scores": {k: round(v, 4) for k, v in r.scores.items()}, "ms": round(ms, 1)}
        if hasattr(reader, "last_unknown"):
            preds[lid]["unknown"] = round(reader.last_unknown, 4)
    ms_sorted = sorted(m for _, m in times)
    per_sec = sorted(m / max(s, 0.5) for s, m in times)
    out["models"][spec.key] = {"label": spec.label, "load_s": round(time.perf_counter() - t0, 1),
                               "median_ms": round(ms_sorted[len(ms_sorted) // 2], 1),
                               "p90_ms": round(ms_sorted[int(len(ms_sorted) * 0.9)], 1),
                               "median_ms_per_audio_s": round(per_sec[len(per_sec) // 2], 1), "preds": preds}
    json.dump(out, open(out_file, "w"))
    print(f"{spec.key}: median {out['models'][spec.key]['median_ms']} ms per line, "
          f"p90 {out['models'][spec.key]['p90_ms']} ms", flush=True)
    del reader
print("run_voice done")
