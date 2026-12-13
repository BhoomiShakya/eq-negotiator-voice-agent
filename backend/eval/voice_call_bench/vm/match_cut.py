"""Find each benchmark line in the recordings and cut it out as its own 16 kHz clip.

lines.json holds the 309 lines of the text benchmark (id + the line as the bot's own ASR wrote it, names
masked as [name]). Each line is fuzzy-matched against every call's Whisper words (words/<call>.json), per
channel; the best match gives the call, the channel and the start/end time. The clip is that channel from
0.15 s before the first matched word to 0.25 s after the last one, resampled to 16 kHz (as the app does).

Writes clips/<line id>.wav and out/matches.json (per line: call, channel, times, match score, whether
another call matched almost as well). No transcript text is written out.
Usage: match_cut.py [minimum score, default 85]
"""
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from rapidfuzz import fuzz
from scipy.signal import resample_poly

ROOT = Path(os.environ.get("VB_ROOT", "/skit/voicebench"))
MIN_SCORE = float(sys.argv[1]) if len(sys.argv) > 1 else 85.0
PAD_BEFORE, PAD_AFTER = 0.15, 0.25


def norm(s: str) -> str:
    s = s.lower().replace("[name]", " ").replace("—", " ").replace("-", " ")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return " ".join(s.split())


# one searchable text per (call, channel), with a map from character offset to word index
docs = []
for f in sorted((ROOT / "words").glob("*.json")):
    d = json.load(open(f))
    for ch in sorted({w[0] for w in d["words"]}):
        words = [w for w in d["words"] if w[0] == ch]
        text, starts = "", []
        for w in words:
            t = norm(w[3])
            if not t:
                continue
            if text:
                text += " "
            starts.append((len(text), w))
            text += t
        if text:
            docs.append({"call": f.stem, "ch": ch, "text": text, "starts": starts, "vocab": set(text.split())})

lines = json.load(open(ROOT / "lines.json"))
matches = []
for ln in lines:
    q = norm(ln["text"])
    qv = set(q.split())
    # only align against the calls that share the most words with the line (fast, and plenty)
    cands = sorted(docs, key=lambda d: -len(qv & d["vocab"]))[:25]
    scored = []
    for d in cands:
        a = fuzz.partial_ratio_alignment(q, d["text"])
        if a is not None:
            scored.append((a.score, d, a))
    scored.sort(key=lambda x: -x[0])
    if not scored or scored[0][0] < MIN_SCORE:
        matches.append({"id": ln["id"], "found": False, "score": round(scored[0][0], 1) if scored else 0})
        continue
    score, d, a = scored[0]
    runner_up = next((s for s, d2, _ in scored[1:] if d2["call"] != d["call"]), 0.0)
    in_span = [w for off, w in d["starts"] if a.dest_start <= off < a.dest_end]
    if not in_span:
        matches.append({"id": ln["id"], "found": False, "score": round(score, 1)})
        continue
    start, end = in_span[0][1], in_span[-1][2]
    matches.append({"id": ln["id"], "found": True, "call": d["call"], "channel": d["ch"], "score": round(score, 1),
                    "runner_up": round(runner_up, 1), "start": start, "end": end})

# cut the clips
by_call = {}
for m in matches:
    if m["found"]:
        by_call.setdefault(m["call"], []).append(m)
for call, ms in by_call.items():
    f = next((ROOT / "audio").glob(f"{call}.*"))
    x, sr = sf.read(str(f), dtype="float32", always_2d=True)
    for m in ms:
        a = max(0, int((m["start"] - PAD_BEFORE) * sr))
        b = min(len(x), int((m["end"] + PAD_AFTER) * sr))
        y = x[a:b, m["channel"]]
        if sr != 16000:
            y = resample_poly(y, 16000, sr).astype(np.float32)
        sf.write(str(ROOT / "clips" / f"{m['id']}.wav"), y, 16000, subtype="PCM_16")
        m["seconds"] = round(len(y) / 16000, 2)
        m["sample_rate_in_recording"] = sr

json.dump(matches, open(ROOT / "out" / "matches.json", "w"), indent=1)
found = [m for m in matches if m["found"]]
print(f"{len(found)} of {len(lines)} lines found (score >= {MIN_SCORE}); "
      f"close second match in another call: {sum(m['runner_up'] >= m['score'] - 2 for m in found)}")
print("score buckets:", sorted(Counter(int(m["score"] // 5 * 5) for m in matches).items()))
secs = [m["seconds"] for m in found]
if secs:
    print(f"clip length: median {np.median(secs):.1f}s, min {min(secs):.1f}s, max {max(secs):.1f}s")
