"""Emotion -> speech, through edge-tts (neural voices, no API key).

What the free Edge endpoint allows: one rate / pitch / volume per request. It rejects Azure's
"speaking style" SSML (`mstts:express-as`) and also `<break>`, `<emphasis>` and pitch contours (all
return "no audio"; checked against edge-tts 7.3.1). So the emotion cannot come from a trained
"sad voice". It has to come from *how the reply is delivered*, and one flat setting for a whole
reply sounds like a robot with a mood dial. A real caller's delivery moves:

  * sadness trails off: each phrase a little lower, slower and quieter, with long pauses;
  * anger is clipped and gets louder, short phrases a touch faster, a firm drop at the end;
  * joy brightens and lifts on questions and exclamations;
  * surprise starts high and quick and then settles;
  * fear is quick and uneven, getting quieter;
  * disgust drags and drops, with slow pauses.

So a reply is split into phrases (sentences, and long sentences at commas), each phrase is spoken with
its own rate / pitch / volume following that contour, and the clips are joined with pauses of our own
(the endpoint cannot insert them). Every question also lifts a little in any emotion.

The base PROSODY numbers are also sent to the browser so its built-in speech synthesis (the fallback
when edge-tts is unreachable) sounds roughly consistent.

I cannot listen to the result, only measure it (tests/test_tts.py and the checks in the README). The
numbers below are starting points to tune by ear.
"""
from __future__ import annotations

import asyncio
import io
import re
import wave
from dataclasses import dataclass

import av
import edge_tts
import numpy as np

# Base delivery per emotion: rate / volume in percent, pitch in Hz, relative to the voice's default.
PROSODY: dict[str, dict[str, int]] = {
    "joy":      {"rate": +8,  "pitch": +6,  "volume": +5},
    "sadness":  {"rate": -14, "pitch": -6,  "volume": -8},
    "anger":    {"rate": +6,  "pitch": -3,  "volume": +12},
    "fear":     {"rate": +6,  "pitch": +4,  "volume": -4},
    "surprise": {"rate": +10, "pitch": +10, "volume": +5},
    "disgust":  {"rate": -8,  "pitch": -8,  "volume": 0},
    "neutral":  {"rate": 0,   "pitch": 0,   "volume": 0},
}

# Silence between phrases, in ms, by what ended the previous phrase; scaled per emotion.
GAP_MS = {"sentence": 260, "clause": 110}
GAP_SCALE = {"sadness": 1.6, "disgust": 1.3, "joy": 0.9, "fear": 0.85, "anger": 0.8, "surprise": 1.0, "neutral": 1.0}
TAIL_MS = 90

RATE_LIMIT, PITCH_LIMIT, VOLUME_LIMIT = 45, 35, 25  # keep every request inside what the voice renders cleanly

# Loudness is done on the audio, not by the service: its volume setting moved anger vs sadness by only
# ~1 dB (barely audible). Each phrase is levelled to the same loudness, then the emotion's volume
# percentage is applied as real gain, so anger is clearly louder and sadness clearly softer.
TARGET_RMS_DB = -21.0
GAIN_DB_PER_PCT = 0.3   # volume +20% -> +6 dB, -14% -> -4.2 dB
PEAK_LIMIT = 0.95       # if the loudest sample would clip, the whole reply is scaled down together
MAX_PHRASES = 8
MIN_CLAUSE_WORDS = 3
MAX_PARALLEL = 4
SAMPLE_RATE = 24_000  # edge-tts neural voices are 24 kHz
MEDIA_TYPE = "audio/wav"
SYNTH_TIMEOUT_S = 25


def prosody_for(emotion: str) -> dict[str, int]:
    return dict(PROSODY.get(emotion, PROSODY["neutral"]))


def edge_params(emotion: str) -> dict[str, str]:
    """edge-tts wants strings such as '+8%', '-6Hz'. (Whole-reply setting; kept for the browser fallback.)"""
    p = prosody_for(emotion)
    return {"rate": f"{p['rate']:+d}%", "pitch": f"{p['pitch']:+d}Hz", "volume": f"{p['volume']:+d}%"}


_MARKDOWN = re.compile(r"[*_`#>~]+")


def clean_for_tts(text: str) -> str:
    text = _MARKDOWN.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------------------
# splitting a reply into phrases
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Phrase:
    text: str
    kind: str  # "statement" | "question" | "exclaim" | "clause" (a sentence continues after it)

    @property
    def words(self) -> int:
        return len(self.text.split())

    @property
    def ends_sentence(self) -> bool:
        return self.kind != "clause"


_SENTENCE = re.compile(r"(?<=[.!?…])\s+")
_CLAUSE = re.compile(r"(?<=[,;:])\s+|\s+[—–-]{1,2}\s+")


def _kind_of(sentence: str) -> str:
    stripped = sentence.rstrip("\"'”’)] ")
    if stripped.endswith("?"):
        return "question"
    if stripped.endswith("!"):
        return "exclaim"
    return "statement"


def _clauses(sentence: str) -> list[str]:
    """Split at commas, semicolons, colons and dashes, but never leave a piece shorter than a few words."""
    pieces = [p.strip() for p in _CLAUSE.split(sentence) if p and p.strip()]
    merged: list[str] = []
    for piece in pieces:
        if merged and (len(piece.split()) < MIN_CLAUSE_WORDS or len(merged[-1].split()) < MIN_CLAUSE_WORDS):
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    return merged or [sentence]


def split_phrases(text: str) -> list[Phrase]:
    sentences = [s.strip() for s in _SENTENCE.split(clean_for_tts(text)) if s.strip()]

    def build(by_clause: bool) -> list[Phrase]:
        out: list[Phrase] = []
        for sentence in sentences:
            parts = _clauses(sentence) if by_clause else [sentence]
            kind = _kind_of(sentence)
            for j, part in enumerate(parts):
                out.append(Phrase(part, kind if j == len(parts) - 1 else "clause"))
        return out

    phrases = build(by_clause=True)
    if len(phrases) > MAX_PHRASES:
        phrases = build(by_clause=False)
    if len(phrases) > MAX_PHRASES:  # still too many: speak the overflow as one final phrase
        head, tail = phrases[: MAX_PHRASES - 1], phrases[MAX_PHRASES - 1 :]
        phrases = [*head, Phrase(" ".join(p.text for p in tail), tail[-1].kind)]
    return phrases


# ---------------------------------------------------------------------------------------
# how each phrase is delivered
# ---------------------------------------------------------------------------------------
def _clamp(value: float, limit: int) -> int:
    return int(round(max(-limit, min(limit, value))))


def phrase_prosody(emotion: str, index: int, count: int, phrase: Phrase) -> dict[str, int]:
    """Rate / pitch / volume for one phrase: the emotion's base delivery plus its contour."""
    base = prosody_for(emotion)
    t = index / (count - 1) if count > 1 else 0.0  # 0 on the first phrase, 1 on the last
    first, last = index == 0, index == count - 1
    question, exclaim = phrase.kind == "question", phrase.kind == "exclaim"
    short = phrase.words <= 5
    rate = pitch = volume = 0.0

    if emotion == "sadness":  # trails off
        rate, pitch, volume = -9 * t, -6 * t - (3 if last else 0), -6 * t
    elif emotion == "anger":  # clipped, firm, louder
        rate = 5 if short else 0
        pitch = -2 if last else 0
        volume = 4 + (4 if exclaim or last else 0)
    elif emotion == "joy":  # bright, lifts
        rate = 2 * t
        pitch = 3 * (1 - t) + (4 if exclaim else 0)
        volume = 4 if exclaim else 0
    elif emotion == "surprise":  # starts high and quick, then settles
        rate = 8 if first else 0
        pitch = (8 if first else 0) - 3 * t
        volume = 3 if first else 0
    elif emotion == "fear":  # quick, uneven, quieter
        rate = 4 * t
        pitch = 3 if index % 2 == 0 else -2
        volume = -4 * t
    elif emotion == "disgust":  # drags and drops
        rate, pitch = -7 * t, -3 * t - (2 if last else 0)

    if question:  # a question lifts, whatever the mood
        pitch += 8 if emotion in ("joy", "surprise", "fear") else 4

    return {
        "rate": _clamp(base["rate"] + rate, RATE_LIMIT),
        "pitch": _clamp(base["pitch"] + pitch, PITCH_LIMIT),
        "volume": _clamp(base["volume"] + volume, VOLUME_LIMIT),
    }


def gap_after_ms(emotion: str, phrase: Phrase) -> int:
    kind = "sentence" if phrase.ends_sentence else "clause"
    return int(GAP_MS[kind] * GAP_SCALE.get(emotion, 1.0))


# ---------------------------------------------------------------------------------------
# synthesis
# ---------------------------------------------------------------------------------------
def decode_audio(encoded: bytes) -> np.ndarray:
    """MP3 (what edge-tts returns) -> mono float32 at SAMPLE_RATE."""
    container = av.open(io.BytesIO(encoded))
    try:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        chunks = []
        for frame in container.decode(audio=0):
            chunks.extend(out.to_ndarray().reshape(-1) for out in resampler.resample(frame))
        chunks.extend(out.to_ndarray().reshape(-1) for out in resampler.resample(None))
    finally:
        container.close()
    if not chunks:
        raise RuntimeError("edge-tts returned audio that could not be decoded")
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def trim_silence(samples: np.ndarray, threshold: float = 0.01, pad_ms: int = 12) -> np.ndarray:
    """Drop the quiet lead-in/out the voice puts around every clip, so the gaps are the ones we choose."""
    loud = np.flatnonzero(np.abs(samples) > threshold)
    if loud.size == 0:
        return samples
    pad = SAMPLE_RATE * pad_ms // 1000
    return samples[max(0, loud[0] - pad) : loud[-1] + pad + 1]


def _fade(samples: np.ndarray, ms: int = 6) -> np.ndarray:
    n = min(SAMPLE_RATE * ms // 1000, samples.size // 2)
    if n:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        samples = samples.copy()
        samples[:n] *= ramp
        samples[-n:] *= ramp[::-1]
    return samples


def level(samples: np.ndarray, gain_db: float = 0.0) -> np.ndarray:
    """Bring a clip to TARGET_RMS_DB (measured over the voiced samples), then add `gain_db`."""
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak < 1e-4:  # silence
        return samples
    voiced = samples[np.abs(samples) > 0.05 * peak]  # relative, so the result does not depend on the clip's scale
    rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(voiced**2))) + 1e-9)
    return samples * np.float32(10.0 ** ((TARGET_RMS_DB + gain_db - rms_db) / 20.0))


def assemble(clips: list[np.ndarray], gaps_ms: list[int], gains_db: list[float] | None = None) -> bytes:
    """Join clips with the given silences (len(gaps) == len(clips)) and return a 16-bit mono WAV.

    `gains_db` is each clip's loudness relative to the common level (default 0 for all).
    """
    gains_db = gains_db if gains_db is not None else [0.0] * len(clips)
    parts: list[np.ndarray] = []
    for clip, gap, gain in zip(clips, gaps_ms, gains_db):
        parts.append(_fade(level(trim_silence(clip), gain)))
        if gap > 0:
            parts.append(np.zeros(SAMPLE_RATE * gap // 1000, dtype=np.float32))
    audio = np.concatenate(parts)
    peak = float(np.max(np.abs(audio)))
    if peak > PEAK_LIMIT:  # scale everything together so the loud-vs-soft difference survives
        audio = audio * np.float32(PEAK_LIMIT / peak)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())
    return out.getvalue()


async def _speak_phrase(phrase: Phrase, params: dict[str, int], voice: str, gate: asyncio.Semaphore) -> np.ndarray:
    async with gate:
        communicate = edge_tts.Communicate(
            phrase.text,
            voice,
            rate=f"{params['rate']:+d}%",
            pitch=f"{params['pitch']:+d}Hz",
            # volume is applied to the audio afterwards (see GAIN_DB_PER_PCT), not requested here
        )
        audio = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio += chunk["data"]
    if not audio:
        raise RuntimeError("edge-tts returned no audio")
    return await asyncio.to_thread(decode_audio, bytes(audio))


async def synthesize(text: str, emotion: str, voice: str) -> bytes:
    """Speak `text` the way someone in `emotion` would; returns a WAV (see MEDIA_TYPE)."""
    phrases = split_phrases(text)
    if not phrases:
        raise ValueError("nothing to speak")

    gate = asyncio.Semaphore(MAX_PARALLEL)
    params = [phrase_prosody(emotion, i, len(phrases), p) for i, p in enumerate(phrases)]
    tasks = [_speak_phrase(p, prm, voice, gate) for p, prm in zip(phrases, params)]
    clips = await asyncio.wait_for(asyncio.gather(*tasks), timeout=SYNTH_TIMEOUT_S)
    gaps = [gap_after_ms(emotion, p) for p in phrases[:-1]] + [TAIL_MS]
    gains = [prm["volume"] * GAIN_DB_PER_PCT for prm in params]
    return assemble(list(clips), gaps, gains)
