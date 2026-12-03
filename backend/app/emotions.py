"""The paper's 7-emotion space and the bridge from emotion2vec+'s 9 labels."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Sequence

EmotionName = Literal["joy", "sadness", "anger", "fear", "surprise", "disgust", "neutral"]

# Order matters: it is the row/column order of the paper's Tables 1-3, and it is the
# tie-break order whenever two options score the same.
EMOTIONS: tuple[str, ...] = ("joy", "sadness", "anger", "fear", "surprise", "disgust", "neutral")

# Paper §3.2: the "negative" set that triggers the HMM.
NEGATIVE: frozenset[str] = frozenset({"sadness", "anger", "fear", "disgust"})

# emotion2vec+ emits 9 classes: angry, disgusted, fearful, happy, neutral, other, sad, surprised, <unk>.
# The paper uses 7. "other" and "<unk>" have no counterpart and are dropped.
_E2V_TO_PAPER = {
    "happy": "joy",
    "sad": "sadness",
    "angry": "anger",
    "fearful": "fear",
    "surprised": "surprise",
    "disgusted": "disgust",
    "neutral": "neutral",
}
_E2V_UNKNOWN = ("other", "<unk>", "unknown")


@dataclass(frozen=True)
class EmotionResult:
    label: str
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)
    # "voice" (emotion2vec+) | "text" (local text classifier) | "llm" (Claude reading the text)
    # | "voice+text" (voice blended with either text reading, see fuse())
    # | "manual" (caller supplied it, e.g. the scripted paper replay)
    source: str = "voice"
    parts: dict = field(default_factory=dict)  # for "voice+text": {"voice": {...}, "text": {...}}, what each one said

    def to_dict(self) -> dict:
        out = {
            "emotion": self.label,
            "confidence": round(self.confidence, 4),
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
            "source": self.source,
        }
        if self.parts:
            out["parts"] = self.parts
        return out


def from_emotion2vec(labels: Sequence[str], scores: Sequence[float]) -> EmotionResult:
    """Collapse emotion2vec+'s 9-way output into the paper's 7 emotions.

    Labels look like "生气/angry" - the English half after the slash is what we use.
    Scores are renormalised over the 7 usable classes. If the model's own mass sits mostly
    on other/<unk> we have no usable signal, so we report neutral at the (low) confidence
    of what is left rather than inventing an emotion.
    """
    raw: dict[str, float] = {}
    for label, score in zip(labels, scores):
        raw[label.split("/")[-1].strip().lower()] = float(score)

    mapped = {paper: raw.get(e2v, 0.0) for e2v, paper in _E2V_TO_PAPER.items()}
    usable = sum(mapped.values())
    unknown = sum(raw.get(k, 0.0) for k in _E2V_UNKNOWN)

    if usable <= 0.0:
        return EmotionResult("neutral", 0.0, {e: 0.0 for e in EMOTIONS})

    normalised = {e: mapped.get(e, 0.0) / usable for e in EMOTIONS}
    top = max(EMOTIONS, key=lambda e: normalised[e])
    if unknown > 0.5:
        return EmotionResult("neutral", round(1.0 - unknown, 4), normalised)
    return EmotionResult(top, normalised[top], normalised)


def from_text_classifier(labels: Sequence[str], scores: Sequence[float]) -> EmotionResult:
    """Turn a text classifier's output into an EmotionResult.

    The model we use already speaks the paper's 7 labels, so this only lower-cases them, drops
    anything unknown, renormalises, and takes the top one (ties go to the paper's column order).
    """
    raw = {str(label).strip().lower(): float(score) for label, score in zip(labels, scores)}
    mapped = {e: raw.get(e, 0.0) for e in EMOTIONS}
    total = sum(mapped.values())
    if total <= 0.0:
        return EmotionResult("neutral", 0.0, {e: 0.0 for e in EMOTIONS}, source="text")
    normalised = {e: mapped[e] / total for e in EMOTIONS}
    top = max(EMOTIONS, key=lambda e: normalised[e])
    return EmotionResult(top, normalised[top], normalised, source="text")


# --- fusing voice and text ------------------------------------------------------------------
# ASSUMPTION: these three numbers are my judgement, not the paper's (it has no voice) and not tuned on
# a labelled speech set. They are kept in one place so they are easy to change.
VOICE_WEIGHT_EMOTIONAL = 0.6  # the voice sounded emotional: trust it more than the words
VOICE_WEIGHT_NEUTRAL = 0.15   # the voice sounded neutral: it says little, so let the words decide
VOICE_SMOOTHING = 0.10        # emotion2vec+ scores are ~0 or ~1; blend in a little uniform so they are not absolute


def fuse(voice: EmotionResult, text: EmotionResult) -> EmotionResult:
    """Combine how the client sounded (emotion2vec+) with what they said (the text classifier).

    emotion2vec+ listens to delivery. Its "neutral" mostly means "no emotional colouring in the voice":
    a calm voice saying "I'm sick of getting ripped off!" comes out as neutral with ~100% confidence, so
    on its own it misses most emotions a person states in a level tone. The words carry that emotion, so
    when the voice is neutral the words decide (weight 0.85); when the voice is emotional it leads (0.6).
    Both readings are kept in `parts` so the UI and logs can show what each one heard.
    """
    voice_signal = sum(voice.scores.values()) > 0.0
    w_voice = (VOICE_WEIGHT_NEUTRAL if voice.label == "neutral" else VOICE_WEIGHT_EMOTIONAL) if voice_signal else 0.0
    uniform = 1.0 / len(EMOTIONS)
    blended = {
        e: w_voice * ((1.0 - VOICE_SMOOTHING) * voice.scores.get(e, 0.0) + VOICE_SMOOTHING * uniform)
        + (1.0 - w_voice) * text.scores.get(e, 0.0)
        for e in EMOTIONS
    }
    total = sum(blended.values()) or 1.0
    blended = {e: v / total for e, v in blended.items()}
    top = max(EMOTIONS, key=lambda e: blended[e])
    parts = {
        "voice": {"emotion": voice.label, "confidence": round(voice.confidence, 4), "source": voice.source},
        "text": {"emotion": text.label, "confidence": round(text.confidence, 4), "source": text.source},
    }
    return EmotionResult(top, blended[top], blended, source="voice+text", parts=parts)


# An LLM names one emotion and gives no calibrated probability, so its reading is stored as a fixed,
# peaked distribution. The number is nominal (it only has to be a valid input for fuse()); the UI does
# not show it as a percentage.
LLM_NOMINAL_CONFIDENCE = 0.8


def from_llm_label(raw: str) -> EmotionResult:
    """Turn the single word an LLM answered with into an EmotionResult.

    Raises ValueError for anything that is not one of the seven emotions, so a rambling or off-script
    answer falls back to the local model instead of reaching the policy.
    """
    tokens = [t for t in re.split(r"[^a-z]+", str(raw).strip().lower()) if t]
    if not tokens or tokens[0] not in EMOTIONS:
        raise ValueError(f"not one of the seven emotions: {str(raw)[:60]!r}")
    label = tokens[0]
    rest = (1.0 - LLM_NOMINAL_CONFIDENCE) / (len(EMOTIONS) - 1)
    scores = {e: (LLM_NOMINAL_CONFIDENCE if e == label else rest) for e in EMOTIONS}
    return EmotionResult(label, LLM_NOMINAL_CONFIDENCE, scores, source="llm")


def from_manual(label: str) -> EmotionResult:
    if label not in EMOTIONS:
        raise ValueError(f"unknown emotion {label!r}; expected one of {EMOTIONS}")
    return EmotionResult(label, 1.0, {e: 1.0 if e == label else 0.0 for e in EMOTIONS}, source="manual")
