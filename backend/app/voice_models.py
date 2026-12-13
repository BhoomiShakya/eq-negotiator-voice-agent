"""The voice emotion models you can switch between in the UI, to compare them on your own voice.

The notes come from my phone-line test: 600 acted clips (CREMA-D, 6 emotions), each heard at normal quality
and again through a simulated US phone line (8 kHz, 300-3400 Hz, G.711). Accuracy is "normal -> phone".
emotion2vec+ was partly trained on CREMA-D, so its normal-quality score is inflated. Times are for a 4 s
turn on 1 CPU thread on a laptop. The real-call results go in voice_call_emotion_test.xlsx.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

from .config import Settings
from .recognition import VOICE_READERS, VoiceEmotionReader


@dataclass(frozen=True)
class VoiceModel:
    key: str
    label: str
    kind: str  # a key of recognition.VOICE_READERS: "emotion2vec" | "sensevoice" | "wavlm-msp"
    repo: str  # Hugging Face model id
    note: str


CATALOG: tuple[VoiceModel, ...] = (
    VoiceModel(
        "e2v-base", "emotion2vec+ base", "emotion2vec", "emotion2vec/emotion2vec_plus_base",
        "The current default · phone-line test 88% -> 39% (over the phone it mostly answers neutral) · "
        "about 80 ms · 1 GB download · FunASR model licence",
    ),
    VoiceModel(
        "e2v-large", "emotion2vec+ large", "emotion2vec", "emotion2vec/emotion2vec_plus_large",
        "Bigger version of the default · phone-line test 86% -> 36% · about 100 ms · 1.8 GB download on first "
        "use · FunASR model licence",
    ),
    VoiceModel(
        "sensevoice", "SenseVoice-Small", "sensevoice", "FunAudioLLM/SenseVoiceSmall",
        "Held up best over the phone: 55% -> 52%, caught 86% of negative clips · hears fear and disgust as sad · "
        "about 110 ms as ONNX, ~450 ms with PyTorch on a Mac (used here) · 900 MB download · FunASR model licence",
    ),
    VoiceModel(
        "wavlm-msp", "WavLM-large · MSP-Podcast", "wavlm-msp", "3loi/SER-Odyssey-Baseline-WavLM-Categorical",
        "Steady over the phone but weak on acted clips: 36% -> 31%, flags many calm clips as negative · "
        "about 210 ms · 2.4 GB download · MIT licence (trained on an academic dataset)",
    ),
)
BY_KEY: dict[str, VoiceModel] = {m.key: m for m in CATALOG}


class VoiceModelRegistry:
    """Voice emotion models loaded on request: each one once, in a background thread, then kept in memory."""

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._lock = threading.Lock()
        self._readers: dict[str, VoiceEmotionReader] = {}

    def get(self, key: str) -> VoiceEmotionReader | None:
        """The reader for `key` if loading has been started, else None."""
        with self._lock:
            return self._readers.get(key)

    def start(self, key: str) -> VoiceEmotionReader:
        """Start loading `key` unless it is already loading or loaded."""
        spec = BY_KEY[key]
        with self._lock:
            reader = self._readers.get(key)
            if reader is not None:
                return reader
            reader = VOICE_READERS[spec.kind](self._s, spec.repo)
            self._readers[key] = reader
        threading.Thread(target=reader.warmup, name=f"voice-model-{key}", daemon=True).start()
        return reader
