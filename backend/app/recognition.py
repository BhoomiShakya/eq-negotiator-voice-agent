"""Understanding the client: what was said (faster-whisper), how it was said (emotion2vec+), and
the emotion in typed text (a RoBERTa text classifier, as in the paper's Step 1).

Each model loads once, in a background thread at start-up, and stays in memory. A model that
fails to load is reported through /api/health instead of crashing the server, so the rest of the
app keeps working even if (say) one download is blocked.
"""
from __future__ import annotations

import io
import logging
import tempfile
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import Settings
from .emotions import EmotionResult, from_emotion2vec, from_text_classifier

log = logging.getLogger("eq.recognition")

SAMPLE_RATE = 16_000
MIN_SECONDS = 0.3


class AudioError(ValueError):
    """The uploaded audio cannot be used (bad format, too short, too long)."""


class NoSpeechError(RuntimeError):
    """The audio was fine but contained no recognisable speech."""


class ModelNotReady(RuntimeError):
    def __init__(self, name: str, detail: str | None = None) -> None:
        super().__init__(f"{name} is not ready" + (f": {detail}" if detail else ""))
        self.name = name
        self.detail = detail


@dataclass
class ModelState:
    model: str
    ready: bool = False
    error: str | None = None

    def to_dict(self) -> dict:
        return {"model": self.model, "ready": self.ready, "error": self.error}


@dataclass
class VoiceResult:
    transcript: str
    emotion: EmotionResult
    audio_seconds: float
    timings_ms: dict[str, int] = field(default_factory=dict)


def read_wav(data: bytes) -> np.ndarray:
    """Decode a 16-bit PCM WAV into mono float32 at 16 kHz.

    The browser already sends exactly that. Anything else (other rates, stereo) is converted so a
    hand-made curl test still works; the resampling is plain linear interpolation, which is fine
    for speech models but not something to rely on for production audio.
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            channels, width, rate, frames = wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()
            raw = wav.readframes(frames)
    except (wave.Error, EOFError) as exc:
        raise AudioError(f"not a readable WAV file ({exc})") from exc
    if width != 2:
        raise AudioError("WAV must be 16-bit PCM")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE and samples.size:
        target = int(round(samples.size * SAMPLE_RATE / rate))
        samples = np.interp(np.linspace(0, samples.size - 1, target), np.arange(samples.size), samples).astype(np.float32)
    return samples


def write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())


class VoiceAnalyzer:
    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._lock = threading.Lock()  # one inference at a time; these models are not built for concurrency
        self._e2v = None
        self._asr = None
        self.state = {
            "emotion2vec": ModelState(settings.emotion2vec_model),
            "asr": ModelState(settings.whisper_model),
        }

    # -- loading ---------------------------------------------------------------------------
    @property
    def warming(self) -> bool:
        return any(not s.ready and s.error is None for s in self.state.values())

    def warmup(self) -> None:
        self._load_asr()
        self._load_emotion2vec()

    def _load_asr(self) -> None:
        st = self.state["asr"]
        try:
            from faster_whisper import WhisperModel

            t0 = time.perf_counter()
            self._asr = WhisperModel(self._s.whisper_model, device="cpu", compute_type=self._s.whisper_compute_type)
            st.ready = True
            log.info("ASR ready: %s (%.1fs)", self._s.whisper_model, time.perf_counter() - t0)
        except Exception as exc:  # model download / import problems must not take the server down
            st.error = f"{type(exc).__name__}: {exc}"[:300]
            log.exception("could not load ASR model")

    def _load_emotion2vec(self) -> None:
        st = self.state["emotion2vec"]
        try:
            from funasr import AutoModel

            t0 = time.perf_counter()
            self._e2v = AutoModel(
                model=self._s.emotion2vec_model,
                hub=self._s.emotion2vec_hub,
                device=self._s.device,
                disable_update=True,
            )
            st.ready = True
            log.info("emotion2vec+ ready: %s (%.1fs)", self._s.emotion2vec_model, time.perf_counter() - t0)
        except Exception as exc:
            st.error = f"{type(exc).__name__}: {exc}"[:300]
            log.exception("could not load emotion2vec+")

    # -- inference -------------------------------------------------------------------------
    def transcribe(self, samples: np.ndarray) -> str:
        if self._asr is None:
            raise ModelNotReady("asr", self.state["asr"].error)
        language = self._s.whisper_language or None
        segments, _info = self._asr.transcribe(
            samples,
            language=language,
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()

    def classify_emotion(self, samples: np.ndarray) -> EmotionResult:
        if self._e2v is None:
            raise ModelNotReady("emotion2vec", self.state["emotion2vec"].error)
        # funasr is happiest with a file path; writing the already-normalised audio guarantees its format.
        with tempfile.TemporaryDirectory(prefix="eq_audio_") as tmp:
            path = Path(tmp) / "utterance.wav"
            write_wav(path, samples)
            result = self._e2v.generate(
                str(path),
                granularity="utterance",
                extract_embedding=False,
                disable_pbar=True,
            )
        if not result:
            raise RuntimeError("emotion2vec+ returned no result")
        return from_emotion2vec(result[0]["labels"], result[0]["scores"])

    def analyze(self, wav_bytes: bytes) -> VoiceResult:
        samples = read_wav(wav_bytes)
        seconds = samples.size / SAMPLE_RATE
        if seconds < MIN_SECONDS:
            raise AudioError(f"audio is too short ({seconds:.2f}s)")
        if seconds > self._s.max_audio_seconds:
            raise AudioError(f"audio is too long ({seconds:.0f}s, limit {self._s.max_audio_seconds:.0f}s)")

        with self._lock:
            t0 = time.perf_counter()
            transcript = self.transcribe(samples)
            t1 = time.perf_counter()
            if not transcript:
                raise NoSpeechError("no speech detected")
            emotion = self.classify_emotion(samples)
            t2 = time.perf_counter()
        return VoiceResult(
            transcript=transcript,
            emotion=emotion,
            audio_seconds=seconds,
            timings_ms={"asr": int((t1 - t0) * 1000), "emotion": int((t2 - t1) * 1000)},
        )


class TextEmotionAnalyzer:
    """Reads the client's emotion from what they typed (paper Step 1: a fine-tuned RoBERTa on text).

    Typed input has no voice, so this stands in for emotion2vec+. The default model is
    j-hartmann/emotion-english-distilroberta-base: about 330 MB, ~10 ms per message on a CPU, and its
    seven labels are exactly the paper's.
    """

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._lock = threading.Lock()
        self._pipe = None
        self.state = ModelState(settings.text_emotion_model)

    @property
    def warming(self) -> bool:
        return not self.state.ready and self.state.error is None

    def warmup(self) -> None:
        try:
            from transformers import pipeline

            t0 = time.perf_counter()
            self._pipe = pipeline(
                "text-classification", model=self._s.text_emotion_model, top_k=None, device=self._s.device
            )
            self.state.ready = True
            log.info("text emotion model ready: %s (%.1fs)", self._s.text_emotion_model, time.perf_counter() - t0)
        except Exception as exc:  # download / import problems must not take the server down
            self.state.error = f"{type(exc).__name__}: {exc}"[:300]
            log.exception("could not load the text emotion model")

    def classify(self, text: str) -> EmotionResult:
        if self._pipe is None:
            raise ModelNotReady("text_emotion", self.state.error)
        with self._lock:
            out = self._pipe(text, truncation=True, max_length=512)
        if out and isinstance(out[0], list):  # one list of {label, score} per input text
            out = out[0]
        return from_text_classifier([d["label"] for d in out], [d["score"] for d in out])
