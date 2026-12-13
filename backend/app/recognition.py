"""Understanding the client: what was said (faster-whisper), how it was said (emotion2vec+ by default, or
another voice model from voice_models.py), and the emotion in typed text (a RoBERTa text classifier, as in
the paper's Step 1).

Each model loads once, in a background thread at start-up, and stays in memory. A model that
fails to load is reported through /api/health instead of crashing the server, so the rest of the
app keeps working even if (say) one download is blocked.
"""
from __future__ import annotations

import io
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import Settings
from .emotions import EmotionResult, from_text_classifier, from_voice_scores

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


class VoiceEmotionReader:
    """One voice emotion model (see voice_models.CATALOG): loaded once in a background thread, then
    classify(samples) -> EmotionResult. Samples are mono float32 at 16 kHz, as read_wav returns them.

    Subclasses only say how to load the model (_load) and how to get its own labels and scores (_scores).
    """

    def __init__(self, settings: Settings, repo: str) -> None:
        self._s = settings
        self._repo = repo
        self._lock = threading.Lock()  # one inference at a time; these models are not built for concurrency
        self._model = None
        self.state = ModelState(repo)

    @property
    def warming(self) -> bool:
        return not self.state.ready and self.state.error is None

    def warmup(self) -> None:
        try:
            t0 = time.perf_counter()
            self._model = self._load()
            # The first calls are slow (weights paging in); pay that here, not on a turn. Quiet noise, not
            # zeros: some front-ends normalise by the signal's level.
            self.classify(np.random.default_rng(0).normal(0, 0.01, SAMPLE_RATE).astype(np.float32))
            self.state.ready = True
            log.info("voice emotion model ready: %s (%.1fs)", self._repo, time.perf_counter() - t0)
        except Exception as exc:  # download / import problems must not take the server down
            self._model = None
            self.state.error = f"{type(exc).__name__}: {exc}"[:300]
            log.exception("could not load the voice emotion model %s", self._repo)

    def classify(self, samples: np.ndarray) -> EmotionResult:
        if self._model is None:
            raise ModelNotReady("voice_emotion", self.state.error)
        with self._lock:
            labels, scores = self._scores(samples)
        return from_voice_scores(labels, scores)

    def _load(self):
        raise NotImplementedError

    def _scores(self, samples: np.ndarray) -> tuple[list[str], list[float]]:
        raise NotImplementedError


class Emotion2vecReader(VoiceEmotionReader):
    """emotion2vec+ (base or large) through FunASR: 9 classes, two of which (other, <unk>) mean "no idea"."""

    def _load(self):
        from funasr import AutoModel

        return AutoModel(model=self._repo, hub=self._s.emotion2vec_hub, device=self._s.device, disable_update=True)

    def _scores(self, samples):
        # funasr is happiest with a file path; writing the already-normalised audio guarantees its format.
        with tempfile.TemporaryDirectory(prefix="eq_audio_") as tmp:
            path = Path(tmp) / "utterance.wav"
            write_wav(path, samples)
            result = self._model.generate(str(path), granularity="utterance", extract_embedding=False, disable_pbar=True)
        if not result:
            raise RuntimeError("emotion2vec+ returned no result")
        return result[0]["labels"], result[0]["scores"]


# SenseVoice writes its answer as tokens: <|en|><|ANGRY|><|Speech|><|woitn|> then the words. The emotion is
# the second token, so its scores are the CTC probabilities of the emotion tokens at output frame 1.
SENSEVOICE_EMOTION_TOKENS = {
    "happy": 25001, "sad": 25002, "angry": 25003, "neutral": 25004,
    "fearful": 25005, "disgusted": 25006, "surprised": 25007, "emo_unknown": 25009,
}


class SenseVoiceReader(VoiceEmotionReader):
    """SenseVoice-Small (FunAudioLLM) through FunASR's PyTorch model.

    FunASR only returns the winning tag, so the per-emotion scores are read from the model's output layer
    (captured as it runs). EMO_UNKNOWN is left out (forced choice, like FunASR's ban_emo_unk): on clean audio
    the model says "unknown" most of the time, and forced choice is the setting that held up best in the
    phone-line test. `last_unknown` keeps how much it leaned to "unknown" on the latest clip.
    """

    last_unknown: float = 0.0

    def _load(self):
        from funasr import AutoModel

        model = AutoModel(model=self._repo, hub="hf", device=self._s.device, disable_update=True)
        ctc = model.model.ctc
        original = ctc.log_softmax

        def capture(x):
            out = original(x)
            self._last_log_probs = out
            return out

        ctc.log_softmax = capture
        return model

    def _scores(self, samples):
        self._last_log_probs = None
        self._model.generate(input=samples, language="en", use_itn=False, disable_pbar=True)
        if self._last_log_probs is None:
            raise RuntimeError("SenseVoice returned no output")
        frame = self._last_log_probs[0, 1].float().cpu().numpy()
        picked = np.array([frame[i] for i in SENSEVOICE_EMOTION_TOKENS.values()], dtype=np.float64)
        probs = np.exp(picked - picked.max())
        probs /= probs.sum()
        names = list(SENSEVOICE_EMOTION_TOKENS)
        self.last_unknown = float(probs[names.index("emo_unknown")])
        known = [(n, p) for n, p in zip(names, probs) if n != "emo_unknown"]
        return [n for n, _ in known], [float(p) for _, p in known]


class WavLMMSPReader(VoiceEmotionReader):
    """WavLM-large fine-tuned on MSP-Podcast (3loi/SER-Odyssey-Baseline-WavLM-Categorical): 8 classes.

    The repo ships its own model code, written for transformers 4; two small shims let it load on 5.
    """

    def _load(self):
        import importlib.util

        import transformers
        import transformers.modeling_utils as mu
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file

        mu.PretrainedConfig = transformers.PretrainedConfig  # the repo imports it from the old location
        path = snapshot_download(self._repo)
        spec = importlib.util.spec_from_file_location("ser_pipeline_utils", f"{path}/pipeline_utils.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        class _FromConfig:  # build the WavLM backbone empty; the real weights come from model.safetensors below
            @staticmethod
            def from_pretrained(name):
                return transformers.AutoModel.from_config(transformers.AutoConfig.from_pretrained(name))

        mod.AutoModel = _FromConfig
        cfg = mod.SERConfig.from_pretrained(path)
        model = mod.SERModel(cfg)
        model.load_state_dict(load_file(f"{path}/model.safetensors"), strict=True)
        model.to(self._s.device).eval()
        self._mean, self._std = cfg.mean, cfg.std
        self._labels = [cfg.id2label[i] if i in cfg.id2label else cfg.id2label[str(i)] for i in range(len(cfg.id2label))]
        return model

    def _scores(self, samples):
        import torch

        x = torch.from_numpy(((samples - self._mean) / (self._std + 1e-6)).astype(np.float32)).unsqueeze(0).to(self._s.device)
        with torch.inference_mode():
            logits = self._model(x, torch.ones_like(x, dtype=torch.long))[0]
        return self._labels, torch.softmax(logits.float(), dim=-1).cpu().tolist()


VOICE_READERS = {"emotion2vec": Emotion2vecReader, "sensevoice": SenseVoiceReader, "wavlm-msp": WavLMMSPReader}


class VoiceAnalyzer:
    """A spoken turn: the words (faster-whisper) and, by default, the emotion in the voice (the model in
    EMOTION2VEC_MODEL, loaded at start-up). Another voice model can be passed per turn; see voice_models.py."""

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._lock = threading.Lock()  # one inference at a time; these models are not built for concurrency
        self._asr = None
        self.emotion = Emotion2vecReader(settings, settings.emotion2vec_model)
        self.state = {
            "emotion2vec": self.emotion.state,
            "asr": ModelState(settings.whisper_model),
        }

    # -- loading ---------------------------------------------------------------------------
    @property
    def warming(self) -> bool:
        return any(not s.ready and s.error is None for s in self.state.values())

    def warmup(self) -> None:
        self._load_asr()
        self.emotion.warmup()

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
        return self.emotion.classify(samples)

    def analyze(self, wav_bytes: bytes, emotion_reader: VoiceEmotionReader | None = None) -> VoiceResult:
        """Words and voice emotion of one turn. `emotion_reader`: a loaded voice model to use instead of
        the default one (the caller checks it is ready)."""
        reader = emotion_reader or self.emotion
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
            emotion = reader.classify(samples)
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

    def __init__(self, settings: Settings, model: str | None = None) -> None:
        self._s = settings
        self._model = model or settings.text_emotion_model  # any classifier whose labels are the paper's 7
        self._lock = threading.Lock()
        self._pipe = None
        self.state = ModelState(self._model)

    @property
    def warming(self) -> bool:
        return not self.state.ready and self.state.error is None

    def warmup(self) -> None:
        try:
            from transformers import pipeline

            t0 = time.perf_counter()
            self._pipe = pipeline("text-classification", model=self._model, top_k=None, device=self._s.device)
            self._pipe("Warming up.")  # the first calls are slow (weights paging in); pay that here, not on a turn
            self.state.ready = True
            log.info("text emotion model ready: %s (%.1fs)", self._model, time.perf_counter() - t0)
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


# One plain sentence per emotion. A zero-shot model scores how strongly the message implies each one, so
# changing what counts as (say) anger means editing a sentence here, not retraining. Wording follows the
# Claude reader's definitions in agent.EMOTION_SYSTEM.
ZERO_SHOT_HYPOTHESES = {
    "anger": "The speaker is angry, irritated or frustrated.",
    "disgust": "The speaker is disgusted or contemptuous.",
    "fear": "The speaker is afraid, anxious or worried.",
    "joy": "The speaker is happy, relieved or grateful.",
    "sadness": "The speaker is sad, hopeless or ashamed.",
    "surprise": "The speaker is surprised or astonished.",
    "neutral": "The speaker shows no particular emotion.",
}


class ZeroShotEmotionAnalyzer:
    """Reads emotion with a natural-language-inference model (no emotion training of its own).

    Each message is paired with the seven sentences above in one batch; the entailment probability of each
    pair is that emotion's score. Slower than a classifier (seven pairs per message, ~0.3 s on a laptop
    CPU for DeBERTa-v3-base) but the labels are just sentences.
    """

    def __init__(self, settings: Settings, model: str) -> None:
        self._s = settings
        self._model_id = model
        self._lock = threading.Lock()
        self._tok = None
        self._model = None
        self._entail = 0
        self.state = ModelState(model)

    @property
    def warming(self) -> bool:
        return not self.state.ready and self.state.error is None

    def warmup(self) -> None:
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            t0 = time.perf_counter()
            self._tok = AutoTokenizer.from_pretrained(self._model_id)
            model = AutoModelForSequenceClassification.from_pretrained(self._model_id).to(self._s.device).eval()
            labels = {i: str(name).lower() for i, name in model.config.id2label.items()}
            self._entail = next(i for i, name in labels.items() if name.startswith("entail"))
            self._model = model
            self.classify("Warming up.")  # the first calls are slow (weights paging in); pay that here, not on a turn
            self.state.ready = True
            log.info("zero-shot emotion model ready: %s (%.1fs)", self._model_id, time.perf_counter() - t0)
        except Exception as exc:  # download / import problems must not take the server down
            self.state.error = f"{type(exc).__name__}: {exc}"[:300]
            log.exception("could not load the zero-shot emotion model")

    def classify(self, text: str) -> EmotionResult:
        if self._model is None:
            raise ModelNotReady("text_emotion", self.state.error)
        import torch

        labels = list(ZERO_SHOT_HYPOTHESES)
        with self._lock, torch.inference_mode():
            enc = self._tok(
                [text] * len(labels), list(ZERO_SHOT_HYPOTHESES.values()),
                return_tensors="pt", padding=True, truncation=True, max_length=256,
            ).to(self._s.device)
            probs = torch.softmax(self._model(**enc).logits, dim=-1)[:, self._entail].tolist()
        return from_text_classifier(labels, probs)


def export_onnx_int8(repo: str, folder: Path) -> None:
    """Convert a Hugging Face text classifier to ONNX, then shrink its weights to int8 (done once).

    No training happens: the model knows exactly what it knew before, it is only stored in a form that
    ONNX Runtime runs quickly. Everything is built in a temporary folder that is renamed into place only
    when it is complete, so an interrupted conversion never leaves a half-written model behind.
    """
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tmp = folder.with_name(folder.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForSequenceClassification.from_pretrained(repo).eval()
        tok.save_pretrained(tmp)
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        (tmp / "labels.json").write_text(json.dumps(labels))
        sample = tok("hello world", return_tensors="pt")
        fp32 = tmp / "model_fp32.onnx"
        torch.onnx.export(
            model, (sample["input_ids"], sample["attention_mask"]), str(fp32),
            input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}},
            opset_version=17, dynamo=False,
        )
        quantize_dynamic(str(fp32), str(tmp / "model_int8.onnx"), weight_type=QuantType.QInt8)
        fp32.unlink()  # the full-size intermediate (about as big as the original model) is not needed
        shutil.rmtree(folder, ignore_errors=True)
        os.replace(tmp, folder)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


class OnnxEmotionAnalyzer:
    """A text classifier run with ONNX Runtime from int8 weights: same answers, several times faster.

    On first use the model is converted (export_onnx_int8) into settings.onnx_cache_dir; later starts load
    the converted copy in seconds. PyTorch is only needed for that one-time conversion.
    """

    def __init__(self, settings: Settings, model: str) -> None:
        self._s = settings
        self._repo = model
        self.folder = Path(settings.onnx_cache_dir) / (model.replace("/", "--") + "-int8")
        self._tok = None
        self._sess = None
        self._labels: list[str] = []
        self._inputs: list[str] = []
        self.state = ModelState(f"{model} (ONNX int8)")

    @property
    def warming(self) -> bool:
        return not self.state.ready and self.state.error is None

    def _open(self, path: Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, self._s.onnx_threads)
        opts.inter_op_num_threads = 1
        return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def warmup(self) -> None:
        try:
            from transformers import AutoTokenizer

            t0 = time.perf_counter()
            if not (self.folder / "model_int8.onnx").exists():
                log.info("converting %s to ONNX int8 (one-time, a minute or two) ...", self._repo)
                export_onnx_int8(self._repo, self.folder)
            self._tok = AutoTokenizer.from_pretrained(self.folder)
            self._labels = json.loads((self.folder / "labels.json").read_text())
            sess = self._open(self.folder / "model_int8.onnx")
            self._inputs = [i.name for i in sess.get_inputs()]
            self._sess = sess
            self.classify("Warming up.")  # the first calls are slow (weights paging in); pay that here, not on a turn
            self.state.ready = True
            log.info("ONNX int8 text emotion model ready: %s (%.1fs)", self._repo, time.perf_counter() - t0)
        except Exception as exc:  # download / conversion problems must not take the server down
            self.state.error = f"{type(exc).__name__}: {exc}"[:300]
            log.exception("could not load the ONNX text emotion model")

    def classify(self, text: str) -> EmotionResult:
        if self._sess is None:
            raise ModelNotReady("text_emotion", self.state.error)
        enc = self._tok(text, return_tensors="np", truncation=True, max_length=512)
        logits = self._sess.run(None, {k: enc[k].astype(np.int64) for k in self._inputs})[0][0]
        probs = np.exp(logits - logits.max())  # ONNX Runtime sessions are thread-safe: no lock needed
        return from_text_classifier(self._labels, (probs / probs.sum()).tolist())
