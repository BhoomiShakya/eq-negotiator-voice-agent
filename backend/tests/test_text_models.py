"""Picking the text emotion model per request (the UI's model dropdown).

No real model is loaded: the registry's analyzers are fakes with the same interface, and the zero-shot
analyzer is exercised with a stand-in tokenizer and model.
"""
import dataclasses
import json
import uuid

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app import main, recognition, text_models
from app.emotions import EMOTIONS, EmotionResult, from_text_classifier
from app.recognition import (
    ZERO_SHOT_HYPOTHESES,
    ModelNotReady,
    ModelState,
    OnnxEmotionAnalyzer,
    VoiceResult,
    ZeroShotEmotionAnalyzer,
)

client = TestClient(main.app)


def sid() -> str:
    return uuid.uuid4().hex


class FakeReader:
    """A loaded (or still loading) local model that reads `label` out of every message."""

    def __init__(self, label="anger", ready=True, error=None, model="fake/model"):
        self.label, self.seen = label, []
        self.state = ModelState(model, ready=ready, error=error)

    @property
    def warming(self):
        return not self.state.ready and self.state.error is None

    def classify(self, text):
        self.seen.append(text)
        return from_text_classifier(EMOTIONS, [0.85 if e == self.label else 0.025 for e in EMOTIONS])


class FakeRegistry:
    """Stands in for main.text_models: `loaded` maps key -> reader; start() records what was asked for."""

    def __init__(self, loaded=None):
        self.loaded, self.started = dict(loaded or {}), []

    def get(self, key):
        return self.loaded.get(key)

    def start(self, key):
        self.started.append(key)
        return self.loaded.setdefault(key, FakeReader(ready=False))


class FakeLLM:
    def __init__(self, answer="sadness", error=None):
        self.answer, self.error = answer, error

    async def classify_emotion(self, text):
        if self.error:
            raise self.error
        return self.answer


@pytest.fixture
def default_reader(monkeypatch):
    reader = FakeReader("fear", model=main.settings.text_emotion_model)
    monkeypatch.setattr(main, "text_analyzer", reader)
    monkeypatch.setattr(main, "emotion_llm", None)
    return reader


def post_text(text_model, text="Why can't you understand something so simple?"):
    return client.post("/api/turn/text", json={"session_id": sid(), "text": text, "text_model": text_model})


# --- the catalogue and /api/health ---------------------------------------------------------------------
def test_the_catalogue_has_the_models_compared_in_the_eval():
    keys = [m.key for m in text_models.CATALOG]
    assert keys == ["claude", "distilroberta", "roberta-large", "roberta-large-onnx", "deberta-zeroshot"]
    assert text_models.BY_KEY["roberta-large-onnx"].repo == text_models.BY_KEY["roberta-large"].repo
    assert text_models.BY_KEY["roberta-large"].repo == "j-hartmann/emotion-english-roberta-large"
    assert all(m.note for m in text_models.CATALOG)


def test_health_lists_each_model_with_its_status(monkeypatch, default_reader):
    monkeypatch.setattr(main, "text_models", FakeRegistry({"deberta-zeroshot": FakeReader(ready=False)}))
    body = client.get("/api/health").json()
    status = {m["key"]: m["status"] for m in body["text_models"]}
    assert status == {"claude": "unavailable", "distilroberta": "ready", "roberta-large": "not_loaded",
                      "roberta-large-onnx": "not_loaded", "deberta-zeroshot": "loading"}
    assert body["text_model_default"] == "distilroberta"  # no Claude: the model loaded at start-up
    assert body["warming"] is True  # a picked model is loading, so the UI polls quickly


def test_the_default_is_claude_when_claude_reads_emotions(monkeypatch, default_reader):
    monkeypatch.setattr(main, "emotion_llm", FakeLLM())
    assert client.get("/api/health").json()["text_model_default"] == "claude"


# --- /api/turn/text with a picked model ----------------------------------------------------------------
def test_a_loaded_model_reads_the_message_and_is_named(monkeypatch, default_reader):
    large = FakeReader("anger")
    monkeypatch.setattr(main, "text_models", FakeRegistry({"roberta-large": large}))
    r = post_text("roberta-large")
    assert r.status_code == 200
    c = r.json()["client"]
    assert c["emotion"] == "anger" and c["source"] == "text" and c["reader"] == "RoBERTa-large · j-hartmann"
    assert large.seen == ["Why can't you understand something so simple?"]
    assert default_reader.seen == []


def test_the_configured_default_model_is_not_loaded_twice(monkeypatch, default_reader):
    registry = FakeRegistry()
    monkeypatch.setattr(main, "text_models", registry)
    c = post_text("distilroberta").json()["client"]
    assert c["emotion"] == "fear" and c["reader"] == "DistilRoBERTa-base · j-hartmann"
    assert registry.started == []


def test_a_model_not_loaded_yet_starts_loading_and_asks_to_wait(monkeypatch, default_reader):
    registry = FakeRegistry()
    monkeypatch.setattr(main, "text_models", registry)
    r = post_text("deberta-zeroshot")
    assert r.status_code == 503
    assert r.json()["detail"]["code"] == "models_loading"
    assert "DeBERTa-v3 zero-shot is still loading" in r.json()["detail"]["message"]
    assert registry.started == ["deberta-zeroshot"]


def test_a_model_that_failed_to_load_says_so(monkeypatch, default_reader):
    monkeypatch.setattr(main, "text_models", FakeRegistry({"roberta-large": FakeReader(ready=False, error="OSError: no disk")}))
    r = post_text("roberta-large")
    assert r.status_code == 503 and r.json()["detail"]["code"] == "models_unavailable"


def test_an_unknown_model_is_rejected(default_reader):
    r = post_text("gpt-9")
    assert r.status_code == 422 and r.json()["detail"]["code"] == "unknown_text_model"


def test_claude_when_it_is_not_configured(default_reader):
    r = post_text("claude")
    assert r.status_code == 503 and r.json()["detail"]["code"] == "models_unavailable"


def test_claude_when_picked(monkeypatch, default_reader):
    monkeypatch.setattr(main, "emotion_llm", FakeLLM("sadness"))
    c = post_text("claude").json()["client"]
    assert c["emotion"] == "sadness" and c["source"] == "llm" and c["reader"] == "Claude Haiku (LLM)"


def test_claude_failing_falls_back_and_the_reader_says_so(monkeypatch, default_reader):
    monkeypatch.setattr(main, "emotion_llm", FakeLLM(error=TimeoutError()))
    c = post_text("claude").json()["client"]
    assert c["emotion"] == "fear"  # the default local model's reading
    assert c["reader"] == "DistilRoBERTa-base · j-hartmann (Claude failed)"


def test_leaving_the_model_out_keeps_the_old_behaviour(default_reader):
    r = client.post("/api/turn/text", json={"session_id": sid(), "text": "I'm scared."})
    c = r.json()["client"]
    assert c["emotion"] == "fear" and "reader" not in c


# --- /api/turn/audio: the picked model reads the transcript for fusion -----------------------------------
class FakeVoice:
    warming = False

    def analyze(self, wav_bytes):
        voice = EmotionResult("neutral", 1.0, {e: (1.0 if e == "neutral" else 0.0) for e in EMOTIONS}, source="voice")
        return VoiceResult("I'm sick of getting ripped off!", voice, 2.0, {"asr": 5, "emotion": 5})


def test_a_spoken_turn_uses_the_picked_model_for_the_words(monkeypatch, default_reader):
    monkeypatch.setattr(main, "analyzer", FakeVoice())
    monkeypatch.setattr(main, "text_models", FakeRegistry({"roberta-large": FakeReader("anger")}))
    r = client.post(
        "/api/turn/audio",
        files={"audio": ("speech.wav", b"not-inspected", "audio/wav")},
        data={"session_id": sid(), "text_model": "roberta-large"},
    )
    c = r.json()["client"]
    assert c["source"] == "voice+text" and c["emotion"] == "anger"
    assert c["parts"]["text"]["reader"] == "RoBERTa-large · j-hartmann"


# --- POST /api/text-models/{key}/load ------------------------------------------------------------------
def test_load_starts_a_model_and_reports_its_status(monkeypatch, default_reader):
    registry = FakeRegistry()
    monkeypatch.setattr(main, "text_models", registry)
    r = client.post("/api/text-models/roberta-large/load")
    assert r.status_code == 200 and r.json()["status"] == "loading"
    assert registry.started == ["roberta-large"]


def test_load_of_an_unknown_model_is_404():
    assert client.post("/api/text-models/nope/load").status_code == 404


# --- the registry ----------------------------------------------------------------------------------------
def test_the_registry_loads_each_model_once_with_the_right_reader(monkeypatch):
    warmed = []

    class Stub:
        def __init__(self, settings, repo):
            self.repo = repo

        def warmup(self):
            warmed.append(self.repo)

    monkeypatch.setattr(text_models, "TextEmotionAnalyzer", type("Clf", (Stub,), {}))
    monkeypatch.setattr(text_models, "ZeroShotEmotionAnalyzer", type("ZS", (Stub,), {}))
    monkeypatch.setattr(text_models, "OnnxEmotionAnalyzer", type("Onnx", (Stub,), {}))
    reg = text_models.TextModelRegistry(main.settings)
    assert reg.get("roberta-large") is None
    a = reg.start("roberta-large")
    assert reg.start("roberta-large") is a and reg.get("roberta-large") is a
    assert type(a).__name__ == "Clf" and type(reg.start("deberta-zeroshot")).__name__ == "ZS"
    assert type(reg.start("roberta-large-onnx")).__name__ == "Onnx"
    with pytest.raises(ValueError):
        reg.start("claude")


def test_the_onnx_variant_is_never_mistaken_for_the_startup_model(monkeypatch):
    # Even when TEXT_EMOTION_MODEL is RoBERTa-large itself, its ONNX variant is a separate model.
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, text_emotion_model="j-hartmann/emotion-english-roberta-large"))
    monkeypatch.setattr(main, "text_analyzer", FakeReader())
    monkeypatch.setattr(main, "text_models", FakeRegistry({"roberta-large-onnx": FakeReader("joy")}))
    assert main.local_reader(text_models.BY_KEY["roberta-large"]) is main.text_analyzer
    assert main.local_reader(text_models.BY_KEY["roberta-large-onnx"]) is main.text_models.get("roberta-large-onnx")


# --- the ONNX int8 analyzer ------------------------------------------------------------------------------
class FakeSession:
    """Logits favour index `top` of the model's own label order."""

    def __init__(self, top=1, n=7):
        self.top, self.n, self.calls = top, n, 0

    def get_inputs(self):
        return [type("I", (), {"name": "input_ids"})(), type("I", (), {"name": "attention_mask"})()]

    def run(self, outputs, feed):
        self.calls += 1
        assert set(feed) == {"input_ids", "attention_mask"} and feed["input_ids"].dtype == np.int64
        logits = np.full((1, self.n), -2.0, dtype=np.float32)
        logits[0, self.top] = 3.0
        return [logits]


class FakeOnnxTokenizer:
    def __call__(self, text, **kw):
        return {"input_ids": np.array([[0, 5, 2]]), "attention_mask": np.array([[1, 1, 1]])}


# The model's own label order is NOT the app's: the analyzer must use labels.json, not assume an order.
MODEL_LABELS = ["sadness", "anger", "joy", "neutral", "fear", "surprise", "disgust"]


def onnx_settings(tmp_path):
    return dataclasses.replace(main.settings, onnx_cache_dir=str(tmp_path))


def fake_export(calls):
    def export(repo, folder):
        calls.append(repo)
        folder.mkdir(parents=True)
        (folder / "model_int8.onnx").write_bytes(b"onnx")
        (folder / "labels.json").write_text(json.dumps(MODEL_LABELS))
    return export


@pytest.fixture
def offline_onnx(monkeypatch):
    """No real tokenizer files or ONNX file: the tokenizer loader and session opener are stand-ins."""
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, path: FakeOnnxTokenizer()))
    monkeypatch.setattr(OnnxEmotionAnalyzer, "_open", lambda self, path: FakeSession(top=1))


def test_onnx_converts_once_then_reuses_the_converted_copy(monkeypatch, tmp_path, offline_onnx):
    calls = []
    monkeypatch.setattr(recognition, "export_onnx_int8", fake_export(calls))
    first = OnnxEmotionAnalyzer(onnx_settings(tmp_path), "j-hartmann/emotion-english-roberta-large")
    first.warmup()
    assert first.state.ready and first.state.error is None
    assert first.folder == tmp_path / "j-hartmann--emotion-english-roberta-large-int8"
    second = OnnxEmotionAnalyzer(onnx_settings(tmp_path), "j-hartmann/emotion-english-roberta-large")
    second.warmup()
    assert second.state.ready and calls == ["j-hartmann/emotion-english-roberta-large"]  # converted only once


def test_onnx_reads_labels_in_the_models_own_order(monkeypatch, tmp_path, offline_onnx):
    monkeypatch.setattr(recognition, "export_onnx_int8", fake_export([]))
    a = OnnxEmotionAnalyzer(onnx_settings(tmp_path), "some/model")
    a.warmup()
    result = a.classify("Your company is completely useless.")
    assert result.label == "anger"  # index 1 of MODEL_LABELS
    assert sum(result.scores.values()) == pytest.approx(1.0) and set(result.scores) == set(EMOTIONS)


def test_onnx_conversion_failure_is_reported_not_raised(monkeypatch, tmp_path, offline_onnx):
    def broken(repo, folder):
        raise OSError("no space left on device")

    monkeypatch.setattr(recognition, "export_onnx_int8", broken)
    a = OnnxEmotionAnalyzer(onnx_settings(tmp_path), "some/model")
    a.warmup()
    assert not a.state.ready and "no space left" in a.state.error and not a.warming
    with pytest.raises(ModelNotReady):
        a.classify("hi")


def test_an_interrupted_conversion_leaves_nothing_behind(monkeypatch, tmp_path):
    import transformers

    def boom(cls, repo):
        raise OSError("download failed")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(boom))
    folder = tmp_path / "some--model-int8"
    with pytest.raises(OSError):
        recognition.export_onnx_int8("some/model", folder)
    assert list(tmp_path.iterdir()) == []  # neither the model folder nor its .partial build folder


# --- the zero-shot analyzer ----------------------------------------------------------------------------
class _Batch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def __call__(self, texts, hypotheses, **kw):
        self.pairs = list(zip(texts, hypotheses))
        return _Batch(n=len(texts))


class FakeNLI:
    """Entailment (index 0) is high only for the pair whose hypothesis mentions `word`."""

    def __init__(self, tok, word):
        self.tok, self.word = tok, word

    def __call__(self, n):
        rows = [[3.0, -3.0] if self.word in hyp else [-3.0, 3.0] for _, hyp in self.tok.pairs]
        return type("Out", (), {"logits": torch.tensor(rows)})()


def test_zero_shot_scores_each_emotion_sentence_against_the_message():
    zs = ZeroShotEmotionAnalyzer(main.settings, "fake/nli")
    tok = FakeTokenizer()
    zs._tok, zs._model, zs._entail = tok, FakeNLI(tok, "afraid"), 0
    result = zs.classify("I'm scared they're going to take my house.")
    assert result.label == "fear" and result.source == "text"
    assert [h for _, h in tok.pairs] == list(ZERO_SHOT_HYPOTHESES.values())  # one batch, all seven sentences
    assert set(result.scores) == set(EMOTIONS) and sum(result.scores.values()) == pytest.approx(1.0)


def test_zero_shot_before_loading_is_not_ready():
    from app.recognition import ModelNotReady

    with pytest.raises(ModelNotReady):
        ZeroShotEmotionAnalyzer(main.settings, "fake/nli").classify("hi")
