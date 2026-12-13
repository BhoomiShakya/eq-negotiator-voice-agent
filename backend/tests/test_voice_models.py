"""Picking the voice emotion model per request (the UI's voice model dropdown).

No real model is loaded: readers are fakes with the same interface as recognition.VoiceEmotionReader.
"""
import dataclasses
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main, voice_models
from app.emotions import EMOTIONS, EmotionResult, from_voice_scores
from app.recognition import VOICE_READERS, ModelState, VoiceResult

client = TestClient(main.app)


def sid() -> str:
    return uuid.uuid4().hex


class FakeVoiceReader:
    def __init__(self, label="anger", ready=True, error=None):
        self.label, self.calls = label, 0
        self.state = ModelState("fake/voice", ready=ready, error=error)

    @property
    def warming(self):
        return not self.state.ready and self.state.error is None

    def classify(self, samples):
        self.calls += 1
        return EmotionResult(self.label, 0.9, {e: (0.9 if e == self.label else 0.1 / 6) for e in EMOTIONS})


class FakeVoiceRegistry:
    def __init__(self, loaded=None):
        self.loaded, self.started = dict(loaded or {}), []

    def get(self, key):
        return self.loaded.get(key)

    def start(self, key):
        self.started.append(key)
        return self.loaded.setdefault(key, FakeVoiceReader(ready=False))


class FakeAnalyzer:
    """Stands in for main.analyzer: records which reader each turn used."""

    warming = False

    def __init__(self):
        self.emotion = FakeVoiceReader("neutral")
        self.state = {"emotion2vec": self.emotion.state, "asr": ModelState("fake/asr", ready=True)}
        self.used = []

    def analyze(self, wav_bytes, emotion_reader=None):
        reader = emotion_reader or self.emotion
        self.used.append(reader)
        return VoiceResult("I'm sick of this.", reader.classify(None), 2.0, {"asr": 5, "emotion": 5})


@pytest.fixture
def fakes(monkeypatch):
    analyzer, registry = FakeAnalyzer(), FakeVoiceRegistry()
    monkeypatch.setattr(main, "analyzer", analyzer)
    monkeypatch.setattr(main, "voice_models", registry)
    # judge the voice reading on its own
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, emotion_fusion=False))
    return analyzer, registry


def post_audio(**data):
    return client.post("/api/turn/audio", files={"audio": ("speech.wav", b"x", "audio/wav")},
                       data={"session_id": sid(), **data})


# --- the catalogue -------------------------------------------------------------------------------------
def test_catalogue_keys_are_unique_and_every_kind_has_a_reader():
    keys = [m.key for m in voice_models.CATALOG]
    assert len(keys) == len(set(keys))
    assert all(m.kind in VOICE_READERS for m in voice_models.CATALOG)


def test_the_startup_model_is_the_default(fakes):
    body = client.get("/api/health").json()
    assert body["voice_model_default"] == "e2v-base"
    assert [m["key"] for m in body["voice_models"]] == [m.key for m in voice_models.CATALOG]
    statuses = {m["key"]: m["status"] for m in body["voice_models"]}
    assert statuses["e2v-base"] == "ready" and statuses["sensevoice"] == "not_loaded"


# --- spoken turns ----------------------------------------------------------------------------------------
def test_no_pick_uses_the_startup_model(fakes):
    analyzer, _ = fakes
    r = post_audio()
    assert r.status_code == 200
    assert analyzer.used == [analyzer.emotion]
    assert r.json()["client"]["reader"] == "emotion2vec+ base"


def test_a_loaded_model_is_used_for_the_turn(fakes):
    analyzer, registry = fakes
    registry.loaded["sensevoice"] = FakeVoiceReader("sadness")
    r = post_audio(voice_model="sensevoice")
    assert r.status_code == 200
    c = r.json()["client"]
    assert c["emotion"] == "sadness" and c["reader"] == "SenseVoice-Small"
    assert analyzer.used == [registry.loaded["sensevoice"]]


def test_a_model_not_loaded_yet_starts_loading_and_asks_to_wait(fakes):
    _, registry = fakes
    r = post_audio(voice_model="wavlm-msp")
    assert r.status_code == 503 and r.json()["detail"]["code"] == "models_loading"
    assert registry.started == ["wavlm-msp"]


def test_a_model_that_failed_to_load_says_so(fakes):
    _, registry = fakes
    registry.loaded["e2v-large"] = FakeVoiceReader(ready=False, error="OSError: no network")
    r = post_audio(voice_model="e2v-large")
    assert r.status_code == 503 and r.json()["detail"]["code"] == "models_unavailable"


def test_an_unknown_model_is_rejected(fakes):
    r = post_audio(voice_model="nope")
    assert r.status_code == 422 and r.json()["detail"]["code"] == "unknown_voice_model"


def test_the_blend_names_the_voice_model(monkeypatch, fakes):
    _, registry = fakes
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, emotion_fusion=True))
    registry.loaded["sensevoice"] = FakeVoiceReader("anger")

    class Words:
        warming = False

        def classify(self, text):
            return EmotionResult("anger", 0.8, {e: (0.8 if e == "anger" else 0.2 / 6) for e in EMOTIONS}, source="text")

    monkeypatch.setattr(main, "text_analyzer", Words())
    monkeypatch.setattr(main, "emotion_llm", None)
    c = post_audio(voice_model="sensevoice").json()["client"]
    assert c["source"] == "voice+text"
    assert c["parts"]["voice"]["reader"] == "SenseVoice-Small"
    assert set(c["parts"]["voice"]["scores"]) == set(EMOTIONS)


# --- POST /api/voice-models/{key}/load ---------------------------------------------------------------------
def test_load_starts_a_model_and_reports_its_status(fakes):
    _, registry = fakes
    r = client.post("/api/voice-models/sensevoice/load")
    assert r.status_code == 200 and r.json()["status"] == "loading"
    assert registry.started == ["sensevoice"]


def test_loading_the_startup_model_does_not_load_it_twice(fakes):
    _, registry = fakes
    r = client.post("/api/voice-models/e2v-base/load")
    assert r.status_code == 200 and r.json()["status"] == "ready"
    assert registry.started == []


def test_load_of_an_unknown_model_is_a_404(fakes):
    assert client.post("/api/voice-models/nope/load").status_code == 404


# --- mapping each model's labels onto the paper's 7 ---------------------------------------------------------
def test_sensevoice_and_wavlm_labels_map_onto_the_paper():
    sv = from_voice_scores(["<|ANGRY|>", "SAD", "neutral"], [0.7, 0.2, 0.1])
    assert sv.label == "anger" and sv.scores["sadness"] == pytest.approx(0.2)
    wl = from_voice_scores(["Angry", "Disgust", "Contempt", "Neutral"], [0.2, 0.3, 0.3, 0.2])
    assert wl.label == "disgust" and wl.scores["disgust"] == pytest.approx(0.6)


def test_mostly_unknown_reads_as_low_confidence_neutral():
    r = from_voice_scores(["emo_unknown", "angry"], [0.8, 0.2])
    assert r.label == "neutral" and r.confidence == pytest.approx(0.2)


def test_the_sensevoice_reader_leaves_out_unknown():
    reader = VOICE_READERS["sensevoice"].__new__(VOICE_READERS["sensevoice"])
    import torch

    from app.recognition import SENSEVOICE_EMOTION_TOKENS

    logits = torch.full((1, 4, 25100), -20.0)
    logits[0, 1, SENSEVOICE_EMOTION_TOKENS["emo_unknown"]] = 5.0
    logits[0, 1, SENSEVOICE_EMOTION_TOKENS["angry"]] = 2.0

    class Model:
        def generate(self, **kw):
            reader._last_log_probs = torch.log_softmax(logits, dim=-1)

    reader._model = Model()
    labels, scores = reader._scores(np.zeros(16000, dtype=np.float32))
    assert "emo_unknown" not in labels
    assert labels[int(np.argmax(scores))] == "angry"
    assert reader.last_unknown > 0.9
