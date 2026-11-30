"""Typed input: the client's emotion is detected from the text, not chosen by the user.

No model is loaded here. The classifier is replaced by a fake with the same interface, and the
analyzer class is exercised with a stand-in for the transformers pipeline.
"""
import dataclasses
import uuid

import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import settings
from app.emotions import EMOTIONS, from_text_classifier
from app.recognition import ModelNotReady, TextEmotionAnalyzer

client = TestClient(main.app)


def sid() -> str:
    return uuid.uuid4().hex


class FakeTextAnalyzer:
    """Pretends to read `label` out of every message and records what it was asked to read."""

    warming = False

    def __init__(self, label="anger", confidence=0.8):
        self.label, self.confidence, self.seen = label, confidence, []

    def classify(self, text):
        self.seen.append(text)
        rest = (1 - self.confidence) / (len(EMOTIONS) - 1)
        scores = [self.confidence if e == self.label else rest for e in EMOTIONS]
        return from_text_classifier(EMOTIONS, scores)


@pytest.fixture
def fake(monkeypatch):
    analyzer = FakeTextAnalyzer()
    monkeypatch.setattr(main, "text_analyzer", analyzer)
    return analyzer


# --- the API -------------------------------------------------------------------------------
def test_without_an_emotion_the_text_is_classified(fake):
    r = client.post("/api/turn/text", json={"session_id": sid(), "text": "  What are these ridiculous fees?  "})
    assert r.status_code == 200
    body = r.json()
    assert fake.seen == ["What are these ridiculous fees?"]  # trimmed text is what gets read
    assert body["client"]["emotion"] == "anger" and body["client"]["source"] == "text"
    assert body["client"]["confidence"] == pytest.approx(0.8, abs=1e-3)
    assert body["policy"]["agent_emotion"] == "surprise"  # WSLS: client anger -> agent surprise
    assert "emotion" in body["meta"]["timings_ms"]


def test_an_explicit_emotion_still_wins_and_skips_the_classifier(fake):
    r = client.post("/api/turn/text", json={"session_id": sid(), "text": "hello", "emotion": "joy"})
    body = r.json()
    assert body["client"]["emotion"] == "joy" and body["client"]["source"] == "manual"
    assert fake.seen == []


def test_detected_emotions_drive_the_policy_across_turns(monkeypatch):
    s = sid()
    outcomes = []
    for label in ["sadness", "fear", "anger", "anger", "sadness"]:
        monkeypatch.setattr(main, "text_analyzer", FakeTextAnalyzer(label))
        outcomes.append(client.post("/api/turn/text", json={"session_id": s, "text": "I cannot pay this"}).json())
    last = outcomes[-1]
    assert [o["client"]["emotion"] for o in outcomes] == ["sadness", "fear", "anger", "anger", "sadness"]
    assert last["policy"]["mode"] == "HMM" and last["agent"]["emotion"] == "anger"  # paper Figure 3, turn 5


def test_whitespace_only_text_is_rejected(fake):
    r = client.post("/api/turn/text", json={"session_id": sid(), "text": "   "})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "empty_text"
    assert fake.seen == []


def test_a_model_that_is_still_loading_gets_a_retry_message(monkeypatch):
    analyzer = TextEmotionAnalyzer(settings)  # never warmed up
    monkeypatch.setattr(main, "text_analyzer", analyzer)
    r = client.post("/api/turn/text", json={"session_id": sid(), "text": "hello"})
    assert r.status_code == 503 and r.json()["detail"]["code"] == "models_loading"


def test_a_model_that_failed_to_load_says_so(monkeypatch):
    analyzer = TextEmotionAnalyzer(settings)
    analyzer.state.error = "OSError: no network"
    monkeypatch.setattr(main, "text_analyzer", analyzer)
    r = client.post("/api/turn/text", json={"session_id": sid(), "text": "hello"})
    assert r.status_code == 503 and r.json()["detail"]["code"] == "models_unavailable"
    assert "no network" in r.json()["detail"]["message"]


def test_health_reports_the_text_model():
    body = client.get("/api/health").json()
    assert set(body["text_emotion"]) == {"model", "ready", "error"}
    assert body["text_emotion"]["model"] == settings.text_emotion_model
    assert set(body["voice"]) == {"emotion2vec", "asr"}  # voice readiness is unchanged


# --- from_text_classifier ------------------------------------------------------------------
def test_top_label_wins_and_scores_are_renormalised():
    result = from_text_classifier(["Anger", "JOY", "fear"], [0.6, 0.3, 0.3])
    assert result.label == "anger" and result.source == "text"
    assert result.confidence == pytest.approx(0.5)  # 0.6 / 1.2
    assert sum(result.scores.values()) == pytest.approx(1.0) and set(result.scores) == set(EMOTIONS)


def test_unknown_labels_are_ignored_and_ties_follow_the_paper_order():
    assert from_text_classifier(["love", "fear", "anger"], [0.9, 0.5, 0.5]).label == "anger"  # anger precedes fear
    assert from_text_classifier(["love"], [1.0]).label == "neutral"  # nothing usable
    assert from_text_classifier([], []).confidence == 0.0


# --- TextEmotionAnalyzer -------------------------------------------------------------------
def test_classify_before_warmup_raises_model_not_ready():
    analyzer = TextEmotionAnalyzer(settings)
    assert analyzer.warming
    with pytest.raises(ModelNotReady):
        analyzer.classify("hello")


@pytest.mark.parametrize("nested", [True, False])
def test_classify_reads_either_pipeline_output_shape(nested):
    scored = [{"label": "sadness", "score": 0.7}, {"label": "fear", "score": 0.2}, {"label": "joy", "score": 0.1}]
    calls = []

    def fake_pipe(text, **kwargs):
        calls.append(kwargs)
        return [scored] if nested else scored

    analyzer = TextEmotionAnalyzer(dataclasses.replace(settings))
    analyzer._pipe = fake_pipe
    result = analyzer.classify("I give up")
    assert result.label == "sadness" and result.source == "text"
    assert calls[0] == {"truncation": True, "max_length": 512}  # long messages cannot crash the model
