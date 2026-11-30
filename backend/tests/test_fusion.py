"""Spoken turns: how the client sounded (emotion2vec+) is combined with what they said (text model).

The motivating case is a calm voice saying an emotional sentence: emotion2vec+ reports `neutral` at
~100% (it hears no emotional delivery), while the words clearly carry the emotion.
"""
import dataclasses
import uuid

import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import settings
from app.emotions import EMOTIONS, EmotionResult, from_emotion2vec, from_text_classifier, fuse
from app.recognition import ModelNotReady, TextEmotionAnalyzer, VoiceResult

client = TestClient(main.app)


def sid() -> str:
    return uuid.uuid4().hex


def reading(label, confidence=1.0, source="voice"):
    """A peaked reading like emotion2vec+ produces (one class ~1, the rest ~0)."""
    rest = (1.0 - confidence) / (len(EMOTIONS) - 1)
    scores = {e: (confidence if e == label else rest) for e in EMOTIONS}
    return EmotionResult(label, confidence, scores, source=source)


def text_reading(label, confidence=0.7):
    others = [(1.0 - confidence) / (len(EMOTIONS) - 1)] * (len(EMOTIONS) - 1)
    scores = iter(others)
    return from_text_classifier(EMOTIONS, [confidence if e == label else next(scores) for e in EMOTIONS])


# --- fuse() ---------------------------------------------------------------------------------
@pytest.mark.parametrize("words", ["anger", "sadness", "fear", "disgust", "surprise", "joy"])
def test_a_neutral_voice_defers_to_the_words(words):
    fused = fuse(reading("neutral"), text_reading(words, 0.6))
    assert fused.label == words and fused.source == "voice+text"


def test_a_neutral_voice_with_neutral_words_stays_neutral():
    assert fuse(reading("neutral"), text_reading("neutral", 0.8)).label == "neutral"


def test_an_emotional_voice_leads_even_when_the_words_disagree():
    assert fuse(reading("anger"), text_reading("sadness", 0.9)).label == "anger"


def test_an_emotional_voice_that_agrees_with_the_words_is_more_confident_than_the_words_alone():
    words = text_reading("sadness", 0.6)
    assert fuse(reading("sadness"), words).confidence > words.confidence


def test_both_readings_are_kept_for_the_ui_and_logs():
    fused = fuse(reading("neutral"), text_reading("anger", 0.66))
    assert fused.parts["voice"]["emotion"] == "neutral" and fused.parts["text"]["emotion"] == "anger"
    assert fused.to_dict()["parts"] == fused.parts


def test_scores_are_a_proper_distribution():
    fused = fuse(reading("anger"), text_reading("joy", 0.5))
    assert set(fused.scores) == set(EMOTIONS)
    assert sum(fused.scores.values()) == pytest.approx(1.0)
    assert fused.confidence == pytest.approx(fused.scores[fused.label])


def test_a_voice_with_no_usable_signal_follows_the_words():
    silent = from_emotion2vec(["other", "<unk>"], [0.6, 0.4])  # all mass on classes we drop
    assert sum(silent.scores.values()) == 0.0
    assert fuse(silent, text_reading("fear", 0.5)).label == "fear"


# --- the API ---------------------------------------------------------------------------------
class FakeVoice:
    warming = False

    def __init__(self, transcript, emotion):
        self._result = VoiceResult(transcript, emotion, 2.0, {"asr": 5, "emotion": 5})

    def analyze(self, wav_bytes):
        return self._result


class FakeText:
    warming = False

    def __init__(self, label):
        self.label = label

    def classify(self, text):
        return text_reading(self.label, 0.66)


def post_audio():
    return client.post(
        "/api/turn/audio",
        files={"audio": ("speech.wav", b"not-inspected-by-the-fake", "audio/wav")},
        data={"session_id": sid()},
    )


def test_a_calm_voice_saying_an_angry_sentence_is_heard_as_anger(monkeypatch):
    monkeypatch.setattr(main, "analyzer", FakeVoice("I'm sick of getting ripped off!", reading("neutral")))
    monkeypatch.setattr(main, "text_analyzer", FakeText("anger"))
    body = post_audio().json()
    assert body["client"]["emotion"] == "anger" and body["client"]["source"] == "voice+text"
    assert body["client"]["parts"]["voice"]["emotion"] == "neutral"
    assert body["client"]["parts"]["text"]["emotion"] == "anger"
    assert body["policy"]["agent_emotion"] == "surprise"  # WSLS: client anger -> agent surprise
    assert "text_emotion" in body["meta"]["timings_ms"]


def test_fusion_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(main, "analyzer", FakeVoice("I'm sick of getting ripped off!", reading("neutral")))
    monkeypatch.setattr(main, "text_analyzer", FakeText("anger"))
    monkeypatch.setattr(main, "settings", dataclasses.replace(settings, emotion_fusion=False))
    body = post_audio().json()
    assert body["client"]["emotion"] == "neutral" and body["client"]["source"] == "voice"
    assert "parts" not in body["client"]


def test_voice_alone_is_used_while_the_text_model_is_still_loading(monkeypatch):
    monkeypatch.setattr(main, "analyzer", FakeVoice("hello", reading("sadness")))
    monkeypatch.setattr(main, "text_analyzer", TextEmotionAnalyzer(settings))  # never warmed up
    r = post_audio()
    assert r.status_code == 200  # a slow text model must never block a spoken turn
    assert r.json()["client"]["emotion"] == "sadness" and r.json()["client"]["source"] == "voice"


def test_health_reports_whether_fusion_is_on():
    assert client.get("/api/health").json()["emotion_fusion"] is True
