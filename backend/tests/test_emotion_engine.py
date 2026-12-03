"""Who reads the emotion in text: Claude first, the local model as the fallback.

Why: on 40 realistic helpline messages the local DistilRoBERTa was right 78% of the time (it called
"i how are you?" surprise 90%) and Claude Haiku about 95% (backend/eval). No network or model is used here.
"""
import asyncio
import dataclasses
import uuid

import pytest
from fastapi.testclient import TestClient

from app import agent as agent_mod
from app import main
from app.agent import AnthropicAgent, ClaudeCLIAgent, TemplateAgent, build_emotion_classifier
from app.config import settings
from app.emotions import EMOTIONS, EmotionResult, from_llm_label, from_text_classifier, fuse
from app.recognition import ModelNotReady, TextEmotionAnalyzer, VoiceResult

client = TestClient(main.app)


def sid() -> str:
    return uuid.uuid4().hex


# --- from_llm_label ------------------------------------------------------------------------------
@pytest.mark.parametrize("raw", ["anger", " Anger.\n", "ANGER", "anger - the customer is frustrated", '"anger"'])
def test_the_one_word_answer_is_accepted_in_any_dress(raw):
    result = from_llm_label(raw)
    assert result.label == "anger" and result.source == "llm"
    assert sum(result.scores.values()) == pytest.approx(1.0) and set(result.scores) == set(EMOTIONS)


@pytest.mark.parametrize("raw", ["", "   ", "frustration", "I think it is anger", "N/A", "42"])
def test_an_off_script_answer_is_rejected_so_it_cannot_reach_the_policy(raw):
    with pytest.raises(ValueError):
        from_llm_label(raw)


def test_the_fused_reading_records_which_reader_produced_the_words():
    voice = EmotionResult("neutral", 1.0, {e: 1.0 if e == "neutral" else 0.0 for e in EMOTIONS}, source="voice")
    assert fuse(voice, from_llm_label("anger")).parts["text"]["source"] == "llm"
    assert fuse(voice, from_text_classifier(["anger"], [1.0])).parts["text"]["source"] == "text"
    assert fuse(voice, from_llm_label("anger")).label == "anger"  # a neutral voice defers to the words


# --- building the classifier -----------------------------------------------------------------------
def test_the_classifier_talks_to_claude_the_same_way_as_the_replies_with_a_small_model():
    cli = ClaudeCLIAgent(dataclasses.replace(settings, llm_provider="cli", anthropic_model="claude-sonnet-5-5"))
    classifier = build_emotion_classifier(dataclasses.replace(settings, text_emotion_engine="auto"), cli)
    assert isinstance(classifier, ClaudeCLIAgent)
    assert classifier._s.anthropic_model == settings.text_emotion_llm_model == "claude-haiku-5-5"
    assert classifier._s.llm_timeout_s == settings.text_emotion_llm_timeout_s  # short: a slow call must not stall a turn
    assert classifier._s.anthropic_effort == "low"
    assert cli._s.anthropic_model == "claude-sonnet-5-5"  # the reply agent is untouched


def test_the_api_classifier_is_an_api_agent_without_an_effort_setting():
    api = AnthropicAgent(dataclasses.replace(settings, llm_provider="anthropic"))
    classifier = build_emotion_classifier(settings, api)
    assert isinstance(classifier, AnthropicAgent) and classifier._s.anthropic_effort == ""


@pytest.mark.parametrize("engine", ["auto", "llm", "local"])
def test_without_a_claude_connection_only_the_local_model_is_used(engine):
    assert build_emotion_classifier(dataclasses.replace(settings, text_emotion_engine=engine), TemplateAgent()) is None


def test_the_local_engine_can_be_forced_even_when_replies_use_claude():
    cli = ClaudeCLIAgent(dataclasses.replace(settings, llm_provider="cli"))
    assert build_emotion_classifier(dataclasses.replace(settings, text_emotion_engine="local"), cli) is None


# --- classify_emotion through a fake `claude` process ------------------------------------------------
class FakeProc:
    def __init__(self, label):
        self._out = ('{"is_error": false, "stop_reason": "end_turn", "result": "%s"}' % label).encode()
        self.returncode = None
        self.stdin_text = None

    async def communicate(self, input=None):
        self.stdin_text = input.decode()
        self.returncode = 0
        return self._out, b""


def test_classify_emotion_sends_the_message_with_the_emotion_prompt(monkeypatch):
    calls = []

    async def spawn(*argv, **kwargs):
        proc = FakeProc("anger")
        calls.append((list(argv), proc))
        return proc

    monkeypatch.setattr(agent_mod.asyncio, "create_subprocess_exec", spawn)
    classifier = ClaudeCLIAgent(dataclasses.replace(settings, llm_provider="cli", anthropic_model="claude-haiku-5-5"))
    label = asyncio.run(classifier.classify_emotion("Your company is completely useless."))

    argv, proc = calls[0]
    assert from_llm_label(label).label == "anger"
    assert proc.stdin_text == "Your company is completely useless."
    assert argv[argv.index("--system-prompt") + 1] == agent_mod.EMOTION_SYSTEM
    assert argv[argv.index("--model") + 1] == "claude-haiku-5-5"


# --- main.read_text_emotion and the API ------------------------------------------------------------------
class FakeLLM:
    def __init__(self, answer="anger", error=None):
        self.answer, self.error, self.seen = answer, error, []

    async def classify_emotion(self, text):
        self.seen.append(text)
        if self.error:
            raise self.error
        return self.answer


class FakeLocal:
    warming = False

    def __init__(self, label="fear"):
        self.label, self.seen = label, []

    def classify(self, text):
        self.seen.append(text)
        return from_text_classifier(EMOTIONS, [0.9 if e == self.label else 0.1 / 6 for e in EMOTIONS])


@pytest.fixture
def readers(monkeypatch):
    llm, local = FakeLLM(), FakeLocal()
    monkeypatch.setattr(main, "emotion_llm", llm)
    monkeypatch.setattr(main, "text_analyzer", local)
    return llm, local


def post_text(text="Your company is completely useless."):
    return client.post("/api/turn/text", json={"session_id": sid(), "text": text})


def test_typed_text_is_read_by_claude_and_the_local_model_is_not_consulted(readers):
    llm, local = readers
    body = post_text().json()
    assert body["client"]["emotion"] == "anger" and body["client"]["source"] == "llm"
    assert llm.seen == ["Your company is completely useless."] and local.seen == []
    assert body["policy"]["agent_emotion"] == "surprise"  # WSLS: client anger -> agent surprise


def test_a_failing_claude_call_falls_back_to_the_local_model_for_that_message(readers):
    llm, local = readers
    llm.error = RuntimeError("the claude CLI failed (Not logged in)")
    body = post_text().json()
    assert body["client"]["emotion"] == "fear" and body["client"]["source"] == "text" and local.seen


def test_an_off_script_answer_falls_back_too(readers):
    llm, local = readers
    llm.answer = "The customer seems quite upset, I would say."
    assert post_text().json()["client"]["source"] == "text"


def test_with_no_working_reader_the_user_is_asked_to_retry(monkeypatch):
    monkeypatch.setattr(main, "emotion_llm", FakeLLM(error=TimeoutError()))
    monkeypatch.setattr(main, "text_analyzer", TextEmotionAnalyzer(settings))  # never warmed up
    r = post_text()
    assert r.status_code == 503 and r.json()["detail"]["code"] == "models_loading"


def test_an_explicit_emotion_skips_both_readers(readers):
    llm, local = readers
    r = client.post("/api/turn/text", json={"session_id": sid(), "text": "hello", "emotion": "joy"})
    assert r.json()["client"]["source"] == "manual" and llm.seen == [] and local.seen == []


class FakeVoice:
    warming = False

    def __init__(self, transcript, label):
        scores = {e: 1.0 if e == label else 0.0 for e in EMOTIONS}
        self._result = VoiceResult(transcript, EmotionResult(label, 1.0, scores), 2.0, {"asr": 5, "emotion": 5})

    def analyze(self, wav_bytes):
        return self._result


def test_spoken_turns_blend_the_voice_with_claudes_reading_of_the_words(readers, monkeypatch):
    monkeypatch.setattr(main, "analyzer", FakeVoice("Why can't you understand something so simple?", "neutral"))
    r = client.post(
        "/api/turn/audio",
        files={"audio": ("speech.wav", b"x", "audio/wav")},
        data={"session_id": sid()},
    )
    body = r.json()["client"]
    assert body["emotion"] == "anger" and body["source"] == "voice+text"
    assert body["parts"]["voice"]["emotion"] == "neutral" and body["parts"]["text"] == {
        "emotion": "anger", "confidence": 0.8, "source": "llm",
    }


def test_health_names_the_engine_in_use(monkeypatch):
    monkeypatch.setattr(main, "emotion_llm", FakeLLM())
    assert client.get("/api/health").json()["text_emotion_engine"] == {"engine": "llm", "model": settings.text_emotion_llm_model}
    monkeypatch.setattr(main, "emotion_llm", None)
    assert client.get("/api/health").json()["text_emotion_engine"] == {"engine": "local", "model": settings.text_emotion_model}
