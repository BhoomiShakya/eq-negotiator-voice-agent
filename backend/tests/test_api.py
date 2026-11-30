"""API contract tests. No models are loaded and no network is used (offline reply engine)."""
import io
import re
import wave
import uuid

import pytest
from fastapi.testclient import TestClient

from app import main, tts

client = TestClient(main.app)  # no `with`: lifespan (model warm-up) deliberately not started


def sid() -> str:
    return uuid.uuid4().hex


def silent_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


def test_health_shape():
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert set(body["voice"]) == {"emotion2vec", "asr"}
    assert body["llm"]["provider"] == "template"
    assert body["tts"]["engine"] == "edge-tts"


def test_text_turn_returns_policy_and_styled_reply():
    r = client.post("/api/turn/text", json={"session_id": sid(), "text": "What are the fees for settlement?", "emotion": "anger"})
    assert r.status_code == 200
    body = r.json()
    assert body["turn"] == 1
    assert body["client"]["emotion"] == "anger" and body["client"]["source"] == "manual"
    assert body["policy"]["mode"] == "WSLS"
    assert body["agent"]["emotion"] == "surprise"  # WSLS table: anger -> surprise
    assert body["agent"]["text"] != body["agent"]["draft"]  # restyled
    assert set(body["agent"]["prosody"]) == {"rate", "pitch", "volume"}


def test_five_negative_turns_switch_on_tough_mode():
    s = sid()
    last = None
    for emotion in ["sadness", "fear", "anger", "anger", "sadness"]:
        last = client.post("/api/turn/text", json={"session_id": s, "text": "I cannot pay this", "emotion": emotion}).json()
    assert last["turn"] == 5
    assert last["policy"]["mode"] == "HMM"
    assert last["policy"]["scores"] is not None
    assert last["agent"]["emotion"] == "anger"  # matches paper Figure 3, turn 5


def test_hmm_can_be_switched_off_per_request():
    s = sid()
    last = None
    for emotion in ["sadness", "fear", "anger", "anger", "sadness"]:
        last = client.post(
            "/api/turn/text", json={"session_id": s, "text": "I cannot pay", "emotion": emotion, "hmm_enabled": False}
        ).json()
    assert last["policy"]["mode"] == "WSLS"


def test_sessions_are_independent():
    a, b = sid(), sid()
    for _ in range(2):
        client.post("/api/turn/text", json={"session_id": a, "text": "hello", "emotion": "joy"})
    assert client.post("/api/turn/text", json={"session_id": b, "text": "hello", "emotion": "joy"}).json()["turn"] == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"session_id": "x", "text": "", "emotion": "joy"},
        {"session_id": "x", "text": "hi", "emotion": "bored"},
        {"text": "hi"},
    ],
)
def test_text_turn_validation(payload):
    assert client.post("/api/turn/text", json=payload).status_code == 422


def test_audio_rejects_garbage():
    r = client.post("/api/turn/audio", files={"audio": ("x.wav", b"not a wav", "audio/wav")}, data={"session_id": sid()})
    assert r.status_code == 400
    assert r.json()["detail"]["code"] == "bad_audio"


def test_audio_before_models_are_loaded_is_a_clear_503():
    r = client.post("/api/turn/audio", files={"audio": ("x.wav", silent_wav(), "audio/wav")}, data={"session_id": sid()})
    assert r.status_code == 503
    assert r.json()["detail"]["code"] in {"models_loading", "models_unavailable"}


def test_tts_success_and_failure(monkeypatch):
    async def ok(text, emotion, voice):
        return b"ID3-fake-mp3"

    async def boom(text, emotion, voice):
        raise ConnectionError("offline")

    monkeypatch.setattr(main.tts, "synthesize", ok)
    r = client.post("/api/tts", json={"text": "hello", "emotion": "joy"})
    assert r.status_code == 200 and r.headers["content-type"] == tts.MEDIA_TYPE and r.content == b"ID3-fake-mp3"

    monkeypatch.setattr(main.tts, "synthesize", boom)
    r = client.post("/api/tts", json={"text": "hello", "emotion": "joy"})
    assert r.status_code == 502 and r.json()["detail"]["code"] == "tts_failed"


def test_local_only_tts_declines_so_the_browser_speaks(monkeypatch):
    monkeypatch.setattr(main, "settings", main.settings.__class__(**{**main.settings.__dict__, "tts_engine": "browser"}))
    r = client.post("/api/tts", json={"text": "hello", "emotion": "joy"})
    assert r.status_code == 501 and r.json()["detail"]["code"] == "tts_local_only"
    assert client.get("/api/health").json()["tts"]["engine"] == "browser"


@pytest.mark.parametrize("emotion", sorted(tts.PROSODY))
def test_every_emotion_has_valid_edge_tts_params(emotion):
    params = tts.edge_params(emotion)
    assert re.fullmatch(r"[+-]\d+%", params["rate"])
    assert re.fullmatch(r"[+-]\d+Hz", params["pitch"])
    assert re.fullmatch(r"[+-]\d+%", params["volume"])


def test_emotions_sound_different():
    assert tts.prosody_for("sadness")["rate"] < tts.prosody_for("neutral")["rate"] < tts.prosody_for("surprise")["rate"]
    assert tts.prosody_for("joy")["pitch"] > tts.prosody_for("sadness")["pitch"]
