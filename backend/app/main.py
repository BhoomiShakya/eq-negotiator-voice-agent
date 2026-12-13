"""FastAPI app: one POST per conversational turn, plus health and TTS.

    voice turn : audio --> faster-whisper (words) + a voice emotion model (emotion2vec+ unless another is picked)
    typed turn : text  --> Claude reads the emotion (local RoBERTa as fallback)   [or a caller-supplied emotion]
                      |
                      v
        policy (WSLS or HMM)  -->  agent emotion
                      |
                      v
        LLM reply restyled in that emotion  -->  /api/tts speaks it with matching prosody
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import tts
from .agent import TemplateAgent, build_agent, build_emotion_classifier, generate_reply
from .config import PROJECT_DIR, settings
from .emotions import EmotionName, EmotionResult, from_llm_label, from_manual, fuse
from .policy import EQPolicy
from .recognition import AudioError, ModelNotReady, NoSpeechError, TextEmotionAnalyzer, VoiceAnalyzer
from .session import Session, SessionStore
from .text_models import BY_KEY as TEXT_MODELS
from .text_models import CATALOG as TEXT_MODEL_CATALOG
from .text_models import TextModel, TextModelRegistry
from .voice_models import BY_KEY as VOICE_MODELS
from .voice_models import CATALOG as VOICE_MODEL_CATALOG
from .voice_models import VoiceModel, VoiceModelRegistry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
log = logging.getLogger("eq.api")

analyzer = VoiceAnalyzer(settings)
text_analyzer = TextEmotionAnalyzer(settings)
policy = EQPolicy()
sessions = SessionStore()
agent = build_agent(settings)
offline_agent = TemplateAgent()
emotion_llm = build_emotion_classifier(settings, agent)  # Claude reading emotion in text; None = local model only
text_models = TextModelRegistry(settings)  # the other local text models, loaded when picked in the UI
voice_models = VoiceModelRegistry(settings)  # the other voice emotion models, loaded when picked in the UI


async def read_text_emotion(text: str, model: str | None = None) -> EmotionResult:
    """The emotion in `text`.

    model=None: Claude first (much better on conversational messages than the local model), the local
    model if Claude is not configured or this call fails. Raises ModelNotReady only when no reader is
    available at all.
    model=<key in text_models.CATALOG>: that reader (picked in the UI to compare models). A local model that
    is not loaded yet starts loading and ModelNotReady is raised; Claude failing falls back to the default
    local model, and the result's `reader` says so.
    """
    if model is None:
        if emotion_llm is not None:
            try:
                return from_llm_label(await emotion_llm.classify_emotion(text))
            except Exception as exc:  # timeout, CLI not logged in, off-script answer...: use the local model
                log.warning("Claude emotion reading failed (%s: %s); using the local model for this message", type(exc).__name__, exc)
        return await asyncio.to_thread(text_analyzer.classify, text)

    spec = TEXT_MODELS[model]
    if spec.kind == "llm":
        if emotion_llm is None:
            raise ModelNotReady("text_emotion", "Claude is not configured (see LLM_PROVIDER in backend/.env)")
        try:
            return dataclasses.replace(from_llm_label(await emotion_llm.classify_emotion(text)), reader=spec.label)
        except Exception as exc:
            log.warning("Claude emotion reading failed (%s: %s); using the local model for this message", type(exc).__name__, exc)
            result = await asyncio.to_thread(text_analyzer.classify, text)
            return dataclasses.replace(result, reader=f"{default_local_label()} (Claude failed)")

    reader = local_reader(spec)
    if reader is None or not reader.state.ready:
        reader = start_loading(spec)
        raise ModelNotReady("text_emotion", reader.state.error)
    result = await asyncio.to_thread(reader.classify, text)
    return dataclasses.replace(result, reader=spec.label)


def is_startup_model(spec: TextModel) -> bool:
    """The plain (PyTorch) classifier configured in TEXT_EMOTION_MODEL is the one loaded at start-up as
    `text_analyzer`, so picking it never loads it twice. (Its ONNX variant is a separate model.)"""
    return spec.kind == "classifier" and spec.repo == settings.text_emotion_model


def local_reader(spec: TextModel):
    """The analyzer behind a local model, or None if it has not been asked for yet."""
    if is_startup_model(spec):
        return text_analyzer
    return text_models.get(spec.key)


def start_loading(spec: TextModel):
    if is_startup_model(spec):
        return text_analyzer  # loads at start-up
    return text_models.start(spec.key)


def default_local_label() -> str:
    return next((m.label for m in TEXT_MODEL_CATALOG if is_startup_model(m)), settings.text_emotion_model)


def default_text_model() -> str:
    """What the UI selects before the user picks: the reader read_text_emotion(model=None) would use."""
    if emotion_llm is not None:
        return "claude"
    return next((m.key for m in TEXT_MODEL_CATALOG if is_startup_model(m)), "distilroberta")


def text_model_status(spec: TextModel) -> dict:
    error = None
    if spec.kind == "llm":
        status = "ready" if emotion_llm is not None else "unavailable"
        if emotion_llm is None:
            error = "Claude is not configured (see LLM_PROVIDER in backend/.env)"
    else:
        reader = local_reader(spec)
        if reader is None:
            status = "not_loaded"
        elif reader.state.ready:
            status = "ready"
        elif reader.state.error:
            status, error = "error", reader.state.error
        else:
            status = "loading"
    return {"key": spec.key, "label": spec.label, "kind": spec.kind, "repo": spec.repo, "note": spec.note,
            "status": status, "error": error}


def check_text_model(key: str | None) -> None:
    if key is not None and key not in TEXT_MODELS:
        raise fail(422, "unknown_text_model", f"Unknown text emotion model {key!r}; pick one of {', '.join(TEXT_MODELS)}.")


def text_model_warming(key: str | None) -> bool:
    """Whether a ModelNotReady for this reader means "wait a moment" rather than "broken"."""
    if key is None:
        return text_analyzer.warming
    spec = TEXT_MODELS[key]
    if spec.kind == "llm":
        return False
    reader = local_reader(spec)
    return reader is None or reader.warming


# --- voice emotion models (the same pattern as the text models above) -----------------------------
def is_startup_voice_model(spec: VoiceModel) -> bool:
    """The model in EMOTION2VEC_MODEL loads at start-up inside `analyzer`, so picking it never loads it twice."""
    return spec.kind == "emotion2vec" and spec.repo == settings.emotion2vec_model


def voice_reader(spec: VoiceModel):
    """The reader behind a voice model, or None if it has not been asked for yet."""
    if is_startup_voice_model(spec):
        return getattr(analyzer, "emotion", None)
    return voice_models.get(spec.key)


def start_voice_loading(spec: VoiceModel):
    if is_startup_voice_model(spec):
        return getattr(analyzer, "emotion", None)  # loads at start-up
    return voice_models.start(spec.key)


def default_voice_model() -> str | None:
    return next((m.key for m in VOICE_MODEL_CATALOG if is_startup_voice_model(m)), None)


def voice_model_label(key: str | None) -> str:
    if key is None:
        key = default_voice_model()
    return VOICE_MODELS[key].label if key in VOICE_MODELS else settings.emotion2vec_model


def voice_model_status(spec: VoiceModel) -> dict:
    error = None
    reader = voice_reader(spec)
    if reader is None:
        status = "not_loaded"
    elif reader.state.ready:
        status = "ready"
    elif reader.state.error:
        status, error = "error", reader.state.error
    else:
        status = "loading"
    return {"key": spec.key, "label": spec.label, "kind": spec.kind, "repo": spec.repo, "note": spec.note,
            "status": status, "error": error}


def check_voice_model(key: str | None) -> None:
    if key is not None and key not in VOICE_MODELS:
        raise fail(422, "unknown_voice_model", f"Unknown voice emotion model {key!r}; pick one of {', '.join(VOICE_MODELS)}.")


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Daemon thread: Ctrl+C must not hang waiting for a model download to finish.
    threading.Thread(target=analyzer.warmup, name="model-warmup", daemon=True).start()
    threading.Thread(target=text_analyzer.warmup, name="text-model-warmup", daemon=True).start()
    log.info("LLM engine: %s | response mode: %s", agent.name, settings.response_mode)
    yield


app = FastAPI(title="EQ-Negotiator", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------------------------------
# request models
# ------------------------------------------------------------------------------------------
class TextTurn(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=1000)
    # Leave this out and the emotion is detected from the text. Passing one forces it (used by the
    # scripted replay of the paper's Figure 3, whose per-turn emotions are the paper's own labels).
    emotion: EmotionName | None = None
    hmm_enabled: bool = True
    # Which reader detects the emotion (a key of text_models.CATALOG). Left out = the default behaviour.
    text_model: str | None = Field(default=None, max_length=40)


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1200)
    emotion: EmotionName = "neutral"


def fail(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


# ------------------------------------------------------------------------------------------
# the turn pipeline (shared by voice and typed input)
# ------------------------------------------------------------------------------------------
async def run_turn(
    session: Session,
    text: str,
    client: EmotionResult,
    hmm_enabled: bool,
    timings: dict[str, int],
    audio_seconds: float | None = None,
) -> dict:
    session.hmm_enabled = hmm_enabled

    history = [*session.client_emotions, client.label]
    decision = policy.decide(client.label, session.last_agent_emotion, history, hmm_enabled=hmm_enabled)

    t0 = time.perf_counter()
    reply = await generate_reply(
        agent, offline_agent, session.messages, text, decision.agent_emotion, settings.response_mode
    )
    timings["llm"] = int((time.perf_counter() - t0) * 1000)

    turn_no = session.record(text, client.label, reply.styled, decision.agent_emotion)
    heard = ""
    if client.parts:  # what each reading said, so a wrong emotion can be traced to its source
        v, t = client.parts["voice"], client.parts["text"]
        heard = f" [voice={v['emotion']} {v['confidence']:.2f}, words={t['emotion']} {t['confidence']:.2f}]"
    log.info(
        "turn %d | client=%s (%.2f, %s)%s -> agent=%s via %s | %r",
        turn_no, client.label, client.confidence, client.source, heard, decision.agent_emotion, decision.mode, text[:80],
    )
    return {
        "turn": turn_no,
        "client": {"text": text, **client.to_dict()},
        "policy": decision.to_dict(),
        "agent": {
            "emotion": decision.agent_emotion,
            "draft": reply.draft,
            "text": reply.styled,
            "prosody": tts.prosody_for(decision.agent_emotion),
        },
        "meta": {
            "llm": reply.provider,
            "warning": reply.warning,
            "audio_seconds": None if audio_seconds is None else round(audio_seconds, 2),
            "timings_ms": timings,
        },
    }


# ------------------------------------------------------------------------------------------
# routes
# ------------------------------------------------------------------------------------------
@app.get("/api/health")
async def health() -> dict:
    live = not isinstance(agent, TemplateAgent)
    models = [text_model_status(m) for m in TEXT_MODEL_CATALOG]
    voices = [voice_model_status(m) for m in VOICE_MODEL_CATALOG]
    return {
        "status": "ok",
        # also true while a picked text or voice model loads, so the UI checks back quickly
        "warming": analyzer.warming or any(m["status"] == "loading" for m in [*models, *voices]),
        "voice": {name: state.to_dict() for name, state in analyzer.state.items()},
        "text_emotion": text_analyzer.state.to_dict(),
        "text_emotion_engine": {
            "engine": "llm" if emotion_llm is not None else "local",
            "model": settings.text_emotion_llm_model if emotion_llm is not None else settings.text_emotion_model,
        },
        "text_models": models,
        "text_model_default": default_text_model(),
        "voice_models": voices,
        "voice_model_default": default_voice_model(),
        "emotion_fusion": settings.emotion_fusion,
        "llm": {
            "provider": agent.name.split(":", 1)[0],  # anthropic | claude-cli | template
            "model": settings.anthropic_model if live else None,
            "live": live,
        },
        "tts": {"engine": "edge-tts" if settings.tts_engine == "edge" else "browser", "voice": settings.tts_voice},
        "response_mode": settings.response_mode,
    }


@app.post("/api/turn/audio")
async def turn_audio(
    audio: UploadFile = File(...),
    session_id: str = Form(..., min_length=1, max_length=64),
    hmm_enabled: bool = Form(True),
    text_model: str | None = Form(None, max_length=40),
    voice_model: str | None = Form(None, max_length=40),
) -> dict:
    check_text_model(text_model)
    check_voice_model(voice_model)
    data = await audio.read()
    if len(data) > settings.max_upload_bytes:
        raise fail(413, "too_large", "That recording is too large.")

    # A voice model other than the start-up one must be loaded before it can be used.
    reader = None
    if voice_model is not None and not is_startup_voice_model(VOICE_MODELS[voice_model]):
        spec = VOICE_MODELS[voice_model]
        reader = voice_reader(spec)
        if reader is None or not reader.state.ready:
            reader = start_voice_loading(spec)
            if reader.state.error:
                raise fail(503, "models_unavailable", f"{spec.label} could not be loaded: {reader.state.error}")
            raise fail(503, "models_loading", f"{spec.label} is still loading - try again in a moment.")

    try:
        if reader is None:
            voice = await asyncio.to_thread(analyzer.analyze, data)
        else:
            voice = await asyncio.to_thread(analyzer.analyze, data, reader)
    except ModelNotReady as exc:
        if analyzer.warming:
            raise fail(503, "models_loading", "The voice models are still loading - try again in a moment.") from exc
        raise fail(503, "models_unavailable", f"Voice model unavailable: {exc}") from exc
    except AudioError as exc:
        raise fail(400, "bad_audio", str(exc)) from exc
    except NoSpeechError as exc:
        raise fail(422, "no_speech", "I could not hear any speech in that recording.") from exc

    timings = dict(voice.timings_ms)
    client = dataclasses.replace(voice.emotion, reader=voice_model_label(voice_model))
    voice = dataclasses.replace(voice, emotion=client)
    if settings.emotion_fusion:
        # The words carry emotion the voice may not (a calm "I'm sick of this!" sounds neutral). If the
        # text model has not finished loading yet, quietly use the voice reading alone.
        t0 = time.perf_counter()
        try:
            text_reading = await read_text_emotion(voice.transcript, text_model)
        except ModelNotReady:
            text_reading = None
        if text_reading is not None:
            client = fuse(voice.emotion, text_reading)
            timings["text_emotion"] = int((time.perf_counter() - t0) * 1000)

    session = sessions.get_or_create(session_id)
    return await run_turn(session, voice.transcript, client, hmm_enabled, timings, voice.audio_seconds)


@app.post("/api/turn/text")
async def turn_text(req: TextTurn) -> dict:
    text = req.text.strip()
    if not text:
        raise fail(422, "empty_text", "Type something first.")
    check_text_model(req.text_model)

    timings: dict[str, int] = {}
    if req.emotion is not None:
        client = from_manual(req.emotion)
    else:
        t0 = time.perf_counter()
        try:
            client = await read_text_emotion(text, req.text_model)
        except ModelNotReady as exc:
            if text_model_warming(req.text_model):
                name = TEXT_MODELS[req.text_model].label if req.text_model else "The emotion model"
                raise fail(503, "models_loading", f"{name} is still loading - try again in a moment.") from exc
            raise fail(503, "models_unavailable", f"Text emotion model unavailable: {exc}") from exc
        timings["emotion"] = int((time.perf_counter() - t0) * 1000)

    session = sessions.get_or_create(req.session_id)
    return await run_turn(session, text, client, req.hmm_enabled, timings)


@app.post("/api/text-models/{key}/load")
async def load_text_model(key: str) -> dict:
    """Start loading a text emotion model picked in the UI. Returns its status at once; poll /api/health."""
    spec = TEXT_MODELS.get(key)
    if spec is None:
        raise fail(404, "unknown_text_model", f"Unknown text emotion model {key!r}.")
    if spec.kind != "llm":
        start_loading(spec)
    return text_model_status(spec)


@app.post("/api/voice-models/{key}/load")
async def load_voice_model(key: str) -> dict:
    """Start loading a voice emotion model picked in the UI. Returns its status at once; poll /api/health."""
    spec = VOICE_MODELS.get(key)
    if spec is None:
        raise fail(404, "unknown_voice_model", f"Unknown voice emotion model {key!r}.")
    start_voice_loading(spec)
    return voice_model_status(spec)


@app.post("/api/tts")
async def speech(req: SpeechRequest) -> Response:
    if settings.tts_engine != "edge":
        # The browser is told to use its own voices (same prosody numbers, see /api/turn/* "prosody").
        raise fail(501, "tts_local_only", "Server-side speech is switched off; the browser will speak instead.")
    try:
        audio = await tts.synthesize(req.text, req.emotion, settings.tts_voice)
    except Exception as exc:  # edge-tts raises a mix of aiohttp/network/protocol errors; all mean "use the fallback"
        log.warning("TTS failed (%s: %s)", type(exc).__name__, exc)
        raise fail(502, "tts_failed", f"Speech synthesis is unavailable ({type(exc).__name__}).") from exc
    return Response(audio, media_type=tts.MEDIA_TYPE, headers={"Cache-Control": "no-store"})


# Serve the built React app when it exists (`npm run build`), so one process is enough in production.
_dist = PROJECT_DIR / "frontend" / "dist"
if _dist.is_dir():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="web")
