"""Runtime configuration. Everything can be overridden from backend/.env or the shell."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent

load_dotenv(BACKEND_DIR / ".env")


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _flag(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- emotion2vec+ : speech emotion recognition (the paper's Step 1, but on voice) ---
    emotion2vec_model: str = _env("EMOTION2VEC_MODEL", "emotion2vec/emotion2vec_plus_base")
    emotion2vec_hub: str = _env("EMOTION2VEC_HUB", "hf")  # "hf" (HuggingFace) or "ms" (ModelScope)
    device: str = _env("DEVICE", "cpu")

    # --- ASR : gives us the transcript that is shown on screen and fed to the LLM ---
    whisper_model: str = _env("WHISPER_MODEL", "base.en")
    whisper_compute_type: str = _env("WHISPER_COMPUTE_TYPE", "int8")
    whisper_language: str = _env("WHISPER_LANGUAGE", "en")  # "" = auto-detect (multilingual models)

    # --- text emotion : reads the client's emotion from typed text (paper Step 1 - a RoBERTa classifier) ---
    # Its 7 labels are exactly the paper's: anger, disgust, fear, joy, neutral, sadness, surprise.
    text_emotion_model: str = _env("TEXT_EMOTION_MODEL", "j-hartmann/emotion-english-distilroberta-base")
    # Who reads the emotion in text: "llm" = Claude (far better on conversational messages: about 95% vs
    # 78% on my 40-message test, see backend/eval), "local" = only the model above, "auto" = llm when replies use
    # Claude, else local. If the LLM call fails, the local model is used for that message.
    text_emotion_engine: str = _env("TEXT_EMOTION_ENGINE", "auto")
    text_emotion_llm_model: str = _env("TEXT_EMOTION_LLM_MODEL", "claude-haiku-5-5")
    text_emotion_llm_timeout_s: float = float(_env("TEXT_EMOTION_LLM_TIMEOUT_S", "15"))
    # Spoken turns: combine how the client sounded (emotion2vec+) with what they said (the reading above).
    # Off = voice only, as before. See emotions.fuse().
    emotion_fusion: bool = _flag("EMOTION_FUSION", True)
    # The ONNX int8 text model (picked in the UI): where its one-time conversion is kept, and how many CPU
    # threads it may use per message (1 = closest to a busy server; ~14 ms for RoBERTa-large on a laptop).
    onnx_cache_dir: str = str(Path(_env("ONNX_CACHE_DIR", "~/.cache/eq-negotiator/onnx")).expanduser())
    onnx_threads: int = int(_env("ONNX_THREADS", "1"))

    # --- LLM : writes the reply, then restyles it into the chosen emotion (paper Step 3) ---
    llm_provider: str = _env("LLM_PROVIDER", "auto")  # auto | anthropic | cli | template
    claude_cli_path: str = _env("CLAUDE_CLI_PATH", "claude")  # used when LLM_PROVIDER=cli
    anthropic_model: str = _env("ANTHROPIC_MODEL", "claude-opus-5-5")  # also the model the CLI is asked for
    anthropic_effort: str = _env("ANTHROPIC_EFFORT", "low")  # "" = model default
    anthropic_fallbacks: bool = _flag("ANTHROPIC_FALLBACKS", True)
    anthropic_max_tokens: int = int(_env("ANTHROPIC_MAX_TOKENS", "4000"))
    llm_timeout_s: float = float(_env("LLM_TIMEOUT_S", "45"))
    response_mode: str = _env("RESPONSE_MODE", "two_stage")  # two_stage (paper) | single

    # --- TTS ---
    # "edge" = Microsoft's neural voices through edge-tts (the reply text leaves your machine);
    # "browser" = the backend declines and the browser speaks with its own built-in voices (fully local).
    tts_engine: str = _env("TTS_ENGINE", "edge")
    tts_voice: str = _env("TTS_VOICE", "en-IN-NeerjaNeural")

    # --- misc ---
    cors_origins: tuple[str, ...] = tuple(
        o.strip()
        for o in _env("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
        if o.strip()
    )
    max_upload_bytes: int = int(_env("MAX_UPLOAD_BYTES", str(15 * 1024 * 1024)))
    max_audio_seconds: float = float(_env("MAX_AUDIO_SECONDS", "60"))


settings = Settings()
