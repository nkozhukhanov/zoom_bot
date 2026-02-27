"""Configuration loading and environment defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


def _env_bool(name: str, default: bool) -> bool:
    """Parse environment boolean value."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    """Parse environment integer value."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class AppConfig:
    """Application settings loaded from environment variables."""

    openai_api_key: str
    telegram_bot_token: str
    telegram_chat_id: str
    openai_whisper_model: str
    openai_chat_model: str
    runs_dir: str
    transcribe_backend: str
    whispercpp_bin: str
    whispercpp_model_path: str
    whisper_language: str
    ffmpeg_bin: str
    normalize_audio: bool
    whisper_enable_vad: bool
    whisper_beam_size: int
    whisper_best_of: int
    debug: bool


def load_config() -> AppConfig:
    """Load configuration from `.env` and process environment."""
    load_dotenv()

    backend = os.getenv("TRANSCRIBE_BACKEND", "whispercpp").strip().lower()
    if backend not in {"openai", "whispercpp"}:
        backend = "whispercpp"

    return AppConfig(
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
        openai_whisper_model=os.getenv("OPENAI_WHISPER_MODEL", "whisper-1").strip(),
        openai_chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1").strip(),
        runs_dir=os.getenv("RUNS_DIR", "./runs").strip(),
        transcribe_backend=backend,
        whispercpp_bin=os.getenv("WHISPERCPP_BIN", "whisper-cli").strip(),
        whispercpp_model_path=os.getenv("WHISPERCPP_MODEL_PATH", "./models/ggml-medium.bin").strip(),
        whisper_language=os.getenv("WHISPER_LANGUAGE", "ru").strip(),
        ffmpeg_bin=os.getenv("FFMPEG_BIN", "ffmpeg").strip(),
        normalize_audio=_env_bool("NORMALIZE_AUDIO", True),
        whisper_enable_vad=_env_bool("WHISPER_ENABLE_VAD", False),
        whisper_beam_size=_env_int("WHISPER_BEAM_SIZE", 5),
        whisper_best_of=_env_int("WHISPER_BEST_OF", 5),
        debug=_env_bool("DEBUG", False),
    )
