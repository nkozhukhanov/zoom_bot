"""CLI entrypoint for Zoom Meeting Summarizer MVP."""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from config import load_config
from summarize import load_summary_prompt, summarize_transcript
from telegram_sender import send_summary_to_telegram
from transcribe import transcribe_audio

load_dotenv()

logger = logging.getLogger(__name__)


def _sanitize_meeting_title(meeting_title: str) -> str:
    """Convert meeting title into a filesystem-safe slug."""
    cleaned = meeting_title.strip().lower()
    cleaned = re.sub(r"[^a-z0-9а-яё]+", "-", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    return cleaned or "meeting"


def _create_run_dir(meeting_title: str, runs_base_dir: Path) -> Path:
    """Create run directory with required timestamp and sanitized title format."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    run_name = f"{timestamp}__{_sanitize_meeting_title(meeting_title)}"
    run_dir = runs_base_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_text(path: Path, content: str) -> None:
    """Write UTF-8 text to file."""
    path.write_text(content, encoding="utf-8")


def _normalize_audio_path_input(audio_path: str) -> str:
    """Normalize user-provided audio path from interactive input."""
    normalized = audio_path.strip()
    if len(normalized) >= 2 and normalized[0] == normalized[-1] and normalized[0] in {"'", '"'}:
        normalized = normalized[1:-1].strip()
    return normalized


def _save_meta(meta_path: Path, meta: dict[str, Any]) -> None:
    """Persist pipeline metadata as JSON."""
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


_STEP_LABELS = {
    "transcribe": "Транскрипция",
    "summarize": "Суммаризация",
    "telegram_send": "Отправка в Telegram",
}


def _print_final_status(run_dir: Path, meta: dict[str, Any]) -> None:
    """Print final result summary for user."""
    print("\nГотово.")
    print(f"Папка результатов: {run_dir}")
    print("Статусы шагов:")
    for step_name, step_data in meta.get("steps", {}).items():
        status = step_data.get("status", "unknown")
        label = _STEP_LABELS.get(step_name, step_name)
        print(f"  {label}: {status}")
    if meta.get("errors"):
        print("Ошибки:")
        for error_text in meta["errors"]:
            print(f"  - {error_text}")


def run_pipeline(audio_path: str, meeting_title: str) -> None:
    """Orchestrate ingest -> transcribe -> summarize -> telegram -> save."""
    cfg = load_config()
    normalized_audio_path = _normalize_audio_path_input(audio_path)
    created_at = datetime.now().isoformat(timespec="seconds")
    runs_base = Path(cfg.runs_dir).expanduser()
    run_dir = _create_run_dir(meeting_title=meeting_title, runs_base_dir=runs_base)
    meta_path = run_dir / "meta.json"

    meta: dict[str, Any] = {
        "created_at": created_at,
        "audio_path": str(Path(normalized_audio_path).expanduser()),
        "meeting_title": meeting_title,
        "steps": {
            "transcribe": {"status": "pending"},
            "summarize": {"status": "pending"},
            "telegram_send": {"status": "pending"},
        },
        "errors": [],
    }
    _save_meta(meta_path, meta)

    whisper_model = cfg.openai_whisper_model
    chat_model = cfg.openai_chat_model
    openai_api_key = cfg.openai_api_key
    bot_token = cfg.telegram_bot_token
    chat_id = cfg.telegram_chat_id

    audio_file_path = Path(normalized_audio_path).expanduser()

    # Pre-checks for common failures.
    if cfg.transcribe_backend == "openai" and not openai_api_key:
        error_message = "Missing required env var: OPENAI_API_KEY"
        meta["steps"]["transcribe"]["status"] = "error"
        meta["steps"]["transcribe"]["error"] = error_message
        meta["steps"]["summarize"]["status"] = "error"
        meta["steps"]["summarize"]["error"] = error_message
        meta["errors"].append(error_message)
        _save_meta(meta_path, meta)
        print("Не задан OPENAI_API_KEY в .env. Укажите ключ и перезапустите.")
        _print_final_status(run_dir, meta)
        return

    if not audio_file_path.exists() or not audio_file_path.is_file():
        error_message = f"Audio file not found: {audio_file_path}"
        meta["steps"]["transcribe"]["status"] = "error"
        meta["steps"]["transcribe"]["error"] = error_message
        meta["errors"].append(error_message)
        _save_meta(meta_path, meta)
        print("Аудиофайл не найден. Проверьте путь и перезапустите.")
        _print_final_status(run_dir, meta)
        return

    if not bot_token.strip() or not chat_id.strip():
        warning_message = (
            "Не указаны Telegram-данные (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID). "
            "Отправка в Telegram не сработает, но файлы сохранятся локально."
        )
        logger.warning(warning_message)
        meta["errors"].append(warning_message)
        _save_meta(meta_path, meta)

    # Step 1: transcribe
    try:
        transcription = transcribe_audio(
            audio_path=normalized_audio_path,
            model_name=whisper_model,
            run_dir=run_dir,
        )
        _write_text(run_dir / "transcript.txt", transcription.transcript_text)
        if transcription.transcript_vtt:
            _write_text(run_dir / "transcript.vtt", transcription.transcript_vtt)
        meta["steps"]["transcribe"]["status"] = "success"
        _save_meta(meta_path, meta)
    except Exception as exc:  # noqa: BLE001
        error_message = f"Transcription failed: {exc}"
        logger.exception(error_message)
        meta["steps"]["transcribe"]["status"] = "error"
        meta["steps"]["transcribe"]["error"] = str(exc)
        meta["errors"].append(error_message)
        _save_meta(meta_path, meta)
        print("Ошибка транскрипции. Проверьте аудиофайл и настройки.")
        _print_final_status(run_dir, meta)
        return

    # Step 2: summarize
    try:
        prompt_template = load_summary_prompt(Path("prompts/summary_prompt.md"))
        summary_markdown = summarize_transcript(
            transcript_text=transcription.transcript_text,
            meeting_title=meeting_title,
            prompt_template=prompt_template,
            model_name=chat_model,
        )
        summary_path = run_dir / "summary.md"
        _write_text(summary_path, summary_markdown)
        meta["steps"]["summarize"]["status"] = "success"
        _save_meta(meta_path, meta)
    except Exception as exc:  # noqa: BLE001
        error_message = f"Summarization failed: {exc}"
        logger.exception(error_message)
        meta["steps"]["summarize"]["status"] = "error"
        meta["steps"]["summarize"]["error"] = str(exc)
        meta["errors"].append(error_message)
        _save_meta(meta_path, meta)
        print("Ошибка суммаризации. Проверьте транскрипт и настройки модели.")
        _print_final_status(run_dir, meta)
        return

    # Step 3: telegram (non-fatal)
    telegram_status = send_summary_to_telegram(
        bot_token=bot_token,
        chat_id=chat_id,
        meeting_title=meeting_title,
        summary_markdown=summary_markdown,
        summary_file_path=summary_path,
    )
    if telegram_status.success:
        meta["steps"]["telegram_send"]["status"] = "success"
    else:
        meta["steps"]["telegram_send"]["status"] = "error"
        meta["steps"]["telegram_send"]["error"] = "; ".join(telegram_status.errors)
        meta["errors"].extend(telegram_status.errors)
    _save_meta(meta_path, meta)

    _print_final_status(run_dir, meta)


def main() -> None:
    """Ask for user input and start pipeline."""
    print("Zoom Meeting Summarizer")
    print("=" * 40)
    audio_path = input("Путь к аудиофайлу: ").strip()
    meeting_title = input("Название встречи: ").strip()
    run_pipeline(audio_path=audio_path, meeting_title=meeting_title)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    main()
