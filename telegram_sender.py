"""Telegram delivery module for summary messages and files."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

TELEGRAM_MESSAGE_CHAR_LIMIT = 4096
REQUEST_TIMEOUT_SECONDS = 20


@dataclass(frozen=True)
class TelegramSendStatus:
    """Delivery status to let caller continue pipeline on Telegram failures."""

    message_sent: bool
    file_sent: bool
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        """Return overall success for both message and file delivery."""
        return self.message_sent and self.file_sent


def _extract_markdown_section(summary_markdown: str, section_header: str) -> str:
    """Extract section body from markdown by `## <section>` header."""
    lines = summary_markdown.splitlines()
    header = f"## {section_header}".strip()
    in_section = False
    collected: list[str] = []

    for line in lines:
        if line.strip() == header:
            in_section = True
            continue
        if in_section and line.startswith("## "):
            break
        if in_section:
            collected.append(line)

    body = "\n".join(collected).strip()
    return body if body else "- ?"


def _build_compact_message(meeting_title: str, summary_markdown: str) -> str:
    """Build short Telegram text with title + TL;DR + Action Items."""
    tldr = _extract_markdown_section(summary_markdown, "TL;DR")
    actions = _extract_markdown_section(summary_markdown, "Action Items")

    message = (
        f"{meeting_title.strip()}\n\n"
        "TL;DR\n"
        f"{tldr}\n\n"
        "Action Items\n"
        f"{actions}"
    ).strip()

    if len(message) <= TELEGRAM_MESSAGE_CHAR_LIMIT:
        return message

    # Keep only compact essentials when text still exceeds Telegram limit.
    compressed = (
        f"{meeting_title.strip()}\n\n"
        "TL;DR\n"
        f"{tldr[:1200].rstrip()}\n\n"
        "Action Items\n"
        f"{actions[:1200].rstrip()}\n\n"
        "(Полный summary отправлен файлом.)"
    )
    return compressed[:TELEGRAM_MESSAGE_CHAR_LIMIT]


def send_summary_message(
    bot_token: str,
    chat_id: str,
    meeting_title: str,
    summary_markdown: str,
) -> dict[str, str | bool]:
    """Send compact Telegram message (title + TL;DR + Action Items).

    Returns:
        dict: {"ok": bool, "error": str | ""}
    """
    if not bot_token.strip():
        error = "Telegram bot token is empty."
        logger.error(error)
        return {"ok": False, "error": error}
    if not chat_id.strip():
        error = "Telegram chat_id is empty."
        logger.error(error)
        return {"ok": False, "error": error}

    message_text = _build_compact_message(
        meeting_title=meeting_title,
        summary_markdown=summary_markdown,
    )
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": message_text,
        "disable_web_page_preview": True,
    }

    try:
        response = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        body = response.json()
        if not body.get("ok", False):
            error = f"Telegram sendMessage API error: {body}"
            logger.error(error)
            return {"ok": False, "error": error}

        logger.info("Telegram short message sent successfully.")
        return {"ok": True, "error": ""}
    except requests.RequestException as exc:
        error = f"Telegram sendMessage request failed: {exc}"
        logger.error(error)
        return {"ok": False, "error": error}
    except ValueError as exc:
        error = f"Invalid Telegram sendMessage response JSON: {exc}"
        logger.error(error)
        return {"ok": False, "error": error}


def send_summary_file(
    bot_token: str,
    chat_id: str,
    summary_file_path: Path,
) -> dict[str, str | bool]:
    """Send full `summary.md` as document via Telegram Bot API.

    Returns:
        dict: {"ok": bool, "error": str | ""}
    """
    if not bot_token.strip():
        error = "Telegram bot token is empty."
        logger.error(error)
        return {"ok": False, "error": error}
    if not chat_id.strip():
        error = "Telegram chat_id is empty."
        logger.error(error)
        return {"ok": False, "error": error}
    if not summary_file_path.exists() or not summary_file_path.is_file():
        error = f"Summary file not found: {summary_file_path}"
        logger.error(error)
        return {"ok": False, "error": error}

    url = f"https://api.telegram.org/bot{bot_token}/sendDocument"
    data = {"chat_id": chat_id, "caption": "Full meeting summary"}

    try:
        with summary_file_path.open("rb") as file_obj:
            files = {"document": (summary_file_path.name, file_obj, "text/markdown")}
            response = requests.post(
                url,
                data=data,
                files=files,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        response.raise_for_status()
        body = response.json()
        if not body.get("ok", False):
            error = f"Telegram sendDocument API error: {body}"
            logger.error(error)
            return {"ok": False, "error": error}

        logger.info("Telegram summary file sent successfully: %s", summary_file_path)
        return {"ok": True, "error": ""}
    except requests.RequestException as exc:
        error = f"Telegram sendDocument request failed: {exc}"
        logger.error(error)
        return {"ok": False, "error": error}
    except ValueError as exc:
        error = f"Invalid Telegram sendDocument response JSON: {exc}"
        logger.error(error)
        return {"ok": False, "error": error}
    except OSError as exc:
        error = f"Could not read summary file: {exc}"
        logger.error(error)
        return {"ok": False, "error": error}


def send_summary_to_telegram(
    bot_token: str,
    chat_id: str,
    meeting_title: str,
    summary_markdown: str,
    summary_file_path: Path,
) -> TelegramSendStatus:
    """Send compact text + full markdown document and never raise.

    This function intentionally returns status instead of raising to allow
    main pipeline to continue saving artifacts on Telegram outages.
    """
    errors: list[str] = []

    message_result = send_summary_message(
        bot_token=bot_token,
        chat_id=chat_id,
        meeting_title=meeting_title,
        summary_markdown=summary_markdown,
    )
    message_ok = bool(message_result.get("ok", False))
    if not message_ok:
        errors.append(str(message_result.get("error", "Unknown sendMessage error")))

    file_result = send_summary_file(
        bot_token=bot_token,
        chat_id=chat_id,
        summary_file_path=summary_file_path,
    )
    file_ok = bool(file_result.get("ok", False))
    if not file_ok:
        errors.append(str(file_result.get("error", "Unknown sendDocument error")))

    if errors:
        logger.warning("Telegram delivery finished with errors: %s", errors)
    else:
        logger.info("Telegram delivery finished successfully.")

    return TelegramSendStatus(
        message_sent=message_ok,
        file_sent=file_ok,
        errors=errors,
    )
