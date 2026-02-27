"""Transcript summarization module producing strict Markdown output."""

from __future__ import annotations

import logging
from pathlib import Path

from openai import OpenAI

logger = logging.getLogger(__name__)

_REQUIRED_SECTIONS = (
    "## TL;DR",
    "## Контекст",
    "## Ключевые решения",
    "## Action Items",
    "## Риски / блокеры",
    "## Открытые вопросы",
)

_TRANSCRIPT_CHUNK_CHAR_LIMIT = 12000

_DEFAULT_SUMMARY_PROMPT = """Ты ассистент по суммаризации встреч на русском языке.
Верни ответ СТРОГО в Markdown и СТРОГО по структуре.
Никакого текста до/после структуры.

# <Название встречи>

## TL;DR
- 3–5 коротких пунктов

## Контекст
- что обсуждали и почему

## Ключевые решения
- ...

## Action Items
- [ ] Задача — owner: <имя или ?> — due: <дата или ?>

## Риски / блокеры
- ...

## Открытые вопросы
- ...

Правила:
- Не выдумывай факты. Используй только информацию из входного текста.
- Не придумывай owner/due. Если не указано, пиши owner: ? и due: ?.
- Не добавляй советы, предположения или новую информацию от себя.
- Если данных для секции мало, оставь краткий пункт с "?" вместо выдумки.
"""


def load_summary_prompt(prompt_path: Path) -> str:
    """Load summarization prompt template from file.

    Falls back to an internal strict prompt if file is missing/empty/template.
    """
    try:
        content = prompt_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        logger.warning(
            "Could not read prompt file '%s'. Using internal default prompt. Error: %s",
            prompt_path,
            exc,
        )
        return _DEFAULT_SUMMARY_PROMPT

    if not content:
        logger.warning("Prompt file '%s' is empty. Using internal default prompt.", prompt_path)
        return _DEFAULT_SUMMARY_PROMPT

    # Current project template may still contain TODO placeholders.
    if "TODO:" in content and "Summary Prompt Template" in content:
        logger.warning(
            "Prompt file '%s' still contains TODO template. Using internal default prompt.",
            prompt_path,
        )
        return _DEFAULT_SUMMARY_PROMPT

    return content


def _split_transcript(transcript_text: str, chunk_char_limit: int = _TRANSCRIPT_CHUNK_CHAR_LIMIT) -> list[str]:
    """Split transcript into readable chunks for map-reduce flow."""
    text = transcript_text.strip()
    if len(text) <= chunk_char_limit:
        return [text]

    paragraphs = text.split("\n\n")
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        addition_len = len(paragraph) + (2 if current else 0)
        if current and current_len + addition_len > chunk_char_limit:
            chunks.append("\n\n".join(current))
            current = [paragraph]
            current_len = len(paragraph)
        else:
            current.append(paragraph)
            current_len += addition_len

    if current:
        chunks.append("\n\n".join(current))

    return chunks or [text]


def _validate_markdown_structure(summary_markdown: str) -> None:
    """Validate that model output follows required markdown skeleton."""
    if not summary_markdown.strip():
        raise ValueError("Model returned empty summary.")
    if not summary_markdown.lstrip().startswith("# "):
        raise ValueError("Summary must start with '# <Название встречи>'.")
    for section in _REQUIRED_SECTIONS:
        if section not in summary_markdown:
            raise ValueError(f"Summary is missing required section: {section}")


def _chat_completion(client: OpenAI, model_name: str, system_prompt: str, user_prompt: str) -> str:
    """Run one deterministic chat completion call and return text."""
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )
    return (response.choices[0].message.content or "").strip()


def _build_map_prompt(chunk_text: str, meeting_title: str, chunk_index: int, total_chunks: int) -> str:
    """Build map-step prompt for a single transcript chunk."""
    return (
        f"Название встречи: {meeting_title}\n"
        f"Фрагмент: {chunk_index}/{total_chunks}\n\n"
        "Извлеки только факты из этого фрагмента.\n"
        "Верни Markdown в формате:\n"
        "## Facts\n"
        "- ...\n"
        "## Decisions\n"
        "- ...\n"
        "## Action Items\n"
        "- [ ] ... — owner: <имя или ?> — due: <дата или ?>\n"
        "## Risks / blockers\n"
        "- ...\n"
        "## Open questions\n"
        "- ...\n\n"
        "Правила:\n"
        "- Не выдумывай.\n"
        "- Если в фрагменте нет данных для раздела, напиши '- ?'.\n"
        "- Только Markdown.\n\n"
        f"Текст фрагмента:\n{chunk_text}"
    )


def _build_reduce_prompt(partials_markdown: str, meeting_title: str) -> str:
    """Build reduce-step prompt from partial chunk summaries."""
    return (
        f"Название встречи: {meeting_title}\n\n"
        "Ниже частичные summary из фрагментов транскрипта.\n"
        "Собери итоговый ответ СТРОГО в требуемой структуре.\n"
        "Удали дубликаты, не выдумывай факты, не добавляй ничего вне входных данных.\n"
        "В Action Items оставляй формат:\n"
        "- [ ] Задача — owner: <имя или ?> — due: <дата или ?>\n\n"
        f"Частичные summary:\n{partials_markdown}"
    )


def summarize_transcript(
    transcript_text: str,
    meeting_title: str,
    prompt_template: str,
    model_name: str,
) -> str:
    """Generate structured Markdown summary from transcript text."""
    if not transcript_text or not transcript_text.strip():
        raise ValueError("Transcript text is empty. Cannot generate summary.")
    if not meeting_title or not meeting_title.strip():
        raise ValueError("Meeting title is empty. Cannot generate summary.")
    if not model_name or not model_name.strip():
        raise ValueError("Model name is empty. Cannot generate summary.")

    logger.info("Starting summarization for meeting: %s", meeting_title)
    client = OpenAI()

    system_prompt = prompt_template.strip() if prompt_template and prompt_template.strip() else _DEFAULT_SUMMARY_PROMPT
    chunks = _split_transcript(transcript_text)

    try:
        if len(chunks) == 1:
            logger.info("Transcript is short enough, using single-pass summarization.")
            user_prompt = (
                f"Название встречи: {meeting_title.strip()}\n\n"
                "Транскрипт встречи:\n"
                f"{transcript_text.strip()}"
            )
            content = _chat_completion(
                client=client,
                model_name=model_name,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        else:
            logger.info(
                "Transcript is long (%s chunks), using map-reduce summarization.",
                len(chunks),
            )
            partial_summaries: list[str] = []
            total_chunks = len(chunks)

            for idx, chunk in enumerate(chunks, start=1):
                map_prompt = _build_map_prompt(
                    chunk_text=chunk,
                    meeting_title=meeting_title.strip(),
                    chunk_index=idx,
                    total_chunks=total_chunks,
                )
                partial = _chat_completion(
                    client=client,
                    model_name=model_name,
                    system_prompt="Извлекай только факты из фрагмента. Только Markdown.",
                    user_prompt=map_prompt,
                )
                partial_summaries.append(f"### Chunk {idx}/{total_chunks}\n{partial}")

            reduce_prompt = _build_reduce_prompt(
                partials_markdown="\n\n".join(partial_summaries),
                meeting_title=meeting_title.strip(),
            )
            content = _chat_completion(
                client=client,
                model_name=model_name,
                system_prompt=system_prompt,
                user_prompt=reduce_prompt,
            )

        _validate_markdown_structure(content)
        logger.info("Summarization completed successfully for meeting: %s", meeting_title)
        return content
    except ValueError:
        logger.exception("Summary validation failed for meeting: %s", meeting_title)
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to summarize transcript for meeting: %s", meeting_title)
        raise RuntimeError(
            "Summary generation failed. Check OPENAI_API_KEY, selected model, and transcript size."
        ) from exc
