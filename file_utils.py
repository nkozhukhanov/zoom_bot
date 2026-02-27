"""Filesystem helpers for run folders and artifacts."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class StepStatus:
    """Status object for each pipeline step.

    TODO:
    - Decide whether to include durations and detailed error context.
    """

    status: str
    duration_seconds: float | None = None
    error: str | None = None


@dataclass
class RunMeta:
    """Metadata persisted to `meta.json` for each run.

    TODO:
    - Finalize schema based on integration needs.
    """

    created_at: str
    audio_path: str
    meeting_title: str
    steps: dict[str, StepStatus]
    errors: list[str] = field(default_factory=list)


def sanitize_meeting_title(meeting_title: str) -> str:
    """Normalize meeting title for safe filesystem path usage.

    TODO:
    - Strip unsafe characters and collapse whitespace.
    - Provide fallback title when input is empty.
    """
    raise NotImplementedError("TODO: implement title sanitization.")


def create_run_folder(runs_dir: Path, meeting_title: str) -> Path:
    """Create run directory using timestamp and sanitized meeting title.

    TODO:
    - Build path format `YYYY-MM-DD_HH-mm__<title>`.
    - Ensure directory exists.
    """
    raise NotImplementedError("TODO: implement run folder creation.")


def save_text_file(path: Path, content: str) -> None:
    """Persist text content to disk.

    TODO:
    - Write UTF-8 content atomically.
    - Ensure parent directories exist when needed.
    """
    raise NotImplementedError("TODO: implement text file saving.")


def save_meta_json(path: Path, meta: RunMeta) -> None:
    """Serialize run metadata into JSON file.

    TODO:
    - Convert dataclasses to JSON-safe structure.
    - Ensure deterministic formatting for readability.
    """
    raise NotImplementedError("TODO: implement meta.json saving.")
