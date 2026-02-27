"""Audio transcription module based on OpenAI Speech-to-Text API."""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError

from config import load_config

logger = logging.getLogger(__name__)

SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".m4a", ".wav"}
WHISPERCPP_DIRECT_INPUT_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac"}
DEFAULT_TRANSCRIBE_RETRIES = 4
DEFAULT_INITIAL_BACKOFF_SECONDS = 0.5
PREFLIGHT_CONNECT_TIMEOUT_SECONDS = 5


@dataclass(frozen=True)
class TranscriptionResult:
    """Structured transcription output for downstream steps."""

    transcript_text: str
    transcript_vtt: str | None


def validate_audio_path(audio_path: str | Path) -> Path:
    """Validate audio path and return normalized `Path`.

    Raises:
        ValueError: If path is empty, file does not exist, or extension is unsupported.
    """
    if not audio_path:
        raise ValueError("Audio path is empty. Please provide a valid .mp3, .m4a, or .wav file.")

    path = Path(audio_path).expanduser()

    if not path.exists():
        raise ValueError(f"Audio file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Audio path is not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise ValueError(
            f"Unsupported audio format '{path.suffix}'. Supported formats: {supported}."
        )

    return path


def transcribe_audio(
    audio_path: str | Path,
    model_name: str = "whisper-1",
    run_dir: Path | None = None,
) -> TranscriptionResult:
    """Transcribe an audio file into plain text and optional VTT subtitles.

    Args:
        audio_path: Path to source audio file (.mp3/.m4a/.wav).
        model_name: OpenAI speech model name.
        run_dir: Current run artifacts directory.

    Returns:
        TranscriptionResult with transcript text and optional VTT payload.

    Raises:
        ValueError: For invalid audio input path.
        RuntimeError: For OpenAI API or transcription failures.
    """
    path = validate_audio_path(audio_path)
    cfg = load_config()
    backend = cfg.transcribe_backend

    logger.info("Starting transcription for file '%s' using backend '%s'.", path, backend)
    if backend == "whispercpp":
        if run_dir is None:
            raise ValueError("run_dir is required for whispercpp backend.")
        return _transcribe_whispercpp(audio_path=path, run_dir=run_dir)

    return _transcribe_openai(audio_path=path, model_name=model_name)


def _transcribe_openai(audio_path: Path, model_name: str) -> TranscriptionResult:
    """OpenAI transcription backend."""
    _preflight_openai_connectivity()
    client = OpenAI(timeout=300, max_retries=3)
    try:
        text_response = _transcribe_with_retry(
            client=client,
            path=audio_path,
            model_name=model_name,
            response_format="text",
            retries=DEFAULT_TRANSCRIBE_RETRIES,
        )
        transcript_text = str(text_response).strip()

        if not transcript_text:
            raise RuntimeError("OpenAI returned an empty transcript.")

        transcript_vtt: str | None = None
        try:
            vtt_response = _transcribe_with_retry(
                client=client,
                path=audio_path,
                model_name=model_name,
                response_format="vtt",
                retries=1,  # VTT is optional; keep retries minimal.
            )
            vtt_candidate = str(vtt_response).strip()
            transcript_vtt = vtt_candidate or None
        except Exception as vtt_exc:  # noqa: BLE001
            logger.warning(
                "VTT generation failed for file '%s'. Continuing without VTT. Error: %s",
                audio_path,
                vtt_exc,
            )

        logger.info("Transcription completed successfully for file: %s", audio_path)
        return TranscriptionResult(
            transcript_text=transcript_text,
            transcript_vtt=transcript_vtt,
        )
    except ValueError:
        logger.exception("Input validation failed for transcription.")
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to transcribe audio file: %s", audio_path)
        raise RuntimeError(
            "Transcription failed. Please verify OPENAI_API_KEY, model name, "
            f"network connection, and audio file integrity. Root cause: {type(exc).__name__}: {exc}"
        ) from exc


def _transcribe_whispercpp(audio_path: Path, run_dir: Path) -> TranscriptionResult:
    """Local whisper.cpp backend using `whisper-cli` binary."""
    cfg = load_config()
    whisper_bin = _resolve_binary(
        cfg.whispercpp_bin,
        install_hint="brew install whisper-cpp",
        binary_name="whisper-cli",
    )
    model_path = Path(cfg.whispercpp_model_path).expanduser()
    if not model_path.exists():
        raise RuntimeError(
            "Whisper model file not found. Download model and set WHISPERCPP_MODEL_PATH "
            f"(current: {model_path})."
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    normalized_path = run_dir / "normalized.wav"
    audio_to_use = audio_path
    keep_normalized = bool(cfg.debug)

    if cfg.normalize_audio:
        ffmpeg_bin = _resolve_binary(
            cfg.ffmpeg_bin,
            install_hint="brew install ffmpeg",
            binary_name="ffmpeg",
        )
        _normalize_audio_with_ffmpeg(
            ffmpeg_bin=ffmpeg_bin,
            input_audio=audio_path,
            output_wav=normalized_path,
        )
        audio_to_use = normalized_path
    elif audio_path.suffix.lower() not in WHISPERCPP_DIRECT_INPUT_EXTENSIONS:
        raise RuntimeError(
            "Input format is not supported by whisper-cli without normalization. "
            "Set NORMALIZE_AUDIO=true (recommended for m4a)."
        )

    output_prefix = run_dir / "transcript"
    cmd = [
        whisper_bin,
        "-m",
        str(model_path),
        "-f",
        str(audio_to_use),
        "-l",
        cfg.whisper_language,
        "-otxt",
        "-ovtt",
        "-of",
        str(output_prefix),
    ]
    if cfg.whisper_beam_size > 0:
        cmd.extend(["-bs", str(cfg.whisper_beam_size)])
    if cfg.whisper_best_of > 0:
        cmd.extend(["-bo", str(cfg.whisper_best_of)])
    if cfg.whisper_enable_vad:
        cmd.append("--vad")

    logger.info("Running local transcription: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        stderr_text = (result.stderr or "").strip()
        stdout_text = (result.stdout or "").strip()
        details = stderr_text or stdout_text or "no process output"
        raise RuntimeError(f"whisper-cli failed with exit code {result.returncode}: {details}")

    transcript_txt = run_dir / "transcript.txt"
    transcript_vtt_file = run_dir / "transcript.vtt"
    if not transcript_txt.exists():
        raise RuntimeError("whisper-cli finished but transcript.txt was not generated.")

    transcript_text = transcript_txt.read_text(encoding="utf-8").strip()
    transcript_vtt = None
    if transcript_vtt_file.exists():
        transcript_vtt = transcript_vtt_file.read_text(encoding="utf-8").strip() or None

    if cfg.normalize_audio and not keep_normalized and normalized_path.exists():
        normalized_path.unlink(missing_ok=True)

    return TranscriptionResult(
        transcript_text=transcript_text,
        transcript_vtt=transcript_vtt,
    )


def _normalize_audio_with_ffmpeg(ffmpeg_bin: str, input_audio: Path, output_wav: Path) -> None:
    """Normalize source audio into WAV 16k mono for whisper-cli."""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_audio),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(output_wav),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        stderr_text = (result.stderr or "").strip()
        raise RuntimeError(f"ffmpeg normalization failed: {stderr_text or 'unknown ffmpeg error'}")


def _resolve_binary(binary: str, install_hint: str, binary_name: str) -> str:
    """Resolve binary path and provide actionable install hints."""
    resolved = shutil.which(binary)
    if resolved:
        return resolved
    raise RuntimeError(f"{binary_name} not found in PATH. Install with `{install_hint}`.")


def _preflight_openai_connectivity() -> None:
    """Fast network preflight to avoid expensive retries when API host is unreachable."""
    try:
        with socket.create_connection(
            ("api.openai.com", 443),
            timeout=PREFLIGHT_CONNECT_TIMEOUT_SECONDS,
        ):
            return
    except OSError as exc:
        raise ConnectionError(
            "Cannot reach api.openai.com:443. Check internet, VPN/proxy, firewall, or corporate network policy."
        ) from exc


def _transcribe_with_retry(
    client: OpenAI,
    path: Path,
    model_name: str,
    response_format: str,
    retries: int,
) -> str:
    """Call OpenAI transcription API with retry/backoff for transient failures."""
    attempt = 0
    backoff_seconds = DEFAULT_INITIAL_BACKOFF_SECONDS
    transient_errors = (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError)
    last_error: Exception | None = None

    while attempt < retries:
        attempt += 1
        try:
            with path.open("rb") as audio_file:
                return client.audio.transcriptions.create(
                    model=model_name,
                    file=audio_file,
                    response_format=response_format,
                )
        except transient_errors as exc:
            last_error = exc
            if attempt >= retries:
                break
            logger.warning(
                "Transient transcription error (%s) on attempt %s/%s for '%s' format=%s. "
                "Retrying in %.1fs.",
                type(exc).__name__,
                attempt,
                retries,
                path,
                response_format,
                backoff_seconds,
            )
            time.sleep(backoff_seconds)
            backoff_seconds *= 2
        except Exception:
            raise

    assert last_error is not None
    raise last_error


def _run_self_check() -> None:
    """Run unit-style validation checks without real API calls."""
    logger.info("Running transcribe.py self-check (validation only).")

    # Case 1: missing file should fail.
    try:
        validate_audio_path("./definitely_missing_file.wav")
    except ValueError as exc:
        logger.info("PASS: missing-file validation -> %s", exc)
    else:
        raise AssertionError("Expected ValueError for missing file path.")

    # Case 2: unsupported extension should fail.
    with tempfile.NamedTemporaryFile(suffix=".txt") as tmp_txt:
        try:
            validate_audio_path(tmp_txt.name)
        except ValueError as exc:
            logger.info("PASS: extension validation -> %s", exc)
        else:
            raise AssertionError("Expected ValueError for unsupported extension.")

    # Case 3: existing file with supported extension should pass.
    with tempfile.NamedTemporaryFile(suffix=".mp3") as tmp_audio:
        validated_path = validate_audio_path(tmp_audio.name)
        assert validated_path.exists(), "Validated path should exist."
        logger.info("PASS: valid audio path accepted -> %s", validated_path)

    logger.info("Self-check completed successfully.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    _run_self_check()
