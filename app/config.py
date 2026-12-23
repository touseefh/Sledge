"""Environment-based configuration for the extraction pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TypeVar
from urllib.parse import urlparse

from dotenv import load_dotenv

from app.exceptions import ConfigurationError

DEFAULT_LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_LLM_MODEL = "gemini-2.5-flash"
DEFAULT_LLM_TIMEOUT = 30.0
DEFAULT_LLM_MAX_RETRIES = 2
DEFAULT_CONFIDENCE_THRESHOLD = 0.80

# Application safeguards (not universal construction-industry standards).
DEFAULT_MAX_DOCUMENT_CHARS = 120_000
DEFAULT_MAX_PDF_PAGES = 50
DEFAULT_MAX_ABS_AMOUNT = 100_000_000.0
DEFAULT_MAX_ABS_SCHEDULE_DAYS = 730

_NumT = TypeVar("_NumT", int, float)


def _parse_number(
    name: str,
    default: _NumT,
    cast: type[_NumT],
    *,
    min_value: _NumT,
    max_value: _NumT | None = None,
) -> _NumT:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = cast(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a valid {cast.__name__}, got {raw!r}.") from exc
    if value < min_value or (max_value is not None and value > max_value):
        bound = f"[{min_value}, {max_value}]" if max_value is not None else f">= {min_value}"
        raise ConfigurationError(f"{name} must be within {bound}, got {value}.")
    return value


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime settings loaded from environment variables."""

    llm_api_key: str
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    llm_model: str = DEFAULT_LLM_MODEL
    llm_timeout: float = DEFAULT_LLM_TIMEOUT
    llm_max_retries: int = DEFAULT_LLM_MAX_RETRIES
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    max_document_chars: int = DEFAULT_MAX_DOCUMENT_CHARS
    max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES
    max_abs_amount: float = DEFAULT_MAX_ABS_AMOUNT
    max_abs_schedule_days: int = DEFAULT_MAX_ABS_SCHEDULE_DAYS

    def __repr__(self) -> str:
        return (
            f"AppConfig(llm_api_key='***', llm_base_url={self.llm_base_url!r}, "
            f"llm_model={self.llm_model!r}, llm_timeout={self.llm_timeout}, "
            f"llm_max_retries={self.llm_max_retries}, "
            f"confidence_threshold={self.confidence_threshold}, "
            f"max_document_chars={self.max_document_chars}, "
            f"max_pdf_pages={self.max_pdf_pages}, "
            f"max_abs_amount={self.max_abs_amount}, "
            f"max_abs_schedule_days={self.max_abs_schedule_days})"
        )


def load_config(*, require_api_key: bool = True, load_env_file: bool = True) -> AppConfig:
    """Load and validate configuration from environment variables (and optional .env)."""
    if load_env_file:
        load_dotenv(override=False)

    api_key = (os.getenv("LLM_API_KEY") or "").strip()
    if require_api_key and not api_key:
        raise ConfigurationError(
            "Missing required environment variable LLM_API_KEY. "
            "Copy .env.example to .env and set LLM_API_KEY to your Gemini API key."
        )

    base_url = (os.getenv("LLM_BASE_URL") or DEFAULT_LLM_BASE_URL).strip()
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ConfigurationError(
            f"LLM_BASE_URL must be a valid HTTP/HTTPS URL, got {base_url!r}."
        )

    model = (os.getenv("LLM_MODEL") or DEFAULT_LLM_MODEL).strip()
    if not model:
        raise ConfigurationError("LLM_MODEL cannot be empty.")

    return AppConfig(
        llm_api_key=api_key,
        llm_base_url=base_url,
        llm_model=model,
        llm_timeout=_parse_number("LLM_TIMEOUT", DEFAULT_LLM_TIMEOUT, float, min_value=1.0, max_value=300.0),
        llm_max_retries=_parse_number("LLM_MAX_RETRIES", DEFAULT_LLM_MAX_RETRIES, int, min_value=0, max_value=5),
        confidence_threshold=_parse_number("CONFIDENCE_THRESHOLD", DEFAULT_CONFIDENCE_THRESHOLD, float, min_value=0.0, max_value=1.0),
        max_document_chars=_parse_number("MAX_DOCUMENT_CHARS", DEFAULT_MAX_DOCUMENT_CHARS, int, min_value=500),
        max_pdf_pages=_parse_number("MAX_PDF_PAGES", DEFAULT_MAX_PDF_PAGES, int, min_value=1),
        max_abs_amount=_parse_number("MAX_ABS_AMOUNT", DEFAULT_MAX_ABS_AMOUNT, float, min_value=1.0),
        max_abs_schedule_days=_parse_number("MAX_ABS_SCHEDULE_DAYS", DEFAULT_MAX_ABS_SCHEDULE_DAYS, int, min_value=1),
    )
