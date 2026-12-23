"""High-level orchestration for change-order extraction."""

from __future__ import annotations

import logging
from pathlib import Path

from app.config import AppConfig, load_config
from app.llm_client import ExtractionLLMClient, OpenAICompatibleLLMClient
from app.models import ExtractionResult
from app.parser import parse_llm_response
from app.pdf_reader import read_document, validate_text_input
from app.validator import validate_extraction

logger = logging.getLogger(__name__)


def extract_from_text(
    text: str,
    *,
    config: AppConfig | None = None,
    llm_client: ExtractionLLMClient | None = None,
    require_evidence: bool = True,
) -> ExtractionResult:
    """Extract and validate a single change-order document from a string."""
    cfg = config or load_config(require_api_key=llm_client is None)
    document = validate_text_input(text, max_document_chars=cfg.max_document_chars)
    client = llm_client or OpenAICompatibleLLMClient(cfg)

    parsed = parse_llm_response(client.extract_raw_json(document.text))
    result = validate_extraction(
        parsed,
        source_text=document.text,
        confidence_threshold=cfg.confidence_threshold,
        max_abs_amount=cfg.max_abs_amount,
        max_abs_schedule_days=cfg.max_abs_schedule_days,
        require_evidence=require_evidence,
    )
    logger.info("Validation completed: needs_review=%s issues=%d", result.output.needs_review, len(result.issues))
    return result


def extract_from_file(
    file_path: str | Path,
    *,
    config: AppConfig | None = None,
    llm_client: ExtractionLLMClient | None = None,
    require_evidence: bool = True,
) -> ExtractionResult:
    """Read a .pdf or .txt change-order file, extract fields, and validate output."""
    cfg = config or load_config(require_api_key=llm_client is None)
    document = read_document(
        file_path,
        max_pdf_pages=cfg.max_pdf_pages,
        max_document_chars=cfg.max_document_chars,
    )
    result = extract_from_text(
        document.text,
        config=cfg,
        llm_client=llm_client,
        require_evidence=require_evidence,
    )
    result.warnings.extend(document.warnings)
    return result
