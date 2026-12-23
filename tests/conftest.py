"""Shared pytest fixtures and test helpers (no network access required)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from app.config import AppConfig

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT_DIR / "samples"
SCHEMA_PATH = ROOT_DIR / "schemas" / "change_order.schema.json"


class StubLLMClient:
    """Deterministic fake LLM client for unit and CLI tests."""

    def __init__(self, response: str | Exception) -> None:
        self._response = response
        self.received_texts: list[str] = []

    def extract_raw_json(self, document_text: str) -> str:
        self.received_texts.append(document_text)
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


@pytest.fixture
def test_config() -> AppConfig:
    return AppConfig(
        llm_api_key="test-key-not-real",
        llm_base_url="https://example.invalid/v1/",
        llm_model="gemini-2.5-flash",
        llm_timeout=5.0,
        llm_max_retries=1,
        confidence_threshold=0.80,
    )


@pytest.fixture
def schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def sample_001_text() -> str:
    return (SAMPLES_DIR / "change_order_001.txt").read_text(encoding="utf-8")


@pytest.fixture
def sample_002_text() -> str:
    return (SAMPLES_DIR / "change_order_002.txt").read_text(encoding="utf-8")


@pytest.fixture
def sample_003_text() -> str:
    return (SAMPLES_DIR / "change_order_003.txt").read_text(encoding="utf-8")


def build_llm_envelope(
    fields: dict[str, dict[str, Any]],
    *,
    ambiguous_amount: bool = False,
    conflicting_schedule: bool = False,
    ambiguous_date: bool = False,
    contradictory_approval: bool = False,
    notes: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "fields": fields,
            "flags": {
                "ambiguous_amount": ambiguous_amount,
                "conflicting_schedule": conflicting_schedule,
                "ambiguous_date": ambiguous_date,
                "contradictory_approval": contradictory_approval,
                "notes": notes or [],
            },
        }
    )


def create_text_pdf(path: Path, text: str) -> Path:
    """Create a real PDF containing selectable text via PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


def create_scanned_pdf(path: Path) -> Path:
    """Create a PDF with a blank/image-only page and no extractable text."""
    doc = pymupdf.open()
    page = doc.new_page()
    # Embed a tiny 2x2 solid PNG image so it behaves like a scanned page.
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 2, 2), False)
    pix.clear_with(240)
    page.insert_image(pymupdf.Rect(50, 50, 250, 250), pixmap=pix)
    doc.save(str(path))
    doc.close()
    return path
