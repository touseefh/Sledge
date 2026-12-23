"""End-to-end CLI tests (LLM mocked, no network access required)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import jsonschema
import pytest

from app import main as cli_main
from app.exceptions import LLMClientError
from tests.conftest import (
    StubLLMClient,
    build_llm_envelope,
    create_scanned_pdf,
    create_text_pdf,
)


def _sample_001_json() -> str:
    return build_llm_envelope(
        {
            "project_name": {
                "value": "ABC Commercial Office Building",
                "confidence": 0.99,
                "evidence": "Project Name: ABC Commercial Office Building",
            },
            "contract_number": {
                "value": "CT-2026-001",
                "confidence": 0.98,
                "evidence": "Contract Number: CT-2026-001",
            },
            "change_order_number": {
                "value": "CO-007",
                "confidence": 0.99,
                "evidence": "Change Order Number: CO-007",
            },
            "date": {
                "value": "December 10, 2026",
                "confidence": 0.99,
                "evidence": "Date: December 10, 2026",
            },
            "requested_by": {
                "value": "John Smith, Project Manager",
                "confidence": 0.97,
                "evidence": "Requested By: John Smith, Project Manager",
            },
            "description": {
                "value": "Additional electrical installation on the third floor.",
                "confidence": 0.97,
                "evidence": "Additional electrical installation is required on the third floor",
            },
            "amount": {
                "value": 15000.0,
                "confidence": 0.98,
                "evidence": "increases the original contract amount by $15,000.00",
            },
            "schedule_impact_days": {
                "value": 5,
                "confidence": 0.98,
                "evidence": "extend the project completion schedule by 5 calendar days",
            },
            "approval_status": {
                "value": "Pending Approval",
                "confidence": 0.99,
                "evidence": "Approval Status: Pending Approval",
            },
        }
    )


def test_cli_valid_text_input_emits_only_valid_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    schema: dict,
) -> None:
    out_dir = tmp_path / "outputs"
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setattr(cli_main, "OUTPUTS_DIR", out_dir)
    stub = StubLLMClient(_sample_001_json())

    with patch("app.extractor.OpenAICompatibleLLMClient", return_value=stub):
        exit_code = cli_main.main(["samples/change_order_001.txt"])

    captured = capsys.readouterr()
    assert exit_code == 0
    payload = json.loads(captured.out)
    jsonschema.validate(payload, schema)
    assert payload["amount"]["value"] == 15000.0
    assert payload["needs_review"] is False
    saved = out_dir / "change_order_001.json"
    assert saved.exists()
    assert json.loads(saved.read_text(encoding="utf-8")) == payload


def test_cli_valid_pdf_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sample_001_text: str,
    schema: dict,
) -> None:
    out_dir = tmp_path / "outputs"
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setattr(cli_main, "OUTPUTS_DIR", out_dir)
    pdf_path = create_text_pdf(tmp_path / "change_order.pdf", sample_001_text)
    stub = StubLLMClient(_sample_001_json())

    with patch("app.extractor.OpenAICompatibleLLMClient", return_value=stub):
        exit_code = cli_main.main([str(pdf_path)])

    captured = capsys.readouterr()
    assert exit_code == 0
    payload = json.loads(captured.out)
    jsonschema.validate(payload, schema)
    assert payload["change_order_number"]["value"] == "CO-007"
    saved = out_dir / "change_order.json"
    assert saved.exists()
    assert json.loads(saved.read_text(encoding="utf-8")) == payload


def test_cli_scanned_pdf_returns_review_required_and_ocr_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    schema: dict,
) -> None:
    out_dir = tmp_path / "outputs"
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setattr(cli_main, "OUTPUTS_DIR", out_dir)
    pdf_path = create_scanned_pdf(tmp_path / "scanned.pdf")

    exit_code = cli_main.main([str(pdf_path)])
    captured = capsys.readouterr()
    assert exit_code == cli_main.EXIT_OCR_REQUIRED
    payload = json.loads(captured.out)
    jsonschema.validate(payload, schema)
    assert payload["needs_review"] is True
    assert payload["amount"] == {"value": None, "confidence": 0.0}
    assert "ocr" in caplog.text.lower()
    saved = out_dir / "scanned.json"
    assert saved.exists()
    assert json.loads(saved.read_text(encoding="utf-8")) == payload


def test_cli_missing_file_returns_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    exit_code = cli_main.main([str(tmp_path / "does_not_exist.txt")])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "does not exist" in caplog.text.lower()


def test_cli_unsupported_extension_returns_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    doc_path = tmp_path / "change_order.docx"
    doc_path.write_text("fake", encoding="utf-8")

    exit_code = cli_main.main([str(doc_path)])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "unsupported" in caplog.text.lower()


def test_cli_invalid_pdf_returns_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"definitely not a pdf file")

    exit_code = cli_main.main([str(bad_pdf)])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "pdf" in caplog.text.lower()


def test_cli_empty_document_returns_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("   \n\n  ", encoding="utf-8")

    exit_code = cli_main.main([str(empty_txt)])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "empty" in caplog.text.lower()


def test_cli_missing_api_credentials_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with patch("app.config.load_dotenv"):
        exit_code = cli_main.main(["samples/change_order_001.txt"])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "LLM_API_KEY" in caplog.text


def test_cli_llm_failure_returns_nonzero_without_fabricating_output(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    stub = StubLLMClient(LLMClientError("provider unavailable"))

    with patch("app.extractor.OpenAICompatibleLLMClient", return_value=stub):
        exit_code = cli_main.main(["samples/change_order_001.txt"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "provider unavailable" in caplog.text.lower()


def test_cli_subprocess_sends_errors_to_stderr_and_nothing_to_stdout() -> None:
    env = dict(os.environ)
    # Empty string stays set so load_dotenv(override=False) does not pull from a local .env.
    env["LLM_API_KEY"] = ""
    proc = subprocess.run(
        [sys.executable, "-m", "app.main", "samples/change_order_001.txt"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert "LLM_API_KEY" in proc.stderr
