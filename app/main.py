"""CLI entrypoint for the construction change-order extraction pipeline.

Stdout emits ONLY JSON. Logs and errors go to stderr.
Exit codes: 0 success | 1 fatal error | 2 scanned PDF (OCR required).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

from app.config import load_config
from app.exceptions import ExtractionPipelineError, ScannedPDFError
from app.extractor import extract_from_file
from app.models import build_review_required_output

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_OCR_REQUIRED = 2
OUTPUTS_DIR = Path("outputs")


def _write_json_stdout(payload: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False))
    sys.stdout.write("\n")


def _save_output_json(source_file: str, payload: dict[str, object]) -> Path:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUTS_DIR / f"{Path(source_file).stem}.json"
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s")
    logger = logging.getLogger(__name__)

    parser = argparse.ArgumentParser(
        prog="python -m app.main",
        description="Extract structured JSON from a single construction change-order PDF or TXT document.",
    )
    parser.add_argument("file", help="Path to a .pdf or .txt change-order document.")
    args = parser.parse_args(argv)

    try:
        config = load_config(require_api_key=True)
        result = extract_from_file(args.file, config=config)
    except ScannedPDFError as exc:
        logger.warning("OCR required: %s", exc)
        payload = build_review_required_output().to_dict()
        saved_path = _save_output_json(args.file, payload)
        logger.info("Saved output to %s", saved_path)
        _write_json_stdout(payload)
        return EXIT_OCR_REQUIRED
    except ExtractionPipelineError as exc:
        logger.error("%s", exc)
        return EXIT_ERROR
    except Exception as exc:  # pragma: no cover
        logger.error("Unexpected error (%s): %s", type(exc).__name__, exc)
        return EXIT_ERROR

    for warning in result.warnings:
        logger.warning("%s", warning)
    if result.output.needs_review:
        issue_codes = sorted({issue.code for issue in result.issues})
        logger.info("Document flagged for review. Issues: %s", ", ".join(issue_codes))

    payload = result.output.to_dict()
    saved_path = _save_output_json(args.file, payload)
    logger.info("Saved output to %s", saved_path)
    _write_json_stdout(payload)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
