"""Input handling for PDF (PyMuPDF) and UTF-8 plain-text documents."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from app.exceptions import (
    DocumentError,
    EmptyDocumentError,
    ScannedPDFError,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})
_MULTIPLE_BLANK_LINES = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class DocumentContent:
    text: str
    source_type: str
    page_count: int | None = None
    warnings: list[str] = field(default_factory=list)


def _normalize_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = "\n".join(line.rstrip() for line in normalized.split("\n"))
    return _MULTIPLE_BLANK_LINES.sub("\n\n", normalized).strip()


def validate_text_input(
    text: str,
    *,
    max_document_chars: int = 120_000,
    source_type: str = "text",
) -> DocumentContent:
    if not isinstance(text, str):
        raise DocumentError("Document text input must be a string.")
    normalized = _normalize_text(text)
    if not normalized:
        raise EmptyDocumentError("Document text is empty or contains only whitespace.")
    if len(normalized) > max_document_chars:
        raise DocumentError(
            f"Document text exceeds MAX_DOCUMENT_CHARS={max_document_chars} (got {len(normalized)})."
        )
    return DocumentContent(text=normalized, source_type=source_type)


def extract_text_from_pdf(
    path: Path,
    *,
    max_pdf_pages: int = 50,
    max_document_chars: int = 120_000,
) -> DocumentContent:
    """Extract text from a PDF file, raising ScannedPDFError if no text layer exists."""
    try:
        header = path.read_bytes()[:1024]
    except OSError as exc:
        raise DocumentError(f"Unable to read PDF file {path}: {exc}") from exc

    if not header:
        raise EmptyDocumentError(f"PDF file {path} is empty (0 bytes).")
    if b"%PDF-" not in header:
        raise DocumentError(f"File {path} does not appear to be a valid PDF document.")

    try:
        doc = pymupdf.open(str(path))
    except (pymupdf.FileDataError, RuntimeError, ValueError, OSError) as exc:
        raise DocumentError(f"Failed to open PDF file {path}: {exc}") from exc

    try:
        if doc.is_encrypted and not doc.authenticate(""):
            raise DocumentError(f"PDF file {path} is password-protected and cannot be read.")

        page_count = doc.page_count
        if page_count == 0:
            raise EmptyDocumentError(f"PDF file {path} contains 0 pages.")
        if page_count > max_pdf_pages:
            raise DocumentError(
                f"PDF file {path} has {page_count} pages, exceeding MAX_PDF_PAGES={max_pdf_pages}."
            )

        page_texts: list[str] = []
        has_images = False
        for page_index in range(page_count):
            page = doc.load_page(page_index)
            if not has_images and page.get_images(full=False):
                has_images = True
            blocks = page.get_text("blocks", sort=True)
            text_blocks = [
                block[4].strip()
                for block in blocks
                if len(block) >= 7 and block[6] == 0 and block[4].strip()
            ]
            if text_blocks:
                page_texts.append("\n\n".join(text_blocks))

        combined = _normalize_text("\n\n".join(page_texts))
        if not combined:
            detail = "images detected on pages" if has_images else "no embedded text layer found"
            raise ScannedPDFError(
                f"PDF contains {page_count} page(s) with no extractable text ({detail}). "
                "This appears to be a scanned or image-based PDF; OCR is required."
            )
        if len(combined) > max_document_chars:
            raise DocumentError(
                f"Extracted PDF text exceeds MAX_DOCUMENT_CHARS={max_document_chars} (got {len(combined)})."
            )

        logger.info("Extracted text from PDF: pages=%d, chars=%d", page_count, len(combined))
        return DocumentContent(text=combined, source_type="pdf", page_count=page_count)
    finally:
        doc.close()


def extract_text_from_txt(path: Path, *, max_document_chars: int = 120_000) -> DocumentContent:
    """Read a UTF-8 plain-text file, replacing undecodable bytes with a warning."""
    warnings: list[str] = []
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise DocumentError(f"Unable to read text file {path}: {exc}") from exc

    if not raw_bytes:
        raise EmptyDocumentError(f"Text file {path} is empty (0 bytes).")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        warnings.append("File contained invalid UTF-8 bytes; undecodable characters were replaced.")
        logger.warning("UTF-8 decoding issue encountered; applied replacement decoding.")
        text = raw_bytes.decode("utf-8-sig", errors="replace")

    content = validate_text_input(text, max_document_chars=max_document_chars, source_type="txt")
    return DocumentContent(text=content.text, source_type="txt", warnings=warnings)


def read_document(
    file_path: str | Path,
    *,
    max_pdf_pages: int = 50,
    max_document_chars: int = 120_000,
) -> DocumentContent:
    path = Path(file_path)
    if not path.exists():
        raise DocumentError(f"Input file does not exist: {path}")
    if not path.is_file():
        raise DocumentError(f"Input path is not a regular file: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file extension {suffix!r} for {path}. "
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    if suffix == ".pdf":
        return extract_text_from_pdf(path, max_pdf_pages=max_pdf_pages, max_document_chars=max_document_chars)
    return extract_text_from_txt(path, max_document_chars=max_document_chars)
