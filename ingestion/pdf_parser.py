"""PDF text extraction with per-page quality flags (PyMuPDF)."""
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz

MIN_CHARS = 30


class PDFParseError(Exception):
    """Raised when a file cannot be opened or has no pages."""


@dataclass
class ParsedPage:
    page_number: int  # 1-based, same as the PDF viewer
    text: str
    warnings: list[str] = field(default_factory=list)


def parse_pdf(path) -> list[ParsedPage]:
    path = Path(path)
    if not path.exists():
        raise PDFParseError(f"file not found: {path}")
    try:
        doc = fitz.open(path)
    except Exception as exc:  # PyMuPDF raises several error types
        raise PDFParseError(f"cannot open {path.name}: {exc}") from exc
    with doc:
        if doc.page_count == 0:
            raise PDFParseError(f"{path.name} has no pages")
        pages = []
        for number, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            warnings = []
            if len(text) < MIN_CHARS:
                warnings.append("little_or_no_text (maybe scanned; OCR not implemented)")
            if "\ufffd" in text:
                warnings.append("replacement_characters (font encoding problem)")
            pages.append(ParsedPage(number, text, warnings))
    return pages
