"""PDF parsing using PyMuPDF with page-number preservation and OCR fallback."""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

import pymupdf

from src.extraction.classifier import classify_document_rules
from src.logging_config import get_logger
from src.schemas import PageContent, ParsedDocument

logger = get_logger("ingestion.pdf_parser")

PATIENT_ID_RE = re.compile(r"\b(PAT-\d{3,6})\b")


def get_ocr_status(tesseract_cmd: str = "") -> dict[str, object]:
    """Report local OCR runtime availability without raising to callers."""
    try:
        import pytesseract
    except ImportError:
        return {
            "available": False,
            "python_package": False,
            "executable": False,
            "version": None,
            "error": "pytesseract package is not installed",
        }

    executable = tesseract_cmd.strip() or shutil.which("tesseract")
    if not executable:
        return {
            "available": False,
            "python_package": True,
            "executable": False,
            "version": None,
            "error": "tesseract executable is not on PATH",
        }

    if tesseract_cmd.strip():
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    try:
        version = str(pytesseract.get_tesseract_version())
    except Exception as exc:
        return {
            "available": False,
            "python_package": True,
            "executable": bool(Path(executable).exists()),
            "version": None,
            "error": str(exc),
        }

    return {
        "available": True,
        "python_package": True,
        "executable": True,
        "version": version,
        "error": None,
    }


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _try_ocr_page(
    page: pymupdf.Page,
    tesseract_cmd: str = "",
) -> tuple[str, bool, str, str | None]:
    """Attempt OCR on an image-only PDF page using pytesseract if available."""
    ocr_status = get_ocr_status(tesseract_cmd)
    if not ocr_status["available"]:
        error = str(ocr_status["error"] or "OCR is unavailable")
        logger.info("OCR unavailable on page %s: %s", page.number + 1, error)
        return "", False, "unavailable", error

    try:
        import io

        import pytesseract  # type: ignore
        from PIL import Image, ImageOps

        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        img = ImageOps.grayscale(img)
        img = ImageOps.autocontrast(img)
        text = pytesseract.image_to_string(img, config="--psm 6")
        cleaned = text.strip()
        if cleaned:
            return cleaned, True, "success", None
        return "", True, "failed", "OCR completed but returned no text"
    except Exception as exc:
        logger.debug("OCR unavailable or failed on page %s: %s", page.number + 1, exc)
        return "", True, "failed", str(exc)


def extract_pdf_text(
    path: Path | str,
    tesseract_cmd: str = "",
) -> list[PageContent]:
    """Extract text per page from a PDF file, preserving 1-based page numbers."""
    pdf_path = Path(path)
    document = pymupdf.open(pdf_path)
    pages: list[PageContent] = []
    try:
        for page_number, page in enumerate(document, start=1):
            raw_text = page.get_text("text") or ""
            ocr_used = False
            ocr_status = "not_needed"
            ocr_error = None
            if len(raw_text.strip()) < 20:
                ocr_text, ocr_used, ocr_status, ocr_error = _try_ocr_page(
                    page,
                    tesseract_cmd=tesseract_cmd,
                )
                if ocr_text:
                    raw_text = ocr_text
            pages.append(
                PageContent(
                    page_number=page_number,
                    text=raw_text,
                    ocr_used=ocr_used,
                    ocr_status=ocr_status,
                    ocr_error=ocr_error,
                    char_count=len(raw_text.strip()),
                )
            )
    finally:
        document.close()
    return pages


def parse_pdf_document(
    path: Path | str,
    document_id: str,
    patient_id: str | None = None,
    filename: str | None = None,
    tesseract_cmd: str = "",
) -> ParsedDocument:
    """Parse a PDF into a ParsedDocument with classification and metadata."""
    pdf_path = Path(path)
    pages = extract_pdf_text(pdf_path, tesseract_cmd=tesseract_cmd)
    combined_text = "\n".join(p.text for p in pages)
    doc_type, confidence = classify_document_rules(combined_text)

    detected_patient_id = patient_id
    if not detected_patient_id:
        match = PATIENT_ID_RE.search(combined_text)
        if match:
            detected_patient_id = match.group(1)

    return ParsedDocument(
        document_id=document_id,
        filename=filename or pdf_path.name,
        file_hash=compute_file_hash(pdf_path),
        patient_id=detected_patient_id,
        document_type=doc_type,
        classification_confidence=confidence,
        page_count=len(pages),
        pages=pages,
        ocr_pages=sum(1 for p in pages if p.ocr_used),
    )
