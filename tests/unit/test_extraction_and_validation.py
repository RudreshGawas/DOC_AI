"""Unit tests for PDF parsing, classification, extraction, validation, and conflict detection."""

from __future__ import annotations

from pathlib import Path

from src.dataset.generator import generate_synthetic_dataset
from src.evaluation.runner import load_ground_truths, load_manifest
from src.extraction.extractors import RegexExtractor, StructuredLLMExtractor
from src.ingestion.pdf_parser import get_ocr_status, parse_pdf_document
from src.preprocessing.cleaner import find_duplicate
from src.validation.validator import (
    detect_cross_document_conflicts,
    normalize_date,
    validate_extraction,
)


def test_date_normalization() -> None:
    assert normalize_date("1984-03-14") == "1984-03-14"
    assert normalize_date("03/14/1984") == "1984-03-14"
    assert normalize_date("March 14, 1984") == "1984-03-14"
    assert normalize_date("invalid-date") is None


def test_ocr_status_diagnostics_and_scanned_page(tmp_path: Path) -> None:
    generate_synthetic_dataset(tmp_path)
    status = get_ocr_status()
    assert set(status) >= {
        "available",
        "python_package",
        "executable",
        "version",
        "error",
    }

    scanned = parse_pdf_document(
        path=tmp_path / "pdfs" / "DOC-043_referral_PAT-015.pdf",
        document_id="DOC-043",
        patient_id="PAT-015",
        filename="DOC-043_referral_PAT-015.pdf",
    )
    assert scanned.page_count == 1
    assert scanned.pages[0].ocr_status in {"success", "failed", "unavailable"}


def test_parsing_extraction_validation_and_conflicts(tmp_path: Path) -> None:
    generate_synthetic_dataset(tmp_path)
    manifest = load_manifest(tmp_path)
    gts = load_ground_truths(tmp_path)

    parsed_docs = []
    extractions = []
    regex_ext = RegexExtractor()
    struct_ext = StructuredLLMExtractor()

    for entry in manifest:
        if entry.scenario == "scanned_style":
            continue
        parsed = parse_pdf_document(
            path=entry.pdf_path,
            document_id=entry.document_id,
            patient_id=entry.patient_id,
            filename=entry.filename,
        )
        parsed_docs.append(parsed)
        assert parsed.document_type == entry.document_type
        assert parsed.page_count == entry.page_count

        r_res = regex_ext.extract(parsed)
        s_res = struct_ext.extract(parsed)
        extractions.append(s_res)

        gt = gts[entry.document_id]
        # Verify missing-field abstention on missing_fields scenario
        if entry.scenario == "missing_fields" and entry.document_type == "referral":
            assert s_res.fields.insurance_id.state == "absent"
            assert s_res.fields.insurance_id.value is None

        # Verify ambiguity handling
        if entry.scenario == "ambiguous_text":
            assert s_res.fields.date_of_birth.state == "ambiguous"
            assert s_res.fields.requested_procedure.state == "ambiguous"

        # Verify evidence on complete docs
        if entry.scenario == "complete":
            assert r_res.fields.patient_name.value == gt.fields["patient_name"].value
            report = validate_extraction(parsed, s_res)
            assert report.is_valid is True
            assert all(report.evidence_verified.values())

    # Duplicate detection
    dup_doc = next(d for d in parsed_docs if d.document_id == "DOC-037")
    dup_target = find_duplicate(dup_doc, parsed_docs)
    assert dup_target == "DOC-001"

    # Cross-document conflicts for PAT-009 & PAT-010
    conflicts = detect_cross_document_conflicts(extractions)
    conflict_patients = {c.patient_id for c in conflicts}
    assert "PAT-009" in conflict_patients
    assert "PAT-010" in conflict_patients
