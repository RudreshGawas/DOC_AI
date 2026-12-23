"""Validation engine: missing fields, format checks, date normalization, evidence checks, and cross-document conflicts."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Iterable

from src.preprocessing.cleaner import normalize_for_matching
from src.schemas import (
    REQUIRED_EXTRACTION_FIELDS,
    ConflictDetail,
    DocumentExtractionResult,
    ParsedDocument,
    ValidationIssue,
    ValidationReport,
)

INSURANCE_ID_RE = re.compile(r"^INS-\d{4,8}(-[A-Z0-9]+)?$", re.IGNORECASE)
_DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%B %d, %Y", "%b %d, %Y")


def normalize_date(raw_date: str | None) -> str | None:
    """Parse common date formats into ISO YYYY-MM-DD."""
    if not raw_date:
        return None
    cleaned = raw_date.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def verify_evidence_on_page(
    doc: ParsedDocument,
    evidence: str | None,
    page_number: int | None,
) -> bool:
    """Verify that the cited evidence snippet exists on the specified page of the parsed PDF."""
    if not evidence or page_number is None:
        return False
    matching_pages = [p for p in doc.pages if p.page_number == page_number]
    if not matching_pages:
        return False
    page_norm = normalize_for_matching(matching_pages[0].text)
    ev_norm = normalize_for_matching(evidence)
    return ev_norm in page_norm if ev_norm else False


def validate_extraction(
    doc: ParsedDocument,
    extraction: DocumentExtractionResult,
    patient_conflicts: list[ConflictDetail] | None = None,
) -> ValidationReport:
    """Validate a single document's extraction results against source pages and format rules."""
    issues: list[ValidationIssue] = []
    missing_fields: list[str] = []
    normalized_dates: dict[str, str] = {}
    evidence_verified: dict[str, bool] = {}

    fields_dict = extraction.fields.model_dump()
    for fname in REQUIRED_EXTRACTION_FIELDS:
        fobj = fields_dict[fname]
        state = fobj["state"]
        val = fobj["value"]
        ev = fobj["evidence"]
        pg = fobj["page_number"]

        if state == "absent":
            missing_fields.append(fname)
            issues.append(
                ValidationIssue(
                    field_name=fname,
                    severity="warning",
                    issue_type="missing_required",
                    message=f"Required field '{fname}' is absent in {doc.document_id}.",
                    document_ids=[doc.document_id],
                )
            )
            continue

        if state == "ambiguous":
            issues.append(
                ValidationIssue(
                    field_name=fname,
                    severity="warning",
                    issue_type="ambiguous_value",
                    message=f"Field '{fname}' contains ambiguous text requiring human review.",
                    document_ids=[doc.document_id],
                )
            )

        # Evidence verification
        ev_ok = verify_evidence_on_page(doc, ev, pg)
        evidence_verified[fname] = ev_ok
        if not ev_ok and doc.ocr_pages == 0:
            issues.append(
                ValidationIssue(
                    field_name=fname,
                    severity="error",
                    issue_type="evidence_not_found",
                    message=f"Evidence for '{fname}' could not be verified on page {pg}.",
                    document_ids=[doc.document_id],
                )
            )

        if state == "present" and val:
            if fname == "date_of_birth":
                iso = normalize_date(val)
                if iso:
                    normalized_dates[fname] = iso
                else:
                    issues.append(
                        ValidationIssue(
                            field_name=fname,
                            severity="error",
                            issue_type="invalid_format",
                            message=f"Invalid date format for date_of_birth: '{val}'.",
                            document_ids=[doc.document_id],
                        )
                    )
            elif fname == "insurance_id" and not INSURANCE_ID_RE.match(val.strip()):
                issues.append(
                    ValidationIssue(
                        field_name=fname,
                        severity="warning",
                        issue_type="invalid_format",
                        message=f"Insurance ID '{val}' does not match expected pattern INS-XXXXX.",
                        document_ids=[doc.document_id],
                    )
                )

    applicable_conflicts = [
        c
        for c in (patient_conflicts or [])
        if doc.document_id in c.values_by_document
    ]
    for conflict in applicable_conflicts:
        issues.append(
            ValidationIssue(
                field_name=conflict.field_name,
                severity="error",
                issue_type="cross_document_conflict",
                message=conflict.description,
                document_ids=list(conflict.values_by_document.keys()),
            )
        )

    has_errors = any(i.severity == "error" for i in issues)
    return ValidationReport(
        document_id=doc.document_id,
        patient_id=doc.patient_id,
        is_valid=not has_errors and len(missing_fields) == 0,
        missing_fields=missing_fields,
        normalized_dates=normalized_dates,
        evidence_verified=evidence_verified,
        issues=issues,
        conflicts=applicable_conflicts,
    )


def detect_cross_document_conflicts(
    extractions: Iterable[DocumentExtractionResult],
) -> list[ConflictDetail]:
    """Detect conflicting field values across multiple documents belonging to the same patient."""
    by_patient: dict[str, list[DocumentExtractionResult]] = {}
    for ext in extractions:
        if ext.patient_id:
            by_patient.setdefault(ext.patient_id, []).append(ext)

    conflicts: list[ConflictDetail] = []
    for patient_id, docs in by_patient.items():
        if len(docs) < 2:
            continue
        for fname in REQUIRED_EXTRACTION_FIELDS:
            values_by_doc: dict[str, str] = {}
            normalized_set: set[str] = set()
            for doc in docs:
                fobj = getattr(doc.fields, fname)
                if fobj.state == "present" and fobj.value:
                    raw_val = fobj.value.strip()
                    values_by_doc[doc.document_id] = raw_val
                    if fname == "date_of_birth":
                        norm = normalize_date(raw_val) or raw_val.lower()
                    else:
                        norm = normalize_for_matching(raw_val)
                    normalized_set.add(norm)

            if len(normalized_set) > 1:
                conflicts.append(
                    ConflictDetail(
                        patient_id=patient_id,
                        field_name=fname,
                        values_by_document=values_by_doc,
                        description=(
                            f"Conflicting values for '{fname}' across documents for {patient_id}: "
                            + ", ".join(f"{k}={v}" for k, v in values_by_doc.items())
                        ),
                    )
                )
    return conflicts
