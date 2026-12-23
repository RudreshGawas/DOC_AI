"""Independent validation script for the generated synthetic dataset and ground truth."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pymupdf

from src.schemas import (
    REQUIRED_EXTRACTION_FIELDS,
    GroundTruthDocument,
    ManifestEntry,
    QABenchmarkItem,
)


def validate_dataset(data_dir: Path | str = Path("data")) -> dict[str, Any]:
    """Validate manifest, PDFs, ground-truth JSONs, evidence spans, and QA benchmark."""
    data_path = Path(data_dir)
    manifest_path = data_path / "manifest.json"
    qa_path = data_path / "ground_truth" / "qa_benchmark.json"

    errors: list[str] = []
    warnings: list[str] = []

    if not manifest_path.exists():
        return {"valid": False, "errors": [f"Missing manifest: {manifest_path}"], "warnings": []}

    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = [ManifestEntry(**item) for item in raw_manifest]

    seen_doc_ids: set[str] = set()
    scenario_counts: dict[str, int] = {}
    type_counts: dict[str, int] = {}

    for entry in manifest:
        if entry.document_id in seen_doc_ids:
            errors.append(f"Duplicate document_id in manifest: {entry.document_id}")
        seen_doc_ids.add(entry.document_id)

        scenario_counts[entry.scenario] = scenario_counts.get(entry.scenario, 0) + 1
        type_counts[entry.document_type] = type_counts.get(entry.document_type, 0) + 1

        pdf_path = Path(entry.pdf_path)
        if not pdf_path.exists():
            errors.append(f"Missing PDF file: {pdf_path}")
            continue

        gt_path = Path(entry.ground_truth_path)
        if not gt_path.exists():
            errors.append(f"Missing ground truth file: {gt_path}")
            continue

        gt_doc = GroundTruthDocument(**json.loads(gt_path.read_text(encoding="utf-8")))
        if gt_doc.document_id != entry.document_id:
            errors.append(f"Mismatched document_id in {gt_path}")

        for req_field in REQUIRED_EXTRACTION_FIELDS:
            if req_field not in gt_doc.fields:
                errors.append(f"{entry.document_id}: missing required field '{req_field}' in GT")

        # Verify PDF opens and non-scanned evidence strings appear on the annotated page
        try:
            doc = pymupdf.open(pdf_path)
            if len(doc) != entry.page_count:
                errors.append(
                    f"{entry.document_id}: expected {entry.page_count} pages, got {len(doc)}"
                )
            page_texts = [p.get_text("text") for p in doc]
            doc.close()

            if entry.scenario != "scanned_style":
                for fname, fobj in gt_doc.fields.items():
                    if fobj.state == "present" and fobj.evidence and fobj.page_number:
                        page_idx = fobj.page_number - 1
                        if page_idx < 0 or page_idx >= len(page_texts):
                            errors.append(
                                f"{entry.document_id}.{fname}: invalid page_number {fobj.page_number}"
                            )
                        elif fobj.evidence not in page_texts[page_idx]:
                            errors.append(
                                f"{entry.document_id}.{fname}: evidence '{fobj.evidence}' not found on page {fobj.page_number}"
                            )
            else:
                if any(t.strip() for t in page_texts):
                    warnings.append(
                        f"{entry.document_id}: scanned_style PDF unexpectedly has embedded text"
                    )
        except Exception as exc:
            errors.append(f"{entry.document_id}: failed to open PDF ({exc})")

    qa_count = 0
    category_counts: dict[str, int] = {}
    if not qa_path.exists():
        errors.append(f"Missing QA benchmark: {qa_path}")
    else:
        qa_items = [QABenchmarkItem(**x) for x in json.loads(qa_path.read_text(encoding="utf-8"))]
        qa_count = len(qa_items)
        for q in qa_items:
            category_counts[q.category] = category_counts.get(q.category, 0) + 1
            for doc_id in q.relevant_document_ids:
                if doc_id not in seen_doc_ids:
                    errors.append(f"{q.qa_id}: unknown relevant_document_id {doc_id}")

    return {
        "valid": len(errors) == 0,
        "total_documents": len(manifest),
        "total_qa_pairs": qa_count,
        "scenario_counts": scenario_counts,
        "type_counts": type_counts,
        "qa_category_counts": category_counts,
        "errors": errors,
        "warnings": warnings,
    }


if __name__ == "__main__":
    report = validate_dataset()
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        raise SystemExit(1)
