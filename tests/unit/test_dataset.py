"""Unit tests for synthetic dataset generation and independent validation."""

from __future__ import annotations

from pathlib import Path

from src.dataset.generator import generate_synthetic_dataset
from src.dataset.validator import validate_dataset


def test_synthetic_dataset_generation_and_validation(tmp_path: Path) -> None:
    summary = generate_synthetic_dataset(tmp_path)
    assert summary["total_documents"] == 45
    assert summary["total_qa_pairs"] >= 50

    report = validate_dataset(tmp_path)
    assert report["valid"] is True, f"Dataset validation errors: {report['errors']}"
    assert report["total_documents"] == 45
    assert set(report["scenario_counts"].keys()) == {
        "complete",
        "missing_fields",
        "conflicting_values",
        "different_layouts",
        "duplicate",
        "ambiguous_text",
        "scanned_style",
    }
    assert set(report["type_counts"].keys()) == {"referral", "insurance", "authorization"}
