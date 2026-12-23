"""Prepare train / validation / test JSONL splits for classification & extraction fine-tuning."""

from __future__ import annotations

import json
import random
from pathlib import Path

from src.dataset.io import load_ground_truths, load_manifest
from src.ingestion.pdf_parser import extract_pdf_text


def prepare_finetuning_splits(
    data_dir: Path | str = Path("data"),
    output_dir: Path | str = Path("data/finetuning"),
    seed: int = 42,
) -> dict[str, int]:
    """Build deterministic train/val/test JSONL datasets from synthetic PDFs and independent ground truth."""
    data_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(data_path)
    ground_truths = load_ground_truths(data_path)

    records: list[dict] = []
    for entry in manifest:
        pdf_path = Path(entry.pdf_path)
        if not pdf_path.exists():
            candidate = data_path / "pdfs" / pdf_path.name
            if candidate.exists():
                pdf_path = candidate

        if entry.scenario == "scanned_style":
            # Exclude image-only docs unless OCR text is present
            pages = extract_pdf_text(pdf_path)
            text = "\n".join(p.text for p in pages).strip()
            if not text:
                continue
        else:
            pages = extract_pdf_text(pdf_path)
            text = "\n".join(f"[Page {p.page_number}]\n{p.text}" for p in pages).strip()

        gt = ground_truths[entry.document_id]
        target_payload = {
            "document_type": gt.document_type,
            "fields": {k: v.model_dump() for k, v in gt.fields.items()},
        }
        records.append(
            {
                "document_id": entry.document_id,
                "patient_id": entry.patient_id,
                "document_type": entry.document_type,
                "scenario": entry.scenario,
                "instruction": (
                    "Classify this healthcare administration document (referral, insurance, authorization, unknown) "
                    "and extract the 5 required fields as JSON with state, value, evidence, and page_number."
                ),
                "input": text,
                "output": json.dumps(target_payload),
            }
        )

    # Keep every patient's documents and explicitly linked duplicates in one split.
    patient_parent = {entry.patient_id: entry.patient_id for entry in manifest}
    document_patient = {entry.document_id: entry.patient_id for entry in manifest}

    def find_patient(patient_id: str) -> str:
        parent = patient_parent[patient_id]
        if parent != patient_id:
            patient_parent[patient_id] = find_patient(parent)
        return patient_parent[patient_id]

    def union_patients(first: str, second: str) -> None:
        first_root = find_patient(first)
        second_root = find_patient(second)
        if first_root != second_root:
            patient_parent[second_root] = first_root

    for entry in manifest:
        if entry.duplicate_of is not None:
            duplicate_patient = document_patient.get(entry.duplicate_of)
            if duplicate_patient is None:
                raise ValueError(
                    f"{entry.document_id} references unknown duplicate {entry.duplicate_of}"
                )
            union_patients(entry.patient_id, duplicate_patient)

    rng = random.Random(seed)
    by_group: dict[str, list[dict]] = {}
    for r in records:
        group_id = find_patient(r["patient_id"])
        by_group.setdefault(group_id, []).append(r)

    group_ids = sorted(by_group)
    rng.shuffle(group_ids)
    n_groups = len(group_ids)
    n_train = max(1, int(0.70 * n_groups))
    n_val = max(1, int(0.15 * n_groups)) if n_groups >= 3 else 0
    if n_train + n_val >= n_groups and n_groups >= 3:
        n_train = n_groups - 2
        n_val = 1

    train_groups = set(group_ids[:n_train])
    val_groups = set(group_ids[n_train : n_train + n_val])

    train_set: list[dict] = []
    val_set: list[dict] = []
    test_set: list[dict] = []
    for group_id in group_ids:
        if group_id in train_groups:
            train_set.extend(by_group[group_id])
        elif group_id in val_groups:
            val_set.extend(by_group[group_id])
        else:
            test_set.extend(by_group[group_id])

    n = len(records)

    for split_name, split_rows in (("train", train_set), ("val", val_set), ("test", test_set)):
        p = out_path / f"{split_name}.jsonl"
        p.write_text(
            "\n".join(json.dumps(r) for r in split_rows) + ("\n" if split_rows else ""),
            encoding="utf-8",
        )

    return {
        "total": n,
        "train": len(train_set),
        "val": len(val_set),
        "test": len(test_set),
    }


if __name__ == "__main__":
    print(json.dumps(prepare_finetuning_splits(), indent=2))
