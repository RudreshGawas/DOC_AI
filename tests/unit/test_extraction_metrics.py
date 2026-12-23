"""Unit tests for retrieval, answer, and extraction evaluation metrics."""

from __future__ import annotations

from src.evaluation.metrics import (
    citation_accuracy_score,
    compute_extraction_metrics,
    exact_match,
    faithfulness_score,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    token_f1,
)
from src.schemas import (
    DocumentExtractionResult,
    ExtractedField,
    ExtractionFields,
    GroundTruthDocument,
    RetrievedChunk,
)


def test_retrieval_ranking_metrics() -> None:
    retrieved = ["DOC-002", "DOC-001", "DOC-003"]
    relevant = ["DOC-001", "DOC-003"]

    assert recall_at_k(retrieved, relevant, k=3) == 1.0
    assert recall_at_k(retrieved, relevant, k=1) == 0.0
    assert round(precision_at_k(retrieved, relevant, k=3), 4) == round(2 / 3, 4)
    assert reciprocal_rank(retrieved, relevant) == 0.5
    assert 0.0 < ndcg_at_k(retrieved, relevant, k=3) <= 1.0


def test_answer_and_citation_metrics() -> None:
    assert exact_match("INS-73137", "INS-73137") == 1.0
    assert token_f1("Dr. Priya Nair", "Dr. Priya Nair") == 1.0
    chunks = [
        RetrievedChunk(
            chunk_id="C1",
            document_id="DOC-001",
            filename="d1.pdf",
            page_number=1,
            document_type="referral",
            text="Patient Name: Aarav Shah Insurance ID: INS-73137",
            score=1.0,
            retrieval_source="bm25",
        )
    ]
    assert faithfulness_score("INS-73137", chunks) == 1.0
    assert citation_accuracy_score(["DOC-001"], ["DOC-001", "DOC-002"]) == 1.0
    assert citation_accuracy_score(["DOC-999"], ["DOC-001"]) == 0.0


def test_extraction_metrics_calculation() -> None:
    gt = {
        "DOC-001": GroundTruthDocument(
            document_id="DOC-001",
            patient_id="PAT-001",
            document_type="referral",
            scenario="complete",
            filename="d1.pdf",
            fields={
                "patient_name": ExtractedField(state="present", value="Aarav Shah", evidence="Patient Name: Aarav Shah", page_number=1),
                "date_of_birth": ExtractedField(state="present", value="1984-03-14", evidence="Date of Birth: 1984-03-14", page_number=1),
                "insurance_id": ExtractedField(state="absent"),
                "referring_doctor": ExtractedField(state="present", value="Dr. Priya Nair", evidence="Referring Doctor: Dr. Priya Nair", page_number=1),
                "requested_procedure": ExtractedField(state="present", value="MRI Lumbar Spine", evidence="Requested Procedure: MRI Lumbar Spine", page_number=1),
            },
        )
    }
    pred = [
        DocumentExtractionResult(
            document_id="DOC-001",
            patient_id="PAT-001",
            fields=ExtractionFields(
                patient_name=ExtractedField(state="present", value="Aarav Shah", evidence="Patient Name: Aarav Shah", page_number=1),
                date_of_birth=ExtractedField(state="present", value="1984-03-14", evidence="Date of Birth: 1984-03-14", page_number=1),
                insurance_id=ExtractedField(state="absent"),
                referring_doctor=ExtractedField(state="present", value="Dr. Priya Nair", evidence="Referring Doctor: Dr. Priya Nair", page_number=1),
                requested_procedure=ExtractedField(state="present", value="MRI Lumbar Spine", evidence="Requested Procedure: MRI Lumbar Spine", page_number=1),
            ),
        )
    ]
    m = compute_extraction_metrics(pred, gt)
    assert m.overall_f1 == 1.0
    assert m.state_accuracy == 1.0
    assert m.evidence_accuracy == 1.0
