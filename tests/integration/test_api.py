"""Integration tests for FastAPI backend endpoints, authentication, extraction, RAG, and evaluation."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import Settings
from src.dataset.generator import generate_synthetic_dataset


def test_full_api_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    data_dir = tmp_path / "data"
    generate_synthetic_dataset(data_dir)

    settings = Settings(
        auth_enabled=True,
        api_keys="test-user-key,test-admin-key",
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        chroma_persist_dir=tmp_path / "chroma",
        upload_dir=tmp_path / "uploads",
        data_dir=data_dir,
        gemini_api_key="",
        openai_api_key="",
        allow_offline_llm_fallback=True,
        allow_offline_model_fallback=True,
    )
    app = create_app(
        settings=settings,
        prefer_local_models=True,
        in_memory_chroma=True,
    )
    client = TestClient(app)
    headers = {"X-API-Key": "test-admin-key"}

    # 1. Health check (public)
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # 2. Auth check on protected endpoint
    unauth = client.get("/documents")
    assert unauth.status_code == 401

    unavailable_live = client.post(
        "/evaluate",
        headers=headers,
        json={"execution_mode": "live"},
    )
    assert unavailable_live.status_code == 503

    # 3. Upload a PDF
    sample_pdf = next((data_dir / "pdfs").glob("DOC-001_*.pdf"))
    with sample_pdf.open("rb") as f:
        upl = client.post(
            "/documents/upload",
            headers=headers,
            files={"file": (sample_pdf.name, f, "application/pdf")},
            data={"document_id": "DOC-UPL-001", "patient_id": "PAT-001"},
        )
    assert upl.status_code == 200
    assert upl.json()["document"]["document_id"] == "DOC-UPL-001"
    assert upl.json()["chunks_indexed"] >= 1

    # 4. Duplicate upload detection
    with sample_pdf.open("rb") as f:
        dup_upl = client.post(
            "/documents/upload",
            headers=headers,
            files={"file": ("dup_copy.pdf", f, "application/pdf")},
            data={"document_id": "DOC-UPL-002", "patient_id": "PAT-001"},
        )
    assert dup_upl.status_code == 200
    assert dup_upl.json()["document"]["is_duplicate"] is True
    assert dup_upl.json()["document"]["duplicate_of"] == "DOC-UPL-001"

    # 5. Extract & validate
    ext = client.post(
        "/extract",
        headers=headers,
        json={"document_id": "DOC-UPL-001", "method": "structured_llm"},
    )
    assert ext.status_code == 200
    assert ext.json()["extraction"]["fields"]["patient_name"]["value"] == "Aarav Shah"
    assert ext.json()["validation"]["is_valid"] is True

    # 6. Query RAG
    q = client.post(
        "/query",
        headers=headers,
        json={
            "question": "What is Aarav Shah's insurance ID?",
            "retrieval_mode": "hybrid_rerank",
            "top_k": 3,
        },
    )
    assert q.status_code == 200
    assert "INS-73137" in q.json()["answer"]
    assert len(q.json()["citations"]) >= 1

    # 7. Bootstrap full synthetic dataset & detect cross-doc conflicts
    boot = client.post("/documents/bootstrap", headers=headers)
    assert boot.status_code == 200
    assert boot.json()["documents_ingested"] == 45

    conflicts = client.get("/conflicts", headers=headers)
    assert conflicts.status_code == 200
    assert conflicts.json()["count"] >= 2

    # 8. Evaluate
    ev = client.post(
        "/evaluate",
        headers=headers,
        json={
            "retrieval_modes": ["bm25", "hybrid_rerank"],
            "top_k": 5,
            "max_questions": 15,
            "run_extraction_eval": True,
            "extraction_method": "structured_llm",
        },
    )
    assert ev.status_code == 200
    body = ev.json()
    assert body["execution_mode"] == "offline"
    assert body["provider_metrics"]["execution_mode"] == "offline"
    assert body["provider_metrics"]["total_cost_usd"] == 0.0
    assert len(body["retrieval_metrics"]) == 2
    assert body["extraction_metrics"]["overall_f1"] > 0.85

    hist = client.get("/evaluation/results", headers=headers)
    assert hist.status_code == 200
    assert hist.json()["count"] >= 1
