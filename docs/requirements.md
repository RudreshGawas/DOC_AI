# Requirements & Acceptance Criteria

## Simulated Client Scenario

> "We receive multiple PDFs for each patient. We want to automatically extract five important fields, identify inconsistencies and answer questions with source-level evidence. We need to know how reliable the system is before deploying it."

## Functional Requirements

1. **Multi-PDF Ingestion (`src/ingestion/`)**
   - Parse PDF text while preserving exact 1-based page numbers (`pymupdf`).
   - Attempt OCR fallback on image-only pages (`pytesseract` when installed) and track `ocr_pages`.
   - Classify documents into `referral`, `insurance`, `authorization`, or `unknown`.
   - Detect duplicate or near-duplicate uploads via SHA-256 hash and content fingerprinting.

2. **Structured Extraction & Validation (`src/extraction/`, `src/validation/`)**
   - Extract 5 required fields: `patient_name`, `date_of_birth`, `insurance_id`, `referring_doctor`, `requested_procedure`.
   - Represent every field with `state` (`present | absent | ambiguous`), `value`, `evidence`, and `page_number`.
   - Normalize dates to ISO `YYYY-MM-DD`, verify `evidence` exists on `page_number`, and detect cross-document conflicts per `patient_id`.

3. **Hybrid Retrieval & Grounded QA (`src/chunking/`, `src/retrieval/`, `src/reranking/`)**
   - Support BM25, Dense (ChromaDB), Hybrid RRF, and Hybrid + Cross-Encoder Reranking.
   - Support metadata filtering by `patient_id` and `document_type`.
   - Return grounded answers with source citations (`document_id`, `filename`, `page_number`, `chunk_id`, `snippet`) and abstain when evidence is insufficient.

4. **Independent Evaluation (`src/evaluation/`)**
   - Evaluate retrieval (`Recall@K`, `Precision@K`, `MRR`, `nDCG@K`), answer quality (`Exact Match`, `Token F1`, `Faithfulness`, `Answer Relevancy`, `Citation Accuracy`, `Abstention Accuracy`), extraction (`Precision`, `Recall`, `F1`, `State Accuracy`, `Evidence Accuracy`), and operational metrics (`latency_ms`, `tokens`, `cost_usd`).

## Non-Functional Requirements

- **Security:** API key authentication (`X-API-Key`), document-level access control, max upload size limits (`25 MB`).
- **Observability:** Structured JSON logs, SQL audit logs, LiteLLM token/cost telemetry.
- **Portability:** Single-command `docker compose up` deployment with PostgreSQL and persistent volumes.
