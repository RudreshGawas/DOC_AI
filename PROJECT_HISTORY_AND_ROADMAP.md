# DocuBench AI: Project History and Roadmap

## 1. Project Overview

DocuBench AI is an evaluation-driven document-intelligence platform for synthetic healthcare administration PDFs. It ingests PDF packets, parses and indexes their pages, extracts five important fields, detects cross-document conflicts, answers questions with page-level citations, and reports benchmark metrics.

The project uses synthetic records and ground-truth annotations only. It is not a clinical diagnosis or treatment system.

## 2. What Has Been Built

### Phase 1: Project foundation and synthetic data

- Added a Python 3.11 project structure with FastAPI, Streamlit, SQLAlchemy, Pydantic settings, Docker, and pytest.
- Built a synthetic dataset generator for referrals, insurance records, and prior-authorizations.
- Generated 45 PDFs for 15 patients and 61 independent QA pairs.
- Added ground-truth JSON for structured extraction and answer evaluation.
- Added data validation so document counts, page counts, fields, duplicates, and QA categories are checked before benchmarking.

**Technologies:** Python, ReportLab, PyMuPDF, Pydantic, pytest.

**Why:** Synthetic data provides a safe, repeatable way to test document layouts and difficult cases without using real patient information.

### Phase 2: PDF ingestion and document processing

- Added page-preserving PDF parsing with 1-based page numbers.
- Added OCR fallback for image-only or low-text pages.
- Added rule-based document classification for referral, insurance, authorization, and unknown types.
- Added SHA-256 and content-based duplicate detection.
- Added text cleaning and page-content metadata.

**Technologies:** PyMuPDF, Pillow, Tesseract/pytesseract fallback, regular expressions.

**Why:** Healthcare PDF packets vary in layout and may contain scanned images. Page preservation is necessary for evidence citations and auditability.

### Phase 3: Chunking, embeddings, and retrieval

- Added page-aware chunking with configurable chunk size and overlap.
- Compared 300/50, 500/75, and 800/120 chunk configurations.
- Added BM25 lexical retrieval.
- Added dense retrieval with `BAAI/bge-small-en-v1.5`.
- Added Reciprocal Rank Fusion for hybrid retrieval.
- Added cross-encoder reranking.
- Added a LangChain `BaseRetriever` compatibility wrapper.
- Added patient/document metadata filtering.

**Technologies:** rank-bm25, ChromaDB, Sentence Transformers, LangChain, Hugging Face models.

**Why:** Lexical retrieval handles exact identifiers while dense retrieval handles semantic phrasing. Hybrid retrieval and reranking combine both strengths and improve ranking robustness.

### Phase 4: Structured extraction and validation

- Added three extraction methods:
  - regex baseline,
  - prompt-LLM extraction,
  - Pydantic-constrained structured extraction.
- Added extraction for `patient_name`, `date_of_birth`, `insurance_id`, `referring_doctor`, and `requested_procedure`.
- Added `present`, `absent`, and `ambiguous` field states.
- Added ISO date normalization.
- Added evidence verification against source page text.
- Added cross-document conflict detection for the same patient.

**Technologies:** Pydantic, LiteLLM, regex, custom validation logic.

**Why:** Structured output makes downstream use and evaluation reliable, while explicit missing/ambiguous states reduce hallucinated values.

### Phase 5: LiteLLM gateway and grounded RAG

- Added a LiteLLM gateway for provider routing.
- Configured Gemini as primary and OpenAI as fallback.
- Added retries, timeout control, and token/latency/cost telemetry.
- Added deterministic offline fallback behavior for CI and credential-free use.
- Added grounded answers with document ID, filename, page number, chunk ID, and snippet citations.
- Added abstention for insufficient evidence.

**Technologies:** LiteLLM, Gemini, OpenAI, httpx.

**Why:** A provider gateway avoids direct vendor lock-in and keeps extraction and RAG behavior consistent. Offline fallback keeps tests and demonstrations usable without API credentials.

### Phase 6: API and persistence

- Added FastAPI endpoints for health checks, bootstrapping, upload, document listing/details, extraction, conflicts, RAG queries, evaluation, persisted results, and telemetry.
- Added API-key authentication and owner/public document access checks.
- Added upload limits and duplicate handling.
- Added SQLAlchemy persistence for documents, extractions, evaluation runs, and audit logs.
- Added SQLite support for local use and PostgreSQL support for Docker deployment.

**Technologies:** FastAPI, SQLAlchemy, SQLite, PostgreSQL, Pydantic.

**Why:** A REST API separates user interfaces from processing logic and allows the same backend to support a UI, tests, automation, and external integrations.

### Phase 7: Streamlit review dashboard

- Built a Streamlit workspace for PDF upload and patient-scoped search.
- Added document inspection, extraction review, conflict review, benchmark charts, and retrieval comparison views.
- Added upload/API configuration and backend health status.
- Added consistent connection and API error feedback.

**Technologies:** Streamlit, httpx, Pandas, Plotly.

**Why:** A review UI makes citations and extraction states visible to operators instead of exposing raw model output alone.

### Phase 8: Independent evaluation suite

- Added retrieval metrics: Recall@K, Precision@K, MRR, nDCG@K, and latency.
- Added answer metrics: exact match, token F1, faithfulness, relevancy, citation accuracy, and abstention accuracy.
- Added extraction metrics: precision, recall, F1, state accuracy, and evidence accuracy.
- Added slice-aware failure reporting.
- Added JSON benchmark output and CLI execution.

**Technologies:** Pandas, NumPy, scikit-learn, custom metrics.

**Why:** A system is not complete merely because it returns an answer. Independent metrics reveal retrieval, grounding, abstention, extraction, and difficult-slice failures.

### Phase 9: Fine-tuning and classification baselines

- Added patient/group-aware JSONL train, validation, and test splits.
- Added rule-based and TF-IDF/LinearSVC classification baselines.
- Added PEFT LoRA training code behind optional ML dependencies.
- Added benchmark integration for classification and LoRA experiment reporting.

**Technologies:** scikit-learn, Transformers, Datasets, Accelerate, PEFT, PyTorch.

**Why:** Classification baselines determine whether an expensive fine-tuned model is necessary. LoRA remains available for noisy layouts or compact local deployment.

### Phase 10: Deployment and automation

- Added a Python 3.11 Docker image with Tesseract OCR support.
- Added Docker Compose services for PostgreSQL, FastAPI, and Streamlit.
- Added persistent volumes for PostgreSQL, ChromaDB, and uploads.
- Added health checks and backend/frontend configuration.
- Added GitHub Actions CI for dependencies, Ruff, dataset validation, tests, and Docker build.

**Technologies:** Docker, Docker Compose, PostgreSQL, GitHub Actions.

**Why:** Containerization and CI make setup, verification, and deployment repeatable.

## 3. Architecture Decision Summary

| Decision | Choice | Reason |
|---|---|---|
| PDF parsing | PyMuPDF | Page preservation and fast text extraction |
| Vector store | ChromaDB | Persistent local-first vector storage and metadata filtering |
| Retrieval | BM25 + dense embeddings + RRF | Exact and semantic retrieval complement each other |
| Reranking | Cross-encoder with fallback | Reorders top candidates for stronger relevance |
| Embeddings | BGE-small-en-v1.5 | Small, capable local embedding model |
| LLM routing | LiteLLM with Gemini/OpenAI | Vendor abstraction and fallback behavior |
| API | FastAPI | Typed REST interface with fast local development |
| UI | Streamlit | Rapid operator dashboard and evidence review |
| Database | SQLite local / PostgreSQL container | Simple local setup and durable deployed storage |
| Deployment | Docker Compose | Reproducible multi-service setup |

## 4. Benchmark Results

The recorded deterministic offline baseline contains 45 PDFs and 61 QA pairs.

| Area | Result |
|---|---|
| Dataset validation | 45 / 45 documents valid; 61 QA pairs |
| Retrieval Recall@5 | 1.0000 for BM25, dense, hybrid RRF, and hybrid rerank |
| Dense MRR@5 | 0.9917, slightly above the other modes |
| Citation accuracy | 1.0000 |
| Abstention accuracy | 1.0000 |
| Answer token F1 | 0.9171 |
| Answer faithfulness | 0.8951 |
| Extraction F1 | 0.9635 |
| Extraction precision | 1.0000 |
| Extraction recall | 0.9296 |
| State accuracy | 0.9333 |
| Evidence accuracy | 0.9296 |

All 15 extraction misses occurred in the 3 scanned-style documents. The misses corresponded to 5-field extraction slots in each scanned document. The local recorded run did not have Tesseract available at test time, while the Docker image installs it.

The 300/50, 500/75, and 800/120 chunk configurations all produced 48 page-aligned chunks on this synthetic dataset, so they did not create a meaningful ranking difference. Their benefit should be remeasured using multi-page documents.

## 5. Known Gaps and Risks

- The host environment is not yet consistently provisioned for all Python dependencies. The first test run could not collect because `pymupdf` and `rank_bm25` were missing.
- A full `pip install -r requirements.txt` attempt on this Windows host currently stops at dependency resolution for ChromaDB/ONNX Runtime. The project should add an environment-specific dependency pin or setup guide before relying on host setup; Docker remains the reproducible target.
- OCR availability and extraction are verified in a minimal Linux container with Tesseract 5.5.0. The Windows host still lacks the Tesseract executable, so its local benchmark retains the no-OCR baseline.
- The benchmark is primarily a deterministic offline benchmark; live Gemini/OpenAI provider metrics are not yet the baseline result.
- The classification baselines already reach 1.0000 on the small synthetic test split, so LoRA should not be run by default.
- Chunking presets need larger, longer, and noisier documents to provide a meaningful comparison.
- API conflict listing and RAG endpoints should receive stricter owner/patient scoping review.
- Upload cleanup and duplicate handling should be hardened for repeated filenames and failed parsing.
- Live telemetry and RAGAS/LangFuse integrations should be tested as optional monitored deployments, not assumed available.
- Production authentication should use secret/configuration management rather than default development API keys.

## 6. Recommended Next Implementation

**Priority 1: OCR hardening and scanned-document closure**

**Status:** Core OCR diagnostics and document/page status fields are implemented. Tesseract availability is reported through `/health`, and low-text pages distinguish unavailable, failed, and successful OCR attempts. A Docker validation with Tesseract 5.5.0 successfully extracted all 15/15 fields across `DOC-043`–`DOC-045`. Installing Tesseract on Windows remains optional for local parity; the recorded host benchmark intentionally still reflects OCR-unavailable behavior.

Implement and verify OCR as a first-class, measured processing stage:

1. Add an explicit OCR availability check that reports Tesseract executable status and version.
2. Include OCR processing diagnostics in ingestion output and `/health`.
3. Improve `_try_ocr_page()` so OCR success/failure is distinguishable from an attempted page.
4. Add preprocessing for scan resolution, grayscale, deskew, and noise where useful.
5. Add Windows setup instructions and automated Docker OCR coverage.
6. Add unit/integration tests with `DOC-043`, `DOC-044`, and `DOC-045`.
7. Rerun extraction and benchmark metrics.

**Acceptance target:** Scanned-style field recall rises above the recorded offline baseline, with an extraction failure report that remains explicit instead of silently producing absent values.

**Priority 2: Live-provider benchmark**

**Status:** Implemented as an opt-in evaluation mode. Offline remains the default; live mode requires credentials, refuses offline-shaped success on provider failure, and persists per-model call, fallback, error, latency, token, and cost metrics. The UI exposes the mode and warns that provider usage may incur cost. A real credentialed benchmark has not yet been run.

1. Configure a provider key locally without committing it.
2. Run `/evaluate` or the UI in `live` mode with `structured_llm` extraction.
3. Inspect the persisted `provider_metrics` and compare against an offline run.
4. Optionally compare `regex`, `prompt_llm`, and `structured_llm` as separate evaluation runs.

**Priority 3: End-to-end product hardening**

1. Add document deletion and re-indexing lifecycle endpoints.
2. Fix and test filename/duplicate edge cases.
3. Tighten patient and document authorization across every RAG and conflict operation.
4. Add a small test environment matrix for Python dependencies and Tesseract.
5. Replace defaults for deployment secrets and require external secrets in production.

**Priority 4: LoRA only when justified**

Run LoRA PEFT training only after the project has a materially harder and larger template dataset or a target compact local deployment. The current 1.0000 rule/TF-IDF baseline does not justify LoRA as the default model.
