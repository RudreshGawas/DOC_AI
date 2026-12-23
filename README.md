# DocuBench AI

**An evaluation-driven document intelligence platform** — from synthetic healthcare administration PDFs and independent ground-truth annotations to hybrid RAG, structured extraction, LiteLLM routing, FastAPI services, Streamlit review UI, and Docker deployment.

> **Disclaimer:** All patient records, referrals, insurance verifications, and prior authorizations in this repository are synthetically generated for engineering evaluation. DocuBench AI is not a clinical diagnosis or treatment tool.

---

## Architecture

Seven decoupled layers ([`docs/architecture.md`](docs/architecture.md)):

1. **Client Interface (`ui/app.py`)** — Streamlit workspace for guided PDF upload, patient-scoped search with page citations, extraction & conflict inspection, evaluation metrics, and retrieval comparisons.
2. **API & Application (`src/api/`)** — FastAPI backend with `X-API-Key` authentication, document-level access control, upload size limits, duplicate detection, and SQL audit logs.
3. **Document Processing (`src/ingestion/`, `src/preprocessing/`, `src/chunking/`)** — PyMuPDF page-preserving parser with OCR fallback, rule/LLM classifier, SHA-256 + content deduplication, and Config A/B/C chunking.
4. **Retrieval & Reranking (`src/embeddings/`, `src/retrieval/`, `src/reranking/`)** — `BM25Okapi`, ChromaDB dense vector search (`BAAI/bge-small-en-v1.5` with local fallback), Hybrid Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, metadata filtering, and LangChain `BaseRetriever` wrapper.
5. **Extraction & Validation (`src/extraction/`, `src/validation/`)** — Regex baseline, Prompt LLM, and Pydantic-constrained Structured LLM extracting 5 required fields (`patient_name`, `date_of_birth`, `insurance_id`, `referring_doctor`, `requested_procedure`) with explicit `present | absent | ambiguous` states, ISO date normalization, page-level evidence verification, and cross-document conflict detection.
6. **LLM Gateway (`src/llm_gateway/`)** — LiteLLM multi-provider routing (`gemini/gemini-2.5-flash` primary, `openai/gpt-4o-mini` fallback), retries, timeouts, and token/latency/cost telemetry.
7. **Evaluation, Fine-Tuning & Deployment (`src/evaluation/`, `src/finetuning/`, `Dockerfile`, `docker-compose.yml`)** — Independent benchmark suite, LoRA/PEFT training & baseline scripts, PostgreSQL/SQLite persistence, Docker Compose, and GitHub Actions CI.

---

## Quickstart

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Generate & Validate Synthetic Dataset

```bash
python -m src.dataset.generator
python -m src.dataset.validator
```

Produces **45 synthetic PDFs** across 3 categories (`referral`, `insurance`, `authorization`) and 7 scenarios (`complete`, `missing_fields`, `conflicting_values`, `different_layouts`, `duplicate`, `ambiguous_text`, `scanned_style`), plus **61 QA pairs** across 6 evaluation categories.

### 3. Run Tests, Linter & Full Benchmark

```bash
pytest -v
ruff check src ui tests
python -m src.evaluation.run_benchmark_cli
```

Fine-tuning data is grouped by patient and explicit duplicate relationships before it is split, so related documents cannot cross train, validation, and test sets. Regenerate the JSONL files with:

```bash
python -c "from src.finetuning.prepare_data import prepare_finetuning_splits; print(prepare_finetuning_splits())"
```

### 4. Launch Backend & Streamlit Dashboard

```bash
# Terminal 1 — FastAPI backend
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Streamlit UI
streamlit run ui/app.py --server.port 8501
```

Or launch the full stack (PostgreSQL + FastAPI + Streamlit) with Docker Compose:

```bash
docker compose up --build -d
```

The PDF upload limit is shared by the backend and Streamlit frontend through `MAX_UPLOAD_SIZE_MB` (default: 25 MB).

---

## Observed Benchmark Results

From [`docs/benchmark_results.json`](docs/benchmark_results.json) (offline deterministic baseline run on 45 synthetic PDFs & 61 QA pairs, `top_k=5`):

| Metric | Result | Notes |
|--------|--------|-------|
| Dataset validation | **45 / 45 valid** | 0 errors, 61 QA pairs |
| Retrieval Recall@5 (`bm25` / `dense` / `hybrid` / `hybrid_rerank`) | **1.0000** | `dense` MRR `0.9917`; others `0.9833` |
| Answer Citation Accuracy | **1.0000** | Across all 4 retrieval modes |
| Answer Abstention Accuracy | **1.0000** | Correctly abstains on missing/unanswerable |
| Answer Token F1 / Faithfulness | **0.9171 / 0.8951** | Deterministic grounded synthesizer |
| Extraction F1 / Precision / Recall | **0.9635 / 1.0000 / 0.9296** | All 15 misses are `scanned_style` docs without Tesseract OCR installed locally |

OCR follow-up: a minimal Linux container with Tesseract 5.5.0 recovered all 15/15 ground-truth fields across the three scanned-style PDFs. This targeted check is separate from the recorded Windows-host benchmark above.

---

## API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `GET` | `/health` | Service status, index size, and provider readiness |
| `POST` | `/documents/bootstrap` | Generate/load the 45-PDF synthetic dataset |
| `POST` | `/documents/upload` | Upload PDF, detect duplicates, parse & index |
| `GET` | `/documents` | List documents (filter by `patient_id`, `document_type`) |
| `GET` | `/documents/{document_id}` | Inspect parsed pages & latest extraction |
| `POST` | `/extract` | Run `regex` / `prompt_llm` / `structured_llm` extraction + validation |
| `GET` | `/conflicts` | List cross-document patient field conflicts |
| `POST` | `/query` | Hybrid RAG Q&A with citations and abstention |
| `POST` | `/evaluate` | Run retrieval, answer, and extraction benchmark (`execution_mode`: `offline` by default; `live` is explicit and may incur provider cost) |
| `GET` | `/evaluation/results` | Retrieve persisted benchmark runs |
| `GET` | `/telemetry` | LiteLLM token, latency, and cost telemetry |

---

## Documentation Index

- [`docs/architecture.md`](docs/architecture.md)
- [`docs/system-requirements-and-theory.md`](docs/system-requirements-and-theory.md)
- [`docs/problem_statement.md`](docs/problem_statement.md)
- [`docs/requirements.md`](docs/requirements.md)
- [`docs/data_dictionary.md`](docs/data_dictionary.md)
- [`docs/evaluation_methodology.md`](docs/evaluation_methodology.md)
- [`docs/retrieval_experiments.md`](docs/retrieval_experiments.md)
- [`docs/model_comparison.md`](docs/model_comparison.md)
- [`docs/deployment.md`](docs/deployment.md)
- [`docs/security_and_privacy.md`](docs/security_and_privacy.md)
- Architecture Decision Records: [`ADR-001`](docs/decisions/ADR-001-chunking-strategy.md), [`ADR-002`](docs/decisions/ADR-002-vector-database.md), [`ADR-003`](docs/decisions/ADR-003-hybrid-retrieval.md), [`ADR-004`](docs/decisions/ADR-004-reranking.md), [`ADR-005`](docs/decisions/ADR-005-model-selection.md)
