# System Requirements, Connections, and Theory

This document explains the runtime and optional dependencies used by DocuBench AI, why each group is present, and how the main components connect. The project is an engineering and evaluation platform for synthetic healthcare-administration documents; it is not a clinical decision system.

## 1. Runtime requirements

The installable runtime set is listed in [`requirements.txt`](../requirements.txt). The project targets Python 3.11 or newer, as declared in [`pyproject.toml`](../pyproject.toml).

| Requirement | Why it is used |
|---|---|
| `pydantic`, `pydantic-settings`, `python-dotenv` | Define and validate API/data models and load typed application settings from environment variables or `.env`. Central settings are in `src/config.py`. |
| `pymupdf`, `pypdf` | Read PDF pages and metadata, preserve source page numbers, and support PDF handling and validation. PyMuPDF is the primary text-extraction path. |
| `reportlab`, `pillow` | Generate synthetic PDF fixtures and create or manipulate images used by document-generation and OCR tests. |
| `fastapi`, `uvicorn[standard]`, `python-multipart`, `httpx` | Build and serve the asynchronous HTTP API, accept multipart PDF uploads, and support HTTP clients and API testing. |
| `sqlalchemy`, `psycopg2-binary` | Persist application records through an ORM, using SQLite for local development and PostgreSQL in Compose deployments. |
| `chromadb` | Persist dense text embeddings and perform semantic nearest-neighbor retrieval. |
| `rank-bm25` | Find lexical matches, especially exact identifiers and names that embedding similarity may underweight. |
| `langchain`, `langchain-core`, `langchain-community`, `langchain-huggingface` | Provide retrieval interfaces and integration points for retrievers and local Hugging Face embedding models. |
| `sentence-transformers` | Load local sentence-embedding and cross-encoder models for dense retrieval and candidate reranking. |
| `litellm` | Route extraction and answer-generation calls through one interface to configured LLM providers, with consistent provider handling and telemetry. |
| `pandas`, `numpy`, `scikit-learn` | Organize benchmark results and perform numerical and metric calculations for evaluation and analysis. |
| `streamlit`, `plotly` | Provide the review and experiment dashboard, including interactive charts. |
| `nbformat` | Read and validate notebook files used for data, retrieval, model-comparison, and fine-tuning experiments. |
| `pytest`, `pytest-asyncio` | Run unit and asynchronous integration tests. |
| `ruff` | Lint and check Python imports/style using the repository's configured rules. |

### Optional / advanced ML requirements

[`requirements-ml.txt`](../requirements-ml.txt) contains dependencies that are not needed for the standard API/UI installation:

| Requirement | Why it is optional |
|---|---|
| `torch`, `transformers` | Provide tensor and pretrained-model infrastructure for local model experiments. |
| `peft`, `accelerate`, `datasets` | Support parameter-efficient LoRA fine-tuning, training execution, and dataset loading. These are experiment dependencies, not required for ordinary inference through the configured LLM gateway. |
| `ragas` | Enables optional RAG evaluation metrics that use an LLM-based evaluator. |
| `pytesseract` | Enables OCR fallback for scanned/image-only PDF pages. It also requires the Tesseract executable to be installed separately; Docker installs it, while Windows users can configure `TESSERACT_CMD`. If OCR is unavailable, the system reports that condition rather than inventing extracted text. |

## 2. External services and local infrastructure

| Component | Role and connection |
|---|---|
| Gemini and OpenAI APIs | Optional remote LLM providers configured through LiteLLM. Gemini is the configured primary model and OpenAI the fallback. Provider credentials are supplied at runtime through environment variables, never as a requirement to use deterministic offline tests. |
| Hugging Face model files | Sentence-transformer embedding and reranking weights are loaded locally when available. The project can use deterministic fallback behavior where configured for offline operation. |
| SQLite | Default local relational database at `data/docubench.db`; SQLAlchemy manages application persistence. |
| PostgreSQL 16 | Compose relational database for the multi-container deployment. The backend connects to it using `DATABASE_URL`; the database volume preserves records across container restarts. |
| ChromaDB | Local persistent vector collection, configured by `CHROMA_PERSIST_DIR`. In Compose, a named volume keeps embeddings outside the disposable container. |
| Tesseract OCR | Optional native executable invoked by the OCR integration to recognize text from scanned page images. |
| Docker Compose | Starts PostgreSQL, the FastAPI backend, and Streamlit; service health checks and dependency ordering determine when the application services start. |
| GitHub Actions | Runs the repository's automated CI checks as configured in `.github/workflows/ci.yml`. |

Secrets such as provider keys, production API keys, and database passwords belong in a local `.env`, deployment secret store, or protected environment—not in source control. `.env.example` is a configuration template; replace its development-only values before deploying.

## 3. How the system is connected

The web dashboard sends requests to FastAPI. The API layer applies authentication, upload limits, ownership checks, and audit logging before coordinating document processing and persistence.

```mermaid
flowchart TD
    User["User"] --> UI["Streamlit dashboard"]
    UI -->|"HTTP + X-API-Key"| API["FastAPI application"]
    API --> Auth["Authentication / access checks / audit"]
    Auth --> Ingest["PDF ingestion"]
    Ingest --> Parse["PyMuPDF text + optional Tesseract OCR"]
    Parse --> Classify["Document classification and deduplication"]
    Classify --> Extract["Field extraction"]
    Extract --> Validate["Pydantic schema, evidence, and conflict validation"]
    Validate --> SQL["SQLAlchemy: SQLite or PostgreSQL"]
    Parse --> Chunk["Page-aware chunking"]
    Chunk --> Embed["Sentence-transformer embeddings"]
    Embed --> Vector["ChromaDB"]
    Chunk --> Lexical["BM25 index"]
    Question["User question"] --> API
    Vector --> Fusion["Hybrid retrieval + RRF"]
    Lexical --> Fusion
    Fusion --> Rerank["Optional cross-encoder reranker"]
    Rerank --> Gateway["LiteLLM gateway"]
    Gateway --> Providers["Configured LLM provider or offline fallback"]
    Providers --> Answer["Grounded response with source citations"]
    Answer --> API
    API --> UI
    API --> Eval["Evaluation and telemetry"]
    SQL --> Eval
```

In the Docker deployment, the frontend reaches the backend at the Compose service address `http://backend:8000`; the backend reaches PostgreSQL at the `postgres` service name. The host can access the published service ports, while named volumes store database, vector-index, and upload data independently of container lifetimes. Local development uses a localhost backend URL and SQLite by default.

### Document and question paths

1. **Upload:** The UI sends a PDF to the API. The API validates the request and applies authentication and size limits.
2. **Read and prepare:** Ingestion extracts text with page numbers, optionally OCRs image-only pages, classifies document type, and checks for duplicates. Text is split into page-aware chunks with metadata such as patient, document, page, and chunk identifiers.
3. **Extract and validate:** Extraction methods produce the configured fields. Pydantic schemas validate output shape; evidence checks ensure a stated value can be traced to source text, and cross-document validation identifies conflicting values.
4. **Persist and index:** Relational entities and audit/evaluation records are stored in SQLite or PostgreSQL. Embeddings and retrieval metadata are persisted in ChromaDB; lexical search is prepared for BM25.
5. **Ask:** A question can be filtered by patient or document type. Dense and lexical retrievers produce candidates, rank fusion combines them, and optional reranking refines their order. The LLM gateway generates an answer from the retrieved evidence; citations point back to the source document and page. When evidence is insufficient, the desired behavior is to abstain rather than guess.
6. **Measure:** The evaluation layer compares retrieval, extraction, and answer output with independent ground truth and records quality and operational measurements.

## 4. Core theory and design rationale

### PDF extraction and OCR

Text-based PDFs contain machine-readable text, which can be extracted directly. Scanned PDFs may contain only page images; OCR estimates text from pixels and may introduce recognition errors. Keeping OCR optional makes ordinary text extraction lighter and allows the system to report when OCR is unavailable. Page provenance is retained so users can verify a field or answer against its source.

### Structured extraction and evidence validation

The system treats extraction as constrained information capture rather than free-form summarization. Each field can be `present`, `absent`, or `ambiguous`, with an optional value and source evidence. Explicit states distinguish “not found” from “unclear,” while schema validation catches malformed outputs. Evidence verification and conflict detection reduce unsupported or silently inconsistent results; they do not prove that the source document itself is correct.

### Chunking and dense retrieval

Long documents are split into smaller, overlapping text chunks so a retrieval step can select only the relevant context. Page-aware metadata supports citations and patient/document filtering. A sentence-transformer maps text and questions to vectors; vector similarity retrieves passages with related meaning even when they do not share exact wording. Chunk size and overlap trade off context preservation against index size and irrelevant neighboring text.

### BM25, hybrid search, and Reciprocal Rank Fusion

BM25 is a sparse lexical ranking method based on term occurrence and term rarity. It is effective for exact tokens such as document IDs, insurance identifiers, and names, but it may miss paraphrases. Dense retrieval captures semantic similarity but can be less dependable on uncommon identifiers. Hybrid search combines these complementary candidate lists.

Reciprocal Rank Fusion (RRF) combines rank positions rather than raw scores. For a document \(d\), its fused score is:

```text
RRF(d) = sum over retrievers r of 1 / (k + rank_r(d))
```

The configured constant is `k = 60`. This makes a high-ranked item from either retriever useful without requiring the lexical and vector scores to share a scale.

### Cross-encoder reranking

Initial retrievers are optimized for candidate recall and efficiency. A cross-encoder jointly scores each question/passage pair, allowing finer interaction between query and passage wording. It is used after hybrid retrieval on a smaller candidate set: this two-stage design limits expensive scoring to likely candidates. Reranking can improve ordering but adds latency and does not guarantee factual correctness.

### Grounded answer generation and abstention

Retrieval-Augmented Generation (RAG) supplies relevant passages to a language model at answer time instead of relying only on model parameters. The model's answer is tied to retrieved passages and citations for verification. Patient/document filters narrow the search scope. An abstention path is important because a fluent response is not evidence that the underlying information was present.

### LLM gateway and offline fallback

LiteLLM centralizes provider selection so model routing, timeouts, retries, and token/cost tracking do not have to be implemented separately in extraction and Q&A. A primary/fallback configuration improves resilience when a provider is unavailable. Deterministic offline paths support credential-free development and reproducible tests; they are not equivalent to a live generative model.

### Evaluation theory

The project separates retrieval, extraction, answer quality, and operational measurements because success in one stage does not imply success in another:

- **Recall@K / Precision@K** measure how many relevant passages are retrieved and how much of the returned set is relevant.
- **MRR / nDCG@K** measure ranking quality, rewarding relevant passages that appear earlier and, for nDCG, graded relevance.
- **Extraction precision / recall / F1 and state/evidence accuracy** compare field values and explicit field states with independent annotations.
- **Citation, faithfulness, and abstention measures** check grounding and whether the system declines unsupported questions.
- **Latency, token use, and estimated cost** measure operational trade-offs alongside answer quality.

Ground truth is maintained independently of generated model responses so benchmark metrics compare system output against reference labels rather than against its own predictions. Synthetic fixtures make repeatable evaluation possible but do not establish clinical readiness or performance on real-world records.

## 5. Configuration and further documentation

Application defaults and environment-variable names are centralized in `src/config.py`; deployment wiring is described in [`deployment.md`](deployment.md), API/data behavior in [`requirements.md`](requirements.md), and security assumptions in [`security_and_privacy.md`](security_and_privacy.md). Architecture decisions for chunking, vector storage, hybrid retrieval, reranking, and model routing are recorded in `docs/decisions/`.

Important settings include `DATABASE_URL`, `CHROMA_PERSIST_DIR`, `UPLOAD_DIR`, `BACKEND_URL`, `BACKEND_API_KEY`, `MAX_UPLOAD_SIZE_MB`, model/provider names, chunking values, `RETRIEVAL_TOP_K`, and `RRF_K`. Keep runtime-specific secrets and data paths outside committed source when deploying.
