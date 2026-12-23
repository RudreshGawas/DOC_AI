# System Architecture — DocuBench AI

DocuBench AI is structured across seven decoupled layers:

| Layer | Responsibility | Key Modules |
|-------|---------------|-------------|
| 1. Client Interface | Upload, extraction review, grounded QA, evaluation & experiment charts | `ui/app.py` (Streamlit) |
| 2. API & Application | REST endpoints, API-key auth, RBAC/owner checks, audit logging | `src/api/main.py`, `src/api/service.py`, `src/api/security.py` |
| 3. Document Processing | PyMuPDF parsing, OCR fallback, rule/LLM classification, duplicate detection, chunking | `src/ingestion/`, `src/preprocessing/`, `src/chunking/` |
| 4A. Retrieval | BM25 (`rank-bm25`), Dense (`ChromaDB`), RRF fusion, Cross-Encoder reranking, LangChain retriever | `src/embeddings/`, `src/retrieval/`, `src/reranking/` |
| 4B. Extraction & Validation | Regex baseline, Prompt LLM, Structured Pydantic LLM, date normalization, evidence verification, conflict detection | `src/extraction/`, `src/validation/` |
| 5. LLM Gateway | LiteLLM multi-provider routing (`Gemini` primary, `OpenAI` fallback), retries, timeouts, cost/token tracking | `src/llm_gateway/` |
| 6. Evaluation & Fine-Tuning | Independent ground-truth benchmarks, retrieval/answer/extraction metrics, failure analysis, LoRA/PEFT pipeline | `src/evaluation/`, `src/finetuning/` |
| 7. Persistence & Deployment | SQLAlchemy (PostgreSQL / SQLite), persistent ChromaDB, Docker Compose, GitHub Actions CI | `src/db/`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` |

## Data Flow

```mermaid
flowchart LR
    PDF["PDF Upload"] --> Parse["PyMuPDF + OCR Fallback"]
    Parse --> Classify["Document Classifier"]
    Parse --> Chunk["Page-Preserving Chunker"]
    Classify --> Extract["Structured Extraction (Pydantic)"]
    Extract --> Validate["Evidence & Conflict Validator"]
    Chunk --> Embed["BGE Embeddings -> ChromaDB"]
    Chunk --> BM25["BM25 Index"]
    Query["User Question"] --> Hybrid["Hybrid RRF Retrieval"]
    Embed --> Hybrid
    BM25 --> Hybrid
    Hybrid --> Rerank["Cross-Encoder Reranker"]
    Rerank --> Gateway["LiteLLM Gateway"]
    Gateway --> Answer["Grounded Answer + Citations"]
```
