# Security and Privacy Architecture

## Data Governance

1. **Synthetic Data Only:** All patient names, DOBs, insurance IDs, and clinical summaries in `data/` are purely synthetic. No real PHI/PII is stored in this repository.
2. **Evidence Traceability:** Extraction and RAG pipelines never fabricate missing values (`absent` / `ambiguous` states) and verify evidence spans against source PDF pages.

## API Security Controls

- **API Key Authentication (`src/api/security.py`):** Protected endpoints require a valid `X-API-Key` header when `AUTH_ENABLED=true`.
- **Document-Level Access Control:** Non-admin API keys are restricted to documents they own (`owner_key`) or explicitly shared (`public`) records (`403 Forbidden` on unauthorized access).
- **Upload Guardrails:** Enforces `.pdf` extension checks, non-empty payload checks, and configurable `MAX_UPLOAD_SIZE_MB` limits (`413 Request Entity Too Large`).
- **Audit Trail:** Every HTTP request is recorded in the `audit_logs` database table with endpoint, method, redacted actor key prefix, status code, and latency.
- **Secret Management:** API keys (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `API_KEYS`) are loaded from environment variables / `.env` and excluded from Git via `.gitignore`.
