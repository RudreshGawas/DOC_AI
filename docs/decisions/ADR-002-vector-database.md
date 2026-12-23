# ADR-002: Vector Database Selection

- **Status:** Accepted
- **Context:** DocuBench AI requires persistent local vector storage during development, fast in-memory isolation for automated tests, and native metadata filtering (`patient_id`, `document_type`).
- **Decision:** Use **ChromaDB** (`PersistentClient` in production/Docker, `EphemeralClient` in unit/integration tests) with cosine similarity.
- **Consequences:** Zero external SaaS vector DB dependency, clean volume persistence in Docker Compose, and seamless metadata-filtered dense search.
