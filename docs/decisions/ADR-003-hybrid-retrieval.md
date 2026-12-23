# ADR-003: Hybrid Retrieval with Reciprocal Rank Fusion

- **Status:** Accepted
- **Context:** Exact identifier lookups (e.g., `INS-73137`, `DOC-002`, physician names) favor lexical matching (`BM25`), whereas clinical rationale and procedure descriptions favor semantic dense retrieval.
- **Decision:** Combine `BM25Okapi` (`rank-bm25`) and ChromaDB dense retrieval via **Reciprocal Rank Fusion (RRF)** with `k = 60`.
- **Consequences:** Captures both exact alphanumeric tokens and semantic paraphrases without fragile score-scale normalization.
