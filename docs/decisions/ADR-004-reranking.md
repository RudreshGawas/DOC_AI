# ADR-004: Cross-Encoder Reranking

- **Status:** Accepted
- **Context:** RRF merges rank positions from lexical and dense retrievers but does not evaluate fine-grained query-passage token interactions.
- **Decision:** Apply a two-stage pipeline (`hybrid_rerank`): retrieve top `max(top_k * 3, 15)` RRF candidates and rerank with `cross-encoder/ms-marco-MiniLM-L-6-v2` (with a deterministic lexical-overlap + exact-entity fallback when offline).
- **Consequences:** Improves MRR and nDCG@K at a small latency overhead over raw RRF candidates.
