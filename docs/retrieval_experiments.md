# Retrieval & Chunking Experiments

Source: [`docs/benchmark_results.json`](benchmark_results.json) (`EVAL-447B124E`, `top_k=5`, 61 QA benchmark pairs across 45 synthetic PDFs, running with deterministic local embeddings & lexical-overlap reranker fallback).

## 1. Retrieval Architecture Comparison (Config B: 500 tokens / 75 overlap)

| Mode | Recall@5 | Precision@5 | MRR | nDCG@5 | Avg Retrieval Latency |
|------|----------|-------------|-----|--------|-----------------------|
| `bm25` | 1.0000 | 0.9000 | 0.9833 | 0.9871 | 0.15 ms |
| `dense` | 1.0000 | 0.9000 | 0.9917 | 0.9895 | 0.68 ms |
| `hybrid` (RRF) | 1.0000 | 0.9000 | 0.9833 | 0.9871 | 0.91 ms |
| `hybrid_rerank` | 1.0000 | 0.9000 | 0.9833 | 0.9871 | 1.00 ms |

## 2. Answer Quality Across Modes

| Mode | Exact Match | Token F1 | Faithfulness | Answer Relevancy | Citation Accuracy | Abstention Accuracy |
|------|-------------|----------|--------------|------------------|-------------------|---------------------|
| `bm25` | 0.7049 | 0.9171 | 0.8951 | 0.8734 | 1.0000 | 1.0000 |
| `dense` | 0.7049 | 0.9171 | 0.8951 | 0.8734 | 1.0000 | 1.0000 |
| `hybrid` | 0.7049 | 0.9171 | 0.8951 | 0.8734 | 1.0000 | 1.0000 |
| `hybrid_rerank` | 0.7049 | 0.9171 | 0.8951 | 0.8734 | 1.0000 | 1.0000 |

## 3. Chunking Preset Comparison (`hybrid_rerank`, `top_k=5`)

| Preset | Chunk Size | Overlap | Total Chunks | Recall@5 | MRR | nDCG@5 |
|--------|------------|---------|--------------|----------|-----|--------|
| A | 300 | 50 | 48 | 1.0000 | 0.9833 | 0.9871 |
| B | 500 | 75 | 48 | 1.0000 | 0.9833 | 0.9871 |
| C | 800 | 120 | 48 | 1.0000 | 0.9833 | 0.9871 |

**Key Observation:** Because synthetic healthcare forms are 1–2 pages (~120–250 words per page), all three presets produce 48 page-aligned chunks; multi-page narrative documents in production will diverge more strongly between Config A and Config C.
