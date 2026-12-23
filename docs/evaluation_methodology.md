# Evaluation Methodology

## Core Principles

1. **Independent Ground Truth:** All ground-truth JSON annotations (`data/ground_truth/DOC-*.json`) and QA pairs (`data/ground_truth/qa_benchmark.json`) are generated directly from generator source seeds — never from LLM predictions.
2. **Slice-Aware Reporting:** Metrics explicitly include difficult slices (`missing_fields`, `conflicting_values`, `different_layouts`, `ambiguous_text`, `scanned_style`, and `unanswerable`).
3. **Zero Silent Hallucination:** Missing/ambiguous fields must abstain (`state="absent"` or `"ambiguous"`), and cited evidence is verified against source page text.
4. **Separate Execution Modes:** Offline deterministic runs and credentialed live-provider runs are labeled separately. Live evaluation is opt-in and does not silently substitute offline answers when provider calls fail.

## Provider Benchmarking

`POST /evaluate` accepts `execution_mode`:

- `offline` (default): forces the evaluation gateway to avoid provider calls and uses the deterministic retrieval/answer and extraction fallbacks.
- `live`: sends only the repository's synthetic benchmark documents and questions to the configured LLM provider. The primary provider is attempted first and the configured fallback is measured separately. If no provider credentials are available, the API returns `503`; if all live attempts fail, the benchmark errors rather than recording an offline result as live.

Each persisted evaluation summary includes `execution_mode` and `provider_metrics`: completed calls, failed provider attempts, fallback calls, token totals, estimated cost, average provider latency, call counts by model, and per-model metrics. Answer metrics continue to report end-to-end query latency separately from provider latency.

Live provider runs can incur usage charges and may vary between runs. Configure credentials through environment variables or `.env`; do not commit keys. The UI defaults to offline and requires selecting Live and starting the run explicitly. No live-provider benchmark result is claimed until run with valid provider credentials.

## Metric Definitions

### Retrieval (`src/evaluation/metrics.py`)
- **Recall@K:** Share of `relevant_document_ids` present in the top-K unique retrieved documents.
- **Precision@K:** Share of top-K retrieved chunks belonging to `relevant_document_ids`.
- **MRR:** Reciprocal rank `1 / rank` of the first relevant document.
- **nDCG@K:** Normalized Discounted Cumulative Gain @ K over unique ranked documents.

### Answer Quality
- **Exact Match:** Case/whitespace-normalized match (or short entity containment).
- **Token F1:** Token-level harmonic mean of precision and recall vs `expected_answer`.
- **Faithfulness:** Fraction of non-stopword answer tokens supported by retrieved chunk text (1.0 on valid abstention).
- **Answer Relevancy:** Alignment between query entities and answer tokens.
- **Citation Accuracy:** Share of cited `document_id`s that belong to `relevant_document_ids`.
- **Abstention Accuracy:** Accuracy of abstaining on `is_answerable=false` (`missing_information`, `unanswerable`) while answering answerable queries.

### Extraction Quality
- **Overall Precision / Recall / F1:** Exact normalized field-value matching across the 5 required fields (`patient_name`, `date_of_birth`, `insurance_id`, `referring_doctor`, `requested_procedure`).
- **State Accuracy:** Agreement on `present | absent | ambiguous` across all 225 field slots (45 documents × 5 fields).
- **Evidence Accuracy:** Fraction of present ground-truth fields where the extracted `evidence` and `page_number` match ground truth.
