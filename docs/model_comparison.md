# Extraction, Gateway & Fine-Tuning Model Comparison

Source: [`docs/benchmark_results.json`](benchmark_results.json).

## 1. Extraction Baseline Comparison (45 Synthetic PDFs)

| Method | Precision | Recall | Overall F1 | State Accuracy | Evidence Accuracy |
|--------|-----------|--------|------------|----------------|-------------------|
| `regex` | 1.0000 | 0.9296 | 0.9635 | 0.9333 | 0.9296 |
| `prompt_llm` (offline fallback) | 1.0000 | 0.9296 | 0.9635 | 0.9333 | 0.9296 |
| `structured_llm` (offline fallback) | 1.0000 | 0.9296 | 0.9635 | 0.9333 | 0.9296 |

### Failure Analysis (15 / 225 field slots)

All 15 extraction misses occurred on the **3 `scanned_style` image-only PDFs** (`DOC-043`, `DOC-044`, `DOC-045`) because `tesseract` OCR is not installed in the local test environment. Importantly, the pipeline reported `state="absent"` with `precision=1.0000` instead of hallucinating values. Installing `tesseract-ocr` (included in `Dockerfile`) enables OCR extraction on scanned pages.

### OCR Follow-up (2026-12-12)

Validated the three scanned PDFs in a minimal Linux container with Tesseract 5.5.0. OCR completed successfully and the regex extractor matched all five ground-truth fields in each document (**15/15 fields**). This was a targeted OCR check; the recorded offline benchmark above remains the Windows-host run without Tesseract and was not overwritten.

## 2. Phase 9 Fine-Tuning & Classification Baseline Comparison

Stratified splits (`data/finetuning/`): `27` train / `6` val / `9` test (`42` text-selectable PDFs).

| Model / Strategy | Test Accuracy | Macro F1 |
|------------------|---------------|----------|
| Rule-based classifier (`classify_document_rules`) | 1.0000 | 1.0000 |
| Supervised TF-IDF (`min_df=3, max_df=0.85`) + `LinearSVC` | 1.0000 | 1.0000 |

**Engineering Conclusion:** On structured administrative headers, rule-based and TF-IDF baselines already reach 1.0000 accuracy on the clean test split. Full PEFT LoRA fine-tuning (`src/finetuning/lora_experiment.py --train-lora`) is reserved for compact local deployment or noisy unseen document templates where prompting and rules degrade.

## 3. LiteLLM Gateway Configuration

Configured in `src/llm_gateway/gateway.py`:
- **Primary:** `gemini/gemini-2.5-flash`
- **Fallback:** `openai/gpt-4o-mini`
- **Resilience:** exponential backoff retries, request timeout enforcement, token/latency/cost tracking, and deterministic offline fallback when no API keys are provided.
