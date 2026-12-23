# ADR-005: LLM Gateway and Model Selection

- **Status:** Accepted
- **Context:** Production document pipelines must avoid vendor lock-in, handle rate limits/timeouts gracefully, and track token cost and latency per request.
- **Decision:** Route all LLM calls through **LiteLLM** (`src/llm_gateway/gateway.py`) with `gemini/gemini-2.5-flash` as primary provider, `openai/gpt-4o-mini` as automatic fallback, exponential backoff retries, and a deterministic offline grounded fallback for credential-free CI/testing.
- **Consequences:** Switching providers requires only configuration changes in `.env`, with unified telemetry across extraction and RAG endpoints.
