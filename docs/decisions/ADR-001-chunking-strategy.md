# ADR-001: Chunking Strategy

- **Status:** Accepted
- **Context:** Healthcare administration documents vary between single-page structured forms and multi-page clinical referrals. Page-level provenance is mandatory for evidence verification.
- **Decision:** Implement page-boundary-respecting overlapping token chunking with three experimental presets: Config A (`300/50`), Config B (`500/75`, default), and Config C (`800/120`), attaching `document_id`, `filename`, `page_number`, `document_type`, `patient_id`, and `chunk_id` to every chunk.
- **Consequences:** Citations never cross page boundaries ambiguously; Config B balances full-record context with focused retrieval granularity.
