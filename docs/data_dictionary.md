# Data Dictionary

## Core Document & Chunk Metadata

| Field | Type | Description |
|-------|------|-------------|
| `document_id` | `str` | Unique identifier (`DOC-001`..`DOC-045` or `DOC-UPL-*`) |
| `patient_id` | `str \| None` | Synthetic patient identifier (`PAT-001`..`PAT-015`) |
| `document_type` | `Literal` | `referral`, `insurance`, `authorization`, `unknown` |
| `scenario` | `Literal` | `complete`, `missing_fields`, `conflicting_values`, `different_layouts`, `duplicate`, `ambiguous_text`, `scanned_style` |
| `file_hash` | `str` | SHA-256 digest of uploaded PDF bytes |
| `page_number` | `int` | 1-based source PDF page index |
| `chunk_id` | `str` | Deterministic chunk ID (`CHUNK-{doc_id}-{page:02d}-{idx:02d}`) |

## Extracted Fields (`ExtractionFields`)

| Field | Expected Format / Meaning |
|-------|--------------------------|
| `patient_name` | Full name of patient |
| `date_of_birth` | Date of birth (normalized to `YYYY-MM-DD`) |
| `insurance_id` | Member insurance identifier (e.g. `INS-73137`) |
| `referring_doctor` | Ordering/referring physician name |
| `requested_procedure` | Requested imaging, diagnostic, or surgical procedure |

Each field uses `ExtractedField`:
- `state`: `"present" | "absent" | "ambiguous"`
- `value`: `str | None` (`null` when `absent` or `ambiguous`)
- `evidence`: verbatim source snippet from the document
- `page_number`: 1-based page number where evidence appears
- `confidence`: float in `[0.0, 1.0]`
