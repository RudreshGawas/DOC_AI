"""Three extraction strategies: Regex baseline, Prompt LLM, and Structured Pydantic LLM."""

from __future__ import annotations

import json
import re
import time
from typing import TYPE_CHECKING, Literal

from src.logging_config import get_logger
from src.schemas import (
    REQUIRED_EXTRACTION_FIELDS,
    DocumentExtractionResult,
    ExtractedField,
    ExtractionFields,
    ParsedDocument,
)

if TYPE_CHECKING:
    from src.llm_gateway.gateway import LiteLLMGateway

logger = get_logger("extraction.extractors")

_ABSENT_MARKERS = (
    "[not provided]",
    "[pending verification]",
    "[not listed]",
    "[to be determined]",
    "n/a",
    "none",
    "unknown",
)

_AMBIGUOUS_MARKERS = (
    "unverified",
    "also lists",
    "or alternative",
    "pending specialist review",
    "uncertain",
)

_FIELD_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "patient_name": [
        re.compile(r"Patient Name\s*[:\-]\s*(.+)", re.IGNORECASE),
    ],
    "date_of_birth": [
        re.compile(r"Date of Birth\s*[:\-]\s*(.+)", re.IGNORECASE),
        re.compile(r"DOB\s*[:\-]\s*(.+)", re.IGNORECASE),
    ],
    "insurance_id": [
        re.compile(r"Insurance ID\s*[:\-]\s*(.+)", re.IGNORECASE),
    ],
    "referring_doctor": [
        re.compile(r"Referring Doctor\s*[:\-]\s*(.+)", re.IGNORECASE),
    ],
    "requested_procedure": [
        re.compile(r"Requested Procedure\s*[:\-]\s*(.+)", re.IGNORECASE),
    ],
}

_TABLE_LABEL_MAP: dict[str, str] = {
    "patient name": "patient_name",
    "date of birth": "date_of_birth",
    "insurance id": "insurance_id",
    "referring doctor": "referring_doctor",
    "requested procedure": "requested_procedure",
}


def _classify_raw_value(raw_val: str, raw_line: str) -> ExtractedField | None:
    cleaned = raw_val.strip()
    lower_val = cleaned.lower()
    if not cleaned or any(m in lower_val for m in _ABSENT_MARKERS):
        return ExtractedField(state="absent", value=None, evidence=None, page_number=None, confidence=0.95)
    if any(m in lower_val for m in _AMBIGUOUS_MARKERS):
        return ExtractedField(
            state="ambiguous",
            value=None,
            evidence=raw_line.strip(),
            page_number=None,
            confidence=0.85,
        )
    return ExtractedField(
        state="present",
        value=cleaned,
        evidence=raw_line.strip(),
        page_number=None,
        confidence=0.95,
    )


class RegexExtractor:
    """Deterministic regex & table-line baseline extractor with page-level evidence."""

    def extract(self, doc: ParsedDocument) -> DocumentExtractionResult:
        t0 = time.perf_counter()
        extracted: dict[str, ExtractedField] = {
            f: ExtractedField(state="absent") for f in REQUIRED_EXTRACTION_FIELDS
        }

        for page in doc.pages:
            lines = [ln.strip() for ln in page.text.splitlines() if ln.strip()]
            for idx, line in enumerate(lines):
                # 1. Key: Value regex match
                for field_name, patterns in _FIELD_PATTERNS.items():
                    if extracted[field_name].state != "absent":
                        continue
                    for pat in patterns:
                        m = pat.search(line)
                        if m:
                            res = _classify_raw_value(m.group(1), line)
                            if res is not None:
                                if res.state != "absent":
                                    res.page_number = page.page_number
                                extracted[field_name] = res
                            break

                # 2. Tabular layout where label is on one line and value is on the next line
                lower_line = line.lower()
                if lower_line in _TABLE_LABEL_MAP and idx + 1 < len(lines):
                    field_name = _TABLE_LABEL_MAP[lower_line]
                    if extracted[field_name].state == "absent":
                        next_line = lines[idx + 1]
                        res = _classify_raw_value(next_line, next_line)
                        if res is not None:
                            if res.state != "absent":
                                res.page_number = page.page_number
                            extracted[field_name] = res

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return DocumentExtractionResult(
            document_id=doc.document_id,
            patient_id=doc.patient_id,
            document_type=doc.document_type,
            extractor_method="regex",
            model_used="regex_baseline",
            fields=ExtractionFields(**extracted),
            latency_ms=latency_ms,
        )


def _format_pages_for_prompt(doc: ParsedDocument) -> str:
    parts = []
    for p in doc.pages:
        parts.append(f"--- PAGE {p.page_number} ---\n{p.text}")
    return "\n".join(parts)


class PromptLLMExtractor:
    """Unconstrained prompt-based JSON extraction via LiteLLM (for baseline comparison)."""

    def __init__(self, gateway: LiteLLMGateway | None = None) -> None:
        self._gateway = gateway
        self._fallback = RegexExtractor()

    def extract(self, doc: ParsedDocument, model: str | None = None) -> DocumentExtractionResult:
        t0 = time.perf_counter()
        if self._gateway is None or not self._gateway.has_live_provider(model):
            # Deterministic offline simulation of prompt extraction
            base = self._fallback.extract(doc)
            base.extractor_method = "prompt_llm"
            base.model_used = model or "offline_prompt_sim"
            base.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return base

        prompt = (
            "Extract the following 5 fields from the document pages below: "
            "patient_name, date_of_birth, insurance_id, referring_doctor, requested_procedure.\n"
            "Rules:\n"
            "- Never invent missing fields. If missing or '[Not Provided]'/'[Pending Verification]'/'[Not Listed]'/'[To Be Determined]', set state='absent' and value=null.\n"
            "- If contradictory or unverified within the same field (e.g. 'unverified', 'or alternative'), set state='ambiguous' and value=null.\n"
            "- Include exact verbatim 'evidence' substring and integer 'page_number' for present/ambiguous fields.\n"
            "Return valid JSON mapping each of the 5 field names to {state, value, evidence, page_number}.\n\n"
            f"{_format_pages_for_prompt(doc)}"
        )
        resp = self._gateway.complete(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            temperature=0.0,
            max_tokens=800,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        raw = resp.content.strip().strip("`").removeprefix("json").strip()
        try:
            data = json.loads(raw)
            fields = ExtractionFields(**data)
        except Exception as exc:
            logger.warning("PromptLLM JSON parse failed (%s); falling back to regex", exc)
            base = self._fallback.extract(doc)
            base.extractor_method = "prompt_llm_fallback"
            base.model_used = resp.model_used
            base.latency_ms = latency_ms
            base.token_usage = resp.token_usage
            base.estimated_cost_usd = resp.estimated_cost_usd
            return base

        return DocumentExtractionResult(
            document_id=doc.document_id,
            patient_id=doc.patient_id,
            document_type=doc.document_type,
            extractor_method="prompt_llm",
            model_used=resp.model_used,
            fields=fields,
            latency_ms=latency_ms,
            token_usage=resp.token_usage,
            estimated_cost_usd=resp.estimated_cost_usd,
        )


class StructuredLLMExtractor:
    """Pydantic-schema-constrained structured extraction via LiteLLM + evidence verification."""

    def __init__(self, gateway: LiteLLMGateway | None = None) -> None:
        self._gateway = gateway
        self._fallback = RegexExtractor()

    def extract(self, doc: ParsedDocument, model: str | None = None) -> DocumentExtractionResult:
        t0 = time.perf_counter()
        if self._gateway is None or not self._gateway.has_live_provider(model):
            base = self._fallback.extract(doc)
            base.extractor_method = "structured_llm"
            base.model_used = model or "offline_structured_deterministic"
            base.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return base

        schema_json = json.dumps(ExtractionFields.model_json_schema(), indent=2)
        prompt = (
            "You are a precision healthcare administration document extractor. "
            "Extract the 5 required fields strictly conforming to the Pydantic JSON schema.\n"
            "Do NOT hallucinate missing values. If absent, state='absent', value=null, evidence=null, page_number=null.\n"
            "If ambiguous or unverified inside the document, state='ambiguous', value=null, include verbatim evidence and page_number.\n"
            f"JSON Schema:\n{schema_json}\n\n"
            f"Document:\n{_format_pages_for_prompt(doc)}"
        )
        resp = self._gateway.complete(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            temperature=0.0,
            max_tokens=900,
            response_format={"type": "json_object"},
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        raw = resp.content.strip().strip("`").removeprefix("json").strip()
        try:
            fields = ExtractionFields.model_validate_json(raw)
        except Exception as exc:
            logger.warning("StructuredLLM validation failed (%s); using deterministic fallback", exc)
            base = self._fallback.extract(doc)
            base.extractor_method = "structured_llm_fallback"
            base.model_used = resp.model_used
            base.latency_ms = latency_ms
            base.token_usage = resp.token_usage
            base.estimated_cost_usd = resp.estimated_cost_usd
            return base

        return DocumentExtractionResult(
            document_id=doc.document_id,
            patient_id=doc.patient_id,
            document_type=doc.document_type,
            extractor_method="structured_llm",
            model_used=resp.model_used,
            fields=fields,
            latency_ms=latency_ms,
            token_usage=resp.token_usage,
            estimated_cost_usd=resp.estimated_cost_usd,
        )


def run_extraction(
    doc: ParsedDocument,
    method: Literal["regex", "prompt_llm", "structured_llm"] = "structured_llm",
    gateway: LiteLLMGateway | None = None,
    model: str | None = None,
) -> DocumentExtractionResult:
    """Dispatch extraction to the requested strategy."""
    if method == "regex":
        return RegexExtractor().extract(doc)
    if method == "prompt_llm":
        return PromptLLMExtractor(gateway=gateway).extract(doc, model=model)
    return StructuredLLMExtractor(gateway=gateway).extract(doc, model=model)
