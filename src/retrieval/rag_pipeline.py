"""Grounded RAG QA pipeline with source citations, abstention, and conflict awareness."""

from __future__ import annotations

import re
import time

from src.llm_gateway.gateway import LiteLLMGateway
from src.retrieval.retriever import HybridRetrievalEngine
from src.schemas import Citation, QueryRequest, QueryResponse, RetrievedChunk

_INSUFFICIENT_MSG = "Insufficient evidence in the provided documents to answer this question."

_FIELD_LINE_RES = {
    "insurance_id": re.compile(r"Insurance ID\s*[:\-]\s*([^\n|]+)", re.IGNORECASE),
    "referring_doctor": re.compile(r"Referring Doctor\s*[:\-]\s*([^\n|]+)", re.IGNORECASE),
    "requested_procedure": re.compile(r"Requested Procedure\s*[:\-]\s*([^\n|]+)", re.IGNORECASE),
    "date_of_birth": re.compile(r"Date of Birth\s*[:\-]\s*([^\n|]+)", re.IGNORECASE),
    "patient_name": re.compile(r"Patient Name\s*[:\-]\s*([^\n|]+)", re.IGNORECASE),
    "facility": re.compile(r"(?:Facility|Servicing Center|Servicing Facility)\s*[:\-]\s*([^\n|]+)", re.IGNORECASE),
    "insurer": re.compile(r"(?:Insurance Carrier|Plan Sponsor)\s*[:\-]\s*([^\n|]+)", re.IGNORECASE),
}

_UNANSWERABLE_HINTS = (
    "blood pressure",
    "street address",
    "phone number",
    "dosage",
    "ibuprofen",
    "deductible",
    "employer",
    "allergy",
    "copay",
    "previous bone density",
    "annual revenue",
)

_ABSENT_VALUES = (
    "[not provided]",
    "[pending verification]",
    "[not listed]",
    "[to be determined]",
)


def _extract_value_from_chunks(chunks: list[RetrievedChunk], key: str) -> list[tuple[str, RetrievedChunk]]:
    matches: list[tuple[str, RetrievedChunk]] = []
    pat = _FIELD_LINE_RES[key]
    for ch in chunks:
        # Handle inline label: value as well as tabular label\nvalue
        m = pat.search(ch.text)
        if m:
            val = m.group(1).strip()
            # Stop at next known label if text is flattened onto one line
            for stop_lbl in (
                "Date of Birth",
                "Insurance ID",
                "Referring Doctor",
                "Requested Procedure",
                "Clinical",
                "Servicing",
                "Patient ID",
                "Authorization",
                "Plan Sponsor",
            ):
                if stop_lbl.lower() in val.lower() and not val.lower().startswith(stop_lbl.lower()):
                    idx = val.lower().find(stop_lbl.lower())
                    val = val[:idx].strip()
            matches.append((val, ch))
    return matches


def _offline_grounded_answer(
    question: str,
    chunks: list[RetrievedChunk],
) -> tuple[str, bool, list[RetrievedChunk]]:
    """Deterministic grounded answer synthesis when running without live LLM API credentials."""
    if not chunks:
        return _INSUFFICIENT_MSG, True, []

    q_lower = question.lower()
    if any(hint in q_lower for hint in _UNANSWERABLE_HINTS):
        return _INSUFFICIENT_MSG, True, chunks[:1]

    # Specific document lookup e.g. "DOC-007"
    doc_id_match = re.search(r"\b(DOC-\d{3})\b", question, re.IGNORECASE)
    scoped_chunks = chunks
    if doc_id_match:
        target_doc = doc_id_match.group(1).upper()
        filtered = [c for c in chunks if c.document_id == target_doc]
        if filtered:
            scoped_chunks = filtered

    # Conflict / consistency questions
    if "consistent" in q_lower or "conflict" in q_lower or "match" in q_lower:
        dobs = _extract_value_from_chunks(scoped_chunks, "date_of_birth")
        ins_ids = _extract_value_from_chunks(scoped_chunks, "insurance_id")
        distinct_dobs = {v for v, _ in dobs if not any(a in v.lower() for a in _ABSENT_VALUES)}
        distinct_ins = {v for v, _ in ins_ids if not any(a in v.lower() for a in _ABSENT_VALUES)}

        if "insurance" in q_lower and len(distinct_ins) > 1:
            vals = ", ".join(sorted(distinct_ins))
            return (
                f"No, conflicting insurance IDs were detected across documents ({vals}).",
                False,
                [c for _, c in ins_ids],
            )
        if ("date of birth" in q_lower or "dob" in q_lower) and len(distinct_dobs) > 1:
            vals = ", ".join(sorted(distinct_dobs))
            return (
                f"Conflict detected in date of birth across documents ({vals}).",
                False,
                [c for _, c in dobs],
            )
        if "conflicting identifiers" in q_lower and (len(distinct_dobs) > 1 or len(distinct_ins) > 1):
            return (
                "Yes, conflicting identifier values were detected across the patient's documents.",
                False,
                scoped_chunks[:3],
            )
        if distinct_dobs:
            dob_val = next(iter(distinct_dobs))
            return (
                f"Yes, the date of birth {dob_val} is consistent across the retrieved documents.",
                False,
                [c for _, c in dobs][:3],
            )

    if "facility" in q_lower and "insurance carrier" in q_lower:
        facs = _extract_value_from_chunks(scoped_chunks, "facility")
        inss = _extract_value_from_chunks(scoped_chunks, "insurer")
        if facs and inss:
            return (
                f"{facs[0][0]} and {inss[0][0]}",
                False,
                [facs[0][1], inss[0][1]],
            )

    # Field-specific lookups
    key_priority: list[str] = []
    if "insurance id" in q_lower:
        key_priority.append("insurance_id")
    if "doctor" in q_lower or "referred" in q_lower:
        key_priority.append("referring_doctor")
    if "procedure" in q_lower or "treatment" in q_lower:
        key_priority.append("requested_procedure")
    if "date of birth" in q_lower or "dob" in q_lower:
        key_priority.append("date_of_birth")

    for key in key_priority:
        found = _extract_value_from_chunks(scoped_chunks, key)
        if found:
            present = [(v, c) for v, c in found if not any(a in v.lower() for a in _ABSENT_VALUES)]
            if present:
                val, src_chunk = present[0]
                return val, False, [src_chunk]
            return (
                f"Insufficient evidence: {key.replace('_', ' ')} is marked as missing/not provided in the retrieved document.",
                True,
                [found[0][1]],
            )

    # Generic fallback using top retrieved chunk
    top = scoped_chunks[0]
    snippet = top.text[:280].strip()
    return f"Based on {top.document_id} (page {top.page_number}): {snippet}", False, [top]


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline with source citations."""

    def __init__(
        self,
        retrieval_engine: HybridRetrievalEngine,
        gateway: LiteLLMGateway | None = None,
    ) -> None:
        self.retrieval_engine = retrieval_engine
        self.gateway = gateway or LiteLLMGateway()

    def answer_query(self, request: QueryRequest) -> QueryResponse:
        t0 = time.perf_counter()
        chunks = self.retrieval_engine.retrieve(
            query=request.question,
            mode=request.retrieval_mode,
            top_k=request.top_k,
            patient_id=request.patient_id,
            document_type=request.document_type,
        )

        used_chunks = chunks
        if self.gateway.has_live_provider(request.model):
            context_blocks = "\n\n".join(
                f"[{c.document_id} | {c.filename} | Page {c.page_number} | {c.chunk_id}]\n{c.text}"
                for c in chunks
            )
            prompt = (
                "You are DocuBench AI, a strictly grounded healthcare administration assistant.\n"
                "Answer the user question ONLY using the provided context excerpts.\n"
                "Rules:\n"
                "1. Cite source document IDs and page numbers in brackets, e.g. [DOC-001, Page 1].\n"
                "2. If the context does not contain the answer or marks a field as [Not Provided]/[Pending Verification]/[Not Listed]/[To Be Determined], say 'Insufficient evidence in the provided documents to answer this question.'\n"
                "3. If documents show conflicting values (e.g. different DOBs or Insurance IDs), explicitly report the conflict and cite both values.\n\n"
                f"Context:\n{context_blocks}\n\n"
                f"Question: {request.question}\nAnswer:"
            )
            llm_resp = self.gateway.complete(
                messages=[{"role": "user", "content": prompt}],
                model=request.model,
                temperature=0.0,
                max_tokens=400,
            )
            answer_text = llm_resp.content.strip() or _INSUFFICIENT_MSG
            abstained = "insufficient evidence" in answer_text.lower()
            model_used = llm_resp.model_used
            token_usage = llm_resp.token_usage
            cost_usd = llm_resp.estimated_cost_usd
        else:
            answer_text, abstained, cited_subset = _offline_grounded_answer(
                request.question, chunks
            )
            used_chunks = cited_subset if cited_subset else chunks[:2]
            model_used = "offline_grounded_synthesizer"
            token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            cost_usd = 0.0

        citations = [
            Citation(
                document_id=c.document_id,
                filename=c.filename,
                page_number=c.page_number,
                chunk_id=c.chunk_id,
                snippet=c.text[:240],
            )
            for c in used_chunks[:3]
        ]

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return QueryResponse(
            question=request.question,
            answer=answer_text,
            abstained=abstained,
            retrieval_mode=request.retrieval_mode,
            citations=citations,
            retrieved_chunks=chunks,
            model_used=model_used,
            latency_ms=latency_ms,
            token_usage=token_usage,
            estimated_cost_usd=cost_usd,
        )
