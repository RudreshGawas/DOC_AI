"""Document type classifier: rule-based baseline and LLM-backed classifier."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from src.schemas import DocumentType

if TYPE_CHECKING:
    from src.llm_gateway.gateway import LiteLLMGateway

_KEYWORDS: dict[DocumentType, list[tuple[str, float]]] = {
    "referral": [
        ("referral letter", 3.0),
        ("specialist referral", 3.0),
        ("referring doctor", 2.0),
        ("clinical summary", 1.5),
        ("outpatient specialist", 2.5),
    ],
    "insurance": [
        ("insurance verification", 3.0),
        ("patient insurance", 2.5),
        ("plan sponsor", 2.0),
        ("coverage identification", 1.5),
        ("insurance carrier", 1.5),
    ],
    "authorization": [
        ("prior authorization", 3.0),
        ("authorization determination", 3.0),
        ("authorization form", 2.5),
        ("authorization number", 1.5),
        ("clinical justification", 1.5),
    ],
}


def classify_document_rules(text: str) -> tuple[DocumentType, float]:
    """Classify a document into referral, insurance, authorization, or unknown using weighted rules."""
    lower = text.lower()
    scores: dict[DocumentType, float] = {
        "referral": 0.0,
        "insurance": 0.0,
        "authorization": 0.0,
    }
    for doc_type, patterns in _KEYWORDS.items():
        for phrase, weight in patterns:
            if re.search(rf"\b{re.escape(phrase)}\b", lower):
                scores[doc_type] += weight

    best_type = max(scores, key=lambda k: scores[k])
    best_score = scores[best_type]
    total_score = sum(scores.values())
    if best_score < 1.5:
        return "unknown", 0.25

    confidence = round(min(0.99, best_score / max(total_score, 1.0)), 3)
    return best_type, confidence


def classify_document_llm(
    text: str,
    gateway: LiteLLMGateway,
    model: str | None = None,
) -> tuple[DocumentType, float]:
    """Classify a document using the LiteLLM gateway, falling back to rules on offline/error."""
    if not gateway.has_live_credentials():
        return classify_document_rules(text)

    prompt = (
        "Classify the following healthcare administration document into exactly one of: "
        "referral, insurance, authorization, unknown.\n"
        'Respond strictly as JSON: {"document_type": "<type>", "confidence": <0.0-1.0>}.\n\n'
        f"Document excerpt:\n{text[:2500]}"
    )
    try:
        resp = gateway.complete(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            temperature=0.0,
            max_tokens=100,
        )
        parsed = json.loads(resp.content.strip().strip("`").removeprefix("json").strip())
        dtype = parsed.get("document_type", "unknown")
        if dtype not in ("referral", "insurance", "authorization", "unknown"):
            dtype = "unknown"
        conf = float(parsed.get("confidence", 0.8))
        return dtype, max(0.0, min(1.0, conf))
    except Exception:
        return classify_document_rules(text)
