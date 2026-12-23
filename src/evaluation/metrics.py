"""Retrieval, answer quality, citation, and structured extraction evaluation metrics."""

from __future__ import annotations

import math
import re
from collections import Counter

from src.preprocessing.cleaner import normalize_for_matching
from src.schemas import (
    REQUIRED_EXTRACTION_FIELDS,
    DocumentExtractionResult,
    ExtractionMetrics,
    GroundTruthDocument,
    RetrievedChunk,
)

_TOKEN_RE = re.compile(r"[a-z0-9\-]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


# ---------------------------------------------------------------------------
# Retrieval Metrics (document-level and chunk-level)
# ---------------------------------------------------------------------------


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Share of relevant IDs found in the top-K retrieved IDs (deduplicated preserving rank)."""
    if not relevant_ids:
        return 1.0
    top_unique = list(dict.fromkeys(retrieved_ids))[:k]
    rel_set = set(relevant_ids)
    hits = sum(1 for rid in top_unique if rid in rel_set)
    return hits / len(rel_set)


def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Share of top-K retrieved items that belong to relevant_ids."""
    if not relevant_ids:
        return 1.0
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    rel_set = set(relevant_ids)
    hits = sum(1 for rid in top_k if rid in rel_set)
    return hits / len(top_k)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    """1 / rank of the first relevant item (1-based)."""
    if not relevant_ids:
        return 1.0
    rel_set = set(relevant_ids)
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in rel_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain @ K using binary relevance on unique doc IDs."""
    if not relevant_ids:
        return 1.0
    rel_set = set(relevant_ids)
    seen: set[str] = set()
    dcg = 0.0
    rank = 0
    for rid in retrieved_ids:
        if rid in seen:
            continue
        seen.add(rid)
        rank += 1
        if rank > k:
            break
        if rid in rel_set:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(k, len(rel_set))
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


# ---------------------------------------------------------------------------
# Answer Metrics
# ---------------------------------------------------------------------------


def exact_match(prediction: str, expected: str) -> float:
    p_norm = normalize_for_matching(prediction)
    e_norm = normalize_for_matching(expected)
    if p_norm == e_norm:
        return 1.0
    # Also accept exact containment when expected is a short entity value
    if e_norm and len(e_norm.split()) <= 6 and e_norm in p_norm:
        return 1.0
    return 0.0


def token_f1(prediction: str, expected: str) -> float:
    p_toks = tokenize(prediction)
    e_toks = tokenize(expected)
    if not p_toks and not e_toks:
        return 1.0
    if not p_toks or not e_toks:
        return 0.0
    common = Counter(p_toks) & Counter(e_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(e_toks)
    return 2 * prec * rec / (prec + rec)


_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "and", "or", "with", "by", "from", "this", "that", "it", "yes", "no",
    "based", "document", "documents", "page", "retrieved", "provided", "patient",
}


def faithfulness_score(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    abstained: bool = False,
) -> float:
    """Fraction of meaningful content tokens in the answer supported by the retrieved context."""
    if abstained or "insufficient evidence" in answer.lower():
        return 1.0
    context_text = " ".join(c.text for c in retrieved_chunks).lower()
    context_tokens = set(tokenize(context_text))
    ans_tokens = [t for t in tokenize(answer) if t not in _STOPWORDS]
    if not ans_tokens:
        return 1.0
    supported = sum(1 for t in ans_tokens if t in context_tokens)
    return round(supported / len(ans_tokens), 4)


def answer_relevancy_score(question: str, answer: str, abstained: bool = False) -> float:
    """Measure whether the answer addresses the question's key entities or cleanly abstains."""
    if abstained and "insufficient evidence" in answer.lower():
        return 1.0
    q_tokens = [t for t in tokenize(question) if t not in _STOPWORDS and len(t) > 2]
    a_tokens = set(tokenize(answer))
    if not q_tokens:
        return 1.0
    overlap = sum(1 for t in q_tokens if t in a_tokens)
    # Direct short entity answers (e.g. 'INS-73137' or 'Dr. Priya Nair') are maximally relevant
    if len(a_tokens) <= 8 and len(a_tokens) >= 1:
        return round(max(0.85, overlap / len(q_tokens)), 4)
    return round(min(1.0, (overlap / len(q_tokens)) + 0.35), 4)


def citation_accuracy_score(
    cited_doc_ids: list[str],
    relevant_doc_ids: list[str],
    is_answerable: bool = True,
) -> float:
    """Fraction of citations pointing to ground-truth relevant documents."""
    if not is_answerable:
        return 1.0
    if not relevant_doc_ids:
        return 1.0
    if not cited_doc_ids:
        return 0.0
    rel_set = set(relevant_doc_ids)
    valid = sum(1 for d in cited_doc_ids if d in rel_set)
    return round(valid / len(cited_doc_ids), 4)


# ---------------------------------------------------------------------------
# Extraction Metrics
# ---------------------------------------------------------------------------


def compute_extraction_metrics(
    predictions: list[DocumentExtractionResult],
    ground_truths: dict[str, GroundTruthDocument],
    method_name: str = "structured_llm",
) -> ExtractionMetrics:
    """Compute field-level Precision, Recall, F1, state accuracy, and evidence accuracy."""
    tp = fp = fn = 0
    state_correct = 0
    state_total = 0
    ev_correct = 0
    ev_total = 0

    per_field_counts: dict[str, dict[str, int]] = {
        f: {"tp": 0, "fp": 0, "fn": 0} for f in REQUIRED_EXTRACTION_FIELDS
    }

    matched_docs = 0
    for pred in predictions:
        gt = ground_truths.get(pred.document_id)
        if gt is None:
            continue
        matched_docs += 1
        pred_fields = pred.fields.model_dump()

        for fname in REQUIRED_EXTRACTION_FIELDS:
            pf = pred_fields[fname]
            gf = gt.fields[fname]
            state_total += 1
            if pf["state"] == gf.state:
                state_correct += 1

            p_present = pf["state"] == "present" and bool(pf["value"])
            g_present = gf.state == "present" and bool(gf.value)

            if g_present and p_present:
                p_norm = normalize_for_matching(pf["value"])
                g_norm = normalize_for_matching(gf.value or "")
                if p_norm == g_norm:
                    tp += 1
                    per_field_counts[fname]["tp"] += 1
                else:
                    fp += 1
                    fn += 1
                    per_field_counts[fname]["fp"] += 1
                    per_field_counts[fname]["fn"] += 1
            elif p_present and not g_present:
                fp += 1
                per_field_counts[fname]["fp"] += 1
            elif not p_present and g_present:
                fn += 1
                per_field_counts[fname]["fn"] += 1

            if gf.state == "present" and gf.evidence:
                ev_total += 1
                p_ev = normalize_for_matching(pf.get("evidence") or "")
                g_ev = normalize_for_matching(gf.evidence)
                if p_ev and (g_ev in p_ev or p_ev in g_ev) and pf.get("page_number") == gf.page_number:
                    ev_correct += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    per_field_f1: dict[str, float] = {}
    for fname, c in per_field_counts.items():
        p_f = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) > 0 else 1.0
        r_f = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) > 0 else 1.0
        f1_f = (2 * p_f * r_f / (p_f + r_f)) if (p_f + r_f) > 0 else 0.0
        per_field_f1[fname] = round(f1_f, 4)

    return ExtractionMetrics(
        method=method_name,
        num_documents=matched_docs,
        overall_precision=round(precision, 4),
        overall_recall=round(recall, 4),
        overall_f1=round(f1, 4),
        state_accuracy=round(state_correct / state_total, 4) if state_total else 0.0,
        evidence_accuracy=round(ev_correct / ev_total, 4) if ev_total else 0.0,
        per_field_f1=per_field_f1,
    )
