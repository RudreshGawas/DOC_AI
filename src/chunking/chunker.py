"""Configurable page-preserving text chunker supporting Configs A (300/50), B (500/75), C (800/120)."""

from __future__ import annotations

import re

from src.preprocessing.cleaner import normalize_text
from src.schemas import DocumentChunk, ParsedDocument

CHUNKING_PRESETS: dict[str, tuple[int, int]] = {
    "A": (300, 50),
    "B": (500, 75),
    "C": (800, 120),
}

_TOKEN_RE = re.compile(r"\S+")


def estimate_tokens(text: str) -> int:
    """Fast whitespace-token count (consistent across offline and online environments)."""
    return len(_TOKEN_RE.findall(text))


def chunk_document(
    doc: ParsedDocument,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
) -> list[DocumentChunk]:
    """Split each page of a ParsedDocument into overlapping token chunks with full provenance."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[DocumentChunk] = []
    global_idx = 0

    for page in doc.pages:
        cleaned = normalize_text(page.text)
        if not cleaned:
            continue

        words = cleaned.split()
        if len(words) <= chunk_size:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"CHUNK-{doc.document_id}-{page.page_number:02d}-{global_idx:02d}",
                    document_id=doc.document_id,
                    filename=doc.filename,
                    page_number=page.page_number,
                    document_type=doc.document_type,
                    patient_id=doc.patient_id,
                    chunk_index=global_idx,
                    text=cleaned,
                    token_estimate=len(words),
                )
            )
            global_idx += 1
            continue

        step = max(1, chunk_size - chunk_overlap)
        start = 0
        while start < len(words):
            end = min(len(words), start + chunk_size)
            slice_text = " ".join(words[start:end])
            chunks.append(
                DocumentChunk(
                    chunk_id=f"CHUNK-{doc.document_id}-{page.page_number:02d}-{global_idx:02d}",
                    document_id=doc.document_id,
                    filename=doc.filename,
                    page_number=page.page_number,
                    document_type=doc.document_type,
                    patient_id=doc.patient_id,
                    chunk_index=global_idx,
                    text=slice_text,
                    token_estimate=end - start,
                )
            )
            global_idx += 1
            if end == len(words):
                break
            start += step

    return chunks


def chunk_documents(
    docs: list[ParsedDocument],
    chunk_size: int = 500,
    chunk_overlap: int = 75,
) -> list[DocumentChunk]:
    """Chunk a collection of documents."""
    all_chunks: list[DocumentChunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return all_chunks
