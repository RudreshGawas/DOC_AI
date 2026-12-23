"""Preprocessing utilities: whitespace cleanup, text normalization, and deduplication."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

from src.schemas import ParsedDocument


def normalize_text(text: str) -> str:
    """Normalize line endings and collapse excessive spaces while keeping line breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def normalize_for_matching(text: str) -> str:
    """Normalize text for case-insensitive substring and evidence matching."""
    return re.sub(r"\s+", " ", text).strip().lower()


def content_fingerprint(doc: ParsedDocument) -> str:
    """Compute a content-only fingerprint ignoring Document ID header differences."""
    joined = "\n".join(normalize_text(p.text) for p in doc.pages)
    # Strip variable Document ID prefix so near-identical duplicates match
    cleaned = re.sub(r"Document ID:\s*DOC-\d+", "Document ID: <ID>", joined)
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def find_duplicate(
    candidate: ParsedDocument,
    existing_docs: Iterable[ParsedDocument],
) -> str | None:
    """Return the document_id of an existing duplicate (by file hash or content fingerprint)."""
    cand_fp = content_fingerprint(candidate)
    for existing in existing_docs:
        if existing.document_id == candidate.document_id:
            continue
        if existing.file_hash == candidate.file_hash:
            return existing.document_id
        if content_fingerprint(existing) == cand_fp and cand_fp:
            return existing.document_id
    return None
