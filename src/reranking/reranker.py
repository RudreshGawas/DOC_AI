"""Cross-encoder reranker with deterministic lexical-overlap fallback."""

from __future__ import annotations

import re

from src.logging_config import get_logger
from src.schemas import RetrievedChunk

logger = get_logger("reranking.reranker")

_TOKEN_RE = re.compile(r"[a-z0-9\-]+")


class CrossEncoderReranker:
    """Reranks candidate chunks using a CrossEncoder or deterministic query-term overlap fallback."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        allow_offline_fallback: bool = True,
        prefer_local_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.allow_offline_fallback = allow_offline_fallback
        self._model = None
        self.using_fallback = False

        if prefer_local_only:
            self.using_fallback = True
            return

        try:
            from sentence_transformers import CrossEncoder

            try:
                self._model = CrossEncoder(model_name, local_files_only=True)
                logger.info("Loaded cached CrossEncoder reranker: %s", model_name)
            except Exception:
                import socket
                with socket.create_connection(("huggingface.co", 443), timeout=1.5):
                    pass
                self._model = CrossEncoder(model_name, local_files_only=False)
                logger.info("Loaded CrossEncoder reranker: %s", model_name)
        except Exception as exc:
            if not allow_offline_fallback:
                raise
            logger.warning(
                "Could not load CrossEncoder %s (%s); using lexical-overlap reranker fallback.",
                model_name,
                exc,
            )
            self.using_fallback = True

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Rerank candidates for a query and return top_k chunks."""
        if not candidates:
            return []

        if self._model is not None:
            pairs = [(query, c.text) for c in candidates]
            scores = self._model.predict(pairs)
            scored = []
            for chunk, score in zip(candidates, scores):
                updated = chunk.model_copy(
                    update={"score": float(score), "retrieval_source": "hybrid_rerank"}
                )
                scored.append(updated)
            scored.sort(key=lambda c: c.score, reverse=True)
            return scored[:top_k]

        # Deterministic cross-score fallback combining exact identifier boost + token overlap + RRF prior
        q_tokens = set(_TOKEN_RE.findall(query.lower()))
        q_lower = query.lower()
        scored_fallback: list[RetrievedChunk] = []
        for chunk in candidates:
            c_lower = chunk.text.lower()
            c_tokens = set(_TOKEN_RE.findall(c_lower))
            overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
            # Boost exact ID or multi-word name matches
            exact_id_boost = 0.0
            for tok in q_tokens:
                if ("-" in tok or any(ch.isdigit() for ch in tok)) and tok in c_lower:
                    exact_id_boost += 0.35
            phrase_boost = 0.2 if any(w in c_lower for w in q_lower.split() if len(w) > 5) else 0.0
            final_score = round(0.55 * overlap + exact_id_boost + phrase_boost + 0.25 * chunk.score, 6)
            scored_fallback.append(
                chunk.model_copy(
                    update={"score": final_score, "retrieval_source": "hybrid_rerank"}
                )
            )
        scored_fallback.sort(key=lambda c: c.score, reverse=True)
        return scored_fallback[:top_k]
