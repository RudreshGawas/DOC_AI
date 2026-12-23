"""Embedding provider wrapping BAAI/bge-small-en-v1.5 with deterministic offline fallback."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

from src.logging_config import get_logger

logger = get_logger("embeddings.embedder")

_WORD_RE = re.compile(r"[a-z0-9\-]+")


class LocalHashingEmbedder:
    """Lightweight deterministic 384-d L2-normalized feature-hashing embedder for offline fallback."""

    dimension: int = 384

    def _embed_single(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = _WORD_RE.findall(text.lower())
        if not tokens:
            return vec
        # Unigrams + character bigrams for resilient semantic/lexical matching
        features = list(tokens)
        for i in range(len(tokens) - 1):
            features.append(f"{tokens[i]}_{tokens[i + 1]}")
        for feat in features:
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_single(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_single(text)


class EmbeddingProvider:
    """Unified embedding provider (Hugging Face SentenceTransformer or deterministic fallback)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        allow_offline_fallback: bool = True,
        prefer_local_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.allow_offline_fallback = allow_offline_fallback
        self._st_model = None
        self._fallback = LocalHashingEmbedder()
        self.using_fallback = False

        if prefer_local_only:
            self.using_fallback = True
            return

        try:
            from sentence_transformers import SentenceTransformer

            try:
                self._st_model = SentenceTransformer(model_name, local_files_only=True)
                logger.info("Loaded cached Hugging Face embedding model: %s", model_name)
            except Exception:
                import socket
                with socket.create_connection(("huggingface.co", 443), timeout=1.5):
                    pass
                self._st_model = SentenceTransformer(model_name, local_files_only=False)
                logger.info("Loaded Hugging Face embedding model: %s", model_name)
        except Exception as exc:
            if not allow_offline_fallback:
                raise
            logger.warning(
                "Could not load %s (%s); using deterministic local hashing embeddings.",
                model_name,
                exc,
            )
            self.using_fallback = True

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._st_model is not None:
            vectors = self._st_model.encode(list(texts), normalize_embeddings=True)
            return [v.tolist() for v in vectors]
        return self._fallback.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        if self._st_model is not None:
            vec = self._st_model.encode([text], normalize_embeddings=True)[0]
            return vec.tolist()
        return self._fallback.embed_query(text)
