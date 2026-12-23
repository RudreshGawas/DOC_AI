"""Unified retrieval engine supporting BM25, ChromaDB dense, Hybrid RRF, and Cross-Encoder reranking."""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any

import chromadb
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document as LCDocument
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

from src.embeddings.embedder import EmbeddingProvider
from src.logging_config import get_logger
from src.reranking.reranker import CrossEncoderReranker
from src.schemas import DocumentChunk, DocumentType, RetrievalMode, RetrievedChunk

logger = get_logger("retrieval.retriever")

_BM25_TOKEN_RE = re.compile(r"[a-z0-9\-]+")


def _tokenize_bm25(text: str) -> list[str]:
    return _BM25_TOKEN_RE.findall(text.lower())


def _matches_filters(
    chunk: DocumentChunk,
    patient_id: str | None = None,
    document_type: DocumentType | None = None,
) -> bool:
    if patient_id and chunk.patient_id != patient_id:
        return False
    if document_type and chunk.document_type != document_type:
        return False
    return True


class HybridRetrievalEngine:
    """Manages indexed chunks across BM25 and ChromaDB for 4 retrieval architectures."""

    def __init__(
        self,
        persist_dir: Path | str = Path("./data/chroma_db"),
        collection_name: str = "docubench_chunks",
        embedder: EmbeddingProvider | None = None,
        reranker: CrossEncoderReranker | None = None,
        rrf_k: int = 60,
        in_memory: bool = False,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = (
            f"{collection_name}_{uuid.uuid4().hex[:8]}" if in_memory else collection_name
        )
        self.embedder = embedder or EmbeddingProvider(prefer_local_only=True)
        self.reranker = reranker or CrossEncoderReranker(prefer_local_only=True)
        self.rrf_k = rrf_k

        if in_memory:
            self._chroma_client = chromadb.EphemeralClient()
        else:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._chroma_client = chromadb.PersistentClient(path=str(self.persist_dir))

        self._collection = self._chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self._chunks_by_id: dict[str, DocumentChunk] = {}
        self._chunk_list: list[DocumentChunk] = []
        self._bm25: BM25Okapi | None = None
        self._load_existing_from_chroma()

    def _load_existing_from_chroma(self) -> None:
        """Hydrate in-memory chunk registry and BM25 index from persisted ChromaDB on startup."""
        try:
            existing = self._collection.get(include=["documents", "metadatas"])
            ids = existing.get("ids") or []
            docs = existing.get("documents") or []
            metas = existing.get("metadatas") or []
            if not ids:
                return
            restored: list[DocumentChunk] = []
            for cid, text, meta in zip(ids, docs, metas):
                meta = meta or {}
                restored.append(
                    DocumentChunk(
                        chunk_id=cid,
                        document_id=str(meta.get("document_id", "")),
                        filename=str(meta.get("filename", "")),
                        page_number=int(meta.get("page_number", 1)),
                        document_type=meta.get("document_type", "unknown"),
                        patient_id=meta.get("patient_id") or None,
                        chunk_index=int(meta.get("chunk_index", 0)),
                        text=text or "",
                        token_estimate=int(meta.get("token_estimate", 0)),
                    )
                )
            self._rebuild_bm25(restored)
            logger.info("Restored %d chunks from ChromaDB collection '%s'", len(restored), self.collection_name)
        except Exception as exc:
            logger.warning("Could not hydrate chunks from ChromaDB: %s", exc)

    def _rebuild_bm25(self, chunks: list[DocumentChunk]) -> None:
        self._chunk_list = chunks
        self._chunks_by_id = {c.chunk_id: c for c in chunks}
        if chunks:
            corpus_tokens = [_tokenize_bm25(c.text) for c in chunks]
            self._bm25 = BM25Okapi(corpus_tokens)
        else:
            self._bm25 = None

    def clear(self) -> None:
        """Reset both ChromaDB collection and BM25 index."""
        self._chroma_client.delete_collection(self.collection_name)
        self._collection = self._chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._rebuild_bm25([])

    def index_chunks(self, chunks: list[DocumentChunk], reset: bool = False) -> int:
        """Index chunks into ChromaDB and BM25."""
        if reset:
            self.clear()
        if not chunks:
            return 0

        # Upsert into ChromaDB in batches
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_documents(texts)
        ids = [c.chunk_id for c in chunks]
        metadatas = [
            {
                "document_id": c.document_id,
                "filename": c.filename,
                "page_number": c.page_number,
                "document_type": c.document_type,
                "patient_id": c.patient_id or "",
                "chunk_index": c.chunk_index,
                "token_estimate": c.token_estimate,
            }
            for c in chunks
        ]
        batch_size = 100
        for i in range(0, len(ids), batch_size):
            self._collection.upsert(
                ids=ids[i : i + batch_size],
                documents=texts[i : i + batch_size],
                embeddings=embeddings[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )

        merged = dict(self._chunks_by_id)
        for c in chunks:
            merged[c.chunk_id] = c
        self._rebuild_bm25(list(merged.values()))
        return len(chunks)

    @property
    def chunk_count(self) -> int:
        return len(self._chunk_list)

    def search_bm25(
        self,
        query: str,
        top_k: int = 5,
        patient_id: str | None = None,
        document_type: DocumentType | None = None,
    ) -> list[RetrievedChunk]:
        if not self._bm25 or not self._chunk_list:
            return []
        q_tokens = _tokenize_bm25(query)
        scores = self._bm25.get_scores(q_tokens)
        candidates: list[tuple[DocumentChunk, float]] = []
        for chunk, score in zip(self._chunk_list, scores):
            if _matches_filters(chunk, patient_id=patient_id, document_type=document_type):
                candidates.append((chunk, float(score)))
        candidates.sort(key=lambda x: x[1], reverse=True)
        return [
            RetrievedChunk(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                page_number=c.page_number,
                document_type=c.document_type,
                patient_id=c.patient_id,
                text=c.text,
                score=round(s, 6),
                retrieval_source="bm25",
            )
            for c, s in candidates[:top_k]
        ]

    def search_dense(
        self,
        query: str,
        top_k: int = 5,
        patient_id: str | None = None,
        document_type: DocumentType | None = None,
    ) -> list[RetrievedChunk]:
        if not self._chunk_list:
            return []
        where_clauses: list[dict[str, Any]] = []
        if patient_id:
            where_clauses.append({"patient_id": patient_id})
        if document_type:
            where_clauses.append({"document_type": document_type})

        where: dict[str, Any] | None = None
        if len(where_clauses) == 1:
            where = where_clauses[0]
        elif len(where_clauses) > 1:
            where = {"$and": where_clauses}

        q_vec = self.embedder.embed_query(query)
        n_results = min(top_k, len(self._chunk_list))
        res = self._collection.query(
            query_embeddings=[q_vec],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            meta = meta or {}
            sim = max(0.0, 1.0 - float(dist))
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    document_id=str(meta.get("document_id", "")),
                    filename=str(meta.get("filename", "")),
                    page_number=int(meta.get("page_number", 1)),
                    document_type=meta.get("document_type", "unknown"),
                    patient_id=meta.get("patient_id") or None,
                    text=text or "",
                    score=round(sim, 6),
                    retrieval_source="dense",
                )
            )
        return results

    def search_hybrid_rrf(
        self,
        query: str,
        top_k: int = 5,
        patient_id: str | None = None,
        document_type: DocumentType | None = None,
        candidate_multiplier: int = 3,
    ) -> list[RetrievedChunk]:
        cand_k = max(top_k * candidate_multiplier, 15)
        bm25_hits = self.search_bm25(
            query, top_k=cand_k, patient_id=patient_id, document_type=document_type
        )
        dense_hits = self.search_dense(
            query, top_k=cand_k, patient_id=patient_id, document_type=document_type
        )

        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, RetrievedChunk] = {}

        for rank, hit in enumerate(bm25_hits, start=1):
            rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
            chunk_map[hit.chunk_id] = hit

        for rank, hit in enumerate(dense_hits, start=1):
            rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
            chunk_map[hit.chunk_id] = hit

        ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
        fused: list[RetrievedChunk] = []
        for cid in ranked_ids[:top_k]:
            fused.append(
                chunk_map[cid].model_copy(
                    update={"score": round(rrf_scores[cid], 6), "retrieval_source": "hybrid"}
                )
            )
        return fused

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        patient_id: str | None = None,
        document_type: DocumentType | None = None,
    ) -> list[RetrievedChunk]:
        """Dispatch retrieval to BM25, Dense, Hybrid RRF, or Hybrid + Cross-Encoder Rerank."""
        if mode == "bm25":
            return self.search_bm25(query, top_k=top_k, patient_id=patient_id, document_type=document_type)
        if mode == "dense":
            return self.search_dense(query, top_k=top_k, patient_id=patient_id, document_type=document_type)
        if mode == "hybrid":
            return self.search_hybrid_rrf(
                query, top_k=top_k, patient_id=patient_id, document_type=document_type
            )
        # hybrid_rerank
        cand_k = max(top_k * 3, 15)
        candidates = self.search_hybrid_rrf(
            query, top_k=cand_k, patient_id=patient_id, document_type=document_type
        )
        return self.reranker.rerank(query, candidates, top_k=top_k)

    def as_langchain_retriever(
        self,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        patient_id: str | None = None,
        document_type: DocumentType | None = None,
    ) -> "DocuBenchLangChainRetriever":
        return DocuBenchLangChainRetriever(
            engine=self,
            mode=mode,
            top_k=top_k,
            patient_id=patient_id,
            document_type=document_type,
        )


class DocuBenchLangChainRetriever(BaseRetriever):
    """LangChain BaseRetriever adapter wrapping HybridRetrievalEngine."""

    engine: HybridRetrievalEngine
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = 5
    patient_id: str | None = None
    document_type: DocumentType | None = None

    model_config = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
    ) -> list[LCDocument]:
        hits = self.engine.retrieve(
            query=query,
            mode=self.mode,
            top_k=self.top_k,
            patient_id=self.patient_id,
            document_type=self.document_type,
        )
        return [
            LCDocument(
                page_content=h.text,
                metadata={
                    "chunk_id": h.chunk_id,
                    "document_id": h.document_id,
                    "filename": h.filename,
                    "page_number": h.page_number,
                    "document_type": h.document_type,
                    "patient_id": h.patient_id,
                    "score": h.score,
                    "retrieval_source": h.retrieval_source,
                },
            )
            for h in hits
        ]
