"""Unit tests for chunking configs, BM25, ChromaDB dense, Hybrid RRF, Reranking, and LangChain wrapper."""

from __future__ import annotations

from src.chunking.chunker import CHUNKING_PRESETS, chunk_document
from src.embeddings.embedder import EmbeddingProvider
from src.reranking.reranker import CrossEncoderReranker
from src.retrieval.retriever import HybridRetrievalEngine
from src.schemas import PageContent, ParsedDocument


def _sample_docs() -> list[ParsedDocument]:
    return [
        ParsedDocument(
            document_id="DOC-101",
            filename="doc101.pdf",
            file_hash="h1",
            patient_id="PAT-101",
            document_type="referral",
            page_count=1,
            pages=[
                PageContent(
                    page_number=1,
                    text=(
                        "OUTPATIENT SPECIALIST REFERRAL LETTER\n"
                        "Patient Name: Aarav Shah\n"
                        "Insurance ID: INS-73137\n"
                        "Referring Doctor: Dr. Priya Nair\n"
                        "Requested Procedure: MRI Lumbar Spine without Contrast"
                    ),
                )
            ],
        ),
        ParsedDocument(
            document_id="DOC-102",
            filename="doc102.pdf",
            file_hash="h2",
            patient_id="PAT-102",
            document_type="authorization",
            page_count=1,
            pages=[
                PageContent(
                    page_number=1,
                    text=(
                        "PRIOR AUTHORIZATION DETERMINATION FORM\n"
                        "Patient Name: Elena Rostova\n"
                        "Insurance ID: INS-48291\n"
                        "Referring Doctor: Dr. Marcus Vance\n"
                        "Requested Procedure: CT Coronary Angiography"
                    ),
                )
            ],
        ),
    ]


def test_chunking_presets_and_metadata() -> None:
    long_text = " ".join(f"word{i}" for i in range(950))
    doc = ParsedDocument(
        document_id="DOC-LONG",
        filename="long.pdf",
        file_hash="hl",
        patient_id="PAT-999",
        document_type="insurance",
        page_count=1,
        pages=[PageContent(page_number=1, text=long_text)],
    )
    for preset_name, (size, overlap) in CHUNKING_PRESETS.items():
        chunks = chunk_document(doc, chunk_size=size, chunk_overlap=overlap)
        assert len(chunks) >= 2, f"Preset {preset_name} should produce multiple chunks"
        assert all(c.document_id == "DOC-LONG" and c.page_number == 1 for c in chunks)
        assert all(c.document_type == "insurance" and c.patient_id == "PAT-999" for c in chunks)


def test_retrieval_modes_and_langchain_retriever() -> None:
    docs = _sample_docs()
    chunks = []
    for d in docs:
        chunks.extend(chunk_document(d, chunk_size=300, chunk_overlap=50))

    engine = HybridRetrievalEngine(
        embedder=EmbeddingProvider(prefer_local_only=True),
        reranker=CrossEncoderReranker(prefer_local_only=True),
        in_memory=True,
    )
    engine.index_chunks(chunks)
    assert engine.chunk_count == 2

    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        hits = engine.retrieve("What is Aarav Shah's insurance ID INS-73137?", mode=mode, top_k=2)
        assert len(hits) >= 1
        assert hits[0].document_id == "DOC-101"

    # Metadata filter check
    filtered = engine.retrieve("insurance ID", mode="hybrid_rerank", top_k=5, patient_id="PAT-102")
    assert len(filtered) == 1
    assert filtered[0].document_id == "DOC-102"

    # LangChain BaseRetriever integration
    lc_ret = engine.as_langchain_retriever(mode="hybrid_rerank", top_k=2)
    lc_docs = lc_ret.invoke("CT Coronary Angiography Elena Rostova")
    assert len(lc_docs) >= 1
    assert lc_docs[0].metadata["document_id"] == "DOC-102"
