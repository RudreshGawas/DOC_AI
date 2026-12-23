"""Application service layer coordinating ingestion, indexing, extraction, validation, RAG, and evaluation."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Literal

from sqlalchemy.orm import Session, sessionmaker

from src.chunking.chunker import chunk_document
from src.config import Settings, get_settings
from src.dataset.generator import generate_synthetic_dataset
from src.db.database import (
    AuditLogRecord,
    DocumentRecord,
    EvaluationRecord,
    ExtractionRecord,
    init_db,
)
from src.embeddings.embedder import EmbeddingProvider
from src.evaluation.runner import EvaluationRunner, load_manifest
from src.extraction.extractors import run_extraction
from src.ingestion.pdf_parser import parse_pdf_document
from src.llm_gateway.gateway import LiteLLMGateway
from src.logging_config import get_logger
from src.preprocessing.cleaner import find_duplicate
from src.reranking.reranker import CrossEncoderReranker
from src.retrieval.rag_pipeline import RAGPipeline
from src.retrieval.retriever import HybridRetrievalEngine
from src.schemas import (
    ConflictDetail,
    DocumentExtractionResult,
    DocumentType,
    EvaluateRequest,
    EvaluationRunSummary,
    ExtractionFields,
    PageContent,
    ParsedDocument,
    QueryRequest,
    QueryResponse,
    ValidationReport,
)
from src.validation.validator import detect_cross_document_conflicts, validate_extraction

logger = get_logger("api.service")


class DocuBenchService:
    """Central service container managing DB, Vector/BM25 retrieval, LLM gateway, and evaluation."""

    def __init__(
        self,
        settings: Settings | None = None,
        prefer_local_models: bool = False,
        in_memory_chroma: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.session_factory: sessionmaker[Session] = init_db(self.settings.database_url)
        self.gateway = LiteLLMGateway(self.settings)

        self.embedder = EmbeddingProvider(
            model_name=self.settings.embedding_model,
            allow_offline_fallback=self.settings.allow_offline_model_fallback,
            prefer_local_only=prefer_local_models,
        )
        self.reranker = CrossEncoderReranker(
            model_name=self.settings.reranker_model,
            allow_offline_fallback=self.settings.allow_offline_model_fallback,
            prefer_local_only=prefer_local_models,
        )
        self.retrieval_engine = HybridRetrievalEngine(
            persist_dir=self.settings.chroma_persist_dir,
            embedder=self.embedder,
            reranker=self.reranker,
            rrf_k=self.settings.rrf_k,
            in_memory=in_memory_chroma,
        )
        self.rag_pipeline = RAGPipeline(self.retrieval_engine, self.gateway)
        self.eval_runner = EvaluationRunner(self.retrieval_engine, self.gateway, self.settings)

    def _record_to_parsed(self, rec: DocumentRecord) -> ParsedDocument:
        pages = [PageContent(**p) for p in json.loads(rec.pages_json)]
        return ParsedDocument(
            document_id=rec.document_id,
            filename=rec.filename,
            file_hash=rec.file_hash,
            patient_id=rec.patient_id,
            document_type=rec.document_type,  # type: ignore[arg-type]
            classification_confidence=rec.classification_confidence,
            page_count=rec.page_count,
            pages=pages,
            is_duplicate=rec.is_duplicate,
            duplicate_of=rec.duplicate_of,
            ocr_pages=rec.ocr_pages,
            created_at=rec.created_at,
        )

    def list_documents(
        self,
        patient_id: str | None = None,
        document_type: DocumentType | None = None,
        owner_key: str | None = None,
        is_admin: bool = True,
    ) -> list[dict]:
        with self.session_factory() as db:
            query = db.query(DocumentRecord)
            if patient_id:
                query = query.filter(DocumentRecord.patient_id == patient_id)
            if document_type:
                query = query.filter(DocumentRecord.document_type == document_type)
            if not is_admin and owner_key:
                query = query.filter(DocumentRecord.owner_key.in_(["public", owner_key]))
            rows = query.order_by(DocumentRecord.created_at.desc()).all()
            return [
                {
                    "document_id": r.document_id,
                    "filename": r.filename,
                    "patient_id": r.patient_id,
                    "document_type": r.document_type,
                    "classification_confidence": r.classification_confidence,
                    "page_count": r.page_count,
                    "is_duplicate": r.is_duplicate,
                    "duplicate_of": r.duplicate_of,
                    "ocr_pages": r.ocr_pages,
                    "created_at": r.created_at.isoformat(),
                }
                for r in rows
            ]

    def get_document_detail(self, document_id: str) -> tuple[DocumentRecord, ParsedDocument, dict | None] | None:
        with self.session_factory() as db:
            rec = db.query(DocumentRecord).filter(DocumentRecord.document_id == document_id).first()
            if not rec:
                return None
            parsed = self._record_to_parsed(rec)
            ext_rec = (
                db.query(ExtractionRecord)
                .filter(ExtractionRecord.document_id == document_id)
                .order_by(ExtractionRecord.created_at.desc())
                .first()
            )
            latest_ext = None
            if ext_rec:
                latest_ext = {
                    "method": ext_rec.method,
                    "model_used": ext_rec.model_used,
                    "fields": json.loads(ext_rec.fields_json),
                    "validation": json.loads(ext_rec.validation_json),
                    "latency_ms": ext_rec.latency_ms,
                }
            return rec, parsed, latest_ext

    def ingest_pdf(
        self,
        pdf_path: Path,
        filename: str,
        document_id: str | None = None,
        patient_id: str | None = None,
        owner_key: str = "public",
        auto_index: bool = True,
    ) -> dict:
        doc_id = document_id or f"DOC-UPL-{uuid.uuid4().hex[:6].upper()}"
        parsed = parse_pdf_document(
            path=pdf_path,
            document_id=doc_id,
            patient_id=patient_id,
            filename=filename,
            tesseract_cmd=self.settings.tesseract_cmd,
        )

        with self.session_factory() as db:
            existing_records = db.query(DocumentRecord).all()
            existing_parsed = [self._record_to_parsed(r) for r in existing_records]
            dup_of = find_duplicate(parsed, existing_parsed)
            if dup_of:
                parsed.is_duplicate = True
                parsed.duplicate_of = dup_of

            existing_same_id = (
                db.query(DocumentRecord).filter(DocumentRecord.document_id == doc_id).first()
            )
            if existing_same_id:
                existing_same_id.filename = parsed.filename
                existing_same_id.file_hash = parsed.file_hash
                existing_same_id.patient_id = parsed.patient_id
                existing_same_id.document_type = parsed.document_type
                existing_same_id.classification_confidence = parsed.classification_confidence
                existing_same_id.page_count = parsed.page_count
                existing_same_id.is_duplicate = parsed.is_duplicate
                existing_same_id.duplicate_of = parsed.duplicate_of
                existing_same_id.ocr_pages = parsed.ocr_pages
                existing_same_id.pages_json = json.dumps([p.model_dump() for p in parsed.pages])
                existing_same_id.pdf_path = str(pdf_path)
            else:
                db.add(
                    DocumentRecord(
                        document_id=parsed.document_id,
                        filename=parsed.filename,
                        file_hash=parsed.file_hash,
                        patient_id=parsed.patient_id,
                        document_type=parsed.document_type,
                        classification_confidence=parsed.classification_confidence,
                        page_count=parsed.page_count,
                        is_duplicate=parsed.is_duplicate,
                        duplicate_of=parsed.duplicate_of,
                        ocr_pages=parsed.ocr_pages,
                        pages_json=json.dumps([p.model_dump() for p in parsed.pages]),
                        pdf_path=str(pdf_path),
                        owner_key=owner_key,
                    )
                )
            db.commit()

        chunks_indexed = 0
        if auto_index:
            chunks = chunk_document(
                parsed,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            chunks_indexed = self.retrieval_engine.index_chunks(chunks)

        return {
            "document": parsed.model_dump(),
            "chunks_indexed": chunks_indexed,
        }

    def extract_and_validate(
        self,
        document_id: str,
        method: Literal["regex", "prompt_llm", "structured_llm"] = "structured_llm",
        model: str | None = None,
    ) -> tuple[DocumentExtractionResult, ValidationReport] | None:
        detail = self.get_document_detail(document_id)
        if not detail:
            return None
        _, parsed, _ = detail
        extraction = run_extraction(parsed, method=method, gateway=self.gateway, model=model)

        # Gather all extractions for same patient to detect cross-document conflicts
        with self.session_factory() as db:
            peer_extractions: list[DocumentExtractionResult] = [extraction]
            if parsed.patient_id:
                rows = (
                    db.query(ExtractionRecord)
                    .filter(
                        ExtractionRecord.patient_id == parsed.patient_id,
                        ExtractionRecord.document_id != document_id,
                    )
                    .all()
                )
                seen_docs: set[str] = {document_id}
                for row in rows:
                    if row.document_id in seen_docs:
                        continue
                    seen_docs.add(row.document_id)
                    peer_extractions.append(
                        DocumentExtractionResult(
                            document_id=row.document_id,
                            patient_id=row.patient_id,
                            extractor_method=row.method,
                            model_used=row.model_used,
                            fields=ExtractionFields(**json.loads(row.fields_json)),
                        )
                    )

            conflicts = detect_cross_document_conflicts(peer_extractions)
            validation = validate_extraction(parsed, extraction, patient_conflicts=conflicts)

            db.add(
                ExtractionRecord(
                    document_id=document_id,
                    patient_id=parsed.patient_id,
                    method=extraction.extractor_method,
                    model_used=extraction.model_used,
                    fields_json=extraction.fields.model_dump_json(),
                    validation_json=validation.model_dump_json(),
                    latency_ms=extraction.latency_ms,
                    estimated_cost_usd=extraction.estimated_cost_usd,
                )
            )
            db.commit()

        return extraction, validation

    def get_all_conflicts(self) -> list[ConflictDetail]:
        """Compute cross-document conflicts across all latest extractions in the database."""
        with self.session_factory() as db:
            rows = (
                db.query(ExtractionRecord)
                .order_by(ExtractionRecord.created_at.desc())
                .all()
            )
            latest_by_doc: dict[str, DocumentExtractionResult] = {}
            for row in rows:
                if row.document_id not in latest_by_doc:
                    latest_by_doc[row.document_id] = DocumentExtractionResult(
                        document_id=row.document_id,
                        patient_id=row.patient_id,
                        extractor_method=row.method,
                        model_used=row.model_used,
                        fields=ExtractionFields(**json.loads(row.fields_json)),
                    )
            return detect_cross_document_conflicts(latest_by_doc.values())

    def query_documents(self, request: QueryRequest) -> QueryResponse:
        return self.rag_pipeline.answer_query(request)

    def run_evaluation(self, request: EvaluateRequest) -> EvaluationRunSummary:
        summary = self.eval_runner.run_full_benchmark(
            data_dir=self.settings.data_dir,
            modes=request.retrieval_modes,
            top_k=request.top_k,
            max_questions=request.max_questions,
            run_extraction_eval=request.run_extraction_eval,
            extraction_method=request.extraction_method,
            model=request.model,
            execution_mode=request.execution_mode,
        )
        with self.session_factory() as db:
            db.add(
                EvaluationRecord(
                    run_id=summary.run_id,
                    summary_json=summary.model_dump_json(),
                )
            )
            db.commit()
        return summary

    def list_evaluation_results(self, limit: int = 10) -> list[EvaluationRunSummary]:
        with self.session_factory() as db:
            rows = (
                db.query(EvaluationRecord)
                .order_by(EvaluationRecord.created_at.desc())
                .limit(limit)
                .all()
            )
            return [EvaluationRunSummary(**json.loads(r.summary_json)) for r in rows]

    def bootstrap_synthetic_dataset(self, force_regenerate: bool = False) -> dict:
        """Generate (if needed), ingest, extract, and index all synthetic dataset PDFs."""
        manifest_path = self.settings.data_dir / "manifest.json"
        if force_regenerate or not manifest_path.exists():
            generate_synthetic_dataset(self.settings.data_dir)

        manifest = load_manifest(self.settings.data_dir)
        ingested = 0
        total_chunks = 0
        for entry in manifest:
            res = self.ingest_pdf(
                pdf_path=Path(entry.pdf_path),
                filename=entry.filename,
                document_id=entry.document_id,
                patient_id=entry.patient_id,
                owner_key="public",
                auto_index=True,
            )
            ingested += 1
            total_chunks += res["chunks_indexed"]
            self.extract_and_validate(entry.document_id, method="structured_llm")

        return {
            "documents_ingested": ingested,
            "chunks_indexed": total_chunks,
            "total_index_chunks": self.retrieval_engine.chunk_count,
        }

    def record_audit_log(
        self,
        endpoint: str,
        method: str,
        actor: str,
        status_code: int,
        latency_ms: float,
    ) -> None:
        try:
            with self.session_factory() as db:
                db.add(
                    AuditLogRecord(
                        endpoint=endpoint,
                        method=method,
                        actor=actor,
                        status_code=status_code,
                        latency_ms=latency_ms,
                    )
                )
                db.commit()
        except Exception as exc:
            logger.debug("Audit log write skipped: %s", exc)
