"""FastAPI application entrypoint for DocuBench AI."""

from __future__ import annotations

import shutil
import sys as _sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse

from src.api.security import AuthContext, check_document_access, verify_api_key
from src.api.service import DocuBenchService
from src.config import Settings, get_settings
from src.ingestion.pdf_parser import get_ocr_status
from src.logging_config import get_logger, setup_logging
from src.schemas import (
    DocumentType,
    EvaluateRequest,
    ExtractRequest,
    QueryRequest,
)

logger = get_logger("api.main")


def create_app(
    settings: Settings | None = None,
    prefer_local_models: bool = False,
    in_memory_chroma: bool = False,
) -> FastAPI:
    cfg = settings or get_settings()
    setup_logging(cfg.log_level, json_format=(cfg.app_env == "production"))
    service = DocuBenchService(
        settings=cfg,
        prefer_local_models=prefer_local_models,
        in_memory_chroma=in_memory_chroma,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.info("DocuBench AI backend started (env=%s)", cfg.app_env)
        yield
        logger.info("DocuBench AI backend shutting down")

    app = FastAPI(
        title="DocuBench AI API",
        version="0.1.0",
        description="Evaluation-driven document intelligence API for healthcare administration PDFs.",
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.settings = cfg

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        api_key = request.headers.get("X-API-Key", "anonymous")
        actor = api_key[:10] if api_key else "anonymous"
        service.record_audit_log(
            endpoint=request.url.path,
            method=request.method,
            actor=actor,
            status_code=response.status_code,
            latency_ms=latency_ms,
        )
        response.headers["X-Process-Time-Ms"] = str(latency_ms)
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception):
        logger.exception("Unhandled server exception: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error", "error": str(exc)},
        )

    @app.get("/health")
    def health_check() -> dict:
        return {
            "status": "ok",
            "app": cfg.app_name,
            "indexed_chunks": service.retrieval_engine.chunk_count,
            "embedding_fallback": service.embedder.using_fallback,
            "reranker_fallback": service.reranker.using_fallback,
            "live_llm_available": service.gateway.has_live_provider(),
            "ocr": get_ocr_status(cfg.tesseract_cmd),
        }

    @app.post("/documents/bootstrap")
    def bootstrap_dataset(
        force_regenerate: bool = False,
        _auth: AuthContext = Depends(verify_api_key),
    ) -> dict:
        return service.bootstrap_synthetic_dataset(force_regenerate=force_regenerate)

    @app.post("/documents/upload")
    async def upload_document(
        file: UploadFile = File(...),
        patient_id: str | None = Form(default=None),
        document_id: str | None = Form(default=None),
        auth: AuthContext = Depends(verify_api_key),
    ) -> dict:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only PDF files are supported.",
            )

        content = await file.read()
        if len(content) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded PDF is empty.",
            )
        if len(content) > cfg.max_upload_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds {cfg.max_upload_size_mb} MB limit.",
            )

        safe_name = Path(file.filename).name
        dest = cfg.upload_dir / safe_name
        dest.write_bytes(content)

        try:
            result = service.ingest_pdf(
                pdf_path=dest,
                filename=safe_name,
                document_id=document_id,
                patient_id=patient_id,
                owner_key=auth.api_key,
                auto_index=True,
            )
        except Exception as exc:
            if dest.exists():
                shutil.copy(dest, dest)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Failed to parse PDF: {exc}",
            ) from exc

        return result

    @app.get("/documents")
    def list_documents(
        patient_id: str | None = None,
        document_type: DocumentType | None = None,
        auth: AuthContext = Depends(verify_api_key),
    ) -> dict:
        docs = service.list_documents(
            patient_id=patient_id,
            document_type=document_type,
            owner_key=auth.api_key,
            is_admin=auth.is_admin,
        )
        return {"count": len(docs), "documents": docs}

    @app.get("/documents/{document_id}")
    def get_document(
        document_id: str,
        auth: AuthContext = Depends(verify_api_key),
    ) -> dict:
        detail = service.get_document_detail(document_id)
        if not detail:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' not found.",
            )
        rec, parsed, latest_ext = detail
        check_document_access(auth, rec.owner_key)
        return {
            "document": parsed.model_dump(),
            "latest_extraction": latest_ext,
        }

    @app.post("/extract")
    def extract_document(
        request: ExtractRequest,
        auth: AuthContext = Depends(verify_api_key),
    ) -> dict:
        detail = service.get_document_detail(request.document_id)
        if not detail:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{request.document_id}' not found.",
            )
        rec, _, _ = detail
        check_document_access(auth, rec.owner_key)

        result = service.extract_and_validate(
            document_id=request.document_id,
            method=request.method,
            model=request.model,
        )
        if not result:
            raise HTTPException(status_code=404, detail="Document not found")
        extraction, validation = result
        return {
            "extraction": extraction.model_dump(),
            "validation": validation.model_dump(),
        }

    @app.get("/conflicts")
    def list_conflicts(
        _auth: AuthContext = Depends(verify_api_key),
    ) -> dict:
        conflicts = service.get_all_conflicts()
        return {"count": len(conflicts), "conflicts": [c.model_dump() for c in conflicts]}

    @app.post("/query")
    def query_rag(
        request: QueryRequest,
        _auth: AuthContext = Depends(verify_api_key),
    ) -> dict:
        response = service.query_documents(request)
        return response.model_dump()

    @app.post("/evaluate")
    def run_evaluation(
        request: EvaluateRequest,
        _auth: AuthContext = Depends(verify_api_key),
    ) -> dict:
        if (
            request.execution_mode == "live"
            and not service.gateway.has_live_provider(request.model)
        ):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Live evaluation requires credentials for an LLM provider.",
            )
        summary = service.run_evaluation(request)
        return summary.model_dump()

    @app.get("/evaluation/results")
    def get_evaluation_results(
        limit: int = 10,
        _auth: AuthContext = Depends(verify_api_key),
    ) -> dict:
        runs = service.list_evaluation_results(limit=limit)
        return {"count": len(runs), "results": [r.model_dump() for r in runs]}

    @app.get("/telemetry")
    def get_telemetry(
        _auth: AuthContext = Depends(verify_api_key),
    ) -> dict:
        t = service.gateway.telemetry
        return {
            "total_calls": t.total_calls,
            "failed_calls": t.failed_calls,
            "provider_errors": t.provider_errors,
            "fallback_calls": t.fallback_calls,
            "total_tokens": t.total_tokens,
            "total_cost_usd": t.total_cost_usd,
            "total_latency_ms": t.total_latency_ms,
            "calls_by_model": t.calls_by_model,
        }

    return app


if "pytest" not in _sys.modules:
    app = create_app()

