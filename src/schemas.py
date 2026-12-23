"""Core Pydantic schemas shared across ingestion, extraction, retrieval, evaluation, and API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

DocumentType = Literal["referral", "insurance", "authorization", "unknown"]
FieldState = Literal["present", "absent", "ambiguous"]
DatasetScenario = Literal[
    "complete",
    "missing_fields",
    "conflicting_values",
    "different_layouts",
    "duplicate",
    "ambiguous_text",
    "scanned_style",
]
OCRStatus = Literal["not_needed", "success", "failed", "unavailable"]
RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
QuestionCategory = Literal[
    "exact_lookup",
    "semantic_lookup",
    "cross_document_reasoning",
    "missing_information",
    "conflicting_information",
    "unanswerable",
]

REQUIRED_EXTRACTION_FIELDS = (
    "patient_name",
    "date_of_birth",
    "insurance_id",
    "referring_doctor",
    "requested_procedure",
)


class PageContent(BaseModel):
    page_number: int = Field(..., ge=1)
    text: str
    ocr_used: bool = False
    ocr_status: OCRStatus = "not_needed"
    ocr_error: str | None = None
    char_count: int = 0


class ParsedDocument(BaseModel):
    document_id: str
    filename: str
    file_hash: str
    patient_id: str | None = None
    document_type: DocumentType = "unknown"
    classification_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    page_count: int = Field(..., ge=1)
    pages: list[PageContent]
    is_duplicate: bool = False
    duplicate_of: str | None = None
    ocr_pages: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ExtractedField(BaseModel):
    state: FieldState
    value: str | None = None
    evidence: str | None = None
    page_number: int | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ExtractionFields(BaseModel):
    patient_name: ExtractedField = Field(
        default_factory=lambda: ExtractedField(state="absent")
    )
    date_of_birth: ExtractedField = Field(
        default_factory=lambda: ExtractedField(state="absent")
    )
    insurance_id: ExtractedField = Field(
        default_factory=lambda: ExtractedField(state="absent")
    )
    referring_doctor: ExtractedField = Field(
        default_factory=lambda: ExtractedField(state="absent")
    )
    requested_procedure: ExtractedField = Field(
        default_factory=lambda: ExtractedField(state="absent")
    )


class DocumentExtractionResult(BaseModel):
    document_id: str
    patient_id: str | None = None
    document_type: DocumentType = "unknown"
    extractor_method: str = "structured_llm"
    model_used: str = "offline_deterministic"
    fields: ExtractionFields
    latency_ms: float = 0.0
    token_usage: dict[str, int] = Field(default_factory=dict)
    estimated_cost_usd: float = 0.0


class ValidationIssue(BaseModel):
    field_name: str
    severity: Literal["info", "warning", "error"]
    issue_type: Literal[
        "missing_required",
        "invalid_format",
        "evidence_not_found",
        "ambiguous_value",
        "cross_document_conflict",
    ]
    message: str
    document_ids: list[str] = Field(default_factory=list)


class ConflictDetail(BaseModel):
    patient_id: str
    field_name: str
    values_by_document: dict[str, str]
    description: str


class ValidationReport(BaseModel):
    document_id: str
    patient_id: str | None = None
    is_valid: bool
    missing_fields: list[str] = Field(default_factory=list)
    normalized_dates: dict[str, str] = Field(default_factory=dict)
    evidence_verified: dict[str, bool] = Field(default_factory=dict)
    issues: list[ValidationIssue] = Field(default_factory=list)
    conflicts: list[ConflictDetail] = Field(default_factory=list)


class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int = Field(..., ge=1)
    document_type: DocumentType = "unknown"
    patient_id: str | None = None
    chunk_index: int = Field(..., ge=0)
    text: str
    token_estimate: int = 0


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    document_type: DocumentType
    patient_id: str | None = None
    text: str
    score: float
    retrieval_source: str


class Citation(BaseModel):
    document_id: str
    filename: str
    page_number: int
    chunk_id: str
    snippet: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    patient_id: str | None = None
    document_type: DocumentType | None = None
    retrieval_mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    model: str | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    abstained: bool = False
    retrieval_mode: RetrievalMode
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    model_used: str
    latency_ms: float
    token_usage: dict[str, int] = Field(default_factory=dict)
    estimated_cost_usd: float = 0.0


class ExtractRequest(BaseModel):
    document_id: str
    method: Literal["regex", "prompt_llm", "structured_llm"] = "structured_llm"
    model: str | None = None


class GroundTruthDocument(BaseModel):
    document_id: str
    patient_id: str
    document_type: DocumentType
    scenario: DatasetScenario
    filename: str
    layout_variant: str = "standard"
    duplicate_of: str | None = None
    fields: dict[str, ExtractedField]


class ManifestEntry(BaseModel):
    document_id: str
    patient_id: str
    document_type: DocumentType
    scenario: DatasetScenario
    filename: str
    pdf_path: str
    ground_truth_path: str
    layout_variant: str
    page_count: int
    duplicate_of: str | None = None


class QABenchmarkItem(BaseModel):
    qa_id: str
    question: str
    expected_answer: str
    patient_id: str | None = None
    relevant_document_ids: list[str]
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    category: QuestionCategory
    is_answerable: bool = True


class EvaluateRequest(BaseModel):
    retrieval_modes: list[RetrievalMode] = Field(
        default_factory=lambda: ["bm25", "dense", "hybrid", "hybrid_rerank"]
    )
    top_k: int = Field(default=5, ge=1, le=20)
    max_questions: int = Field(default=50, ge=1, le=200)
    run_extraction_eval: bool = True
    extraction_method: Literal["regex", "prompt_llm", "structured_llm"] = "structured_llm"
    execution_mode: Literal["offline", "live"] = "offline"
    model: str | None = None


class RetrievalMetrics(BaseModel):
    mode: RetrievalMode
    top_k: int
    num_queries: int
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    avg_latency_ms: float


class AnswerMetrics(BaseModel):
    mode: RetrievalMode
    num_queries: int
    exact_match: float
    token_f1: float
    faithfulness: float
    answer_relevancy: float
    citation_accuracy: float
    abstention_accuracy: float
    avg_latency_ms: float
    total_tokens: int
    total_cost_usd: float


class ExtractionMetrics(BaseModel):
    method: str
    num_documents: int
    overall_precision: float
    overall_recall: float
    overall_f1: float
    state_accuracy: float
    evidence_accuracy: float
    per_field_f1: dict[str, float]


class FailureCase(BaseModel):
    item_id: str
    stage: Literal["retrieval", "answer", "extraction"]
    category: str
    reason: str
    expected: Any
    predicted: Any


class ModelRunMetrics(BaseModel):
    model: str
    calls: int
    failed_calls: int
    fallback_calls: int
    total_tokens: int
    total_cost_usd: float
    avg_latency_ms: float


class ProviderRunMetrics(BaseModel):
    execution_mode: Literal["offline", "live"] = "offline"
    total_calls: int = 0
    failed_calls: int = 0
    provider_errors: int = 0
    fallback_calls: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    avg_latency_ms: float = 0.0
    calls_by_model: dict[str, int] = Field(default_factory=dict)
    models: list[ModelRunMetrics] = Field(default_factory=list)


class EvaluationRunSummary(BaseModel):
    run_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    chunk_size: int
    chunk_overlap: int
    top_k: int
    model_used: str
    execution_mode: Literal["offline", "live"] = "offline"
    provider_metrics: ProviderRunMetrics = Field(default_factory=ProviderRunMetrics)
    retrieval_metrics: list[RetrievalMetrics] = Field(default_factory=list)
    answer_metrics: list[AnswerMetrics] = Field(default_factory=list)
    extraction_metrics: ExtractionMetrics | None = None
    failure_cases: list[FailureCase] = Field(default_factory=list)
