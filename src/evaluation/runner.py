"""End-to-end benchmark evaluation runner for retrieval modes, QA quality, and extraction."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Literal

from src.config import Settings, get_settings
from src.dataset.io import load_ground_truths, load_manifest
from src.evaluation.metrics import (
    answer_relevancy_score,
    citation_accuracy_score,
    compute_extraction_metrics,
    exact_match,
    faithfulness_score,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    token_f1,
)
from src.extraction.extractors import run_extraction
from src.ingestion.pdf_parser import parse_pdf_document
from src.llm_gateway.gateway import LiteLLMGateway
from src.logging_config import get_logger
from src.retrieval.rag_pipeline import RAGPipeline
from src.retrieval.retriever import HybridRetrievalEngine
from src.schemas import (
    AnswerMetrics,
    DocumentExtractionResult,
    EvaluationRunSummary,
    ExtractionMetrics,
    FailureCase,
    GroundTruthDocument,
    ModelRunMetrics,
    ParsedDocument,
    ProviderRunMetrics,
    QABenchmarkItem,
    QueryRequest,
    RetrievalMetrics,
    RetrievalMode,
)

logger = get_logger("evaluation.runner")


def load_qa_benchmark(data_dir: Path | str) -> list[QABenchmarkItem]:
    qa_path = Path(data_dir) / "ground_truth" / "qa_benchmark.json"
    raw = json.loads(qa_path.read_text(encoding="utf-8"))
    return [QABenchmarkItem(**item) for item in raw]


class EvaluationRunner:
    """Runs reproducible benchmarks across retrieval architectures and extraction baselines."""

    def __init__(
        self,
        retrieval_engine: HybridRetrievalEngine,
        gateway: LiteLLMGateway | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retrieval_engine = retrieval_engine
        self.gateway = gateway or LiteLLMGateway(self.settings)
        self.rag_pipeline = RAGPipeline(self.retrieval_engine, self.gateway)

    def evaluate_retrieval_and_qa(
        self,
        qa_items: list[QABenchmarkItem],
        modes: list[RetrievalMode],
        top_k: int = 5,
        model: str | None = None,
        gateway: LiteLLMGateway | None = None,
    ) -> tuple[list[RetrievalMetrics], list[AnswerMetrics], list[FailureCase]]:
        rag_pipeline = RAGPipeline(self.retrieval_engine, gateway or self.gateway)
        retrieval_results: list[RetrievalMetrics] = []
        answer_results: list[AnswerMetrics] = []
        failures: list[FailureCase] = []

        for mode in modes:
            recalls: list[float] = []
            precisions: list[float] = []
            mrrs: list[float] = []
            ndcgs: list[float] = []
            ret_latencies: list[float] = []

            ems: list[float] = []
            f1s: list[float] = []
            faiths: list[float] = []
            rels: list[float] = []
            cites: list[float] = []
            abst_correct: list[float] = []
            ans_latencies: list[float] = []
            total_tokens = 0
            total_cost = 0.0

            for item in qa_items:
                t_ret = time.perf_counter()
                hits = self.retrieval_engine.retrieve(
                    query=item.question,
                    mode=mode,
                    top_k=top_k,
                    patient_id=item.patient_id,
                )
                ret_ms = (time.perf_counter() - t_ret) * 1000
                ret_latencies.append(ret_ms)

                ret_doc_ids = [h.document_id for h in hits]
                if item.relevant_document_ids:
                    r_k = recall_at_k(ret_doc_ids, item.relevant_document_ids, top_k)
                    p_k = precision_at_k(ret_doc_ids, item.relevant_document_ids, top_k)
                    mrr_v = reciprocal_rank(ret_doc_ids, item.relevant_document_ids)
                    ndcg_v = ndcg_at_k(ret_doc_ids, item.relevant_document_ids, top_k)
                    recalls.append(r_k)
                    precisions.append(p_k)
                    mrrs.append(mrr_v)
                    ndcgs.append(ndcg_v)

                    if r_k < 1.0 and mode == modes[-1]:
                        failures.append(
                            FailureCase(
                                item_id=item.qa_id,
                                stage="retrieval",
                                category=item.category,
                                reason=f"Recall@{top_k}={r_k:.2f} under mode '{mode}'",
                                expected=item.relevant_document_ids,
                                predicted=list(dict.fromkeys(ret_doc_ids)),
                            )
                        )

                resp = rag_pipeline.answer_query(
                    QueryRequest(
                        question=item.question,
                        patient_id=item.patient_id,
                        retrieval_mode=mode,
                        top_k=top_k,
                        model=model,
                    )
                )
                ans_latencies.append(resp.latency_ms)
                total_tokens += resp.token_usage.get("total_tokens", 0)
                total_cost += resp.estimated_cost_usd

                em = exact_match(resp.answer, item.expected_answer)
                f1 = token_f1(resp.answer, item.expected_answer)
                faith = faithfulness_score(resp.answer, resp.retrieved_chunks, resp.abstained)
                rel = answer_relevancy_score(item.question, resp.answer, resp.abstained)
                cited_ids = [c.document_id for c in resp.citations]
                cite_acc = citation_accuracy_score(
                    cited_ids, item.relevant_document_ids, item.is_answerable
                )
                expected_abstain = not item.is_answerable
                abst_ok = 1.0 if (resp.abstained == expected_abstain) else 0.0

                ems.append(em)
                f1s.append(f1)
                faiths.append(faith)
                rels.append(rel)
                cites.append(cite_acc)
                abst_correct.append(abst_ok)

                if (f1 < 0.4 or abst_ok == 0.0) and mode == modes[-1]:
                    failures.append(
                        FailureCase(
                            item_id=item.qa_id,
                            stage="answer",
                            category=item.category,
                            reason=f"Low F1 ({f1:.2f}) or abstention mismatch (expected={expected_abstain}, got={resp.abstained})",
                            expected=item.expected_answer,
                            predicted=resp.answer,
                        )
                    )

            n_ret = max(len(recalls), 1)
            n_ans = max(len(qa_items), 1)
            retrieval_results.append(
                RetrievalMetrics(
                    mode=mode,
                    top_k=top_k,
                    num_queries=len(recalls),
                    recall_at_k=round(sum(recalls) / n_ret, 4),
                    precision_at_k=round(sum(precisions) / n_ret, 4),
                    mrr=round(sum(mrrs) / n_ret, 4),
                    ndcg_at_k=round(sum(ndcgs) / n_ret, 4),
                    avg_latency_ms=round(sum(ret_latencies) / n_ans, 2),
                )
            )
            answer_results.append(
                AnswerMetrics(
                    mode=mode,
                    num_queries=len(qa_items),
                    exact_match=round(sum(ems) / n_ans, 4),
                    token_f1=round(sum(f1s) / n_ans, 4),
                    faithfulness=round(sum(faiths) / n_ans, 4),
                    answer_relevancy=round(sum(rels) / n_ans, 4),
                    citation_accuracy=round(sum(cites) / n_ans, 4),
                    abstention_accuracy=round(sum(abst_correct) / n_ans, 4),
                    avg_latency_ms=round(sum(ans_latencies) / n_ans, 2),
                    total_tokens=total_tokens,
                    total_cost_usd=round(total_cost, 6),
                )
            )

        return retrieval_results, answer_results, failures

    def evaluate_extraction(
        self,
        parsed_docs: list[ParsedDocument],
        ground_truths: dict[str, GroundTruthDocument],
        method: Literal["regex", "prompt_llm", "structured_llm"] = "structured_llm",
        model: str | None = None,
        gateway: LiteLLMGateway | None = None,
    ) -> tuple[ExtractionMetrics, list[FailureCase]]:
        predictions: list[DocumentExtractionResult] = []
        failures: list[FailureCase] = []
        for doc in parsed_docs:
            res = run_extraction(doc, method=method, gateway=gateway or self.gateway, model=model)
            predictions.append(res)
            gt = ground_truths.get(doc.document_id)
            if gt:
                pred_fields = res.fields.model_dump()
                for fname, pf in pred_fields.items():
                    gf = gt.fields[fname]
                    if pf["state"] != gf.state or (
                        gf.state == "present"
                        and (pf.get("value") or "").strip().lower() != (gf.value or "").strip().lower()
                    ):
                        failures.append(
                            FailureCase(
                                item_id=f"{doc.document_id}:{fname}",
                                stage="extraction",
                                category=gt.scenario,
                                reason=f"Extraction mismatch in {gt.scenario} doc",
                                expected={"state": gf.state, "value": gf.value},
                                predicted={"state": pf["state"], "value": pf.get("value")},
                            )
                        )
        metrics = compute_extraction_metrics(predictions, ground_truths, method_name=method)
        return metrics, failures

    def run_full_benchmark(
        self,
        data_dir: Path | str = Path("data"),
        modes: list[RetrievalMode] | None = None,
        top_k: int = 5,
        max_questions: int = 60,
        run_extraction_eval: bool = True,
        extraction_method: Literal["regex", "prompt_llm", "structured_llm"] = "structured_llm",
        model: str | None = None,
        execution_mode: Literal["offline", "live"] = "offline",
    ) -> EvaluationRunSummary:
        run_gateway = LiteLLMGateway(
            self.settings,
            force_offline=execution_mode == "offline",
            require_live=execution_mode == "live",
        )
        if execution_mode == "live" and not run_gateway.has_live_provider(model):
            raise ValueError(
                "Live evaluation requires credentials for the selected or fallback LLM provider."
            )

        modes = modes or ["bm25", "dense", "hybrid", "hybrid_rerank"]
        data_path = Path(data_dir)
        qa_items = load_qa_benchmark(data_path)[:max_questions]

        ret_metrics, ans_metrics, failures = self.evaluate_retrieval_and_qa(
            qa_items=qa_items,
            modes=modes,
            top_k=top_k,
            model=model,
            gateway=run_gateway,
        )

        ext_metrics = None
        if run_extraction_eval:
            manifest = load_manifest(data_path)
            ground_truths = load_ground_truths(data_path)
            parsed_docs = [
                parse_pdf_document(
                    path=entry.pdf_path,
                    document_id=entry.document_id,
                    patient_id=entry.patient_id,
                    filename=entry.filename,
                    tesseract_cmd=self.settings.tesseract_cmd,
                )
                for entry in manifest
            ]
            ext_metrics, ext_failures = self.evaluate_extraction(
                parsed_docs=parsed_docs,
                ground_truths=ground_truths,
                method=extraction_method,
                model=model,
                gateway=run_gateway,
            )
            failures.extend(ext_failures)

        telemetry = run_gateway.telemetry
        models = [
            ModelRunMetrics(
                model=model_name,
                calls=metrics.calls,
                failed_calls=metrics.failed_calls,
                fallback_calls=metrics.fallback_calls,
                total_tokens=metrics.total_tokens,
                total_cost_usd=metrics.total_cost_usd,
                avg_latency_ms=round(metrics.total_latency_ms / max(metrics.calls, 1), 2),
            )
            for model_name, metrics in sorted(telemetry.model_metrics.items())
        ]
        provider_metrics = ProviderRunMetrics(
            execution_mode=execution_mode,
            total_calls=telemetry.total_calls,
            failed_calls=telemetry.failed_calls,
            provider_errors=telemetry.provider_errors,
            fallback_calls=telemetry.fallback_calls,
            total_tokens=telemetry.total_tokens,
            total_cost_usd=telemetry.total_cost_usd,
            avg_latency_ms=round(
                telemetry.total_latency_ms / max(telemetry.total_calls, 1),
                2,
            ),
            calls_by_model=telemetry.calls_by_model.copy(),
            models=models,
        )
        live_models = [name for name in telemetry.calls_by_model if not name.startswith("offline_")]
        if execution_mode == "offline":
            used_model = "offline_deterministic"
        elif model:
            used_model = model
        elif len(live_models) == 1:
            used_model = live_models[0]
        elif live_models:
            used_model = "multi_provider"
        else:
            used_model = self.settings.primary_llm_model

        return EvaluationRunSummary(
            run_id=f"EVAL-{uuid.uuid4().hex[:8].upper()}",
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            top_k=top_k,
            model_used=used_model,
            execution_mode=execution_mode,
            provider_metrics=provider_metrics,
            retrieval_metrics=ret_metrics,
            answer_metrics=ans_metrics,
            extraction_metrics=ext_metrics,
            failure_cases=failures,
        )
