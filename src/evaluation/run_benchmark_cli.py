"""CLI script to run full DocuBench AI evaluation and save reproducible JSON/Markdown reports."""

from __future__ import annotations

import json
from pathlib import Path

from src.chunking.chunker import CHUNKING_PRESETS, chunk_documents
from src.config import get_settings
from src.dataset.validator import validate_dataset
from src.embeddings.embedder import EmbeddingProvider
from src.evaluation.runner import EvaluationRunner, load_ground_truths, load_manifest
from src.finetuning.lora_experiment import evaluate_classification_baselines
from src.finetuning.prepare_data import prepare_finetuning_splits
from src.ingestion.pdf_parser import parse_pdf_document
from src.reranking.reranker import CrossEncoderReranker
from src.retrieval.retriever import HybridRetrievalEngine


def main() -> None:
    data_dir = Path("data")
    settings = get_settings()
    val_report = validate_dataset(data_dir)
    if not val_report["valid"]:
        raise RuntimeError(f"Dataset invalid: {val_report['errors']}")

    manifest = load_manifest(data_dir)
    ground_truths = load_ground_truths(data_dir)
    parsed_docs = [
        parse_pdf_document(
            path=entry.pdf_path,
            document_id=entry.document_id,
            patient_id=entry.patient_id,
            filename=entry.filename,
            tesseract_cmd=settings.tesseract_cmd,
        )
        for entry in manifest
    ]

    embedder = EmbeddingProvider(prefer_local_only=True)
    reranker = CrossEncoderReranker(prefer_local_only=True)

    # 1. Main benchmark with default Config B (500/75)
    chunks = chunk_documents(parsed_docs, chunk_size=500, chunk_overlap=75)
    engine = HybridRetrievalEngine(embedder=embedder, reranker=reranker, in_memory=True)
    engine.index_chunks(chunks)

    runner = EvaluationRunner(engine)
    summary = runner.run_full_benchmark(
        data_dir=data_dir,
        modes=["bm25", "dense", "hybrid", "hybrid_rerank"],
        top_k=5,
        max_questions=len(json.loads((data_dir / "ground_truth" / "qa_benchmark.json").read_text(encoding="utf-8"))),
        run_extraction_eval=True,
        extraction_method="structured_llm",
    )

    # 2. Extraction method comparison (regex vs prompt_llm vs structured_llm)
    extraction_comparison = []
    for method in ("regex", "prompt_llm", "structured_llm"):
        m, _ = runner.evaluate_extraction(parsed_docs, ground_truths, method=method)  # type: ignore[arg-type]
        extraction_comparison.append(m.model_dump())

    # 3. Chunking preset comparison
    chunking_comparison = []
    from src.evaluation.runner import load_qa_benchmark

    qa_items = load_qa_benchmark(data_dir)
    for preset, (c_size, c_overlap) in CHUNKING_PRESETS.items():
        p_chunks = chunk_documents(parsed_docs, chunk_size=c_size, chunk_overlap=c_overlap)
        p_engine = HybridRetrievalEngine(embedder=embedder, reranker=reranker, in_memory=True)
        p_engine.index_chunks(p_chunks)
        p_runner = EvaluationRunner(p_engine)
        ret_m, _, _ = p_runner.evaluate_retrieval_and_qa(
            qa_items=qa_items,
            modes=["hybrid_rerank"],
            top_k=5,
        )
        row = ret_m[0].model_dump()
        row["preset"] = preset
        row["chunk_size"] = c_size
        row["chunk_overlap"] = c_overlap
        row["num_chunks"] = len(p_chunks)
        chunking_comparison.append(row)

    # 4. Phase 9 LoRA/classification baseline splits & evaluation
    splits = prepare_finetuning_splits(data_dir=data_dir, output_dir=data_dir / "finetuning")
    lora_baseline = evaluate_classification_baselines(split_dir=data_dir / "finetuning")

    out = {
        "dataset_validation": val_report,
        "benchmark_summary": summary.model_dump(mode="json"),
        "extraction_comparison": extraction_comparison,
        "chunking_comparison": chunking_comparison,
        "finetuning_splits": splits,
        "lora_baseline_comparison": lora_baseline,
    }
    out_path = Path("docs/benchmark_results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved full benchmark report to {out_path}")


if __name__ == "__main__":
    main()
