"""Unit tests for LiteLLM gateway telemetry/fallback and Phase 9 fine-tuning splits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import Settings
from src.dataset.generator import generate_synthetic_dataset
from src.finetuning.lora_experiment import evaluate_classification_baselines
from src.finetuning.prepare_data import prepare_finetuning_splits
from src.llm_gateway.gateway import LiteLLMGateway, LLMResponse
from src.schemas import EvaluateRequest


def test_gateway_offline_fallback_and_telemetry(tmp_path: Path) -> None:
    cfg = Settings(
        data_dir=tmp_path,
        chroma_persist_dir=tmp_path / "chroma",
        upload_dir=tmp_path / "uploads",
        gemini_api_key="",
        openai_api_key="",
        allow_offline_llm_fallback=True,
    )
    gw = LiteLLMGateway(cfg)
    assert gw.has_live_credentials() is False

    resp = gw.complete(messages=[{"role": "user", "content": "test"}])
    assert resp.model_used == "offline_deterministic"
    assert resp.used_fallback is True
    assert gw.telemetry.total_calls == 1


def test_evaluation_defaults_to_offline_and_can_force_it(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    cfg = Settings(
        data_dir=tmp_path,
        chroma_persist_dir=tmp_path / "chroma",
        upload_dir=tmp_path / "uploads",
    )

    gateway = LiteLLMGateway(cfg, force_offline=True)
    assert EvaluateRequest().execution_mode == "offline"
    assert gateway.has_live_provider() is False
    response = gateway.complete(messages=[{"role": "user", "content": "test"}])
    assert response.model_used == "offline_deterministic"


def test_live_gateway_requires_credentials_and_never_uses_offline_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = Settings(
        data_dir=tmp_path,
        chroma_persist_dir=tmp_path / "chroma",
        upload_dir=tmp_path / "uploads",
        gemini_api_key="",
        openai_api_key="",
        allow_offline_llm_fallback=True,
    )
    gateway = LiteLLMGateway(cfg, require_live=True)

    with pytest.raises(RuntimeError, match="No live LLM provider credentials"):
        gateway.complete(messages=[{"role": "user", "content": "test"}])

    assert gateway.telemetry.total_calls == 0
    assert gateway.telemetry.failed_calls == 1


def test_live_gateway_records_provider_fallback_metrics(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    cfg = Settings(
        data_dir=tmp_path,
        chroma_persist_dir=tmp_path / "chroma",
        upload_dir=tmp_path / "uploads",
        gemini_api_key="",
        openai_api_key="",
        llm_max_retries=0,
    )
    gateway = LiteLLMGateway(cfg, require_live=True)

    def fake_call(model, messages, temperature, max_tokens, response_format=None):
        if model == cfg.primary_llm_model:
            raise RuntimeError("simulated primary provider failure")
        return LLMResponse(
            content="ok",
            model_used=model,
            latency_ms=125.0,
            token_usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            estimated_cost_usd=0.001,
        )

    monkeypatch.setattr(gateway, "_call_litellm", fake_call)
    response = gateway.complete(messages=[{"role": "user", "content": "test"}])

    assert response.model_used == cfg.fallback_llm_model
    assert response.used_fallback is True
    assert gateway.telemetry.provider_errors == 1
    assert gateway.telemetry.failed_calls == 0
    assert gateway.telemetry.fallback_calls == 1
    assert gateway.telemetry.calls_by_model == {cfg.fallback_llm_model: 1}
    assert gateway.telemetry.model_metrics[cfg.primary_llm_model].failed_calls == 1
    fallback_metrics = gateway.telemetry.model_metrics[cfg.fallback_llm_model]
    assert fallback_metrics.fallback_calls == 1
    assert fallback_metrics.total_tokens == 12
    assert fallback_metrics.total_cost_usd == 0.001


def test_finetuning_splits_and_baselines(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ft_dir = tmp_path / "ft"
    generate_synthetic_dataset(data_dir)
    splits = prepare_finetuning_splits(data_dir=data_dir, output_dir=ft_dir)
    assert splits["total"] == 42  # 45 total minus 3 scanned_style docs without OCR text
    assert splits["train"] > splits["val"]
    assert splits["test"] >= 1

    split_rows = {
        split: [
            json.loads(line)
            for line in (ft_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        for split in ("train", "val", "test")
    }
    patient_splits: dict[str, set[str]] = {}
    for split, rows in split_rows.items():
        for row in rows:
            patient_splits.setdefault(row["patient_id"], set()).add(split)
    assert all(len(splits_for_patient) == 1 for splits_for_patient in patient_splits.values())

    document_splits = {
        row["document_id"]: split
        for split, rows in split_rows.items()
        for row in rows
    }
    assert document_splits["DOC-001"] == document_splits["DOC-037"]

    res = evaluate_classification_baselines(split_dir=ft_dir)
    assert res["rule_baseline"]["accuracy"] >= 0.9
    assert res["supervised_tfidf"]["accuracy"] >= 0.9


def test_finetuning_duplicate_links_stay_together_across_patient_ids(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ft_dir = tmp_path / "ft"
    generate_synthetic_dataset(data_dir)

    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    duplicate = next(entry for entry in manifest if entry["document_id"] == "DOC-037")
    duplicate["patient_id"] = "PAT-013"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    prepare_finetuning_splits(data_dir=data_dir, output_dir=ft_dir)

    document_splits = {
        json.loads(line)["document_id"]: split
        for split in ("train", "val", "test")
        for line in (ft_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    }
    assert document_splits["DOC-001"] == document_splits["DOC-037"]
    assert document_splits["DOC-038"] == document_splits["DOC-037"]
