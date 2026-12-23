"""LiteLLM gateway providing multi-provider routing, automatic fallback, retries, and telemetry."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from src.config import Settings, get_settings
from src.logging_config import get_logger

logger = get_logger("llm_gateway.gateway")

# Approximate per-1K token USD pricing fallback when litellm cost lookup is unavailable
_FALLBACK_PRICING_PER_1K: dict[str, tuple[float, float]] = {
    "gemini/gemini-2.5-flash": (0.00015, 0.00060),
    "gemini/gemini-2.0-flash": (0.00010, 0.00040),
    "openai/gpt-4o-mini": (0.00015, 0.00060),
    "openai/gpt-4o": (0.00250, 0.01000),
}


@dataclass
class LLMResponse:
    content: str
    model_used: str
    latency_ms: float
    token_usage: dict[str, int]
    estimated_cost_usd: float
    used_fallback: bool = False


@dataclass
class ModelTelemetry:
    calls: int = 0
    failed_calls: int = 0
    fallback_calls: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0


@dataclass
class GatewayTelemetry:
    total_calls: int = 0
    failed_calls: int = 0
    provider_errors: int = 0
    fallback_calls: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    calls_by_model: dict[str, int] = field(default_factory=dict)
    model_metrics: dict[str, ModelTelemetry] = field(default_factory=dict)


class LiteLLMGateway:
    """Unified LLM gateway with primary/fallback routing, retries, and cost tracking."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        force_offline: bool = False,
        require_live: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        if force_offline and require_live:
            raise ValueError("A gateway cannot be forced offline and require live responses.")
        self.force_offline = force_offline
        self.require_live = require_live
        self.telemetry = GatewayTelemetry()
        self._sync_env_keys()

    def _sync_env_keys(self) -> None:
        if self.settings.gemini_api_key and not os.environ.get("GEMINI_API_KEY"):
            os.environ["GEMINI_API_KEY"] = self.settings.gemini_api_key
        if self.settings.openai_api_key and not os.environ.get("OPENAI_API_KEY"):
            os.environ["OPENAI_API_KEY"] = self.settings.openai_api_key

    def has_live_credentials(self, model: str | None = None) -> bool:
        if self.force_offline:
            return False
        target = model or self.settings.primary_llm_model
        if target.startswith("gemini/"):
            return bool(self.settings.gemini_api_key or os.environ.get("GEMINI_API_KEY"))
        if target.startswith("openai/"):
            return bool(self.settings.openai_api_key or os.environ.get("OPENAI_API_KEY"))
        return bool(
            self.settings.gemini_api_key
            or os.environ.get("GEMINI_API_KEY")
            or self.settings.openai_api_key
            or os.environ.get("OPENAI_API_KEY")
        )

    def has_live_provider(self, model: str | None = None) -> bool:
        """Return whether the requested or configured fallback provider has credentials."""
        primary = model or self.settings.primary_llm_model
        if self.has_live_credentials(primary):
            return True
        fallback = self.settings.fallback_llm_model
        return bool(fallback and fallback != primary and self.has_live_credentials(fallback))

    def _estimate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        in_rate, out_rate = _FALLBACK_PRICING_PER_1K.get(model, (0.0002, 0.0006))
        return round((prompt_tokens / 1000.0) * in_rate + (completion_tokens / 1000.0) * out_rate, 6)

    def _call_litellm(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        import litellm

        t0 = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": self.settings.llm_timeout_seconds,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        resp = litellm.completion(**kwargs)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        content = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        t_tok = int(getattr(usage, "total_tokens", p_tok + c_tok) or (p_tok + c_tok))

        try:
            cost = float(litellm.completion_cost(completion_response=resp))
        except Exception:
            cost = self._estimate_cost(model, p_tok, c_tok)

        return LLMResponse(
            content=content,
            model_used=model,
            latency_ms=latency_ms,
            token_usage={
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": t_tok,
            },
            estimated_cost_usd=round(cost, 6),
        )

    def complete(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Execute an LLM completion with retries and provider fallback."""
        primary = model or self.settings.primary_llm_model
        fallback = self.settings.fallback_llm_model
        models_to_try = [primary]
        if fallback and fallback != primary and self.has_live_credentials(fallback):
            models_to_try.append(fallback)

        last_exc: Exception | None = None
        for m_idx, target_model in enumerate(models_to_try):
            if not self.has_live_credentials(target_model):
                continue
            for attempt in range(self.settings.llm_max_retries + 1):
                try:
                    res = self._call_litellm(
                        model=target_model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        response_format=response_format,
                    )
                    res.used_fallback = m_idx > 0
                    self._record_telemetry(res)
                    return res
                except Exception as exc:
                    last_exc = exc
                    self.telemetry.provider_errors += 1
                    model_metrics = self.telemetry.model_metrics.setdefault(
                        target_model,
                        ModelTelemetry(),
                    )
                    model_metrics.failed_calls += 1
                    logger.warning(
                        "LLM call failed (model=%s, attempt=%d): %s",
                        target_model,
                        attempt + 1,
                        exc,
                    )
                    if attempt < self.settings.llm_max_retries:
                        time.sleep(min(2**attempt * 0.5, 2.0))

        if self.require_live or not self.settings.allow_offline_llm_fallback:
            self.telemetry.failed_calls += 1
            message = "Live LLM call failed; offline fallback was not used."
            if last_exc:
                raise RuntimeError(message) from last_exc
            raise RuntimeError("No live LLM provider credentials are configured.")

        # Deterministic offline fallback response when no API credentials exist
        response = LLMResponse(
            content="",
            model_used="offline_deterministic",
            latency_ms=1.0,
            token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            estimated_cost_usd=0.0,
            used_fallback=True,
        )
        self._record_telemetry(response)
        return response

    def _record_telemetry(self, res: LLMResponse) -> None:
        self.telemetry.total_calls += 1
        if res.used_fallback:
            self.telemetry.fallback_calls += 1
        self.telemetry.total_tokens += res.token_usage.get("total_tokens", 0)
        self.telemetry.total_cost_usd = round(
            self.telemetry.total_cost_usd + res.estimated_cost_usd, 6
        )
        self.telemetry.total_latency_ms = round(
            self.telemetry.total_latency_ms + res.latency_ms, 2
        )
        self.telemetry.calls_by_model[res.model_used] = (
            self.telemetry.calls_by_model.get(res.model_used, 0) + 1
        )
        model_metrics = self.telemetry.model_metrics.setdefault(
            res.model_used,
            ModelTelemetry(),
        )
        model_metrics.calls += 1
        if res.used_fallback:
            model_metrics.fallback_calls += 1
        model_metrics.total_tokens += res.token_usage.get("total_tokens", 0)
        model_metrics.total_cost_usd = round(
            model_metrics.total_cost_usd + res.estimated_cost_usd,
            6,
        )
        model_metrics.total_latency_ms = round(
            model_metrics.total_latency_ms + res.latency_ms,
            2,
        )
