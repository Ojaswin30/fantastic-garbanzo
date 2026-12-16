"""StrictDriver wrapping LiteLLM + Instructor with multi-provider fallback."""

from __future__ import annotations

import os
from collections.abc import Callable
from time import perf_counter
from typing import Any

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import instructor
import litellm

from ..schemas import (
    DirectorConfig,
    GameState,
    GuardrailPolicy,
    ProviderEndpoint,
    RawAITurnOutput,
    SceneSpec,
    StoryDefinition,
    UsageMetadata,
)
from .base import DriverResponse


def _extract_tokens(completion: Any) -> tuple[int, int]:
    usage = getattr(completion, "usage", None)
    if usage is None and isinstance(completion, dict):
        usage = completion.get("usage")
    if usage is None:
        return 0, 0
    if isinstance(usage, dict):
        return int(usage.get("prompt_tokens", 0) or 0), int(usage.get("completion_tokens", 0) or 0)
    return (
        int(getattr(usage, "prompt_tokens", 0) or 0),
        int(getattr(usage, "completion_tokens", 0) or 0),
    )


class StrictDriver:
    """Structured single-turn driver using LiteLLM + Instructor with provider fallback."""

    def __init__(
        self,
        *,
        completion_fn: Callable[..., Any] | None = None,
        mode: instructor.Mode = instructor.Mode.JSON,
    ) -> None:
        self._completion_fn = completion_fn or litellm.acompletion
        self._mode = mode
        self._client = instructor.from_litellm(self._completion_fn, mode=self._mode)

    async def _call_endpoint(
        self,
        endpoint: ProviderEndpoint,
        messages: list[dict[str, str]],
        policy: GuardrailPolicy,
        config: DirectorConfig,
    ) -> DriverResponse:
        model_name = endpoint.resolve_model(config.env_file)
        kwargs: dict[str, Any] = {
            "model": model_name,
            "response_model": RawAITurnOutput,
            "messages": messages,
            "max_retries": max(1, policy.max_validation_retries),
            "temperature": endpoint.temperature,
            "max_tokens": endpoint.max_tokens,
            "timeout": config.text_timeout_s,
            "num_retries": 0,
        }
        api_key = endpoint.resolve_api_key(config.env_file)
        if api_key is not None:
            kwargs["api_key"] = api_key
        api_base = endpoint.resolve_api_base(config.env_file)
        if api_base is not None:
            kwargs["api_base"] = api_base
        if endpoint.extra_headers:
            kwargs["extra_headers"] = endpoint.extra_headers

        t0 = perf_counter()
        parsed, completion = await self._client.chat.completions.create_with_completion(**kwargs)
        latency_ms = round((perf_counter() - t0) * 1000.0, 2)
        prompt_toks, comp_toks = _extract_tokens(completion)

        return DriverResponse(
            raw_output=parsed,
            usage=UsageMetadata(
                driver="strict",
                provider=endpoint.name,
                model=model_name,
                prompt_tokens=prompt_toks,
                completion_tokens=comp_toks,
                latency_ms=latency_ms,
            ),
        )

    async def generate_turn(
        self,
        *,
        story: StoryDefinition,
        scene: SceneSpec,
        state: GameState,
        policy: GuardrailPolicy,
        config: DirectorConfig,
        messages: list[dict[str, str]],
    ) -> DriverResponse:
        if not config.providers:
            raise RuntimeError("No providers configured in DirectorConfig.providers.")

        errors: list[str] = []
        for endpoint in config.providers:
            try:
                return await self._call_endpoint(endpoint, messages, policy, config)
            except Exception as exc:  # noqa: BLE001 - fall back across providers
                errors.append(f"{endpoint.name} ({endpoint.model or endpoint.model_env}): {exc}")

        raise RuntimeError("All StrictDriver providers failed: " + " | ".join(errors))
