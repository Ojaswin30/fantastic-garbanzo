"""AgenticDriver wrapping PydanticAI for multi-NPC and tool-assisted turns."""

from __future__ import annotations

import inspect
import os
from dataclasses import dataclass
from time import perf_counter
from typing import Any

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from ..engine.context_slicer import sanitize_player_input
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

_KNOWN_BASE_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "nvidia_nim": "https://integrate.api.nvidia.com/v1",
    "mistral": "https://api.mistral.ai/v1",
    "together_ai": "https://api.together.xyz/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "ollama": "http://localhost:11434/v1",
}

_KNOWN_KEY_ENVS: dict[str, str | None] = {
    "groq": "GROQ_API_KEY",
    "nvidia_nim": "NVIDIA_NIM_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "together_ai": "TOGETHER_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "ollama": None,
}


@dataclass
class TurnContextDeps:
    """Read-only dependencies exposed to PydanticAI agent tools."""

    story: StoryDefinition
    scene: SceneSpec
    state: GameState
    policy: GuardrailPolicy


def _resolve_openai_model(
    endpoint: ProviderEndpoint, env_file: str | None = None
) -> tuple[OpenAIChatModel, str]:
    """Build an OpenAIChatModel while preventing credential/host mismatches."""
    model_name = endpoint.resolve_model(env_file)
    base_url = endpoint.resolve_api_base(env_file)

    if "/" in model_name:
        prefix, stripped = model_name.split("/", 1)
        if prefix in _KNOWN_BASE_URLS:
            if base_url is None:
                name_matches = endpoint.name == prefix or endpoint.name.startswith(f"{prefix}_")
                expected_key_env = _KNOWN_KEY_ENVS.get(prefix)
                if endpoint.api_key_env is not None:
                    allowed = (
                        expected_key_env is not None
                        and endpoint.api_key_env == expected_key_env
                    )
                else:
                    allowed = name_matches
                if not allowed:
                    raise ValueError(
                        f"Provider '{endpoint.name}' cannot infer host for mismatched model "
                        f"prefix '{prefix}'. Set explicit api_base or matching provider/api_key_env."
                    )
                base_url = _KNOWN_BASE_URLS[prefix]
            model_name = stripped

    api_key = endpoint.resolve_api_key(env_file) or "no-key-required"
    provider = OpenAIProvider(base_url=base_url, api_key=api_key)
    return OpenAIChatModel(model_name, provider=provider), model_name


def _build_agent(instructions: str, retries: int) -> Agent[TurnContextDeps, RawAITurnOutput]:
    agent: Agent[TurnContextDeps, RawAITurnOutput] = Agent(
        output_type=RawAITurnOutput,
        deps_type=TurnContextDeps,
        instructions=instructions,
        retries=max(1, retries),
        defer_model_check=True,
    )

    @agent.tool
    def get_character_profile(ctx: RunContext[TurnContextDeps], npc_id: str) -> str:
        """Fetch an active scene participant's profile, temperament, and deflection style."""
        if not ctx.deps.policy.allow_unscripted_events and npc_id not in ctx.deps.scene.participants:
            return f"Character '{npc_id}' is not present in this scene."
        char = ctx.deps.story.characters.get(npc_id)
        if char is None:
            return f"Unknown character '{npc_id}'."
        return (
            f"{char.name} ({char.role}): temperament={char.temperament}, "
            f"speech_style={char.speech_style}, max_questions={char.max_questions_per_turn}, "
            f"deflection_style={char.deflection_style}"
        )

    @agent.tool
    def get_relationship_status(ctx: RunContext[TurnContextDeps], npc_id: str) -> str:
        """Fetch the player's current likeability, trust, and mood with an NPC."""
        rel = ctx.deps.state.relationships.get(npc_id)
        if rel is None:
            return f"No recorded relationship for '{npc_id}'."
        return f"{npc_id}: likeability={rel.likeability}, trust={rel.trust}, mood={rel.current_mood}"

    @agent.tool
    def check_unlocked_knowledge(ctx: RunContext[TurnContextDeps]) -> list[str]:
        """Return information items currently unlocked by the player."""
        return list(ctx.deps.state.unlocked_information)

    @agent.tool
    def get_scene_history_summary(ctx: RunContext[TurnContextDeps]) -> str:
        """Return compact summary of previous exchanges in the current scene."""
        max_chars = ctx.deps.policy.max_input_chars
        entries = [
            f"<player_utterance>{sanitize_player_input(h.player_input, max_chars)}</player_utterance>"
            f" -> {[r.get('dialogue', '') for r in h.reactions]}"
            for h in ctx.deps.state.recent_history
            if h.scene_id == ctx.deps.scene.id
        ]
        return "\n".join(entries) if entries else "No prior turns in this scene."

    return agent


class AgenticDriver:
    """Tool-enabled multi-NPC driver powered by PydanticAI."""

    def __init__(self, *, model_override: Any | None = None) -> None:
        self._model_override = model_override

    async def _run_with_model(
        self,
        *,
        model: Any,
        provider_name: str,
        model_label: str,
        settings: ModelSettings | None,
        deps: TurnContextDeps,
        messages: list[dict[str, str]],
        policy: GuardrailPolicy,
        config: DirectorConfig,
    ) -> DriverResponse:
        system_prompt = messages[0]["content"] if messages else ""
        user_prompt = "\n\n".join(m["content"] for m in messages[1:])
        agent = _build_agent(system_prompt, retries=policy.max_validation_retries)

        t0 = perf_counter()
        result = await agent.run(
            user_prompt,
            model=model,
            deps=deps,
            model_settings=settings,
            timeout=config.text_timeout_s,
        )
        latency_ms = round((perf_counter() - t0) * 1000.0, 2)
        usage_info = result.usage() if inspect.ismethod(result.usage) else result.usage

        return DriverResponse(
            raw_output=result.output,
            usage=UsageMetadata(
                driver="agentic",
                provider=provider_name,
                model=model_label,
                prompt_tokens=int(getattr(usage_info, "input_tokens", 0) or 0),
                completion_tokens=int(getattr(usage_info, "output_tokens", 0) or 0),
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
        deps = TurnContextDeps(story=story, scene=scene, state=state, policy=policy)

        if self._model_override is not None:
            model_name = getattr(self._model_override, "model_name", "custom")
            return await self._run_with_model(
                model=self._model_override,
                provider_name="override",
                model_label=str(model_name),
                settings=None,
                deps=deps,
                messages=messages,
                policy=policy,
                config=config,
            )

        if not config.providers:
            raise RuntimeError("No providers configured in DirectorConfig.providers.")

        errors: list[str] = []
        for endpoint in config.providers:
            try:
                model, model_label = _resolve_openai_model(endpoint, config.env_file)
                settings_kwargs: dict[str, Any] = {
                    "temperature": endpoint.temperature,
                    "max_tokens": endpoint.max_tokens,
                }
                if endpoint.extra_headers:
                    settings_kwargs["extra_headers"] = endpoint.extra_headers
                settings = ModelSettings(**settings_kwargs)
                return await self._run_with_model(
                    model=model,
                    provider_name=endpoint.name,
                    model_label=model_label,
                    settings=settings,
                    deps=deps,
                    messages=messages,
                    policy=policy,
                    config=config,
                )
            except Exception as exc:  # noqa: BLE001 - fall back across providers
                errors.append(f"{endpoint.name} ({endpoint.model or endpoint.model_env}): {exc}")

        raise RuntimeError("All AgenticDriver providers failed: " + " | ".join(errors))
