"""Configuration schemas for director_core."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Self

from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator

DriverKind = Literal["strict", "agentic"]
OnMaxDeflections = Literal["nudge", "force_choice", "auto_fallback"]

_ENV_PROVIDER_SPECS: tuple[tuple[str, str | None, str, str | None, str | None], ...] = (
    ("groq", "GROQ_API_KEY", "GROQ_MODEL", "groq/llama-3.3-70b-versatile", None),
    (
        "nvidia_nim",
        "NVIDIA_NIM_API_KEY",
        "NVIDIA_NIM_MODEL",
        "nvidia_nim/minimaxai/minimax-m3.1-flash",
        None,
    ),
    ("nvidia_nim_fallback", "NVIDIA_NIM_API_KEY", "NVIDIA_NIM_FALLBACK_MODEL", None, None),
    ("mistral", "MISTRAL_API_KEY", "MISTRAL_MODEL", "mistral/mistral-medium-latest", None),
    ("together_ai", "TOGETHER_API_KEY", "TOGETHER_MODEL", None, None),
    ("deepseek", "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "deepseek/deepseek-chat", None),
    ("ollama", None, "OLLAMA_MODEL", None, "OLLAMA_API_BASE"),
)


def load_env_file(env_file: str | Path | None = None) -> bool:
    """Load environment variables from a .env file without overriding existing OS env vars."""
    if env_file is not None:
        return load_dotenv(dotenv_path=Path(env_file), override=False)
    discovered = find_dotenv(usecwd=True)
    if discovered:
        return load_dotenv(dotenv_path=discovered, override=False)
    return False


class GuardrailPolicy(BaseModel):
    """Developer-configurable guardrail and narrative freedom policy."""

    enforce_known_facts: bool = True
    block_forbidden_revelations: bool = True
    restrict_decision_categories: bool = True
    clamp_state_deltas: bool = True
    enforce_expression_enum: bool = True
    allow_unscripted_events: bool = False
    max_deflections: int | None = Field(default=3, ge=0)
    on_max_deflections: OnMaxDeflections = "nudge"
    max_probes_per_scene: int | None = Field(default=3, ge=1)
    max_validation_retries: int = Field(default=2, ge=0)
    max_input_chars: int = Field(default=500, ge=1)

    @classmethod
    def strict(cls) -> Self:
        """Preset for tightly controlled narrative rails."""
        return cls()

    @classmethod
    def balanced(cls) -> Self:
        """Preset allowing unscripted side-events while preserving secrets and bounds."""
        return cls(
            restrict_decision_categories=False,
            allow_unscripted_events=True,
            max_probes_per_scene=None,
        )

    @classmethod
    def unrestricted(cls) -> Self:
        """Preset disabling rail enforcement for open sandbox play."""
        return cls(
            enforce_known_facts=False,
            block_forbidden_revelations=False,
            restrict_decision_categories=False,
            clamp_state_deltas=False,
            enforce_expression_enum=False,
            allow_unscripted_events=True,
            max_deflections=None,
            max_probes_per_scene=None,
        )


class ProviderEndpoint(BaseModel):
    """Single OpenAI-compatible or LiteLLM provider configuration (keys & models via .env/env)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    model: str | None = None
    model_env: str | None = None
    api_base: str | None = None
    api_base_env: str | None = None
    api_key_env: str | None = None
    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    max_tokens: int = Field(default=700, ge=64)
    extra_headers: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_model_source(self) -> Self:
        if not self.model and not self.model_env:
            raise ValueError(f"Provider '{self.name}' requires either 'model' or 'model_env'.")
        return self

    def resolve_model(self, env_file: str | Path | None = None) -> str:
        """Resolve model name from model_env (.env/env) first, falling back to model."""
        if self.model_env:
            val = os.getenv(self.model_env)
            if val is None:
                load_env_file(env_file)
                val = os.getenv(self.model_env)
            if val:
                return val.strip()
        if self.model:
            return self.model
        raise ValueError(
            f"Provider '{self.name}' has no 'model' fallback and '{self.model_env}' is unset."
        )

    def resolve_api_base(self, env_file: str | Path | None = None) -> str | None:
        """Resolve optional api_base from api_base_env (.env/env) or static api_base."""
        if self.api_base_env:
            val = os.getenv(self.api_base_env)
            if val is None:
                load_env_file(env_file)
                val = os.getenv(self.api_base_env)
            if val:
                return val.strip()
        return self.api_base

    def resolve_api_key(self, env_file: str | Path | None = None) -> str | None:
        """Load .env if present and look up the configured environment variable name."""
        if not self.api_key_env:
            return None
        value = os.getenv(self.api_key_env)
        if value is None:
            load_env_file(env_file)
            value = os.getenv(self.api_key_env)
        return value.strip() if value and value.strip() else None


class DirectorConfig(BaseModel):
    """Top-level configuration for DirectorEngine."""

    default_driver: DriverKind = "strict"
    default_guardrails: GuardrailPolicy = Field(default_factory=GuardrailPolicy.strict)
    providers: list[ProviderEndpoint] = Field(default_factory=list)
    auto_load_env: bool = True
    env_file: str | None = None
    text_timeout_s: float = Field(default=15.0, gt=0.0)
    asset_timeout_s: float = Field(default=300.0, gt=0.0)
    history_window: int = Field(default=8, ge=0)

    @classmethod
    def from_env(
        cls,
        env_file: str | Path | None = None,
        *,
        default_driver: DriverKind = "strict",
        default_guardrails: GuardrailPolicy | None = None,
    ) -> Self:
        """Build DirectorConfig with active providers and model names loaded from .env/env."""
        load_env_file(env_file)
        endpoints: list[ProviderEndpoint] = []

        for name, key_env, model_env, default_model, base_env in _ENV_PROVIDER_SPECS:
            if key_env is not None:
                if not os.getenv(key_env):
                    continue
                if default_model is None and not os.getenv(model_env):
                    continue
            elif not os.getenv(model_env):
                continue

            endpoints.append(
                ProviderEndpoint(
                    name=name,
                    model=default_model,
                    model_env=model_env,
                    api_key_env=key_env,
                    api_base_env=base_env,
                )
            )

        return cls(
            default_driver=default_driver,
            default_guardrails=default_guardrails or GuardrailPolicy.strict(),
            providers=endpoints,
            env_file=str(env_file) if env_file is not None else None,
        )
