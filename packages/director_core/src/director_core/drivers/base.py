"""Abstract driver interface and response contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..schemas import (
    DirectorConfig,
    GameState,
    GuardrailPolicy,
    RawAITurnOutput,
    SceneSpec,
    StoryDefinition,
    UsageMetadata,
)


@dataclass
class DriverResponse:
    """Raw structured output paired with execution telemetry."""

    raw_output: RawAITurnOutput
    usage: UsageMetadata


class BaseDriver(Protocol):
    """Protocol implemented by StrictDriver and AgenticDriver."""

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
        """Execute one structured AI turn using the provided scoped messages."""
        ...
