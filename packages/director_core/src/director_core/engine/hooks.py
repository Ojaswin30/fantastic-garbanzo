"""Developer-extensible lifecycle hooks for director_core."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from ..schemas import DecisionOption, GameState, RawAITurnOutput, SceneSpec, TurnResult

BeforeTurnHook = Callable[[GameState, SceneSpec, str], str | None | Awaitable[str | None]]
CustomValidatorHook = Callable[
    [RawAITurnOutput, GameState, SceneSpec], list[str] | Awaitable[list[str]]
]
DecisionCommitHook = Callable[[DecisionOption, GameState, SceneSpec], None | Awaitable[None]]
AfterTurnHook = Callable[[TurnResult, GameState], None | Awaitable[None]]


async def maybe_await(value: Any) -> Any:
    """Await coroutine/awaitable results while passing sync values straight through."""
    if inspect.isawaitable(value):
        return await value
    return value


@dataclass
class DirectorHooks:
    """Optional developer callbacks invoked during DirectorEngine.run_turn."""

    before_turn: BeforeTurnHook | None = None
    custom_validator: CustomValidatorHook | None = None
    on_decision_commit: DecisionCommitHook | None = None
    after_turn: AfterTurnHook | None = None
