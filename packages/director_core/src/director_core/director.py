"""Primary DirectorEngine entrypoint orchestrating drivers, guardrails, and state."""

from __future__ import annotations

import asyncio
import logging
from time import perf_counter

logger = logging.getLogger(__name__)

from .assets import AssetProvider, StaticAssetProvider
from .drivers.agentic_driver import AgenticDriver
from .drivers.base import BaseDriver, DriverResponse
from .drivers.strict_driver import StrictDriver
from .engine import (
    DirectorHooks,
    apply_turn_to_state,
    build_fallback_output,
    build_turn_messages,
    init_game_state,
    validate_and_sanitize,
)
from .engine.hooks import maybe_await
from .schemas import (
    DirectorConfig,
    DriverKind,
    GameState,
    GuardrailPolicy,
    RawAITurnOutput,
    SceneSpec,
    StoryDefinition,
    TurnResult,
    UsageMetadata,
    load_env_file,
)


class DirectorEngine:
    """High-level controlled narrative engine wrapping StrictDriver and AgenticDriver."""

    def __init__(
        self,
        story: StoryDefinition,
        config: DirectorConfig | None = None,
        *,
        strict_driver: BaseDriver | None = None,
        agentic_driver: BaseDriver | None = None,
        hooks: DirectorHooks | None = None,
        asset_provider: AssetProvider | None = None,
    ) -> None:
        self.story = story
        self.config = config or DirectorConfig()
        if self.config.auto_load_env:
            load_env_file(self.config.env_file)
        self.strict_driver: BaseDriver = strict_driver or StrictDriver()
        self.agentic_driver: BaseDriver = agentic_driver or AgenticDriver()
        self.hooks = hooks or DirectorHooks()
        self.asset_provider: AssetProvider = asset_provider or StaticAssetProvider()

    def new_session(self) -> GameState:
        """Initialize a fresh GameState at the story's opening scene."""
        return init_game_state(self.story)

    def resolve_driver_kind(
        self, scene: SceneSpec, override: DriverKind | None = None
    ) -> DriverKind:
        """Resolve driver precedence: explicit call override -> scene -> config default."""
        return override or scene.driver or self.config.default_driver

    def resolve_policy(
        self, scene: SceneSpec, override: GuardrailPolicy | None = None
    ) -> GuardrailPolicy:
        """Resolve guardrail precedence: explicit call override -> scene -> config default."""
        return override or scene.guardrails or self.config.default_guardrails

    def _get_driver(self, kind: DriverKind) -> BaseDriver:
        return self.strict_driver if kind == "strict" else self.agentic_driver

    async def run_turn(
        self,
        state: GameState,
        player_input: str,
        *,
        driver: DriverKind | None = None,
        policy_override: GuardrailPolicy | None = None,
    ) -> tuple[TurnResult, GameState]:
        """Run one player turn through context slicing, AI driver, guardrails, and FSM."""
        if state.ended:
            scene = self.story.scenes[state.current_scene_id]
            fallback = build_fallback_output(self.story, scene, state, status_hint="default")
            result = TurnResult(
                turn_status="ended",
                reactions=fallback.reactions,
                analysis=fallback.analysis,
                ending_id=state.ending_id,
                used_fallback=True,
                warnings=["Story has already ended."],
                usage=UsageMetadata(
                    driver=self.config.default_driver,
                    provider="none",
                    model="none",
                ),
            )
            return result, state

        scene = self.story.scenes[state.current_scene_id]
        driver_kind = self.resolve_driver_kind(scene, driver)
        policy = self.resolve_policy(scene, policy_override)
        active_driver = self._get_driver(driver_kind)

        effective_input = player_input
        if self.hooks.before_turn is not None:
            modified = await maybe_await(self.hooks.before_turn(state, scene, player_input))
            if modified is not None:
                effective_input = modified

        pending_errors: list[str] | None = None
        accepted_raw: RawAITurnOutput | None = None
        accumulated_warnings: list[str] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        final_provider = "fallback"
        final_model = "none"
        calls_made = 0
        t0 = perf_counter()

        for attempt in range(policy.max_validation_retries + 1):
            messages = build_turn_messages(
                story=self.story,
                scene=scene,
                state=state,
                policy=policy,
                player_input=effective_input,
                history_window=self.config.history_window,
                correction_errors=pending_errors,
            )

            try:
                response: DriverResponse = await active_driver.generate_turn(
                    story=self.story,
                    scene=scene,
                    state=state,
                    policy=policy,
                    config=self.config,
                    messages=messages,
                )
            except Exception as exc:  # noqa: BLE001 - graceful fallback on provider outage
                logger.warning("Driver '%s' failed on scene '%s': %s", driver_kind, scene.id, exc)
                accumulated_warnings.append("AI provider unavailable; used in-character fallback.")
                break

            calls_made += 1
            total_prompt_tokens += response.usage.prompt_tokens
            total_completion_tokens += response.usage.completion_tokens
            final_provider = response.usage.provider
            final_model = response.usage.model

            custom_errors: list[str] = []
            if self.hooks.custom_validator is not None:
                custom_errors = await maybe_await(
                    self.hooks.custom_validator(response.raw_output, state, scene)
                )

            validation = validate_and_sanitize(
                response.raw_output,
                self.story,
                scene,
                policy,
                custom_errors=custom_errors,
            )
            if validation.valid:
                accepted_raw = validation.sanitized
                accumulated_warnings.extend(validation.warnings)
                break

            pending_errors = validation.errors
            logger.warning(
                "Guardrail validation failed (attempt %d/%d) in scene '%s': %s",
                attempt + 1,
                policy.max_validation_retries + 1,
                scene.id,
                "; ".join(validation.errors),
            )
            if "Blocked response that violated scene disclosure policy." not in accumulated_warnings:
                accumulated_warnings.append("Blocked response that violated scene disclosure policy.")

        used_fallback = False
        if accepted_raw is None:
            used_fallback = True
            accepted_raw = build_fallback_output(
                self.story, scene, state, status_hint="deflect", policy=policy
            )

        turn_usage = UsageMetadata(
            driver=driver_kind,
            provider=final_provider if not used_fallback else "fallback",
            model=final_model if not used_fallback else "none",
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            latency_ms=round((perf_counter() - t0) * 1000.0, 2),
            retries_used=max(0, calls_made - 1),
        )

        result, next_state, committed_decision = apply_turn_to_state(
            story=self.story,
            scene=scene,
            state=state,
            policy=policy,
            raw=accepted_raw,
            player_input=effective_input,
            usage=turn_usage,
            used_fallback=used_fallback,
            warnings=accumulated_warnings,
            history_window=self.config.history_window,
        )

        if committed_decision is not None and self.hooks.on_decision_commit is not None:
            await maybe_await(self.hooks.on_decision_commit(committed_decision, next_state, scene))

        if self.hooks.after_turn is not None:
            await maybe_await(self.hooks.after_turn(result, next_state))

        return result, next_state

    def run_turn_sync(
        self,
        state: GameState,
        player_input: str,
        *,
        driver: DriverKind | None = None,
        policy_override: GuardrailPolicy | None = None,
    ) -> tuple[TurnResult, GameState]:
        """Synchronous convenience wrapper around run_turn."""
        return asyncio.run(
            self.run_turn(
                state,
                player_input,
                driver=driver,
                policy_override=policy_override,
            )
        )
