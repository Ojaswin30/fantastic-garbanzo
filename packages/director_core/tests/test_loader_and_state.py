"""Tests for StoryLoader, referential integrity, GameState serialization, and endings."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from director_core.engine import apply_turn_to_state, init_game_state, resolve_ending
from director_core.loader import load_story, validate_story_integrity
from director_core.schemas import (
    DeltaBounds,
    DirectorConfig,
    GameState,
    GuardrailPolicy,
    InputAnalysis,
    NPCReaction,
    ProviderEndpoint,
    RawAITurnOutput,
    UsageMetadata,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "sample_mystery"


def test_load_sample_mystery_directory() -> None:
    story = load_story(FIXTURE_DIR)
    assert story.story_id == "sample_mystery_001"
    assert story.opening_scene_id == "d1_trust"
    assert set(story.characters.keys()) == {"elena", "boris"}
    assert len(story.scenes) == 5
    assert len(story.endings) == 3
    assert story.scenes["d3_confrontation"].driver == "agentic"


def test_broken_scene_reference_raises(tmp_path: Path) -> None:
    (tmp_path / "story.yaml").write_text(
        """
story_id: broken
title: Broken Story
opening_scene_id: s1
characters:
  elena:
    id: elena
    name: Elena
    role: Keeper
scenes:
  s1:
    id: s1
    title: Start
    situation: Test
    participants: [elena]
    allowed_decisions:
      - id: go
        description: Go missing
        next_scene_id: missing_scene
endings: {}
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown scene 'missing_scene'"):
        load_story(tmp_path / "story.yaml")


def test_game_state_json_roundtrip_and_endings() -> None:
    story = load_story(FIXTURE_DIR)
    state = init_game_state(story)
    state.story_flags["trusted_elena"] = True
    state.story_flags["protected_evidence"] = True
    state.story_flags["truth_exposed"] = True
    state.relationships["elena"].trust = 5

    raw_json = state.model_dump_json()
    restored = GameState.model_validate_json(raw_json)
    assert restored == state

    ending = resolve_ending(story, restored)
    assert ending is not None
    assert ending.id == "truth_revealed"

    # Without truth exposed, trusted_elena routes to uneasy_alliance
    restored.story_flags["truth_exposed"] = False
    ending2 = resolve_ending(story, restored)
    assert ending2 is not None
    assert ending2.id == "uneasy_alliance"

    # Without trusted_elena or truth_exposed, falls back to dead_end_coverup
    restored.story_flags["trusted_elena"] = False
    ending3 = resolve_ending(story, restored)
    assert ending3 is not None
    assert ending3.id == "dead_end_coverup"


def _clear_env_cleanly(monkeypatch: pytest.MonkeyPatch, keys: tuple[str, ...]) -> None:
    for var in keys:
        if var not in os.environ:
            monkeypatch.setenv(var, "")
        monkeypatch.delenv(var, raising=False)


def test_provider_endpoint_forbids_raw_api_key_and_loads_from_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValidationError):
        ProviderEndpoint(
            name="groq",
            model="groq/llama-3.3-70b-versatile",
            api_key="gsk_hardcoded_secret",  # type: ignore[call-arg]
        )

    _clear_env_cleanly(monkeypatch, ("TEST_DIRECTOR_GROQ_KEY",))
    env_file = tmp_path / ".env"
    env_file.write_text("TEST_DIRECTOR_GROQ_KEY=from_dotenv_value\n", encoding="utf-8")

    endpoint = ProviderEndpoint(
        name="groq",
        model="groq/llama-3.3-70b-versatile",
        api_key_env="TEST_DIRECTOR_GROQ_KEY",
    )
    assert endpoint.resolve_api_key(env_file=env_file) == "from_dotenv_value"


def test_model_names_and_config_loaded_from_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env_cleanly(
        monkeypatch,
        (
            "GROQ_API_KEY",
            "GROQ_MODEL",
            "NVIDIA_NIM_API_KEY",
            "NVIDIA_NIM_MODEL",
            "NVIDIA_NIM_FALLBACK_MODEL",
            "MISTRAL_API_KEY",
            "TOGETHER_API_KEY",
            "DEEPSEEK_API_KEY",
            "OLLAMA_MODEL",
        ),
    )

    env_file = tmp_path / ".env"
    env_file.write_text(
        "NVIDIA_NIM_API_KEY=nim_test_key\n"
        "NVIDIA_NIM_MODEL=nvidia_nim/custom-model-from-env\n"
        "NVIDIA_NIM_FALLBACK_MODEL=nvidia_nim/backup-model-from-env\n",
        encoding="utf-8",
    )

    cfg = DirectorConfig.from_env(env_file=env_file)
    assert [p.name for p in cfg.providers] == ["nvidia_nim", "nvidia_nim_fallback"]
    assert cfg.providers[0].resolve_model(env_file) == "nvidia_nim/custom-model-from-env"
    assert cfg.providers[1].resolve_model(env_file) == "nvidia_nim/backup-model-from-env"
    assert cfg.providers[0].resolve_api_key(env_file) == "nim_test_key"


def test_schema_and_loader_edge_validations(tmp_path: Path) -> None:
    # Reversed delta bounds rejected
    with pytest.raises(ValidationError):
        DeltaBounds(trait_min=5, trait_max=-5)
    with pytest.raises(ValidationError):
        DeltaBounds(per_trait_bounds={"empathy": (4, 1)})

    # Empty allowed_expressions rejected; mismatched mapping key vs embedded id rejected
    (tmp_path / "bad_expr.yaml").write_text(
        """
story_id: s
title: S
opening_scene_id: s1
characters:
  elena:
    id: elena
    name: Elena
    role: Keeper
    allowed_expressions: []
scenes:
  s1:
    id: s1
    title: Start
    situation: Test
    participants: [elena]
endings: {}
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_story(tmp_path / "bad_expr.yaml")

    story = load_story(FIXTURE_DIR)
    mismatched = story.model_copy(deep=True)
    mismatched.endings["truth_revealed"].id = "other_ending"
    with pytest.raises(ValueError, match="does not match embedded id"):
        validate_story_integrity(mismatched)


def test_resolve_ending_returns_none_and_terminal_turn_marked_ended() -> None:
    story = load_story(FIXTURE_DIR)
    # Strip unconditional fallback ending so all remaining endings require flags
    conditional_only = story.model_copy(deep=True)
    conditional_only.endings.pop("dead_end_coverup")

    state = init_game_state(conditional_only)
    assert resolve_ending(conditional_only, state) is None

    state.current_scene_id = "d5_final"
    res, next_state, _ = apply_turn_to_state(
        story=conditional_only,
        scene=conditional_only.scenes["d5_final"],
        state=state,
        policy=GuardrailPolicy.strict(),
        raw=RawAITurnOutput(
            analysis=InputAnalysis(
                intent="decide",
                tone="firm",
                emotion="calm",
                decision_category="cover_up",
            ),
            reactions=[NPCReaction(speaker_id="elena", dialogue="So be it.", expression="Sad")],
            should_commit_decision=True,
        ),
        player_input="Bury it.",
        usage=UsageMetadata(driver="strict", provider="mock", model="mock"),
    )
    assert next_state.ended is True
    assert next_state.ending_id is None
    assert res.turn_status == "ended"
