"""Story definition schemas loaded from JSON/YAML."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from .config import DriverKind, GuardrailPolicy

DEFAULT_EXPRESSIONS: tuple[str, ...] = (
    "Neutral",
    "Happy",
    "Sad",
    "Angry",
    "Surprised",
    "Suspicious",
    "Afraid",
    "Determined",
)


class CharacterProfile(BaseModel):
    """Defines a character's identity, personality, speech traits, and fallback lines."""

    id: str
    name: str
    role: str
    bio: str = ""
    temperament: str = "balanced"
    speech_style: str = "natural"
    base_patience: int = Field(default=2, ge=0)
    max_questions_per_turn: int | None = Field(default=2, ge=0)
    deflection_style: str = (
        "Deflect extra or off-topic questions in character without acting like an AI assistant."
    )
    initial_mood: str = "Neutral"
    allowed_expressions: list[str] = Field(
        default_factory=lambda: list(DEFAULT_EXPRESSIONS),
        min_length=1,
    )
    fallback_lines: dict[str, str] = Field(default_factory=dict)


class DeltaBounds(BaseModel):
    """Per-turn numeric clamping bounds for traits and relationships."""

    trait_min: int = -10
    trait_max: int = 10
    likeability_min: int = -10
    likeability_max: int = 10
    trust_min: int = -10
    trust_max: int = 10
    per_trait_bounds: dict[str, tuple[int, int]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_bounds_order(self) -> DeltaBounds:
        if self.trait_min > self.trait_max:
            raise ValueError(f"trait_min ({self.trait_min}) > trait_max ({self.trait_max})")
        if self.likeability_min > self.likeability_max:
            raise ValueError(
                f"likeability_min ({self.likeability_min}) > likeability_max ({self.likeability_max})"
            )
        if self.trust_min > self.trust_max:
            raise ValueError(f"trust_min ({self.trust_min}) > trust_max ({self.trust_max})")
        for trait, (low, high) in self.per_trait_bounds.items():
            if low > high:
                raise ValueError(f"per_trait_bounds['{trait}'] has min ({low}) > max ({high})")
        return self


class DecisionOption(BaseModel):
    """Canonical decision outcome for a SceneSpec."""

    id: str
    description: str
    next_scene_id: str | None = None
    flag_effects: dict[str, bool] = Field(default_factory=dict)
    unlock_information: list[str] = Field(default_factory=list)
    ends_story: bool = False


class SceneSpec(BaseModel):
    """Scoped definition of a single decision point or narrative scene."""

    id: str
    title: str
    situation: str
    location: str = ""
    participants: list[str] = Field(min_length=1)
    known_facts: list[str] = Field(default_factory=list)
    discoverable_clues: list[str] = Field(default_factory=list)
    forbidden_revelations: list[str] = Field(default_factory=list)
    forbidden_keywords: list[str] = Field(default_factory=list)
    allowed_decisions: list[DecisionOption] = Field(default_factory=list)
    default_decision_id: str | None = None
    delta_bounds: DeltaBounds = Field(default_factory=DeltaBounds)
    driver: DriverKind | None = None
    guardrails: GuardrailPolicy | None = None

    @model_validator(mode="after")
    def _validate_default_decision(self) -> SceneSpec:
        if self.default_decision_id is not None:
            decision_ids = {d.id for d in self.allowed_decisions}
            if self.default_decision_id not in decision_ids:
                raise ValueError(
                    f"default_decision_id '{self.default_decision_id}' not in allowed_decisions"
                )
        return self


class EndingSpec(BaseModel):
    """Condition-matched story ending."""

    id: str
    title: str
    narration: str
    required_flags: dict[str, bool] = Field(default_factory=dict)
    min_likeability: dict[str, int] = Field(default_factory=dict)
    min_trust: dict[str, int] = Field(default_factory=dict)
    min_traits: dict[str, int] = Field(default_factory=dict)
    priority: int = 0


class StoryDefinition(BaseModel):
    """Complete authored story container."""

    story_id: str
    title: str
    opening_scene_id: str
    initial_traits: dict[str, int] = Field(default_factory=dict)
    initial_flags: dict[str, bool] = Field(default_factory=dict)
    initial_information: list[str] = Field(default_factory=list)
    characters: dict[str, CharacterProfile]
    scenes: dict[str, SceneSpec]
    endings: dict[str, EndingSpec]
