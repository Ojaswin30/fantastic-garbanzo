"""Turn input/output and AI structured output schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .config import DriverKind

AggressionLevel = Literal["none", "low", "medium", "high"]
CooperationLevel = Literal["none", "low", "medium", "high"]
TurnStatus = Literal["probe", "deflect", "commit", "force_choice", "ended"]


class InputAnalysis(BaseModel):
    """Structured interpretation of the player's utterance."""

    intent: str
    tone: str
    emotion: str
    aggression: AggressionLevel = "low"
    cooperation: CooperationLevel = "medium"
    questions_detected: int = Field(default=0, ge=0)
    decision_category: str = "probe"
    is_off_topic: bool = False


class NPCReaction(BaseModel):
    """Single character reaction in a turn (supports 1 or more NPCs)."""

    speaker_id: str
    dialogue: str
    expression: str = "Neutral"
    mood_shift: str | None = None


class RelationshipDelta(BaseModel):
    """Numeric change proposed or applied to an NPC relationship."""

    likeability: int = 0
    trust: int = 0


class RawAITurnOutput(BaseModel):
    """Structured JSON schema produced by StrictDriver and AgenticDriver."""

    analysis: InputAnalysis
    proposed_trait_deltas: dict[str, int] = Field(default_factory=dict)
    proposed_relationship_deltas: dict[str, RelationshipDelta] = Field(default_factory=dict)
    reactions: list[NPCReaction] = Field(min_length=1)
    should_commit_decision: bool = False
    proposed_unscripted_flags: dict[str, bool] = Field(default_factory=dict)


class UsageMetadata(BaseModel):
    """Execution telemetry returned for external logging/cost tracking."""

    driver: DriverKind
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    retries_used: int = 0


class TurnResult(BaseModel):
    """Validated final turn output returned by DirectorEngine."""

    turn_status: TurnStatus
    reactions: list[NPCReaction]
    analysis: InputAnalysis
    applied_trait_deltas: dict[str, int] = Field(default_factory=dict)
    applied_relationship_deltas: dict[str, RelationshipDelta] = Field(default_factory=dict)
    next_scene_id: str | None = None
    ending_id: str | None = None
    used_fallback: bool = False
    warnings: list[str] = Field(default_factory=list)
    usage: UsageMetadata
