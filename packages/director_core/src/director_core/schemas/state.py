"""Serializable game-state schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RelationshipState(BaseModel):
    """Per-character relationship metrics tracked across scenes."""

    likeability: int = 0
    trust: int = 0
    current_mood: str = "Neutral"


class HistoryEntry(BaseModel):
    """Compact turn record retained in GameState for windowed context."""

    scene_id: str
    player_input: str
    reactions: list[dict[str, str]] = Field(default_factory=list)
    turn_status: str
    decision_id: str | None = None


class GameState(BaseModel):
    """Authoritative, JSON-serializable session state."""

    story_id: str
    current_scene_id: str
    completed_decisions: list[str] = Field(default_factory=list)
    player_profile: dict[str, int] = Field(default_factory=dict)
    relationships: dict[str, RelationshipState] = Field(default_factory=dict)
    story_flags: dict[str, bool] = Field(default_factory=dict)
    unlocked_information: list[str] = Field(default_factory=list)
    scene_probe_counts: dict[str, int] = Field(default_factory=dict)
    scene_deflection_counts: dict[str, int] = Field(default_factory=dict)
    recent_history: list[HistoryEntry] = Field(default_factory=list)
    ended: bool = False
    ending_id: str | None = None
