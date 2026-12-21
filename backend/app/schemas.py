"""HTTP API schemas for the FastAPI game backend (never exposes hidden story data)."""

from __future__ import annotations

from director_core import DriverKind, EndingSpec, GameState, SceneSpec, TurnResult
from pydantic import BaseModel, Field


class DecisionPromptView(BaseModel):
    """Player-safe summary of a scene's decision option."""

    id: str
    description: str


class SceneSummary(BaseModel):
    """Client-safe projection of SceneSpec (excludes forbidden_revelations/keywords)."""

    id: str
    title: str
    location: str
    situation: str
    participants: list[str]
    allowed_decisions: list[DecisionPromptView]

    @classmethod
    def from_scene(cls, scene: SceneSpec) -> SceneSummary:
        return cls(
            id=scene.id,
            title=scene.title,
            location=scene.location,
            situation=scene.situation,
            participants=list(scene.participants),
            allowed_decisions=[
                DecisionPromptView(id=d.id, description=d.description)
                for d in scene.allowed_decisions
            ],
        )


class SessionCreateRequest(BaseModel):
    """Optional metadata when starting a new game session."""

    player_id: str | None = None


class SessionView(BaseModel):
    """Current playable session state and safe scene metadata."""

    session_id: str
    state: GameState
    scene: SceneSummary | None = None
    ending: EndingSpec | None = None
    asset_keys: dict[str, str] = Field(default_factory=dict)


class TurnRequest(BaseModel):
    """Player utterance submitted to the active scene."""

    player_input: str = Field(min_length=1, max_length=1000)
    driver: DriverKind | None = None


class UnlockClueRequest(BaseModel):
    """Clue ID discovered via 2.5D room interaction."""

    clue_id: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9_-]+$")


class TurnAPIResponse(BaseModel):
    """Validated turn outcome returned to Godot / web clients."""

    session_id: str
    turn: TurnResult
    state: GameState
    scene: SceneSummary | None = None
    ending: EndingSpec | None = None
    asset_keys: dict[str, str] = Field(default_factory=dict)


class SaveRequest(BaseModel):
    """Named save slot request."""

    slot_name: str = Field(default="autosave", min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class SaveSlotSummary(BaseModel):
    """Metadata for a saved game slot."""

    slot_name: str
    story_id: str
    player_id: str | None = None
    current_scene_id: str
    ended: bool
    saved_at: str


class HealthResponse(BaseModel):
    """Server health and configured provider names (never exposes secrets)."""

    status: str
    story_id: str
    story_title: str
    providers: list[str]
