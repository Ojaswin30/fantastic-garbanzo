"""JSON file persistence for active sessions, save slots, and usage telemetry."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from director_core import GameState, UsageMetadata
from pydantic import BaseModel

from .schemas import SaveSlotSummary


class StoredSession(BaseModel):
    """Internal persisted record for an active gameplay session."""

    session_id: str
    player_id: str | None = None
    state: GameState
    updated_at: str


class StoredSaveSlot(BaseModel):
    """Internal persisted snapshot for a named save slot."""

    slot_name: str
    story_id: str
    state: GameState
    saved_at: str


class JsonSessionStore:
    """File-backed session, save-slot, and usage log repository."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.sessions_dir = data_dir / "sessions"
        self.saves_dir = data_dir / "saves"
        self.usage_file = data_dir / "usage.jsonl"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.saves_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(UTC).isoformat()

    def _session_path(self, session_id: str) -> Path:
        safe_id = "".join(c for c in session_id if c.isalnum() or c in "-_")
        return self.sessions_dir / f"{safe_id}.json"

    def _save_path(self, slot_name: str) -> Path:
        safe_slot = "".join(c for c in slot_name if c.isalnum() or c in "-_")
        return self.saves_dir / f"{safe_slot}.json"

    def save_session(
        self, session_id: str, state: GameState, player_id: str | None = None
    ) -> StoredSession:
        record = StoredSession(
            session_id=session_id,
            player_id=player_id,
            state=state,
            updated_at=self._now_iso(),
        )
        self._session_path(session_id).write_text(
            record.model_dump_json(indent=2), encoding="utf-8"
        )
        return record

    def load_session(self, session_id: str) -> StoredSession | None:
        path = self._session_path(session_id)
        if not path.is_file():
            return None
        return StoredSession.model_validate_json(path.read_text(encoding="utf-8"))

    def write_save_slot(self, slot_name: str, state: GameState) -> SaveSlotSummary:
        slot = StoredSaveSlot(
            slot_name=slot_name,
            story_id=state.story_id,
            state=state,
            saved_at=self._now_iso(),
        )
        self._save_path(slot_name).write_text(slot.model_dump_json(indent=2), encoding="utf-8")
        return SaveSlotSummary(
            slot_name=slot.slot_name,
            story_id=slot.story_id,
            current_scene_id=slot.state.current_scene_id,
            ended=slot.state.ended,
            saved_at=slot.saved_at,
        )

    def read_save_slot(self, slot_name: str) -> StoredSaveSlot | None:
        path = self._save_path(slot_name)
        if not path.is_file():
            return None
        return StoredSaveSlot.model_validate_json(path.read_text(encoding="utf-8"))

    def list_save_slots(self) -> list[SaveSlotSummary]:
        summaries: list[SaveSlotSummary] = []
        for path in sorted(self.saves_dir.glob("*.json")):
            slot = StoredSaveSlot.model_validate_json(path.read_text(encoding="utf-8"))
            summaries.append(
                SaveSlotSummary(
                    slot_name=slot.slot_name,
                    story_id=slot.story_id,
                    current_scene_id=slot.state.current_scene_id,
                    ended=slot.state.ended,
                    saved_at=slot.saved_at,
                )
            )
        return summaries

    def log_usage(
        self, session_id: str, player_id: str | None, usage: UsageMetadata
    ) -> None:
        entry = {
            "timestamp": self._now_iso(),
            "session_id": session_id,
            "player_id": player_id,
            **usage.model_dump(),
        }
        with self.usage_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
