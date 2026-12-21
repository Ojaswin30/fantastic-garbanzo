"""JSON file persistence for active sessions, save slots, and usage telemetry."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from director_core import GameState, UsageMetadata
from pydantic import BaseModel

from .schemas import SaveSlotSummary

logger = logging.getLogger(__name__)
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _atomic_write_text(path: Path, content: str) -> None:
    """Write content to a sibling temp file, fsync, close, and atomically replace path."""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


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
    player_id: str | None = None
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

    @staticmethod
    def _validate_name(value: str, label: str) -> str:
        if not _SAFE_NAME_RE.fullmatch(value):
            raise ValueError(f"Invalid {label}: {value!r}")
        return value

    def _session_path(self, session_id: str) -> Path:
        safe_id = self._validate_name(session_id, "session_id")
        return self.sessions_dir / f"{safe_id}.json"

    def _save_path(self, slot_name: str) -> Path:
        safe_slot = self._validate_name(slot_name, "slot_name")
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
        _atomic_write_text(self._session_path(session_id), record.model_dump_json(indent=2))
        return record

    def load_session(self, session_id: str) -> StoredSession | None:
        try:
            path = self._session_path(session_id)
        except ValueError:
            return None
        if not path.is_file():
            return None
        return StoredSession.model_validate_json(path.read_text(encoding="utf-8"))

    def write_save_slot(
        self, slot_name: str, state: GameState, player_id: str | None = None
    ) -> SaveSlotSummary:
        slot = StoredSaveSlot(
            slot_name=slot_name,
            story_id=state.story_id,
            player_id=player_id,
            state=state,
            saved_at=self._now_iso(),
        )
        _atomic_write_text(self._save_path(slot_name), slot.model_dump_json(indent=2))
        return SaveSlotSummary(
            slot_name=slot.slot_name,
            story_id=slot.story_id,
            player_id=slot.player_id,
            current_scene_id=slot.state.current_scene_id,
            ended=slot.state.ended,
            saved_at=slot.saved_at,
        )

    def read_save_slot(self, slot_name: str) -> StoredSaveSlot | None:
        try:
            path = self._save_path(slot_name)
        except ValueError:
            return None
        if not path.is_file():
            return None
        return StoredSaveSlot.model_validate_json(path.read_text(encoding="utf-8"))

    def list_save_slots(self, player_id: str | None = None) -> list[SaveSlotSummary]:
        summaries: list[SaveSlotSummary] = []
        for path in sorted(self.saves_dir.glob("*.json")):
            try:
                slot = StoredSaveSlot.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.warning("Skipping unreadable save slot file '%s': %s", path.name, exc)
                continue
            if player_id is not None and slot.player_id != player_id:
                continue
            summaries.append(
                SaveSlotSummary(
                    slot_name=slot.slot_name,
                    story_id=slot.story_id,
                    player_id=slot.player_id,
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
