"""Backend runtime settings loaded from environment / .env."""

from __future__ import annotations

import os
from pathlib import Path

from director_core.schemas import load_env_file
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORY_DIR = (
    REPO_ROOT / "packages" / "director_core" / "tests" / "fixtures" / "sample_mystery"
)
DEFAULT_DATA_DIR = REPO_ROOT / "backend" / "data"


class BackendSettings(BaseModel):
    """Configuration for the FastAPI narrative game server."""

    story_dir: Path = DEFAULT_STORY_DIR
    data_dir: Path = DEFAULT_DATA_DIR
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8000", "http://127.0.0.1:8000"]
    )
    allow_client_driver_override: bool = False
    api_key: str | None = None

    @classmethod
    def from_env(cls) -> BackendSettings:
        load_env_file()
        story_override = os.getenv("GAME_STORY_DIR")
        data_override = os.getenv("GAME_DATA_DIR")
        cors_override = os.getenv("GAME_CORS_ORIGINS")
        cors_origins = (
            [origin.strip() for origin in cors_override.split(",") if origin.strip()]
            if cors_override is not None
            else ["http://localhost:8000", "http://127.0.0.1:8000"]
        )
        allow_override = os.getenv("GAME_ALLOW_DRIVER_OVERRIDE", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        api_key = os.getenv("GAME_BACKEND_API_KEY") or None
        return cls(
            story_dir=Path(story_override) if story_override else DEFAULT_STORY_DIR,
            data_dir=Path(data_override) if data_override else DEFAULT_DATA_DIR,
            host=os.getenv("GAME_BACKEND_HOST", "127.0.0.1"),
            port=int(os.getenv("GAME_BACKEND_PORT", "8000")),
            cors_origins=cors_origins,
            allow_client_driver_override=allow_override,
            api_key=api_key,
        )
