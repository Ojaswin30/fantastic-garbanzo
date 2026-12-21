"""Asset resolution protocol (static in v1.0, async local GPU ready for Phase 5)."""

from __future__ import annotations

from typing import Protocol


class AssetProvider(Protocol):
    """Abstract interface for resolving character portraits and scene backgrounds."""

    async def resolve_portrait(
        self,
        character_id: str,
        expression: str,
        *,
        custom_prompt: str | None = None,
        timeout_s: float = 300.0,
    ) -> str:
        """Return an asset key, URI, or local file path for the requested expression."""
        ...


class StaticAssetProvider:
    """Default v1.0 provider mapping character + expression to deterministic asset keys."""

    def __init__(self, prefix: str = "portraits") -> None:
        self.prefix = prefix

    async def resolve_portrait(
        self,
        character_id: str,
        expression: str,
        *,
        custom_prompt: str | None = None,
        timeout_s: float = 300.0,
    ) -> str:
        """Return deterministic key such as 'portraits/elena/suspicious'."""
        return f"{self.prefix}/{character_id}/{expression.lower()}"
