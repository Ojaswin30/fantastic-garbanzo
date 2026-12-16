"""FastAPI application wrapping DirectorEngine for Godot 4 / web clients."""

from __future__ import annotations

from uuid import uuid4

from director_core import (
    BaseDriver,
    DirectorConfig,
    DirectorEngine,
    GameState,
    load_story,
)
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .config import BackendSettings
from .schemas import (
    HealthResponse,
    SaveRequest,
    SaveSlotSummary,
    SceneSummary,
    SessionCreateRequest,
    SessionView,
    TurnAPIResponse,
    TurnRequest,
    UnlockClueRequest,
)
from .storage import JsonSessionStore


async def _resolve_scene_assets(
    engine: DirectorEngine, state: GameState, expressions_override: dict[str, str] | None = None
) -> dict[str, str]:
    scene = engine.story.scenes.get(state.current_scene_id)
    if scene is None:
        return {}
    assets: dict[str, str] = {}
    for char_id in scene.participants:
        rel = state.relationships.get(char_id)
        expr = (
            (expressions_override or {}).get(char_id)
            or (rel.current_mood if rel else None)
            or "Neutral"
        )
        assets[char_id] = await engine.asset_provider.resolve_portrait(char_id, expr)
    return assets


def create_app(
    settings: BackendSettings | None = None,
    *,
    config: DirectorConfig | None = None,
    strict_driver: BaseDriver | None = None,
    agentic_driver: BaseDriver | None = None,
) -> FastAPI:
    """Create configured FastAPI app instance (dependency-injectable for tests)."""
    cfg_settings = settings or BackendSettings.from_env()
    story = load_story(cfg_settings.story_dir)
    director_cfg = config or DirectorConfig.from_env()
    engine = DirectorEngine(
        story,
        config=director_cfg,
        strict_driver=strict_driver,
        agentic_driver=agentic_driver,
    )
    store = JsonSessionStore(cfg_settings.data_dir)

    app = FastAPI(title="Controlled AI Narrative Game Backend", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    async def _build_session_view(
        session_id: str, state: GameState, expr_map: dict[str, str] | None = None
    ) -> SessionView:
        scene = None if state.ended else SceneSummary.from_scene(story.scenes[state.current_scene_id])
        ending = story.endings.get(state.ending_id) if state.ended and state.ending_id else None
        asset_keys = await _resolve_scene_assets(engine, state, expr_map)
        return SessionView(
            session_id=session_id,
            state=state,
            scene=scene,
            ending=ending,
            asset_keys=asset_keys,
        )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            story_id=story.story_id,
            story_title=story.title,
            providers=[p.name for p in engine.config.providers],
        )

    @app.post("/sessions", response_model=SessionView)
    async def create_session(req: SessionCreateRequest | None = None) -> SessionView:
        session_id = uuid4().hex[:12]
        state = engine.new_session()
        player_id = req.player_id if req else None
        store.save_session(session_id, state, player_id=player_id)
        return await _build_session_view(session_id, state)

    @app.get("/sessions/{session_id}", response_model=SessionView)
    async def get_session(session_id: str) -> SessionView:
        record = store.load_session(session_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return await _build_session_view(session_id, record.state)

    @app.post("/sessions/{session_id}/clues", response_model=SessionView)
    async def unlock_clue(session_id: str, req: UnlockClueRequest) -> SessionView:
        record = store.load_session(session_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Session not found")
        next_state = record.state.model_copy(deep=True)
        if req.clue_id not in next_state.unlocked_information:
            next_state.unlocked_information.append(req.clue_id)
            store.save_session(session_id, next_state, player_id=record.player_id)
        return await _build_session_view(session_id, next_state)

    @app.post("/sessions/{session_id}/turn", response_model=TurnAPIResponse)
    async def run_turn(session_id: str, req: TurnRequest) -> TurnAPIResponse:
        record = store.load_session(session_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Session not found")

        result, next_state = await engine.run_turn(
            record.state,
            req.player_input,
            driver=req.driver,
        )
        store.save_session(session_id, next_state, player_id=record.player_id)
        store.log_usage(session_id, record.player_id, result.usage)

        expr_map = {r.speaker_id: r.expression for r in result.reactions}
        scene = (
            None
            if next_state.ended
            else SceneSummary.from_scene(story.scenes[next_state.current_scene_id])
        )
        ending = (
            story.endings.get(next_state.ending_id)
            if next_state.ended and next_state.ending_id
            else None
        )
        asset_keys = await _resolve_scene_assets(engine, next_state, expr_map)
        return TurnAPIResponse(
            session_id=session_id,
            turn=result,
            state=next_state,
            scene=scene,
            ending=ending,
            asset_keys=asset_keys,
        )

    @app.post("/sessions/{session_id}/save", response_model=SaveSlotSummary)
    async def save_slot(session_id: str, req: SaveRequest) -> SaveSlotSummary:
        record = store.load_session(session_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return store.write_save_slot(req.slot_name, record.state)

    @app.get("/saves", response_model=list[SaveSlotSummary])
    async def list_saves() -> list[SaveSlotSummary]:
        return store.list_save_slots()

    @app.post("/sessions/load/{slot_name}", response_model=SessionView)
    async def load_slot(slot_name: str) -> SessionView:
        slot = store.read_save_slot(slot_name)
        if slot is None:
            raise HTTPException(status_code=404, detail="Save slot not found")
        session_id = uuid4().hex[:12]
        store.save_session(session_id, slot.state)
        return await _build_session_view(session_id, slot.state)

    return app


app = create_app()
