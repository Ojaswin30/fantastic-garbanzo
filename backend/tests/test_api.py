"""FastAPI backend integration tests using mocked director_core drivers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.app.config import BackendSettings
from backend.app.main import create_app
from director_core import InputAnalysis, NPCReaction, RawAITurnOutput, RelationshipDelta
from director_core.drivers.base import DriverResponse
from director_core.schemas import UsageMetadata
from fastapi.testclient import TestClient


class MockDriver:
    def __init__(self, outputs: list[RawAITurnOutput]) -> None:
        self.outputs = list(outputs)

    async def generate_turn(self, **_: Any) -> DriverResponse:
        out = self.outputs.pop(0)
        return DriverResponse(
            raw_output=out,
            usage=UsageMetadata(
                driver="strict",
                provider="mock",
                model="mock-model",
                prompt_tokens=80,
                completion_tokens=30,
                latency_ms=12.5,
            ),
        )


def test_full_backend_session_clues_turns_save_and_load(tmp_path: Path) -> None:
    strict_mock = MockDriver(
        [
            RawAITurnOutput(
                analysis=InputAnalysis(
                    intent="probe",
                    tone="polite",
                    emotion="curious",
                    decision_category="probe",
                ),
                proposed_relationship_deltas={
                    "elena": RelationshipDelta(likeability=1, trust=1)
                },
                reactions=[
                    NPCReaction(
                        speaker_id="elena",
                        dialogue="Show me what you found first.",
                        expression="Suspicious",
                    )
                ],
                should_commit_decision=False,
            ),
            RawAITurnOutput(
                analysis=InputAnalysis(
                    intent="decide",
                    tone="trusting",
                    emotion="calm",
                    decision_category="trust_elena",
                ),
                proposed_relationship_deltas={
                    "elena": RelationshipDelta(likeability=2, trust=2)
                },
                reactions=[
                    NPCReaction(
                        speaker_id="elena",
                        dialogue="Step inside, quickly.",
                        expression="Determined",
                    )
                ],
                should_commit_decision=True,
            ),
        ]
    )

    settings = BackendSettings(data_dir=tmp_path / "data")
    app = create_app(settings=settings, strict_driver=strict_mock)
    client = TestClient(app)

    # 1. Health
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["story_id"] == "sample_mystery_001"

    # 2. New session (verify forbidden_revelations are NOT exposed in client view)
    sess = client.post("/sessions", json={"player_id": "steam_test_1"})
    assert sess.status_code == 200
    sess_body = sess.json()
    session_id = sess_body["session_id"]
    assert sess_body["scene"]["id"] == "d1_trust"
    assert "forbidden_revelations" not in sess_body["scene"]
    assert sess_body["asset_keys"]["elena"] == "portraits/elena/suspicious"

    # 3. Unlock 2.5D room clue
    clue_res = client.post(f"/sessions/{session_id}/clues", json={"clue_id": "muddy_bootprint"})
    assert clue_res.status_code == 200
    assert "muddy_bootprint" in clue_res.json()["state"]["unlocked_information"]

    # 4. Probe turn
    t1 = client.post(
        f"/sessions/{session_id}/turn",
        json={"player_input": "What happened outside?"},
    )
    assert t1.status_code == 200
    assert t1.json()["turn"]["turn_status"] == "probe"
    assert t1.json()["asset_keys"]["elena"] == "portraits/elena/suspicious"

    # 5. Save slot before committing
    save_res = client.post(f"/sessions/{session_id}/save", json={"slot_name": "slot1"})
    assert save_res.status_code == 200
    assert save_res.json()["current_scene_id"] == "d1_trust"

    # 6. Commit turn -> advances to d2_investigation
    t2 = client.post(
        f"/sessions/{session_id}/turn",
        json={"player_input": "I trust you, Elena. Let me help."},
    )
    assert t2.status_code == 200
    assert t2.json()["turn"]["turn_status"] == "commit"
    assert t2.json()["scene"]["id"] == "d2_investigation"

    # 7. List saves and load slot1 -> restores back to d1_trust
    saves = client.get("/saves")
    assert saves.status_code == 200
    assert [s["slot_name"] for s in saves.json()] == ["slot1"]

    loaded = client.post("/sessions/load/slot1")
    assert loaded.status_code == 200
    assert loaded.json()["scene"]["id"] == "d1_trust"
    assert "muddy_bootprint" in loaded.json()["state"]["unlocked_information"]

    # 8. Usage log recorded
    usage_lines = (tmp_path / "data" / "usage.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(usage_lines) == 2


def test_missing_session_and_slot_return_404(tmp_path: Path) -> None:
    app = create_app(settings=BackendSettings(data_dir=tmp_path / "data"))
    client = TestClient(app)

    assert client.get("/sessions/nonexistent").status_code == 404
    assert client.post("/sessions/load/missing_slot").status_code == 404


def test_atomic_write_preserves_existing_file_and_corrupt_save_is_skipped(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from backend.app import storage as storage_mod
    from backend.app.storage import JsonSessionStore
    from director_core import GameState

    store = JsonSessionStore(tmp_path / "data")
    state_v1 = GameState(story_id="s1", current_scene_id="sc1")
    store.save_session("sess1", state_v1, player_id="p1")
    store.write_save_slot("slot1", state_v1, player_id="p1")

    orig_session_text = (store.sessions_dir / "sess1.json").read_text(encoding="utf-8")
    orig_save_text = (store.saves_dir / "slot1.json").read_text(encoding="utf-8")

    def boom_replace(src: Any, dst: Any) -> None:
        raise OSError("simulated disk failure")

    monkeypatch.setattr(storage_mod.os, "replace", boom_replace)
    state_v2 = GameState(story_id="s1", current_scene_id="sc2")
    try:
        store.save_session("sess1", state_v2, player_id="p1")
    except OSError:
        pass
    try:
        store.write_save_slot("slot1", state_v2, player_id="p1")
    except OSError:
        pass

    # Existing valid snapshots remain untouched and no temp files are left behind
    assert (store.sessions_dir / "sess1.json").read_text(encoding="utf-8") == orig_session_text
    assert (store.saves_dir / "slot1.json").read_text(encoding="utf-8") == orig_save_text
    assert list(store.sessions_dir.glob("*.tmp")) == []
    assert list(store.saves_dir.glob("*.tmp")) == []

    # Corrupt save file does not break listing intact slots
    (store.saves_dir / "corrupt.json").write_text("{broken json", encoding="utf-8")
    slots = store.list_save_slots()
    assert [s.slot_name for s in slots] == ["slot1"]


def test_session_mutations_are_serialized_per_session(tmp_path: Path) -> None:
    import asyncio

    import httpx

    entered = asyncio.Event()
    release = asyncio.Event()

    class SlowMockDriver:
        async def generate_turn(self, **_: Any) -> DriverResponse:
            entered.set()
            await release.wait()
            return DriverResponse(
                raw_output=RawAITurnOutput(
                    analysis=InputAnalysis(
                        intent="probe", tone="calm", emotion="curious", decision_category="probe"
                    ),
                    reactions=[
                        NPCReaction(speaker_id="elena", dialogue="Okay.", expression="Neutral")
                    ],
                ),
                usage=UsageMetadata(driver="strict", provider="mock", model="mock-model"),
            )

    app = create_app(
        settings=BackendSettings(data_dir=tmp_path / "data"),
        strict_driver=SlowMockDriver(),
    )

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            sess = (await client.post("/sessions")).json()
            sid = sess["session_id"]

            turn_task = asyncio.create_task(
                client.post(f"/sessions/{sid}/turn", json={"player_input": "Hello"})
            )
            await entered.wait()
            clue_task = asyncio.create_task(
                client.post(f"/sessions/{sid}/clues", json={"clue_id": "muddy_bootprint"})
            )
            await asyncio.sleep(0.05)
            release.set()

            turn_res, clue_res = await asyncio.gather(turn_task, clue_task)
            assert turn_res.status_code == 200
            assert clue_res.status_code == 200

            final_state = (await client.get(f"/sessions/{sid}")).json()["state"]
            assert "muddy_bootprint" in final_state["unlocked_information"]
            assert len(final_state["recent_history"]) == 1

    asyncio.run(scenario())


def test_story_mismatch_rejected_before_use(tmp_path: Path) -> None:
    from backend.app.storage import JsonSessionStore
    from director_core import GameState

    data_dir = tmp_path / "data"
    store = JsonSessionStore(data_dir)
    foreign_state = GameState(story_id="other_story_999", current_scene_id="d1_trust")
    store.save_session("foreign_sess", foreign_state, player_id="p1")
    store.write_save_slot("foreign_slot", foreign_state, player_id="p1")

    app = create_app(settings=BackendSettings(data_dir=data_dir))
    client = TestClient(app)

    assert client.post("/sessions/load/foreign_slot").status_code == 409
    assert list(store.sessions_dir.glob("*.json")) == [store.sessions_dir / "foreign_sess.json"]
    assert client.get("/sessions/foreign_sess").status_code == 409
    assert (
        client.post("/sessions/foreign_sess/clues", json={"clue_id": "muddy_bootprint"}).status_code
        == 409
    )
    assert (
        client.post("/sessions/foreign_sess/turn", json={"player_input": "Hi"}).status_code == 409
    )
    assert client.post("/sessions/foreign_sess/save", json={"slot_name": "copy"}).status_code == 409


def test_driver_override_clues_save_ownership_api_key_and_cors(tmp_path: Path) -> None:
    default_settings = BackendSettings(data_dir=tmp_path / "data")
    assert "*" not in default_settings.cors_origins

    strict_mock = MockDriver(
        [
            RawAITurnOutput(
                analysis=InputAnalysis(
                    intent="probe", tone="calm", emotion="curious", decision_category="probe"
                ),
                reactions=[NPCReaction(speaker_id="elena", dialogue="Speak.", expression="Neutral")],
            )
        ]
    )
    agentic_mock = MockDriver(
        [
            RawAITurnOutput(
                analysis=InputAnalysis(
                    intent="probe", tone="calm", emotion="curious", decision_category="probe"
                ),
                reactions=[
                    NPCReaction(speaker_id="elena", dialogue="Tool reply.", expression="Neutral")
                ],
            )
        ]
    )
    app = create_app(
        settings=default_settings,
        strict_driver=strict_mock,
        agentic_driver=agentic_mock,
    )
    client = TestClient(app)

    # Driver override blocked by default
    s1 = client.post("/sessions", json={"player_id": "alice"}).json()["session_id"]
    s2 = client.post("/sessions", json={"player_id": "bob"}).json()["session_id"]
    assert (
        client.post(
            f"/sessions/{s1}/turn",
            json={"player_input": "Hi", "driver": "agentic"},
        ).status_code
        == 403
    )

    # Undiscoverable / arbitrary clue rejected
    assert (
        client.post(
            f"/sessions/{s1}/clues",
            json={"clue_id": "injected_clue"},
        ).status_code
        == 400
    )

    # Save-slot ownership blocks cross-player overwrite and filters listings
    assert client.post(f"/sessions/{s1}/save", json={"slot_name": "shared"}).status_code == 200
    assert client.post(f"/sessions/{s2}/save", json={"slot_name": "shared"}).status_code == 403
    assert client.get("/saves", params={"player_id": "bob"}).json() == []
    assert [s["slot_name"] for s in client.get("/saves", params={"player_id": "alice"}).json()] == [
        "shared"
    ]
    assert client.post("/sessions/load/shared", params={"player_id": "bob"}).status_code == 403

    # Opt-in driver override and API key auth
    secured_app = create_app(
        settings=BackendSettings(
            data_dir=tmp_path / "data_secured",
            allow_client_driver_override=True,
            api_key="test-secret-key",
        ),
        strict_driver=strict_mock,
        agentic_driver=agentic_mock,
    )
    secured_client = TestClient(secured_app)
    assert secured_client.get("/health").status_code == 200
    assert secured_client.post("/sessions").status_code == 401
    headers = {"X-API-Key": "test-secret-key"}
    sec_sid = secured_client.post("/sessions", headers=headers).json()["session_id"]
    turn = secured_client.post(
        f"/sessions/{sec_sid}/turn",
        headers=headers,
        json={"player_input": "Use tools", "driver": "agentic"},
    )
    assert turn.status_code == 200
    assert turn.json()["turn"]["reactions"][0]["dialogue"] == "Tool reply."
