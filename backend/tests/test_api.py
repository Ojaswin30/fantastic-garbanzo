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
