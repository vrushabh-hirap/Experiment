from __future__ import annotations

import json

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.brain.loop import NPCBrain
from app.config import get_settings
from app.db.fts import ensure_fts
from app.db.models import Base, LLMCall, Relationship
from app.llm.providers.fake import FakeLLMProvider
from app.llm.router import LLMRouter
from app.main import create_app
from scripts.seed_db import seed_session


def _doctor_fake_handler(messages: list[dict[str, str]]) -> str:
    user_prompt = messages[-1]["content"]
    lower = user_prompt.lower()
    player_said = ""
    for line in lower.splitlines():
        if line.startswith("[player said]"):
            player_said = line
            break
    if "medicine" in player_said or "fever" in player_said or "room 2" in player_said:
        return json.dumps({
            "reply": "Of course, I will check the medicine cabinet in room 1 right away.",
            "mood": "concerned",
            "action": {
                "action": "move_to",
                "target": "clinic_room_1",
                "reason": "Fetch fever medicine for room 2 patient.",
                "next_intent": "inspect medicine_cabinet",
            },
        })
    if "engineer" in player_said and "kabir" in player_said:
        return json.dumps({
            "reply": "Good to meet you, Kabir. I will keep in mind that you are an engineer.",
            "mood": "calm",
            "action": None,
        })
    if "what is my profession" in player_said or "remember" in player_said:
        has_fact = "engineer" in lower and "kabir" in lower
        reply = (
            "You told me earlier that you are Kabir, an engineer."
            if has_fact
            else "I am sorry, I do not recall."
        )
        return json.dumps({"reply": reply, "mood": "calm", "action": None})
    return json.dumps({
        "reply": "I am here at the clinic if anyone in Amberbrook needs care.",
        "mood": "calm",
        "action": None,
    })


async def test_phase1_50_conversations_exit_criteria(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'phase1.db'}", future=True)
    Base.metadata.create_all(engine)
    ensure_fts(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    session = Session()
    seed_session(session)

    fake = FakeLLMProvider(name="groq", model="fake-doctor", tier=2, handler=_doctor_fake_handler)
    router = LLMRouter(providers={"groq": fake}, routing={"dialogue": ["groq"], "decision": ["groq"]})
    brain = NPCBrain(router)

    prompts = [
        "Hello Dr. Nora, I am Kabir and I work as an engineer.",
        "The patient in room 2 needs fever medicine.",
        "How are clinic supplies looking today?",
        "What is my profession and name? Do you remember?",
        "Thank you for taking care of Amberbrook.",
    ]

    valid_count = 0
    total = 50
    for i in range(total):
        msg = prompts[i % len(prompts)]
        out = await brain.reply_to_player(
            session,
            npc_id="doctor_01",
            player_message=msg,
            recent_turns=[],
            sim_min=540 + i * 3,
        )
        if not out.used_fallback and out.reply:
            valid_count += 1
        if i % len(prompts) == 3:
            assert "engineer" in out.reply.lower()
            assert "kabir" in out.reply.lower()

    session.commit()

    assert valid_count / total >= 0.95
    logged = list(session.scalars(select(LLMCall)))
    assert len(logged) == total
    assert all(c.schema_ok == 1 for c in logged)

    rel = session.get(Relationship, ("doctor_01", "player"))
    assert rel is not None
    assert rel.trust > 0.5
    session.close()


def test_dialogue_rest_endpoints(tmp_path, monkeypatch):
    db_path = tmp_path / "api_dialogue.db"
    monkeypatch.setenv("MOHALLA_DB_PATH", str(db_path))
    get_settings.cache_clear()

    import app.db.session as session_mod
    session_mod._engine = None
    session_mod._SessionLocal = None

    engine = session_mod.get_engine()
    Base.metadata.create_all(engine)
    ensure_fts(engine)
    with session_mod.get_db() as s:
        seed_session(s)

    # Monkeypatch LLMRouter in dialogue API to use deterministic FakeLLM
    import app.api.dialogue as dlg_mod
    dlg_mod.reset_router()
    fake = FakeLLMProvider(name="groq", model="fake-doctor", tier=2, handler=_doctor_fake_handler)
    monkeypatch.setattr(
        dlg_mod,
        "LLMRouter",
        lambda: LLMRouter(providers={"groq": fake}, routing={"dialogue": ["groq"]}),
    )

    with TestClient(create_app()) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health_body = health_resp.json()
        assert health_body["status"] == "ok"
        assert health_body["seeded"] is True
        assert health_body["npcs"] == 10
        assert health_body["sim_min"] == 540

        # All six frontend NPC ids resolve to seeded cast profiles.
        cast_aliases = [
            ("nora", "doctor_01", "Dr. Nora"),
            ("maya", "maya", "Maya"),
            ("leo", "leo", "Leo"),
            ("eli", "eli", "Eli"),
            ("iris", "iris", "Iris"),
            ("sam", "sam", "Sam"),
        ]
        for raw_id, expected_id, expected_name in cast_aliases:
            start = client.post("/api/dialogue/start", json={"npc_id": raw_id})
            assert start.status_code == 200, (raw_id, start.text)
            payload = start.json()
            assert payload["npc_id"] == expected_id
            assert payload["npc_name"] == expected_name
            end = client.post("/api/dialogue/end", json={"session_id": payload["session_id"]})
            assert end.status_code == 200

        # Tightened NPC matching must not treat stray letters as fuzzy hits.
        for bogus in ("a", "or", "n", "unknown"):
            bogus_resp = client.post("/api/dialogue/start", json={"npc_id": bogus})
            assert bogus_resp.status_code == 404, (bogus, bogus_resp.text)
        whitespace_id = client.post("/api/dialogue/start", json={"npc_id": "   "})
        assert whitespace_id.status_code == 422

        # Also verify Godot's npc_id ("nora") resolves cleanly to doctor_01
        start_resp = client.post("/api/dialogue/start", json={"npc_id": "nora"})
        assert start_resp.status_code == 200
        assert start_resp.json()["npc_id"] == "doctor_01"
        sid = start_resp.json()["session_id"]

        # Whitespace-only messages are rejected before touching the LLM/state.
        for bad_text in ("   ", "\n\t  "):
            bad_resp = client.post(
                "/api/dialogue/message",
                json={"session_id": sid, "text": bad_text},
            )
            assert bad_resp.status_code == 422, (bad_text, bad_resp.text)

        msg_resp = client.post(
            "/api/dialogue/message",
            json={"session_id": sid, "text": "  The patient in room 2 needs medicine.  "},
        )
        assert msg_resp.status_code == 200
        body = msg_resp.json()
        assert "cabinet" in body["reply"].lower()
        assert body["action_taken"]["action"] == "move_to"
        assert body["action_taken"]["target"] == "clinic_room_1"

        end_resp = client.post("/api/dialogue/end", json={"session_id": sid})
        assert end_resp.status_code == 200
        assert end_resp.json()["ok"] is True

        # Closed session must reject further messages and double-end
        closed_msg = client.post("/api/dialogue/message", json={"session_id": sid, "text": "Still there?"})
        assert closed_msg.status_code == 400
        closed_end = client.post("/api/dialogue/end", json={"session_id": sid})
        assert closed_end.status_code == 400

        # Health sim_min should have advanced by 1 after the 1 message turn
        assert client.get("/api/health").json()["sim_min"] == 541

    dlg_mod.reset_router()
    get_settings.cache_clear()


def test_dialogue_response_normalizes_empty_action():
    from app.schemas.actions import DialogueResponse
    r1 = DialogueResponse.model_validate({"reply": "Hello!", "action": {}})
    assert r1.action is None
    r2 = DialogueResponse.model_validate({"reply": "Hello!", "action": {"action": "none"}})
    assert r2.action is None
