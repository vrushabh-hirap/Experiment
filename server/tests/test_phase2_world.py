from __future__ import annotations

import json

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.actions.validator import validate_action
from app.brain.loop import NPCBrain
from app.brain.world_adapter import DBWorldAdapter
from app.config import get_settings
from app.db.fts import ensure_fts
from app.db.models import Base, NPCState, WorldObject
from app.llm.providers.fake import FakeLLMProvider
from app.llm.router import LLMRouter
from app.main import create_app
from app.schemas.actions import ActionDecision
from app.world.map import TownMap
from app.world.state import WorldService
from scripts.seed_db import seed_session

ALL_ACTIONS = {
    "move_to", "talk_to", "say", "look_at", "gesture",
    "use_object", "pick_up", "give", "inspect", "wait", "update_goal",
}


def _make_session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'p2.db'}", future=True)
    Base.metadata.create_all(engine)
    ensure_fts(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    s = Session()
    seed_session(s)
    return s


def test_astar_pathfinding_and_pond_obstacles():
    m = TownMap()
    # Path inside clinic
    plan = m.find_path((25, 8), (24, 6))
    assert plan is not None
    assert plan.waypoints[0] == (25, 8)
    assert plan.waypoints[-1] == (24, 6)
    assert plan.distance_tiles > 0
    assert plan.eta_sim_min > 0

    # Pond center is blocked, wooden dock is walkable
    assert not m.is_walkable(43, 26)
    assert m.is_walkable(39, 26)

    # Path crossing near the pond routes around water
    around = m.find_path((35, 26), (50, 26))
    assert around is not None
    assert all(m.is_walkable(x, y) for x, y in around.waypoints)


def test_object_reservation_and_last_medicine_race(tmp_path):
    session = _make_session(tmp_path)
    ws = WorldService()

    ok1, _ = ws.reserve_object(session, object_id="medicine_cabinet", npc_id="doctor_01", sim_min=540, duration_min=10)
    ok2, msg2 = ws.reserve_object(session, object_id="medicine_cabinet", npc_id="leo", sim_min=541, duration_min=10)
    assert ok1 is True
    assert ok2 is False
    assert "reserved" in msg2.lower()

    ws.release_object(session, object_id="medicine_cabinet", npc_id="doctor_01")

    # Only 1 fever_medicine exists: first pick succeeds, second fails
    p1, _, _ = ws.transfer_item_from_object(session, object_id="medicine_cabinet", npc_id="doctor_01", item="fever_medicine", sim_min=542)
    p2, _, _ = ws.transfer_item_from_object(session, object_id="medicine_cabinet", npc_id="leo", item="fever_medicine", sim_min=542)
    assert p1 is True
    assert p2 is False
    session.close()


def test_world_rest_and_websocket_endpoints(tmp_path, monkeypatch):
    db_path = tmp_path / "p2_api.db"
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

    with TestClient(create_app()) as client:
        snap = client.get("/api/world/snapshot")
        assert snap.status_code == 200
        body = snap.json()
        assert len(body["npcs"]) >= 1
        assert any(o["id"] == "medicine_cabinet" for o in body["objects"])

        npc = client.get("/api/npcs/doctor_01")
        assert npc.status_code == 200
        assert npc.json()["profile"]["name"] == "Dr. Nora"

        mems = client.get("/api/npcs/doctor_01/memories?q=medicine")
        assert mems.status_code == 200
        assert len(mems.json()["memories"]) >= 1

        preview = client.get("/api/npcs/doctor_01/prompt-preview?trigger=patient+needs+medicine")
        assert preview.status_code == 200
        assert preview.json()["estimated_tokens"] > 50

        with client.websocket_connect("/ws/world") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "snapshot"
            ws.send_json({"v": 1, "type": "ping", "payload": {}})
            pong = ws.receive_json()
            assert pong["type"] == "pong"

    get_settings.cache_clear()


async def test_phase2_doctor_experiment_10_runs(tmp_path):
    """Exit test: Dr. Nora walks to cabinet, inspects, picks up medicine, treats room 2 patient (10/10)."""
    successes = 0
    for run_idx in range(10):
        session = _make_session(tmp_path / f"run_{run_idx}") if False else None
        run_dir = tmp_path / f"run_{run_idx}"
        run_dir.mkdir()
        session = _make_session(run_dir)

        fake = FakeLLMProvider(
            name="groq",
            model="fake-doctor",
            tier=2,
            responses=[
                json.dumps({
                    "reply": "Of course, I'll fetch the fever medicine from room 1.",
                    "mood": "concerned",
                    "action": {
                        "action": "move_to",
                        "target": "medicine_cabinet",
                        "reason": "Go to cabinet for fever medicine.",
                        "next_intent": "inspect medicine_cabinet",
                    },
                }),
                json.dumps({
                    "action": "inspect",
                    "object": "medicine_cabinet",
                    "reason": "Check fever medicine stock.",
                    "next_intent": "pick_up fever_medicine",
                }),
                json.dumps({
                    "action": "pick_up",
                    "object": "medicine_cabinet",
                    "item": "fever_medicine",
                    "reason": "Take the dose for room 2 patient.",
                    "next_intent": "move_to clinic_room_2",
                }),
                json.dumps({
                    "action": "move_to",
                    "target": "clinic_room_2",
                    "reason": "Bring medicine to patient in room 2.",
                    "next_intent": "give fever_medicine",
                }),
                json.dumps({
                    "action": "give",
                    "item": "fever_medicine",
                    "target": "room_2_patient_bed",
                    "reason": "Treat patient in room 2.",
                }),
            ],
        )
        adapter = DBWorldAdapter(WorldService())
        brain = NPCBrain(
            LLMRouter(providers={"groq": fake}, routing={"dialogue": ["groq"], "decision": ["groq"]}),
            world_adapter=adapter,
        )

        # Turn 1: player asks Dr. Nora for help
        await brain.reply_to_player(
            session,
            npc_id="doctor_01",
            player_message="The patient in room 2 needs medicine.",
            recent_turns=[],
            sim_min=540,
        )
        # Autonomous steps 2-5
        for step in range(4):
            await brain.think(session, npc_id="doctor_01", sim_min=541 + step, trigger="continue")

        session.commit()

        cab = session.get(WorldObject, "medicine_cabinet")
        bed = session.get(WorldObject, "room_2_patient_bed")
        st = session.get(NPCState, "doctor_01")
        cab_stock = json.loads(cab.state_json)["stock"]["fever_medicine"]
        bed_treated = json.loads(bed.state_json)["treated"]
        inv = json.loads(st.inventory_json)

        if cab_stock == 0 and bed_treated is True and inv.get("fever_medicine", 0) == 0:
            successes += 1
        session.close()

    assert successes == 10


def _scripted_doctor_fake() -> FakeLLMProvider:
    return FakeLLMProvider(
        name="fake",
        model="fake-doctor",
        tier=2,
        responses=[
            json.dumps({
                "reply": "Of course, I'll fetch the fever medicine from room 1.",
                "mood": "concerned",
                "action": {
                    "action": "move_to",
                    "target": "medicine_cabinet",
                    "reason": "Go to cabinet for fever medicine.",
                    "next_intent": "inspect medicine_cabinet",
                },
            }),
            json.dumps({
                "action": "inspect",
                "object": "medicine_cabinet",
                "reason": "Check fever medicine stock.",
                "next_intent": "pick_up fever_medicine",
            }),
            json.dumps({
                "action": "pick_up",
                "object": "medicine_cabinet",
                "item": "fever_medicine",
                "reason": "Take the dose for room 2 patient.",
                "next_intent": "move_to clinic_room_2",
            }),
            json.dumps({
                "action": "move_to",
                "target": "clinic_room_2",
                "reason": "Bring medicine to patient in room 2.",
                "next_intent": "give fever_medicine",
            }),
            json.dumps({
                "action": "give",
                "item": "fever_medicine",
                "target": "room_2_patient_bed",
                "reason": "Treat patient in room 2.",
            }),
        ],
    )


async def test_brain_prompts_include_database_objects_and_stock(tmp_path):
    session = _make_session(tmp_path)
    fake = _scripted_doctor_fake()
    adapter = DBWorldAdapter(WorldService())
    brain = NPCBrain(
        LLMRouter(providers={"fake": fake}, routing={"dialogue": ["fake"], "decision": ["fake"]}),
        world_adapter=adapter,
    )

    await brain.reply_to_player(
        session,
        npc_id="doctor_01",
        player_message="The patient in room 2 needs medicine.",
        recent_turns=[],
        sim_min=540,
    )
    dialogue_prompt = fake.calls[-1][-1]["content"]
    assert "medicine_cabinet (Medicine Cabinet)" in dialogue_prompt
    assert "fever_medicine" in dialogue_prompt

    await brain.think(session, npc_id="doctor_01", sim_min=541, trigger="continue")
    decision_prompt = fake.calls[-1][-1]["content"]
    assert "medicine_cabinet (Medicine Cabinet)" in decision_prompt
    assert "Nearby objects: medicine_cabinet (Medicine Cabinet)" in decision_prompt
    assert '"fever_medicine": 1' in decision_prompt
    assert "room_2_patient_bed (Room 2 Patient Bed) at clinic_room_2" in decision_prompt
    assert "needs_item" in decision_prompt and "fever_medicine" in decision_prompt
    assert '"treated": false' in decision_prompt
    session.close()


async def test_continuation_guard_completes_task_when_llm_omits_next_intent(tmp_path):
    session = _make_session(tmp_path)
    fake = FakeLLMProvider(
        name="fake",
        model="fake-doctor",
        tier=2,
        responses=[
            json.dumps({
                "reply": "I'll take care of the patient in room 2.",
                "mood": "concerned",
                "action": {
                    "action": "move_to",
                    "target": "medicine_cabinet",
                    "reason": "Get the fever medicine.",
                },
            }),
            json.dumps({
                "action": "inspect",
                "object": "medicine_cabinet",
                "reason": "Check the stock.",
            }),
            json.dumps({
                "action": "pick_up",
                "object": "medicine_cabinet",
                "item": "fever_medicine",
                "reason": "Take one dose for room 2.",
            }),
            json.dumps({
                "action": "move_to",
                "target": "clinic_room_2",
                "reason": "Bring the medicine to room 2.",
            }),
            json.dumps({
                "action": "give",
                "item": "fever_medicine",
                "target": "room_2_patient_bed",
                "reason": "Treat the patient.",
            }),
        ],
    )
    brain = NPCBrain(
        LLMRouter(providers={"fake": fake}, routing={"dialogue": ["fake"], "decision": ["fake"]}),
        world_adapter=DBWorldAdapter(WorldService()),
    )

    first = await brain.reply_to_player(
        session,
        npc_id="doctor_01",
        player_message="The patient in room 2 needs medicine.",
        recent_turns=[],
        sim_min=540,
    )
    assert first.action_taken is not None
    assert first.action_taken.next_intent == "inspect medicine_cabinet"
    for step in range(4):
        out = await brain.think(session, npc_id="doctor_01", sim_min=541 + step)
        assert out.decision.next_intent is None if step == 3 else bool(out.decision.next_intent)
        if step < 3:
            assert not out.used_fallback, out.observation

    cabinet = session.get(WorldObject, "medicine_cabinet")
    bed = session.get(WorldObject, "room_2_patient_bed")
    doc = session.get(NPCState, "doctor_01")
    assert json.loads(cabinet.state_json)["stock"]["fever_medicine"] == 0
    assert json.loads(bed.state_json)["treated"] is True
    assert doc.place_id == "clinic_room_2"
    assert doc.current_intent is None
    assert "fever_medicine" not in json.loads(doc.inventory_json or "{}")
    session.close()


def test_validator_rejects_remote_object_actions_and_allows_room_patient_target(tmp_path):
    session = _make_session(tmp_path)
    state = session.get(NPCState, "doctor_01")
    ws = WorldService()
    view = ws.build_validation_view(session, "doctor_01", state)

    remote_pickup = validate_action(
        ActionDecision(
            action="pick_up",
            object="medicine_cabinet",
            item="fever_medicine",
            reason="Try taking medicine from the lobby",
        ),
        ALL_ACTIONS,
        view,
    )
    assert not remote_pickup.ok
    assert "not nearby" in (remote_pickup.error or "").lower()

    remote_inspect = validate_action(
        ActionDecision(action="inspect", object="medicine_cabinet", reason="Peek remotely"),
        ALL_ACTIONS,
        view,
    )
    assert not remote_inspect.ok

    state.place_id = "clinic_room_2"
    state.inventory_json = json.dumps({"fever_medicine": 1})
    view2 = ws.build_validation_view(session, "doctor_01", state)
    for target in ("room_2_patient_bed", "patient", "clinic_room_2"):
        res = validate_action(
            ActionDecision(action="give", item="fever_medicine", target=target, reason="Treat patient"),
            ALL_ACTIONS,
            view2,
        )
        assert res.ok, f"target {target} should be valid: {res.error}"
    session.close()


def test_rest_ws_doctor_task_runs_automatically(tmp_path, monkeypatch):
    import app.api.dialogue as dialogue_api
    from app.world.scheduler import action_scheduler

    db_path = tmp_path / "phase2_chain.db"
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

    fake = _scripted_doctor_fake()
    dialogue_api._router = LLMRouter(
        providers={"fake": fake},
        routing={"dialogue": ["fake"], "decision": ["fake"]},
    )
    old_scale = action_scheduler.delay_scale
    action_scheduler.delay_scale = 0.01
    try:
        with TestClient(create_app()) as client:
            with client.websocket_connect("/ws/world") as ws:
                hello = ws.receive_json()
                assert hello["type"] == "snapshot"
                snap = hello["payload"]
                assert any(o["id"] == "medicine_cabinet" for o in snap["objects"])
                assert any(s["npc_id"] == "doctor_01" for s in snap["npc_state"])

                start = client.post("/api/dialogue/start", json={"npc_id": "nora"})
                assert start.status_code == 200
                sid = start.json()["session_id"]
                msg = client.post(
                    "/api/dialogue/message",
                    json={"session_id": sid, "text": "The patient in room 2 needs medicine."},
                )
                assert msg.status_code == 200
                assert msg.json()["action_taken"]["action"] == "move_to"

                received = []
                deltas = []
                while len(received) < 6:
                    frame = ws.receive_json()
                    if frame["type"] == "dialogue_delta":
                        deltas.append(frame["payload"])
                    else:
                        received.append(frame)
                assert any(d.get("done") is True for d in deltas)
                types = [m["type"] for m in received]
                assert types == [
                    "npc_action",
                    "object_state",
                    "event_fx",
                    "npc_action",
                    "object_state",
                    "event_fx",
                ]
                move1, pick_state, transfer1, move2, give_state, transfer2 = received
                assert move1["payload"]["npc_id"] == "doctor_01"
                assert move1["payload"]["plan"]["target"] == "medicine_cabinet"
                assert pick_state["payload"]["object_id"] == "medicine_cabinet"
                assert pick_state["payload"]["state"]["stock"]["fever_medicine"] == 0
                assert transfer1["payload"]["to"] == "doctor_01"
                assert move2["payload"]["plan"]["place_id"] == "clinic_room_2"
                assert give_state["payload"]["object_id"] == "room_2_patient_bed"
                assert give_state["payload"]["state"]["treated"] is True
                assert transfer2["payload"]["item"] == "fever_medicine"

            final_snap = client.get("/api/world/snapshot").json()
            cabinet = next(o for o in final_snap["objects"] if o["id"] == "medicine_cabinet")
            bed = next(o for o in final_snap["objects"] if o["id"] == "room_2_patient_bed")
            doctor = next(s for s in final_snap["npc_state"] if s["npc_id"] == "doctor_01")
            assert cabinet["state"]["stock"]["fever_medicine"] == 0
            assert bed["state"]["treated"] is True
            assert doctor["place_id"] == "clinic_room_2"
            assert doctor["current_intent"] is None
            assert doctor["current_action"] is None
            assert "fever_medicine" not in doctor["inventory"]
            assert len(fake.calls) == 5
            assert client.post("/api/dialogue/end", json={"session_id": sid}).status_code == 200
    finally:
        action_scheduler.delay_scale = old_scale
        dialogue_api.reset_router()
        get_settings.cache_clear()
