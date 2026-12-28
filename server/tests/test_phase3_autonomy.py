from __future__ import annotations

import json

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.brain.loop import NPCBrain
from app.brain.scheduler import ThinkScheduler
from app.brain.triggers import PRIORITY_LOW, PRIORITY_NORMAL, PRIORITY_PLAYER
from app.brain.world_adapter import DBWorldAdapter
from app.config import get_settings
from app.db.fts import ensure_fts
from app.db.models import Base, Event, Memory, NPCState, SimMeta, WorldObject
from app.llm.providers.fake import FakeLLMProvider
from app.llm.router import LLMRouter
from app.main import create_app
from app.rules.needs import NeedsEngine
from app.sim.clock import SimClock
from app.sim.engine import SimEngine
from app.sim.schedules import get_active_schedule, next_schedule_boundary
from app.world.state import WorldService
from scripts.seed_db import seed_session


def _make_session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'p3.db'}", future=True)
    Base.metadata.create_all(engine)
    ensure_fts(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    s = Session()
    seed_session(s)
    return s


def test_scheduler_priority_and_stale_discard():
    sched = ThinkScheduler()
    sched.enqueue(npc_id="doctor_01", trigger="schedule_change", priority=PRIORITY_LOW)
    sched.enqueue(npc_id="doctor_01", trigger="player_speech", priority=PRIORITY_PLAYER)
    job = sched.pop_next()
    assert job is not None
    assert job.trigger == "player_speech"
    # Superseded schedule_change job must be discarded
    assert sched.pop_next() is None
    # Cancelling supersedes any queued work for that NPC.
    sched.enqueue(npc_id="doctor_01", trigger="world_event", priority=PRIORITY_NORMAL)
    sched.cancel("doctor_01")
    assert sched.pop_next() is None


def test_dialogue_followup_dispatch_uses_single_scheduler(monkeypatch):
    import app.api.dialogue as dialogue_api

    scheduled: list[tuple] = []
    legacy: list[tuple] = []
    cancelled: list[tuple[str, str]] = []
    monkeypatch.setattr(dialogue_api.sim_runtime, "is_enabled", lambda: True)
    monkeypatch.setattr(
        dialogue_api.sim_runtime,
        "schedule_followup",
        lambda followup: scheduled.append(followup),
    )
    monkeypatch.setattr(
        dialogue_api.action_scheduler,
        "schedule",
        lambda *args, **kwargs: legacy.append((args, kwargs)),
    )
    monkeypatch.setattr(
        dialogue_api.action_scheduler,
        "cancel",
        lambda npc_id: cancelled.append(("legacy", npc_id)),
    )
    monkeypatch.setattr(
        dialogue_api.sim_engine.scheduler,
        "cancel",
        lambda npc_id: cancelled.append(("sim", npc_id)),
    )

    dialogue_api._dispatch_dialogue_followup(
        "doctor_01",
        next_intent="inspect medicine_cabinet",
        observation="Walked to cabinet.",
        delay_sec=0.75,
        router=object(),
    )
    assert legacy == []
    assert cancelled == [("legacy", "doctor_01")]
    assert len(scheduled) == 1
    assert scheduled[0]["npc_id"] == "doctor_01"
    assert scheduled[0]["trigger"] == "meaningful_completion"
    assert scheduled[0]["delay_sec"] == 0.75
    assert "Next intent: inspect medicine_cabinet" in scheduled[0]["observation"]

    # A dialogue turn without a follow-up cancels queued work on both schedulers.
    scheduled.clear()
    dialogue_api._dispatch_dialogue_followup(
        "doctor_01",
        next_intent=None,
        observation="Treated patient.",
        delay_sec=0.0,
        router=object(),
    )
    assert scheduled == []
    assert ("legacy", "doctor_01") in cancelled and ("sim", "doctor_01") in cancelled

    # Loop-disabled Phase 2 tests retain the legacy chain.
    scheduled.clear()
    legacy.clear()
    monkeypatch.setattr(dialogue_api.sim_runtime, "is_enabled", lambda: False)
    dialogue_api._dispatch_dialogue_followup(
        "doctor_01",
        next_intent="pick_up fever_medicine",
        observation="Inspected cabinet.",
        delay_sec=0.1,
        router=object(),
    )
    assert scheduled == []
    assert len(legacy) == 1 and legacy[0][0][0] == "doctor_01"


def test_needs_decay_and_utility_ai(tmp_path):
    session = _make_session(tmp_path)
    st = session.get(NPCState, "doctor_01")
    st.activity = "work"
    st.is_sleeping = 0
    st.needs_json = json.dumps({"energy": 0.30, "hunger": 0.65, "social": 0.50})

    engine = NeedsEngine()
    needs = engine.step(st, delta_min=120)
    assert needs["energy"] < 0.25
    assert needs["hunger"] > 0.70

    rec = engine.pick_urgent_need(needs)
    assert rec is not None
    assert rec.activity in {"sleep", "eat"}
    session.close()


async def test_phase3_one_simulated_day_exit_criteria(tmp_path):
    session = _make_session(tmp_path)
    clock = SimClock()
    clock.set_sim_min(session, 0)  # Day 1 00:00

    fake = FakeLLMProvider(
        name="groq",
        model="fake-p3",
        tier=2,
        handler=lambda msgs: (
            json.dumps({
                "priorities": [
                    "Inspect clinic medicine stock",
                    "Treat patients in room 2",
                    "Have lunch at Sunny Cup Cafe",
                ],
                "summary": "Keep clinic stocked and care for patients.",
            })
            if "top 3 priorities" in msgs[-1]["content"].lower()
            else json.dumps({
                "action": "inspect",
                "object": "medicine_cabinet",
                "reason": "Low stock reported; verify medicine cabinet.",
            })
        ),
    )
    brain = NPCBrain(
        LLMRouter(providers={"groq": fake}, routing={"planning": ["groq"], "decision": ["groq"]}),
        world_adapter=DBWorldAdapter(WorldService()),
    )
    sim = SimEngine(clock=clock)

    # Morning half: 00:00 -> 10:00 (600 min)
    s1 = await sim.step_minutes(session, delta_min=600, brain=brain, npc_ids=["doctor_01"], tick_size_min=30)
    assert s1.daily_plans_created == 1
    assert s1.tier0_transitions >= 2  # sleep -> eat -> work

    # Verify active schedule lookup & boundary
    cur_sched = get_active_schedule(session, "doctor_01", 600)
    assert cur_sched is not None and cur_sched.activity == "work"
    assert next_schedule_boundary(session, "doctor_01", 600) == 750

    # Inject low_stock problem on medicine_cabinet
    sim.inject_event(
        session,
        event_type="low_stock",
        payload={"object_id": "medicine_cabinet", "item": "fever_medicine", "quantity": 0, "description": "Medicine cabinet is empty!"},
        sim_min=600,
    )
    cab = session.get(WorldObject, "medicine_cabinet")
    assert json.loads(cab.state_json)["stock"]["fever_medicine"] == 0

    # Afternoon + night: 10:00 -> 24:00 (840 min)
    s2 = await sim.step_minutes(session, delta_min=840, brain=brain, npc_ids=["doctor_01"], tick_size_min=30)
    assert s2.llm_thinks_run >= 1
    assert s2.tier0_transitions >= 3  # work -> eat -> work -> socialise -> free -> sleep

    session.commit()
    st = session.get(NPCState, "doctor_01")
    assert st.activity == "sleep"
    assert st.is_sleeping == 1

    plan_mems = [m for m in session.scalars(select(Memory).where(Memory.npc_id == "doctor_01")) if "Daily plan" in m.text]
    assert len(plan_mems) == 1
    session.close()


async def test_retry_guard_after_two_consecutive_failures(tmp_path):
    session = _make_session(tmp_path)
    fake = FakeLLMProvider(
        name="groq",
        model="broken-fake",
        tier=2,
        handler=lambda _msgs: "bad",
    )
    brain = NPCBrain(
        LLMRouter(providers={"groq": fake}, routing={"decision": ["groq"], "planning": ["groq"]}),
        world_adapter=DBWorldAdapter(WorldService()),
    )
    sim = SimEngine(max_consecutive_failures=2)

    sim.scheduler.enqueue(npc_id="doctor_01", trigger="world_event", observation="fail 1", priority=8)
    await sim.step_minutes(session, delta_min=30, brain=brain, npc_ids=["doctor_01"], tick_size_min=30)

    sim.scheduler.enqueue(npc_id="doctor_01", trigger="world_event", observation="fail 2", priority=8)
    s = await sim.step_minutes(session, delta_min=30, brain=brain, npc_ids=["doctor_01"], tick_size_min=30)
    assert s.retries_guarded == 1

    guarded = list(session.scalars(select(Event).where(Event.type == "retry_guard_wait")))
    assert len(guarded) == 1
    session.close()


def test_admin_rest_endpoints(tmp_path, monkeypatch):
    db_path = tmp_path / "p3_admin.db"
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
        ctrl = client.post("/api/admin/sim/control", json={"paused": True, "speed": 25.0})
        assert ctrl.status_code == 200
        assert ctrl.json()["clock"]["paused"] is True
        assert ctrl.json()["clock"]["speed"] == 25.0

        inj = client.post(
            "/api/admin/events/inject",
            json={"type": "low_stock", "payload": {"object_id": "medicine_cabinet", "item": "fever_medicine", "quantity": 0}},
        )
        assert inj.status_code == 200
        assert inj.json()["queue_len"] >= 1

        usage = client.get("/api/admin/llm/usage")
        assert usage.status_code == 200
        assert "budget" in usage.json()

        metrics = client.get("/api/admin/metrics")
        assert metrics.status_code == 200
        assert "schema_validity_rate" in metrics.json()

    get_settings.cache_clear()


async def test_phase3_schedule_transition_walks_with_broadcasts(tmp_path):
    session = _make_session(tmp_path)
    clock = SimClock()
    clock.set_sim_min(session, 720)  # 12:00, doctor is scheduled to work
    st = session.get(NPCState, "doctor_01")
    st.place_id = "clinic_lobby"
    st.activity = "work"
    st.is_sleeping = 0
    st.current_intent = None
    session.flush()
    sim = SimEngine(clock=clock)

    s1 = await sim.step_minutes(
        session, delta_min=60, npc_ids=["doctor_01"], tick_size_min=30, mode="jump", broadcast=True
    )
    assert st.activity == "eat"
    assert st.place_id == "cafe"
    moves = [
        payload for typ, payload in s1.broadcasts
        if typ == "npc_action" and payload["action"] == "move_to"
    ]
    assert moves and moves[0]["plan"]["target"] == "cafe"
    assert moves[0]["plan"]["waypoints"]
    assert moves[0]["plan"]["place_name"] == "Sunny Cup Cafe"
    assert moves[0]["plan"]["ends_sim_min"] <= 780
    # By 13:00 the walk plan has expired and must not replay on reconnect.
    assert st.current_action_json is None

    s2 = await sim.step_minutes(
        session, delta_min=90, npc_ids=["doctor_01"], tick_size_min=30, mode="jump", broadcast=True
    )
    assert st.activity == "work"
    assert st.place_id == "clinic_lobby"
    back_moves = [
        payload for typ, payload in s2.broadcasts
        if typ == "npc_action" and payload["action"] == "move_to"
    ]
    assert any(m["plan"]["target"] == "clinic_lobby" for m in back_moves)
    session.close()


async def test_phase3_urgent_hunger_eats_then_resumes_schedule(tmp_path):
    session = _make_session(tmp_path)
    clock = SimClock()
    clock.set_sim_min(session, 600)  # 10:00, daytime work schedule
    st = session.get(NPCState, "doctor_01")
    st.place_id = "clinic_lobby"
    st.activity = "work"
    st.is_sleeping = 0
    st.current_intent = None
    st.needs_json = json.dumps({"energy": 0.9, "hunger": 0.90, "social": 0.6})
    session.flush()
    sim = SimEngine(clock=clock)

    s1 = await sim.step_minutes(
        session, delta_min=30, npc_ids=["doctor_01"], tick_size_min=10, mode="jump", broadcast=True
    )
    assert st.activity == "eat"
    assert st.place_id == "cafe"
    assert any(
        typ == "npc_action" and payload["action"] == "move_to" and payload["plan"]["target"] == "cafe"
        for typ, payload in s1.broadcasts
    )
    assert any(e.startswith("need:doctor_01:hunger") for e in s1.events_emitted)

    # 120 min later (still before the 12:30 lunch schedule) the need override has
    # cleared and the doctor is back at work in the clinic.
    await sim.step_minutes(session, delta_min=100, npc_ids=["doctor_01"], tick_size_min=10, mode="jump")
    needs = json.loads(st.needs_json)
    assert needs["hunger"] < 0.35
    assert st.activity == "work"
    assert st.place_id == "clinic_lobby"
    session.close()


async def test_phase3_injected_low_stock_solved_autonomously(tmp_path):
    session = _make_session(tmp_path)
    clock = SimClock()
    clock.set_sim_min(session, 600)  # 10:00
    session.flush()

    def handler(msgs):
        content = msgs[-1]["content"].lower()
        if "top 3 priorities" in content:
            return json.dumps({
                "priorities": ["Keep clinic stocked", "Care for patients", "Check supplies"],
                "summary": "Keep the clinic ready.",
            })
        if "previous step:" in content and "next intent: use_object" in content:
            return json.dumps({
                "action": "use_object",
                "object": "market_counter",
                "use": "order_stock",
                "reason": "Restock the clinic medicine cabinet.",
                "next_intent": None,
            })
        if "low stock reported" in content:
            return json.dumps({
                "action": "move_to",
                "target": "market_counter",
                "reason": "Go to the market counter to order medicine.",
                "next_intent": "use_object market_counter with use='order_stock'",
            })
        return json.dumps({
            "action": "wait",
            "duration_min": 5,
            "reason": "Nothing to do.",
            "next_intent": None,
        })

    fake = FakeLLMProvider(name="groq", model="fake-p3-lowstock", tier=2, handler=handler)
    brain = NPCBrain(
        LLMRouter(providers={"groq": fake}, routing={"planning": ["groq"], "decision": ["groq"]}),
        world_adapter=DBWorldAdapter(WorldService()),
    )
    sim = SimEngine(clock=clock)

    await sim.step_minutes(session, delta_min=30, brain=brain, npc_ids=["doctor_01"], tick_size_min=30)
    sim.inject_event(
        session,
        event_type="low_stock",
        payload={"object_id": "medicine_cabinet", "item": "fever_medicine", "quantity": 0},
        sim_min=630,
    )
    cabinet = session.get(WorldObject, "medicine_cabinet")
    assert json.loads(cabinet.state_json)["stock"]["fever_medicine"] == 0

    s = await sim.step_minutes(
        session, delta_min=30, brain=brain, npc_ids=["doctor_01"], tick_size_min=30, mode="jump", broadcast=True
    )
    final_state = json.loads(cabinet.state_json)
    assert final_state["stock"]["fever_medicine"] == 5
    doctor = session.get(NPCState, "doctor_01")
    assert doctor.place_id == "market"
    assert doctor.current_intent is None

    moves = [
        payload for typ, payload in s.broadcasts
        if typ == "npc_action" and payload["action"] == "move_to"
    ]
    assert any(m["plan"]["target"] == "market_counter" for m in moves)
    cabinet_bcast = [
        payload for typ, payload in s.broadcasts
        if typ == "object_state" and payload["object_id"] == "medicine_cabinet"
    ]
    assert cabinet_bcast and cabinet_bcast[-1]["state"]["stock"]["fever_medicine"] == 5
    session.close()


async def test_phase3_runtime_tick_broadcasts_clock_and_schedule(tmp_path, monkeypatch):
    import time as _time

    db_path = tmp_path / "p3_runtime.db"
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
        # 12:20 on Day 1, speed 60 sim-min per real second
        clock = SimClock()
        clock.set_sim_min(s, 740)
        clock.set_control(s, paused=False, speed=60.0)
        s.add(SimMeta(key="sim_frac", value="0"))
        s.commit()

    from app.sim.runtime import SimRuntime
    from app.world.events import event_bus

    fake = FakeLLMProvider(
        name="groq", model="fake-runtime", tier=2,
        handler=lambda msgs: json.dumps({"priorities": ["Work", "Eat", "Rest"], "summary": "ok"})
        if "top 3 priorities" in msgs[-1]["content"].lower()
        else json.dumps({"action": "wait", "duration_min": 5, "reason": "none", "next_intent": None}),
    )
    runtime = SimRuntime(
        SimEngine(clock=SimClock()),
        router_factory=lambda: LLMRouter(providers={"groq": fake}, routing={"planning": ["groq"], "decision": ["groq"]}),
    )
    captured: list[tuple[str, dict]] = []

    async def listener(envelope: dict) -> None:
        captured.append((envelope["type"], envelope["payload"]))

    event_bus.subscribe(listener)
    now = _time.time()
    try:
        with session_mod.get_db() as s:
            row = s.get(SimMeta, "last_wall_time")
            if row is None:
                s.add(SimMeta(key="last_wall_time", value=str(now - 1.0)))
            else:
                row.value = str(now - 1.0)
            s.commit()

        summary = await runtime.tick_once(now_ts=now)
        assert summary is not None
        assert summary.sim_min_start == 740 and summary.sim_min_end == 800
        types = [t for t, _ in captured]
        assert "clock" in types
        clock_msg = [p for t, p in captured if t == "clock"][-1]
        assert clock_msg["sim_min"] == 800
        assert clock_msg["speed"] == 60.0 and clock_msg["paused"] is False
        moves = [p for t, p in captured if t == "npc_action" and p.get("action") == "move_to"]
        assert moves and moves[0]["plan"]["target"] == "cafe"

        # Heartbeat persisted and pauses stop advancement.
        with session_mod.get_db() as s:
            assert float(s.get(SimMeta, "last_wall_time").value) == now
            SimClock().set_control(s, paused=True)
            s.commit()
        paused_summary = await runtime.tick_once(now_ts=now + 2.0)
        assert paused_summary is None
        with session_mod.get_db() as s:
            assert SimClock().get_sim_min(s) == 800

        # Offline catch-up resolves elapsed time without broadcasts and without daily planning.
        # Orphaned in-memory intent queues from a previous process must be cleared.
        captured.clear()
        with session_mod.get_db() as s:
            SimClock().set_control(s, paused=False, speed=10.0)
            s.get(SimMeta, "last_wall_time").value = str(_time.time() - 5.5)
            stale_state = s.get(NPCState, "sam")
            stale_state.current_intent = "inspect stale_supply_machine"
            s.commit()
        await runtime._offline_catchup()
        with session_mod.get_db() as s:
            assert SimClock().get_sim_min(s) == 855
            assert s.get(NPCState, "sam").current_intent is None
        assert all(t != "clock" for t, _ in captured)

        # Offline catch-up is capped at max_offline_sim_min (4320 = 3 sim days).
        with session_mod.get_db() as s:
            before = SimClock().get_sim_min(s)
            s.get(SimMeta, "last_wall_time").value = str(_time.time() - 100000)
            s.commit()
        captured.clear()
        await runtime._offline_catchup()
        with session_mod.get_db() as s:
            after = SimClock().get_sim_min(s)
        assert after - before == 4320
        assert all(t != "clock" for t, _ in captured)
    finally:
        event_bus.unsubscribe(listener)
        await runtime.stop()
        session_mod._engine = None
        session_mod._SessionLocal = None
        get_settings.cache_clear()


async def test_phase3_full_day_schedule_no_early_need_override(tmp_path):
    session = _make_session(tmp_path)
    clock = SimClock()
    clock.set_sim_min(session, 0)  # Day 1 00:00
    fake = FakeLLMProvider(
        name="groq",
        model="fake-day",
        tier=2,
        handler=lambda msgs: json.dumps({
            "priorities": ["Run clinic rounds", "Restock medicine", "Evening walk"],
            "summary": "A balanced clinic day.",
        }),
    )
    brain = NPCBrain(
        LLMRouter(providers={"groq": fake}, routing={"planning": ["groq"], "decision": ["groq"]}),
        world_adapter=DBWorldAdapter(WorldService()),
    )
    sim = SimEngine(clock=clock)
    summary = await sim.step_minutes(
        session, delta_min=1440, brain=brain, npc_ids=["doctor_01"], tick_size_min=30
    )
    assert summary.daily_plans_created == 1
    events = list(session.scalars(select(Event).where(Event.actors_json.like('%"doctor_01"%'))))
    schedule_descs = [e.description for e in events if e.type == "schedule_change"]
    need_descs = [e.description for e in events if e.type == "need_threshold"]
    # Energy/hunger never override the day's scheduled blocks; a social need may
    # start socialising just before the 19:00 schedule boundary, then the schedule
    # takes over and the daily-plan goal is restored.
    assert not any("Goal: rest at home" in d or "Goal: eat a meal" in d for d in need_descs)
    all_transition_descs = schedule_descs + need_descs
    assert any("switched to socialise at town_square" in d for d in all_transition_descs)
    assert any("switched to free at birch_cottage" in d for d in schedule_descs)
    assert any("switched to sleep at birch_cottage" in d for d in schedule_descs)
    st = session.get(NPCState, "doctor_01")
    assert st.activity == "sleep" and st.is_sleeping == 1
    assert st.place_id == "birch_cottage"
    assert st.current_goal == "Run clinic rounds"
    # One daily plan memory only.
    plans = [m for m in session.scalars(select(Memory).where(Memory.npc_id == "doctor_01")) if "Daily plan" in m.text]
    assert len(plans) == 1
    session.close()


async def test_phase3_rejected_action_replans_and_counts(tmp_path):
    session = _make_session(tmp_path)
    clock = SimClock()
    clock.set_sim_min(session, 600)
    session.flush()
    calls = {"planning": 0, "decision": 0}

    def handler(msgs):
        content = msgs[-1]["content"].lower()
        if "top 3 priorities" in content:
            calls["planning"] += 1
            return json.dumps({"priorities": ["Keep clinic stocked"], "summary": "Stock first."})
        calls["decision"] += 1
        if "action failed:" in content and "previous intent:" in content:
            return json.dumps({
                "action": "move_to",
                "target": "market_counter",
                "reason": "Recovered from rejection by walking to market.",
                "next_intent": None,
            })
        if "low stock reported" in content:
            # Invalid use verb rejected by the validator.
            return json.dumps({
                "action": "use_object",
                "object": "market_counter",
                "use": "fly",
                "reason": "Try an invalid interaction.",
                "next_intent": "use_object market_counter use='order_stock'",
            })
        return json.dumps({"action": "wait", "duration_min": 5, "reason": "idle", "next_intent": None})

    fake = FakeLLMProvider(name="groq", model="fake-replan", tier=2, handler=handler)
    brain = NPCBrain(
        LLMRouter(providers={"groq": fake}, routing={"planning": ["groq"], "decision": ["groq"]}),
        world_adapter=DBWorldAdapter(WorldService()),
    )
    sim = SimEngine(clock=clock)
    await sim.step_minutes(session, delta_min=30, brain=brain, npc_ids=["doctor_01"], tick_size_min=30)
    assert calls["planning"] == 1
    sim.inject_event(
        session,
        event_type="low_stock",
        payload={"object_id": "medicine_cabinet", "item": "fever_medicine", "quantity": 0},
        sim_min=630,
    )
    s = await sim.step_minutes(
        session, delta_min=30, brain=brain, npc_ids=["doctor_01"], tick_size_min=30, mode="jump", broadcast=True
    )
    assert s.llm_thinks_run >= 2
    rejected = list(session.scalars(select(Event).where(Event.type == "action_rejected")))
    assert len(rejected) == 1
    failed = list(session.scalars(select(Event).where(Event.type == "action_failed")))
    assert not failed
    doctor = session.get(NPCState, "doctor_01")
    assert doctor.place_id == "market"
    assert doctor.current_intent is None
    assert any(
        typ == "npc_action" and payload["action"] == "move_to" and payload["plan"]["target"] == "market_counter"
        for typ, payload in s.broadcasts
    )
    # No need override was created by the action failure.
    assert not any(m.key == "need_override:doctor_01" and (m.value or "") for m in session.scalars(select(SimMeta)))
    session.close()


async def test_phase3_execution_failure_guard_after_two_rejections(tmp_path):
    session = _make_session(tmp_path)
    clock = SimClock()
    clock.set_sim_min(session, 600)
    session.flush()

    def handler(msgs):
        content = msgs[-1]["content"].lower()
        if "top 3 priorities" in content:
            return json.dumps({"priorities": ["Keep clinic stocked"], "summary": "Stock first."})
        return json.dumps({
            "action": "use_object",
            "object": "market_counter",
            "use": "fly",
            "reason": "Always invalid on purpose.",
            "next_intent": "stuck intent",
        })

    fake = FakeLLMProvider(name="groq", model="fake-guard", tier=2, handler=handler)
    brain = NPCBrain(
        LLMRouter(providers={"groq": fake}, routing={"planning": ["groq"], "decision": ["groq"]}),
        world_adapter=DBWorldAdapter(WorldService()),
    )
    sim = SimEngine(clock=clock, max_consecutive_failures=2)
    await sim.step_minutes(session, delta_min=30, brain=brain, npc_ids=["doctor_01"], tick_size_min=30)
    sim.inject_event(
        session,
        event_type="low_stock",
        payload={"object_id": "medicine_cabinet", "item": "fever_medicine", "quantity": 0},
        sim_min=630,
    )
    s = await sim.step_minutes(session, delta_min=30, brain=brain, npc_ids=["doctor_01"], tick_size_min=30)
    assert s.retries_guarded == 1
    guard = list(session.scalars(select(Event).where(Event.type == "retry_guard_wait")))
    assert len(guard) == 1
    doctor = session.get(NPCState, "doctor_01")
    assert doctor.current_intent is None
    session.close()


async def test_phase3_need_override_and_daily_plan_survive_engine_restart(tmp_path):
    session = _make_session(tmp_path)
    clock = SimClock()
    clock.set_sim_min(session, 600)  # 10:00 work time
    st = session.get(NPCState, "doctor_01")
    st.place_id = "clinic_lobby"
    st.activity = "work"
    st.is_sleeping = 0
    st.current_intent = None
    st.current_goal = "Keep clinic stocked"
    st.needs_json = json.dumps({"energy": 0.9, "hunger": 0.9, "social": 0.6})
    session.flush()
    plan_calls = {"n": 0}

    def handler(msgs):
        if "top 3 priorities" in msgs[-1]["content"].lower():
            plan_calls["n"] += 1
            return json.dumps({"priorities": ["Keep clinic stocked"], "summary": "Stock first."})
        return json.dumps({"action": "wait", "duration_min": 5, "reason": "idle", "next_intent": None})

    fake = FakeLLMProvider(name="groq", model="fake-restart", tier=2, handler=handler)
    brain1 = NPCBrain(
        LLMRouter(providers={"groq": fake}, routing={"planning": ["groq"], "decision": ["groq"]}),
        world_adapter=DBWorldAdapter(WorldService()),
    )
    sim1 = SimEngine(clock=clock)
    await sim1.step_minutes(session, delta_min=30, brain=brain1, npc_ids=["doctor_01"], tick_size_min=30)
    assert plan_calls["n"] == 1
    assert st.activity == "eat" and st.place_id == "cafe"
    assert sim1._need_override.get("doctor_01") == "hunger"
    assert st.current_goal == "eat a meal to recover hunger"

    # New engine instance = server restart. No in-memory override/plan state.
    brain2 = NPCBrain(
        LLMRouter(providers={"groq": fake}, routing={"planning": ["groq"], "decision": ["groq"]}),
        world_adapter=DBWorldAdapter(WorldService()),
    )
    sim2 = SimEngine(clock=clock)
    await sim2.step_minutes(session, delta_min=10, brain=brain2, npc_ids=["doctor_01"], tick_size_min=10)
    # Still eating at cafe, schedule not yanked back mid-meal, no duplicate plan call.
    assert st.activity == "eat" and st.place_id == "cafe"
    assert plan_calls["n"] == 1
    assert sim2._need_override.get("doctor_01") == "hunger"

    # Finish the meal -> need clears, original daily-plan goal restored, schedule resumes.
    await sim2.step_minutes(session, delta_min=90, brain=brain2, npc_ids=["doctor_01"], tick_size_min=10)
    needs = json.loads(st.needs_json)
    assert needs["hunger"] <= 0.35
    assert st.current_goal == "Keep clinic stocked"
    meta_override = session.get(SimMeta, "need_override:doctor_01")
    assert meta_override is None or not (meta_override.value or "")
    assert st.activity == "work" and st.place_id == "clinic_lobby"
    session.close()


def test_phase3_admin_control_broadcasts_clock_over_ws(tmp_path, monkeypatch):
    db_path = tmp_path / "p3_clock_ws.db"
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
        with client.websocket_connect("/ws/world") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "snapshot"
            assert "clock" in hello["payload"]
            assert hello["payload"]["clock"]["sim_min"] == 540
            res = client.post("/api/admin/sim/control", json={"paused": True, "speed": 25.0})
            assert res.status_code == 200
            msg = ws.receive_json()
            while msg.get("type") != "clock":
                msg = ws.receive_json()
            assert msg["type"] == "clock"
            assert msg["payload"]["paused"] is True
            assert msg["payload"]["speed"] == 25.0
    get_settings.cache_clear()


def test_phase3_all_six_residents_have_contiguous_schedules(tmp_path):
    from app.db.models import NPC, Schedule

    session = _make_session(tmp_path)
    npc_ids = [n.id for n in session.scalars(select(NPC))]
    assert len(npc_ids) == 10
    for npc_id in npc_ids:
        rows = sorted(
            session.scalars(select(Schedule).where(Schedule.npc_id == npc_id)),
            key=lambda r: r.start_min,
        )
        assert rows, f"{npc_id} has no schedule"
        assert rows[0].start_min == 0
        assert rows[-1].end_min == 1440
        for prev, nxt in zip(rows, rows[1:]):
            assert prev.end_min == nxt.start_min, (npc_id, prev.id, nxt.id)
        assert any(r.activity in {"work", "patrol"} for r in rows)
        assert any(r.activity == "sleep" for r in rows)
    session.close()


async def test_phase3_all_residents_full_day_autonomous(tmp_path):
    from app.db.models import Memory, NPCState

    session = _make_session(tmp_path)
    clock = SimClock()
    clock.set_sim_min(session, 0)
    plan_calls: list[str] = []

    def handler(msgs):
        content = msgs[-1]["content"]
        if "top 3 priorities" in content.lower():
            plan_calls.append(content[:40])
            return json.dumps({"priorities": ["Follow today's town routine"], "summary": "Routine day."})
        return json.dumps({"action": "wait", "duration_min": 5, "reason": "idle", "next_intent": None})

    fake = FakeLLMProvider(name="groq", model="fake-all-day", tier=2, handler=handler)
    brain = NPCBrain(
        LLMRouter(providers={"groq": fake}, routing={"planning": ["groq"], "decision": ["groq"]}),
        world_adapter=DBWorldAdapter(WorldService()),
    )
    sim = SimEngine(clock=clock)
    summary = await sim.step_minutes(
        session, delta_min=1440, brain=brain, tick_size_min=30, mode="jump"
    )
    assert summary.daily_plans_created == 10
    assert len(plan_calls) == 10
    states = {st.npc_id: st for st in session.scalars(select(NPCState))}
    assert len(states) == 10
    for npc_id, st in states.items():
        assert st.activity == "sleep", (npc_id, st.activity)
        assert st.is_sleeping == 1, npc_id
        assert st.updated_sim_min >= 1380, (npc_id, st.updated_sim_min)
        plans = [
            m for m in session.scalars(select(Memory).where(Memory.npc_id == npc_id))
            if "Daily plan" in m.text
        ]
        assert len(plans) == 1, (npc_id, len(plans))
        transition_events = [
            e for e in session.scalars(
                select(Event).where(Event.type.in_(["schedule_change", "need_threshold"]))
            )
            if npc_id in e.actors_json
        ]
        acts = " | ".join(e.description for e in transition_events)
        assert "switched to socialise at town_square" in acts, (npc_id, acts)
        assert "switched to free" in acts, (npc_id, acts)
        assert "switched to sleep" in acts, (npc_id, acts)
    session.close()


async def test_fallback_retries_next_tick_and_recovers(tmp_path):
    session = _make_session(tmp_path)
    clock = SimClock()
    clock.set_sim_min(session, 600)
    session.flush()

    def handler(msgs):
        content = msgs[-1]["content"].lower()
        if "top 3 priorities" in content:
            return json.dumps({"priorities": ["Keep clinic stocked"], "summary": "Stock first."})
        if "decision attempt failed (provider fallback)" in content:
            return json.dumps({"action": "wait", "duration_min": 5, "reason": "Recovered", "next_intent": None})
        return "not json at all"

    fake = FakeLLMProvider(name="groq", model="fake-fallback", tier=2, handler=handler)
    brain = NPCBrain(
        LLMRouter(providers={"groq": fake}, routing={"planning": ["groq"], "decision": ["groq"]}),
        world_adapter=DBWorldAdapter(WorldService()),
    )
    sim = SimEngine(clock=clock)
    await sim.step_minutes(session, delta_min=30, brain=brain, npc_ids=["doctor_01"], tick_size_min=30)
    sim.inject_event(
        session,
        event_type="low_stock",
        payload={"object_id": "medicine_cabinet", "item": "fever_medicine", "quantity": 0},
        sim_min=630,
    )
    s1 = await sim.step_minutes(session, delta_min=30, brain=brain, npc_ids=["doctor_01"], tick_size_min=30)
    assert s1.llm_thinks_run == 1
    assert s1.retries_guarded == 0
    assert not list(session.scalars(select(Event).where(Event.type == "retry_guard_wait")))
    # Auto-queued fallback retry must be pending for the next tick.
    assert "doctor_01" in sim.scheduler.pending_npc_ids()

    s2 = await sim.step_minutes(session, delta_min=30, brain=brain, npc_ids=["doctor_01"], tick_size_min=30)
    assert s2.llm_thinks_run == 1
    assert s2.retries_guarded == 0
    assert not list(session.scalars(select(Event).where(Event.type == "retry_guard_wait")))
    assert "doctor_01" not in sim.scheduler.pending_npc_ids()
    session.close()


async def test_fallback_auto_retry_triggers_guard_after_two_failures(tmp_path):
    session = _make_session(tmp_path)
    clock = SimClock()
    clock.set_sim_min(session, 600)
    st = session.get(NPCState, "doctor_01")
    st.current_intent = "restore clinic supplies"
    session.flush()

    def handler(msgs):
        if "top 3 priorities" in msgs[-1]["content"].lower():
            return json.dumps({"priorities": ["Keep clinic stocked"], "summary": "Stock first."})
        return "bad"

    fake = FakeLLMProvider(name="groq", model="fake-fallback-guard", tier=2, handler=handler)
    brain = NPCBrain(
        LLMRouter(providers={"groq": fake}, routing={"planning": ["groq"], "decision": ["groq"]}),
        world_adapter=DBWorldAdapter(WorldService()),
    )
    sim = SimEngine(clock=clock, max_consecutive_failures=2)
    await sim.step_minutes(session, delta_min=30, brain=brain, npc_ids=["doctor_01"], tick_size_min=30)
    sim.inject_event(
        session,
        event_type="low_stock",
        payload={"object_id": "medicine_cabinet", "item": "fever_medicine", "quantity": 0},
        sim_min=630,
    )
    s1 = await sim.step_minutes(session, delta_min=30, brain=brain, npc_ids=["doctor_01"], tick_size_min=30)
    assert s1.llm_thinks_run == 1
    assert s1.retries_guarded == 0
    assert st.current_intent == "restore clinic supplies"
    assert "doctor_01" in sim.scheduler.pending_npc_ids()

    s2 = await sim.step_minutes(session, delta_min=30, brain=brain, npc_ids=["doctor_01"], tick_size_min=30)
    assert s2.llm_thinks_run == 1
    assert s2.retries_guarded == 1
    assert st.current_intent is None
    guards = list(session.scalars(select(Event).where(Event.type == "retry_guard_wait")))
    assert len(guards) == 1
    assert "doctor_01" not in sim.scheduler.pending_npc_ids()
    session.close()
