from __future__ import annotations

import json

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from app.actions.executor import ActionExecutor
from app.brain.loop import NPCBrain
from app.brain.scheduler import ThinkScheduler
from app.brain.world_adapter import DBWorldAdapter
from app.communication.bundle import CommServices, set_session_services
from app.communication.config import CommConfig
from app.db.fts import ensure_fts
from app.db.models import (
    Base,
    Conversation,
    Event,
    Knowledge,
    Memory,
    NPCState,
    Promise,
    Relationship,
    WorldObject,
)
from app.knowledge.promises import PromiseService
from app.knowledge.service import KnowledgeService
from app.llm.providers.fake import FakeLLMProvider
from app.llm.router import LLMRouter
from app.memory.store import MemoryStore
from app.rules.engine import RuleEngine
from app.schemas.actions import ActionDecision
from app.schemas.conversation import NPCConversationExchange
from app.communication.conversation import ConversationEngine
from app.world.state import WorldService
from scripts.seed_db import seed_session

MACHINE_FACT = "machine:hospital_supply_machine:broken"
REPAIRED_FACT = "machine:hospital_supply_machine:repaired"
REPAIR_TASK = "repair:hospital_supply_machine"


def _make_session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'p4.db'}", future=True)
    Base.metadata.create_all(engine)
    ensure_fts(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    s = Session()
    seed_session(s)
    return s


def _services(
    *,
    persistent: bool = True,
    enabled: bool = True,
    use_llm: bool = False,
) -> CommServices:
    return CommServices.from_config(
        CommConfig(
            enabled=enabled,
            persistent_memory=persistent,
            use_llm=use_llm,
            pair_cooldown_min=180,
            npc_cooldown_min=20,
        )
    )


def _wait_router(on_dialogue=None):
    def handler(msgs):
        content = msgs[-1]["content"].lower()
        if "talking to the player" in content and on_dialogue is not None:
            return on_dialogue
        if "top 3 priorities" in content:
            return json.dumps({"priorities": ["Help neighbours"], "summary": "ok"})
        return json.dumps(
            {"action": "wait", "duration_min": 5, "reason": "idle", "next_intent": None}
        )

    fake = FakeLLMProvider(name="groq", model="fake-p4", tier=2, handler=handler)
    router = LLMRouter(
        providers={"groq": fake},
        routing={
            "planning": ["groq"],
            "decision": ["groq"],
            "dialogue": ["groq"],
            "npc_npc": ["groq"],
        },
    )
    return router, fake


def test_knowledge_observe_share_decay_prompt_injection_and_ablation(tmp_path):
    session = _make_session(tmp_path)
    services = _services()
    set_session_services(session, services)
    k = services.knowledge

    # Idempotent seed_session does not duplicate seeded knowledge.
    before = int(session.scalar(select(func.count()).select_from(Knowledge)))
    seed_session(session)
    after = int(session.scalar(select(func.count()).select_from(Knowledge)))
    assert before == after and before >= 10

    row = k.observe(session, npc_id="doctor_01", fact_key=MACHINE_FACT, sim_min=600)
    assert row is not None and row.source_type == "observation" and row.hops == 0
    assert k.knows(session, "doctor_01", MACHINE_FACT) is not None

    # First hop: confidence decays 0.95 -> 0.8075 and a hearsay memory is written.
    assert k.share(
        session,
        from_npc_id="doctor_01",
        to_npc_id="leo",
        fact_key=MACHINE_FACT,
        sim_min=610,
    ) is True
    leo_row = k.knows(session, "leo", MACHINE_FACT)
    assert leo_row is not None
    assert leo_row.source_type == "hearsay"
    assert leo_row.source_npc_id == "doctor_01"
    assert leo_row.hops == 1
    assert abs(float(leo_row.confidence) - 0.8075) < 1e-6
    leo_mem = list(
        session.scalars(
            select(Memory).where(Memory.npc_id == "leo", Memory.source_type == "hearsay")
        )
    )
    assert any("Dr. Nora told me" in m.text and "supply machine" in m.text.lower() for m in leo_mem)
    doctor_mem = list(
        session.scalars(select(Memory).where(Memory.npc_id == "doctor_01"))
    )
    assert any("I told Leo" in m.text for m in doctor_mem)

    # Re-sharing to someone who already knows does not duplicate or downgrade.
    assert k.share(
        session, from_npc_id="doctor_01", to_npc_id="leo", fact_key=MACHINE_FACT, sim_min=620
    ) is False
    assert k.share(
        session, from_npc_id="maya", to_npc_id="iris", fact_key=MACHINE_FACT, sim_min=620
    ) is False

    # Second hop: another decay step and hop count 2.
    assert k.share(
        session, from_npc_id="leo", to_npc_id="maya", fact_key=MACHINE_FACT, sim_min=630
    ) is True
    maya_row = k.knows(session, "maya", MACHINE_FACT)
    assert maya_row is not None
    assert maya_row.hops == 2
    assert abs(float(maya_row.confidence) - round(0.8075 * 0.85, 4)) < 1e-6
    assert maya_row.source_npc_id == "leo"

    # Prompt injection: beliefs + open promises appear in the decision prompt.
    promises = services.promises
    p = promises.create(
        session,
        from_npc_id="leo",
        to_npc_id="doctor_01",
        task_key=REPAIR_TASK,
        description="I will repair the Hospital Supply Machine.",
        object_id="hospital_supply_machine",
        due_sim_min=1000,
        created_sim_min=630,
    )
    assert p is not None
    router, fake = _wait_router()
    brain = NPCBrain(
        router,
        world_adapter=DBWorldAdapter(WorldService()),
        knowledge=k,
        promises=promises,
    )
    import asyncio

    asyncio.run(
        brain.think(
            session,
            npc_id="leo",
            sim_min=640,
            trigger="npc_conversation",
            observation="Keep your promise to repair the hospital supply machine.",
        )
    )
    prompt = fake.calls[-1][-1]["content"]
    assert "[BELIEFS]" in prompt and "[PROMISES]" in prompt
    assert MACHINE_FACT in prompt
    assert REPAIR_TASK in prompt
    assert "due" in prompt.lower()

    # Ablation: persistent memory off => no beliefs stored, shared, or injected.
    brittle = KnowledgeService(persistent=False)
    assert brittle.observe(session, npc_id="eli", fact_key=MACHINE_FACT, sim_min=650) is None
    assert brittle.share(
        session, from_npc_id="doctor_01", to_npc_id="eli", fact_key=MACHINE_FACT, sim_min=650
    ) is False
    assert brittle.belief_lines(session, "doctor_01") == []
    assert brittle.list_beliefs(session, "doctor_01") == []
    session.close()


def test_transcript_validation_rejects_unverified_and_unknown_facts(tmp_path):
    session = _make_session(tmp_path)
    services = _services()
    set_session_services(session, services)
    services.knowledge.observe(
        session, npc_id="doctor_01", fact_key=MACHINE_FACT, sim_min=600
    )
    engine = ConversationEngine(
        config=services.config,
        knowledge=services.knowledge,
        promises=services.promises,
    )
    bad = NPCConversationExchange(
        topic="machine",
        turns=[
            {
                "speaker": "doctor_01",
                "text": "The hospital supply machine is broken and I need help.",
                "facts": [MACHINE_FACT],
            },
            {
                "speaker": "doctor_01",
                "text": "The player is an engineer.",
                "facts": ["player:is_engineer"],
            },
            {
                "speaker": "leo",
                "text": "I can fix the surgical_laser too.",
                "facts": ["machine:surgical_laser:broken"],
            },
            {
                "speaker": "leo",
                "text": "I promise I will repair the hospital supply machine.",
                "facts": [],
            },
        ],
        promise={
            "from_npc": "leo",
            "to_npc": "doctor_01",
            "description": "I will repair the Hospital Supply Machine.",
            "task_key": REPAIR_TASK,
            "object_id": "hospital_supply_machine",
            "due_in_min": 300,
        },
        warmth=0.2,
    )
    cleaned, rejected = engine._validate_exchange(
        session,
        bad,
        a_id="doctor_01",
        b_id="leo",
        a_name="Dr. Nora",
        b_name="Leo",
    )
    assert cleaned is not None
    assert len(cleaned.turns) == 2
    assert cleaned.turns[0].facts == [MACHINE_FACT]
    assert any("unverified_claim:doctor_01:player:is_engineer" in r for r in rejected)
    assert any("unknown_fact:leo:machine:surgical_laser:broken" in r for r in rejected)

    # A transcript where the only turn is an unverified claim is rejected wholesale.
    only_bad = NPCConversationExchange(
        topic="rumor",
        turns=[{"speaker": "maya", "text": "The hospital supply machine is broken.", "facts": []}],
    )
    cleaned2, rejected2 = engine._validate_exchange(
        session, only_bad, a_id="maya", b_id="eli", a_name="Maya", b_name="Eli"
    )
    assert cleaned2 is None
    assert rejected2
    session.close()


async def test_npc_conversation_llm_meeting_promise_relationship_and_cooldown(tmp_path):
    session = _make_session(tmp_path)
    services = _services(use_llm=True)
    set_session_services(session, services)
    services.knowledge.observe(
        session,
        npc_id="doctor_01",
        fact_key=MACHINE_FACT,
        sim_min=600,
        description="The Hospital Supply Machine is broken and needs repair.",
    )
    machine = session.get(WorldObject, "hospital_supply_machine")
    machine_state = json.loads(machine.state_json)
    machine_state["working"] = False
    machine.state_json = json.dumps(machine_state)
    # Put doctor and engineer together at town square, idle and not urgent.
    for npc_id, tile in (("doctor_01", 27), ("leo", 28)):
        st = session.get(NPCState, npc_id)
        st.place_id = "town_square"
        st.tile_x = tile
        st.tile_y = 16
        st.current_intent = None
        st.is_sleeping = 0
        st.needs_json = json.dumps({"energy": 0.8, "hunger": 0.2, "social": 0.3, "money": 100})
    session.flush()

    def handler(msgs):
        content = msgs[-1]["content"]
        if "[participants]" in content.lower():
            return json.dumps(
                {
                    "topic": "broken supply machine",
                    "turns": [
                        {
                            "speaker": "Dr. Nora",
                            "text": "The hospital supply machine is broken and needs repair.",
                            "facts": [MACHINE_FACT],
                        },
                        {
                            "speaker": "Dr. Nora",
                            "text": "The player is an engineer.",
                            "facts": ["player:is_engineer"],
                        },
                        {
                            "speaker": "Leo",
                            "text": "I can fix the surgical_laser.",
                            "facts": ["machine:surgical_laser:broken"],
                        },
                        {
                            "speaker": "Leo",
                            "text": "I promise I will repair the hospital supply machine.",
                            "facts": [],
                        },
                    ],
                    "promise": {
                        "from_npc": "leo",
                        "to_npc": "doctor_01",
                        "description": "I will repair the Hospital Supply Machine.",
                        "task_key": REPAIR_TASK,
                        "object_id": "hospital_supply_machine",
                        "due_in_min": 300,
                    },
                    "warmth": 0.25,
                    "note": "Agreed on a repair.",
                }
            )
        return json.dumps({"action": "wait", "duration_min": 5, "reason": "idle", "next_intent": None})

    fake = FakeLLMProvider(name="groq", model="fake-conv", tier=2, handler=handler)
    router = LLMRouter(
        providers={"groq": fake},
        routing={
            "planning": ["groq"],
            "decision": ["groq"],
            "npc_npc": ["groq"],
        },
    )
    brain = NPCBrain(
        router,
        world_adapter=DBWorldAdapter(WorldService()),
        knowledge=services.knowledge,
        promises=services.promises,
    )
    from app.communication.conversation import ConversationEngine

    engine = ConversationEngine(
        config=services.config, knowledge=services.knowledge, promises=services.promises
    )
    out = await engine.maybe_meet(
        session, sim_min=660, brain=brain, active_ids=["doctor_01", "leo"]
    )
    assert out["conversations"] == 1
    assert out["promises_created"] == 1
    assert out["knowledge_shared"] == 1

    # Transcript persisted with unverified turns dropped, invalid facts rejected.
    convo = session.scalar(select(Conversation).where(Conversation.kind == "npc_npc"))
    assert convo is not None
    transcript = json.loads(convo.transcript_json)
    assert len(transcript) == 2
    outcome = json.loads(convo.outcome_json)
    assert outcome["source"] == "llm"
    assert outcome["shared_facts"] == [
        {"from": "doctor_01", "to": "leo", "fact_key": MACHINE_FACT}
    ]
    assert any("unverified_claim" in r for r in outcome["rejected"])

    leo_row = services.knowledge.knows(session, "leo", MACHINE_FACT)
    assert leo_row is not None and leo_row.source_type == "hearsay" and leo_row.hops == 1
    promise = session.scalar(select(Promise).where(Promise.task_key == REPAIR_TASK))
    assert promise is not None
    assert promise.from_npc_id == "leo" and promise.to_npc_id == "doctor_01"
    assert promise.due_sim_min == 960 and promise.status == "open"
    assert promise.source_conversation_id == convo.id

    # Relationship deltas + familiarity recorded both ways.
    rel = session.get(Relationship, ("doctor_01", "leo"))
    assert rel is not None and rel.familiarity >= 0.08 and rel.trust > 0.5
    assert session.get(Relationship, ("leo", "doctor_01")) is not None
    assert out["broadcasts"] == []  # broadcast disabled for this call

    # Leo gets a queued think to act on the promise.
    assert any(t["npc_id"] == "leo" and t["trigger"] == "npc_conversation" for t in out["thinks"])
    ev = session.scalar(select(Event).where(Event.type == "npc_conversation"))
    assert ev is not None

    # Cooldown prevents an immediate repeat conversation for the same pair.
    out2 = await engine.maybe_meet(
        session, sim_min=670, brain=brain, active_ids=["doctor_01", "leo"]
    )
    assert out2["conversations"] == 0

    # An NPC with an active intent (urgent task) is not eligible for small talk.
    for npc_id in ("doctor_01", "leo"):
        st = session.get(NPCState, npc_id)
        st.current_intent = "finish urgent task"
    out3 = await engine.maybe_meet(
        session, sim_min=2000, brain=brain, active_ids=["doctor_01", "leo"]
    )
    assert out3["conversations"] == 0
    session.close()


def test_say_perception_writes_hearsay_and_queues_think_without_forging_claims(tmp_path):
    session = _make_session(tmp_path)
    services = _services()
    set_session_services(session, services)
    sched = ThinkScheduler()
    session.info["think_scheduler"] = sched

    # Put speaker + two listeners in clinic_lobby.
    for npc_id in ("leo", "maya", "iris"):
        st = session.get(NPCState, npc_id)
        st.place_id = "clinic_lobby"
        st.tile_x = 25
        st.tile_y = 9
    session.flush()
    services.knowledge.observe(session, npc_id="leo", fact_key=MACHINE_FACT, sim_min=600)

    executor = ActionExecutor(WorldService())
    leo_npc = session.get(__import__("app.db.models", fromlist=["NPC"]).NPC, "leo")
    leo_state = session.get(NPCState, "leo")
    out = executor.execute(
        session,
        npc=leo_npc,
        state=leo_state,
        decision=ActionDecision(
            action="say",
            message="The hospital supply machine is broken and needs repair.",
            reason="Share the problem.",
        ),
        sim_min=605,
    )
    assert out.ok
    assert any(t == "npc_said" for t, _ in out.broadcasts)
    say_ev = session.scalar(select(Event).where(Event.type == "say"))
    assert say_ev is not None and "hospital supply machine" in say_ev.description

    maya_row = services.knowledge.knows(session, "maya", MACHINE_FACT)
    assert maya_row is not None
    assert maya_row.source_type == "hearsay" and maya_row.hops == 1
    assert maya_row.source_npc_id == "leo"
    assert abs(float(maya_row.confidence) - 0.8075) < 1e-6
    maya_mem = list(session.scalars(select(Memory).where(Memory.npc_id == "maya")))
    assert any("heard Leo say" in m.text and m.source_type == "hearsay" for m in maya_mem)
    assert {"maya", "iris"} <= sched.pending_npc_ids()
    job = sched.pop_next()
    assert job is not None and job.trigger == "world_event"

    # Unknown claim: eli does not know the fact, so sam must not learn it from eli.
    for npc_id in ("eli", "sam"):
        st = session.get(NPCState, npc_id)
        st.place_id = "park"
        st.tile_x = 40
        st.tile_y = 22
    session.flush()
    sam_before = services.knowledge.knows(session, "sam", MACHINE_FACT)
    assert sam_before is None
    eli_npc = session.get(__import__("app.db.models", fromlist=["NPC"]).NPC, "eli")
    eli_state = session.get(NPCState, "eli")
    executor.execute(
        session,
        npc=eli_npc,
        state=eli_state,
        decision=ActionDecision(
            action="say",
            message="The hospital supply machine is broken.",
            reason="Repeat a rumor I do not actually know.",
        ),
        sim_min=610,
    )
    assert services.knowledge.knows(session, "sam", MACHINE_FACT) is None
    sam_mem = list(session.scalars(select(Memory).where(Memory.npc_id == "sam")))
    assert any("heard Eli say" in m.text for m in sam_mem)
    session.close()


def test_repair_requires_wrench_engineer_skill_30min_reservation_and_fulfills_promise(tmp_path):
    session = _make_session(tmp_path)
    services = _services()
    set_session_services(session, services)
    machine = session.get(WorldObject, "hospital_supply_machine")
    state_data = json.loads(machine.state_json)
    state_data["working"] = False
    state_data.pop("repaired_at_sim_min", None)
    machine.state_json = json.dumps(state_data)
    session.flush()

    # Promise from Leo to doctor: due later, fulfilled by the actual repair.
    promise = services.promises.create(
        session,
        from_npc_id="leo",
        to_npc_id="doctor_01",
        task_key=REPAIR_TASK,
        description="I will repair the Hospital Supply Machine.",
        object_id="hospital_supply_machine",
        due_sim_min=900,
        created_sim_min=600,
    )
    assert promise is not None
    executor = ActionExecutor(WorldService())
    from app.db.models import NPC

    doctor = session.get(NPC, "doctor_01")
    doctor_state = session.get(NPCState, "doctor_01")
    leo = session.get(NPC, "leo")
    leo_state = session.get(NPCState, "leo")
    decision = ActionDecision(
        action="use_object",
        object="hospital_supply_machine",
        use="repair",
        reason="Repair the broken machine.",
    )

    # Doctor is at clinic_lobby, but has no engineer skill.
    doctor_state.place_id = "clinic_lobby"
    doctor_out = executor.execute(
        session, npc=doctor, state=doctor_state, decision=decision, sim_min=700
    )
    assert not doctor_out.ok
    assert "requires engineer skill" in doctor_out.observation
    assert json.loads(machine.state_json)["working"] is False

    # Leo is an engineer, but without the wrench cannot repair.
    leo_state.place_id = "clinic_lobby"
    inv = json.loads(leo_state.inventory_json)
    inv.pop("wrench", None)
    leo_state.inventory_json = json.dumps(inv)
    session.flush()
    no_tool = executor.execute(session, npc=leo, state=leo_state, decision=decision, sim_min=700)
    assert not no_tool.ok and "missing wrench" in no_tool.observation
    assert json.loads(machine.state_json)["working"] is False

    # With wrench + engineer skill: repair succeeds and holds a 30 sim-min reservation.
    inv["wrench"] = 1
    leo_state.inventory_json = json.dumps(inv)
    session.flush()
    ok_out = executor.execute(session, npc=leo, state=leo_state, decision=decision, sim_min=700)
    assert ok_out.ok, ok_out.observation
    assert "Repaired" in ok_out.observation
    machine_state = json.loads(machine.state_json)
    assert machine_state["working"] is True
    assert machine_state["repaired_at_sim_min"] == 700
    assert machine.reserved_by == "leo"
    assert machine.reserved_until_sim_min == 730
    assert session.get(WorldObject, "hospital_supply_machine").reserved_by == "leo"

    # Reservation blocks others for 30 sim-min, then expires.
    world = WorldService()
    blocked, _ = world.reserve_object(
        session, object_id="hospital_supply_machine", npc_id="doctor_01", sim_min=725, duration_min=2
    )
    assert blocked is False
    allowed, _ = world.reserve_object(
        session, object_id="hospital_supply_machine", npc_id="doctor_01", sim_min=731, duration_min=2
    )
    assert allowed is True
    world.release_object(session, object_id="hospital_supply_machine", npc_id="doctor_01")

    # Repair observed as a fact and fulfilled the promise with evidence.
    repaired_row = services.knowledge.knows(session, "leo", REPAIRED_FACT)
    assert repaired_row is not None and repaired_row.source_type == "observation"
    session.refresh(promise)
    assert promise.status == "fulfilled"
    assert promise.resolved_sim_min == 700
    assert promise.evidence_event_id is not None
    rel = session.get(Relationship, ("doctor_01", "leo"))
    assert rel is not None and rel.trust > 0.5 and rel.respect > 0.5
    ev_types = {e.type for e in session.scalars(select(Event))}
    assert {"object_repaired", "promise_created", "promise_fulfilled"} <= ev_types
    session.close()


def test_broken_promise_penalizes_trust_mood_and_memory(tmp_path):
    session = _make_session(tmp_path)
    services = _services()
    set_session_services(session, services)
    machine = session.get(WorldObject, "hospital_supply_machine")
    st = json.loads(machine.state_json)
    st["working"] = False
    machine.state_json = json.dumps(st)
    session.flush()

    ps = PromiseService(
        memory_store=MemoryStore(), rules=RuleEngine(), persistent=True
    )
    promise = ps.create(
        session,
        from_npc_id="leo",
        to_npc_id="doctor_01",
        task_key=REPAIR_TASK,
        description="I will repair the Hospital Supply Machine.",
        object_id="hospital_supply_machine",
        due_sim_min=800,
        created_sim_min=600,
    )
    assert promise is not None
    # Not yet due: still open, no penalty.
    before = ps.check_lifecycle(session, sim_min=800)
    assert before == {"fulfilled": [], "broken": []}
    session.refresh(promise)
    assert promise.status == "open"

    # Past due with machine still broken: broken + penalties.
    after = ps.check_lifecycle(session, sim_min=801)
    assert len(after["broken"]) == 1
    session.refresh(promise)
    assert promise.status == "broken" and promise.resolved_sim_min == 801
    rel = session.get(Relationship, ("doctor_01", "leo"))
    assert rel is not None
    assert abs(rel.trust - 0.30) < 1e-6
    assert abs(rel.respect - 0.40) < 1e-6
    assert session.get(NPCState, "leo").mood == "guilty"
    assert session.get(NPCState, "doctor_01").mood == "disappointed"
    leo_mems = [m.text for m in session.scalars(select(Memory).where(Memory.npc_id == "leo"))]
    doc_mems = [m.text for m in session.scalars(select(Memory).where(Memory.npc_id == "doctor_01"))]
    assert any("I broke my promise" in t for t in leo_mems)
    assert any("broke their promise" in t for t in doc_mems)
    broken_events = list(session.scalars(select(Event).where(Event.type == "promise_broken")))
    assert len(broken_events) == 1
    assert broken_events[0].result == "failure"
    session.close()


async def test_player_fact_reaches_engineer_secondhand_and_engineer_greets_accordingly(tmp_path):
    session = _make_session(tmp_path)
    services = _services()
    set_session_services(session, services)
    router, fake = _wait_router(
        on_dialogue=json.dumps(
            {"reply": "Hello! Good to see you around town.", "mood": "calm", "action": None}
        )
    )
    brain = NPCBrain(
        router,
        world_adapter=DBWorldAdapter(WorldService()),
        knowledge=services.knowledge,
        promises=services.promises,
    )

    maya_state = session.get(NPCState, "maya")
    out = await brain.reply_to_player(
        session,
        npc_id="maya",
        player_message="Hi Maya! I am an engineer.",
        recent_turns=[],
        sim_min=600,
    )
    assert out.learned_facts == ["player:is_engineer"]
    assert "engineer" in out.reply.lower()
    maya_row = services.knowledge.knows(session, "maya", "player:is_engineer")
    assert maya_row is not None
    assert maya_row.source_type == "player" and maya_row.hops == 0
    assert float(maya_row.confidence) >= 0.95
    maya_mem = [m.text for m in session.scalars(select(Memory).where(Memory.npc_id == "maya"))]
    assert any("I am an engineer" in t for t in maya_mem)

    # Maya tells others; Leo (the engineer) receives it secondhand by next day.
    assert services.knowledge.share(
        session,
        from_npc_id="maya",
        to_npc_id="doctor_01",
        fact_key="player:is_engineer",
        sim_min=700,
    ) is True
    assert services.knowledge.share(
        session,
        from_npc_id="doctor_01",
        to_npc_id="leo",
        fact_key="player:is_engineer",
        sim_min=800,
    ) is True
    leo_row = services.knowledge.knows(session, "leo", "player:is_engineer")
    assert leo_row is not None
    assert leo_row.source_type == "hearsay"
    assert leo_row.source_npc_id == "doctor_01"
    assert leo_row.hops == 2
    assert abs(float(leo_row.confidence) - round(0.95 * 0.85 * 0.85, 4)) < 1e-6
    leo_mems = list(session.scalars(select(Memory).where(Memory.npc_id == "leo")))
    assert any("Dr. Nora told me" in m.text and "engineer" in m.text for m in leo_mems)

    # Next day the engineer greets the player acknowledging the secondhand fact.
    leo_out = await brain.reply_to_player(
        session,
        npc_id="leo",
        player_message="Hello Leo!",
        recent_turns=[],
        sim_min=1980,
    )
    assert "engineer" in leo_out.reply.lower()
    dialogue_prompt = fake.calls[-1][-1]["content"]
    assert "player:is_engineer" in dialogue_prompt
    assert "[BELIEFS]" in dialogue_prompt
    session.close()


async def test_llm_outage_fallback_still_advances_open_repair_promise(tmp_path):
    """Provider failure must not strand an engineer who can keep a repair promise."""
    session = _make_session(tmp_path)
    services = _services()
    set_session_services(session, services)
    machine = session.get(WorldObject, "hospital_supply_machine")
    data = json.loads(machine.state_json)
    data["working"] = False
    machine.state_json = json.dumps(data)
    services.promises.create(
        session,
        from_npc_id="leo",
        to_npc_id="doctor_01",
        task_key=REPAIR_TASK,
        description="I will repair the Hospital Supply Machine.",
        object_id="hospital_supply_machine",
        due_sim_min=1000,
        created_sim_min=700,
    )
    session.flush()

    failing = FakeLLMProvider(
        name="groq", model="fake-outage", tier=2, handler=lambda _msgs: "not json"
    )
    router = LLMRouter(providers={"groq": failing}, routing={"decision": ["groq"]})
    brain = NPCBrain(
        router,
        world_adapter=DBWorldAdapter(),
        knowledge=services.knowledge,
        promises=services.promises,
    )
    leo_state = session.get(NPCState, "leo")
    leo_state.place_id = "workshop"
    session.flush()

    # Far from the clinic: fallback walks toward the broken machine.
    out = await brain.think(
        session,
        npc_id="leo",
        sim_min=700,
        trigger="promise_created",
        observation="I promised Dr. Nora I would repair the hospital supply machine.",
    )
    assert out.used_fallback is False
    assert out.decision.action == "move_to"
    assert out.decision.target == "hospital_supply_machine"
    assert leo_state.current_intent == "use_object hospital_supply_machine repair"

    # At the clinic: fallback actually repairs, fulfilling the promise.
    leo_state.place_id = "clinic_lobby"
    session.flush()
    out2 = await brain.think(
        session,
        npc_id="leo",
        sim_min=720,
        trigger="meaningful_completion",
        observation="Previous step: walked to the clinic. Next intent: use_object hospital_supply_machine repair",
    )
    assert out2.used_fallback is False
    assert out2.decision.action == "use_object"
    assert out2.decision.use == "repair"
    assert json.loads(machine.state_json)["working"] is True
    promise = session.scalars(select(Promise)).first()
    assert promise is not None and promise.status == "fulfilled"
    session.close()


def test_repaired_fact_supersedes_stale_broken_belief(tmp_path):
    session = _make_session(tmp_path)
    services = _services()
    set_session_services(session, services)
    k = services.knowledge
    k.observe(session, npc_id="doctor_01", fact_key=MACHINE_FACT, sim_min=600)
    assert k.share(session, from_npc_id="doctor_01", to_npc_id="leo", fact_key=MACHINE_FACT, sim_min=610)
    leo_broken = k.knows(session, "leo", MACHINE_FACT)
    assert leo_broken is not None and leo_broken.active == 1

    # Direct observation of the repair retires Leo's stale "broken" belief.
    k.observe(
        session,
        npc_id="leo",
        fact_key=REPAIRED_FACT,
        sim_min=900,
        source_type="observation",
        hops=0,
    )
    assert k.knows(session, "leo", REPAIRED_FACT) is not None
    assert k.knows(session, "leo", MACHINE_FACT) is None
    lines = "\n".join(k.belief_lines(session, "leo"))
    assert REPAIRED_FACT in lines
    assert "hospital_supply_machine:broken" not in lines

    # A stale hearsay "broken" report must not revive the retired belief.
    assert not k.share(session, from_npc_id="doctor_01", to_npc_id="leo", fact_key=MACHINE_FACT, sim_min=920)
    assert k.knows(session, "leo", MACHINE_FACT) is None

    # Leo can pass the repair news on; Doctor's own broken belief is retired.
    assert k.share(session, from_npc_id="leo", to_npc_id="doctor_01", fact_key=REPAIRED_FACT, sim_min=930)
    assert k.knows(session, "doctor_01", MACHINE_FACT) is None
    assert k.knows(session, "doctor_01", REPAIRED_FACT) is not None
    session.close()


def test_llm_repair_promise_requires_skill_tool_and_actually_broken_object(tmp_path):
    session = _make_session(tmp_path)
    services = _services()
    set_session_services(session, services)
    engine = ConversationEngine(
        config=services.config,
        knowledge=services.knowledge,
        promises=services.promises,
    )
    services.knowledge.observe(session, npc_id="doctor_01", fact_key=MACHINE_FACT, sim_min=600)
    services.knowledge.share(
        session, from_npc_id="doctor_01", to_npc_id="maya", fact_key=MACHINE_FACT, sim_min=610
    )
    machine = session.get(WorldObject, "hospital_supply_machine")
    data = json.loads(machine.state_json)
    data["working"] = False
    machine.state_json = json.dumps(data)
    # The affordance seed already marks it working=True initially; make sure it is broken.
    session.flush()

    exchange = NPCConversationExchange(
        topic="broken machine",
        turns=[
            {"speaker": "doctor_01", "text": "The hospital supply machine is broken.", "facts": [MACHINE_FACT]},
            {"speaker": "maya", "text": "I can fix that, I promise.", "facts": []},
        ],
        promise={
            "from_npc": "maya",
            "to_npc": "doctor_01",
            "description": "I will repair the Hospital Supply Machine.",
            "task_key": REPAIR_TASK,
            "object_id": "hospital_supply_machine",
            "due_in_min": 300,
        },
    )
    cleaned, rejected = engine._validate_exchange(
        session, exchange, a_id="doctor_01", b_id="maya", a_name="Dr. Nora", b_name="Maya"
    )
    assert cleaned is not None
    assert cleaned.promise is None
    assert any("promise_missing_skill:maya:engineer" in r for r in rejected)

    # Engineer without the wrench is also rejected.
    leo_state = session.get(NPCState, "leo")
    old_inv = leo_state.inventory_json
    leo_state.inventory_json = "{}"
    session.flush()
    services.knowledge.share(
        session, from_npc_id="doctor_01", to_npc_id="leo", fact_key=MACHINE_FACT, sim_min=620
    )
    exchange2 = NPCConversationExchange(
        topic="broken machine",
        turns=[
            {"speaker": "doctor_01", "text": "The hospital supply machine is broken.", "facts": [MACHINE_FACT]},
            {"speaker": "leo", "text": "I will repair it.", "facts": []},
        ],
        promise={
            "from_npc": "leo",
            "to_npc": "doctor_01",
            "description": "I will repair the Hospital Supply Machine.",
            "task_key": REPAIR_TASK,
            "object_id": "hospital_supply_machine",
            "due_in_min": 300,
        },
    )
    cleaned2, rejected2 = engine._validate_exchange(
        session, exchange2, a_id="doctor_01", b_id="leo", a_name="Dr. Nora", b_name="Leo"
    )
    assert cleaned2 is not None and cleaned2.promise is None
    assert any("promise_missing_item:leo:wrench" in r for r in rejected2)
    leo_state.inventory_json = old_inv
    session.flush()

    # Once the machine is repaired, promises to repair it are rejected too.
    data["working"] = True
    machine.state_json = json.dumps(data)
    session.flush()
    exchange3 = NPCConversationExchange(
        topic="broken machine",
        turns=[
            {"speaker": "doctor_01", "text": "The hospital supply machine is broken.", "facts": [MACHINE_FACT]},
            {"speaker": "leo", "text": "I will repair it.", "facts": []},
        ],
        promise={
            "from_npc": "leo",
            "to_npc": "doctor_01",
            "description": "I will repair the Hospital Supply Machine.",
            "task_key": REPAIR_TASK,
            "object_id": "hospital_supply_machine",
            "due_in_min": 300,
        },
    )
    cleaned3, rejected3 = engine._validate_exchange(
        session, exchange3, a_id="doctor_01", b_id="leo", a_name="Dr. Nora", b_name="Leo"
    )
    assert cleaned3 is not None and cleaned3.promise is None
    assert any("promise_object_not_broken:hospital_supply_machine" in r for r in rejected3)
    assert session.scalars(select(Promise)).all() == []
    session.close()


async def test_tier0_repair_news_beats_stale_broken_and_creates_no_extra_promise(tmp_path):
    session = _make_session(tmp_path)
    services = _services(use_llm=False)
    set_session_services(session, services)
    k = services.knowledge
    machine = session.get(WorldObject, "hospital_supply_machine")
    state = json.loads(machine.state_json)
    state["working"] = False
    machine.state_json = json.dumps(state)
    k.observe(session, npc_id="doctor_01", fact_key=MACHINE_FACT, sim_min=600)
    assert k.share(session, from_npc_id="doctor_01", to_npc_id="leo", fact_key=MACHINE_FACT, sim_min=610)
    # Leo repairs the machine; repair news arrives at 700.
    state["working"] = True
    machine.state_json = json.dumps(state)
    k.observe(session, npc_id="leo", fact_key=REPAIRED_FACT, sim_min=700)

    for npc_id, tile in (("doctor_01", 27), ("leo", 28)):
        st = session.get(NPCState, npc_id)
        st.place_id = "town_square"
        st.tile_x = tile
        st.tile_y = 16
        st.current_intent = None
        st.is_sleeping = 0
        st.needs_json = json.dumps({"energy": 0.8, "hunger": 0.2, "social": 0.3, "money": 100})
    session.flush()

    router, _fake = _wait_router()
    brain = NPCBrain(
        router,
        world_adapter=DBWorldAdapter(WorldService()),
        knowledge=services.knowledge,
        promises=services.promises,
    )
    engine = ConversationEngine(
        config=services.config, knowledge=services.knowledge, promises=services.promises
    )
    out = await engine.maybe_meet(
        session, sim_min=720, brain=brain, active_ids=["doctor_01", "leo"]
    )
    assert out["conversations"] == 1
    assert out["promises_created"] == 0
    # Doctor learns the repair and her stale broken belief is hidden/retired.
    assert k.knows(session, "doctor_01", REPAIRED_FACT) is not None
    assert k.knows(session, "doctor_01", MACHINE_FACT) is None
    assert session.scalars(select(Promise)).all() == []
    convo = session.scalar(select(Conversation).where(Conversation.kind == "npc_npc"))
    outcome = json.loads(convo.outcome_json)
    assert outcome["topic"] == "machine repair"
    assert outcome["shared_facts"] == [
        {"from": "leo", "to": "doctor_01", "fact_key": REPAIRED_FACT}
    ]
    session.close()
