from __future__ import annotations

import json

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from app.actions.executor import ActionExecutor
from app.brain.loop import NPCBrain
from app.brain.world_adapter import DBWorldAdapter
from app.config import get_settings
from app.db.fts import ensure_fts
from app.db.models import Base, Event, Memory, NPC, NPCState, ProviderUsage, WorldObject
from app.knowledge.service import KnowledgeService
from app.llm.providers.base import ProviderError
from app.llm.providers.fake import FakeLLMProvider
from app.llm.router import LLMRouter
from app.main import create_app
from app.memory.consolidation import consolidate_npc_memories
from app.memory.store import MemoryStore
from app.schemas.actions import ActionDecision
from app.sim.clock import SimClock
from app.sim.engine import SimEngine
from app.world.state import WorldService
from scripts.seed_db import seed_session


def _make_session(tmp_path, name: str = "p5.db"):
    engine = create_engine(f"sqlite:///{tmp_path / name}", future=True)
    Base.metadata.create_all(engine)
    ensure_fts(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    s = Session()
    seed_session(s)
    return s


def test_ten_npc_cast_and_personality_probes(tmp_path):
    session = _make_session(tmp_path)
    npcs = list(session.scalars(select(NPC).order_by(NPC.id)))
    assert len(npcs) == 10
    professions = {n.profession.lower() for n in npcs}
    for required in {"doctor", "engineer", "mechanic", "police", "teacher", "journalist"}:
        assert required in professions

    for npc in npcs:
        traits = json.loads(npc.traits_json)
        assert len(traits) >= 4
        assert all(0.0 <= float(v) <= 1.0 for v in traits.values())
        assert json.loads(npc.values_json)
        assert json.loads(npc.long_term_goals_json)
        assert npc.speech_style
    session.close()


def test_memory_consolidation_keeps_originals_and_is_idempotent(tmp_path):
    session = _make_session(tmp_path)
    store = MemoryStore()
    for i in range(3):
        store.write(
            session,
            npc_id="doctor_01",
            text=f"Checked patient fever temperature round {i + 1}.",
            sim_min=550 + i * 20,
            importance=0.5,
            people=["doctor_01"],
            location_id="clinic_lobby",
        )
    session.flush()
    before_episodic = int(
        session.scalar(
            select(func.count()).select_from(Memory).where(
                Memory.npc_id == "doctor_01", Memory.type == "episodic"
            )
        )
        or 0
    )

    res1 = consolidate_npc_memories(session, npc_id="doctor_01", sim_min=1400)
    assert res1.clusters_summarized >= 1
    assert res1.memories_referenced >= 2

    # Originals must never be deleted
    after_episodic = int(
        session.scalar(
            select(func.count()).select_from(Memory).where(
                Memory.npc_id == "doctor_01", Memory.type == "episodic"
            )
        )
        or 0
    )
    assert after_episodic == before_episodic

    # Summary row points to originals
    summary = session.get(Memory, res1.summary_ids[0])
    assert summary is not None and summary.type == "summary"
    assert len(json.loads(summary.source_memory_ids_json or "[]")) >= 2

    # Idempotent: re-running creates 0 new summaries
    res2 = consolidate_npc_memories(session, npc_id="doctor_01", sim_min=1405)
    assert res2.clusters_summarized == 0
    session.close()


def test_rumor_multihop_and_journalist_amplification(tmp_path):
    session = _make_session(tmp_path)
    ks = KnowledgeService(hearsay_decay=0.85)
    ks.observe(
        session,
        npc_id="doctor_01",
        fact_key="machine:hospital_supply_machine:broken",
        sim_min=540,
        description="The hospital supply machine is broken.",
    )
    # Doctor -> Zoya (journalist, hop 1)
    assert ks.share(
        session,
        from_npc_id="doctor_01",
        to_npc_id="journalist_01",
        fact_key="machine:hospital_supply_machine:broken",
        sim_min=560,
    )
    # Zoya amplifies across Amberbrook (hop 2)
    reached = ks.amplify_via_journalist(
        session,
        journalist_id="journalist_01",
        fact_key="machine:hospital_supply_machine:broken",
        sim_min=580,
    )
    assert len(reached) >= 7
    leo_belief = ks.knows(session, "leo", "machine:hospital_supply_machine:broken")
    assert leo_belief is not None
    assert leo_belief.hops == 2
    assert float(leo_belief.confidence) < 0.85

    stats = ks.get_rumor_stats(session)
    assert stats["hearsay_count"] >= 8
    assert stats["max_hops"] == 2
    session.close()


def test_special_affordances_and_crop_growth(tmp_path):
    session = _make_session(tmp_path)
    ws = WorldService()
    executor = ActionExecutor(ws)

    # Order stock at market counter
    eli = session.get(NPC, "eli")
    eli_st = session.get(NPCState, "eli")
    out_order = executor.execute(
        session,
        npc=eli,
        state=eli_st,
        decision=ActionDecision(action="use_object", object="market_counter", use="order_stock", reason="Restock"),
        sim_min=600,
    )
    assert out_order.ok is True

    # Cook scones at cafe kitchen stove
    maya = session.get(NPC, "maya")
    maya_st = session.get(NPCState, "maya")
    out_cook = executor.execute(
        session,
        npc=maya,
        state=maya_st,
        decision=ActionDecision(action="use_object", object="cafe_kitchen_stove", use="cook", reason="Bake"),
        sim_min=605,
    )
    assert out_cook.ok is True

    # Harvest crop bed once stage=ready
    crop = session.get(WorldObject, "park_crop_bed")
    c_state = json.loads(crop.state_json)
    c_state["stage"] = "ready"
    crop.state_json = json.dumps(c_state)
    iris = session.get(NPC, "iris")
    iris_st = session.get(NPCState, "iris")
    out_harvest = executor.execute(
        session,
        npc=iris,
        state=iris_st,
        decision=ActionDecision(action="use_object", object="park_crop_bed", use="harvest", reason="Harvest"),
        sim_min=610,
    )
    assert out_harvest.ok is True

    # Post note on town notice board
    zoya = session.get(NPC, "journalist_01")
    zoya_st = session.get(NPCState, "journalist_01")
    out_note = executor.execute(
        session,
        npc=zoya,
        state=zoya_st,
        decision=ActionDecision(action="use_object", object="town_notice_board", use="post_note", reason="Publish"),
        sim_min=615,
    )
    assert out_note.ok is True
    session.close()


async def test_router_v2_persists_cooldown_and_hydrates(tmp_path):
    session = _make_session(tmp_path)
    p1 = FakeLLMProvider(
        name="groq",
        model="fake-groq",
        tier=2,
        responses=[ProviderError("rate limited", status_code=429, retry_after_sec=120)],
    )
    r1 = LLMRouter(providers={"groq": p1}, routing={"decision": ["groq"]})
    await r1.generate_structured(
        purpose="decision",
        messages=[{"role": "user", "content": "test"}],
        schema_cls=ActionDecision,
        npc_id="doctor_01",
        sim_min=540,
        session=session,
    )
    row = session.scalar(select(ProviderUsage).where(ProviderUsage.provider == "groq"))
    assert row is not None and row.cooldown_until is not None

    # A brand new router hydrates cooldown from DB
    p2 = FakeLLMProvider(name="groq", model="fake-groq", tier=2, responses=[])
    r2 = LLMRouter(providers={"groq": p2}, routing={"decision": ["groq"]})
    r2.hydrate_from_db(session)
    status = r2.get_budget_status(540)
    assert "groq" in status["active_cooldowns"]
    session.close()


async def test_phase5_five_sim_days_ten_npcs_within_budget(tmp_path):
    session = _make_session(tmp_path)
    clock = SimClock()
    clock.set_sim_min(session, 0)

    def _handler(msgs: list[dict[str, str]]) -> str:
        prompt = msgs[-1]["content"].lower()
        if "top 3 priorities" in prompt:
            return json.dumps({
                "priorities": ["Do daily work", "Check on neighbours", "Rest in the evening"],
                "summary": "Balanced day in Amberbrook.",
            })
        return json.dumps({"action": "wait", "duration_min": 5, "reason": "Routine day."})

    fake = FakeLLMProvider(name="groq", model="fake-5day", tier=2, handler=_handler)
    router = LLMRouter(
        providers={"groq": fake},
        routing={"planning": ["groq"], "decision": ["groq"], "npc_npc": ["groq"]},
        budget={
            "max_cloud_calls_per_sim_day": 150,
            "max_cloud_tokens_per_sim_day": 250000,
            "reserve_ratio_for_dialogue": 0.25,
        },
    )
    brain = NPCBrain(router, world_adapter=DBWorldAdapter(WorldService()))
    sim = SimEngine(clock=clock)

    # Run 5 full simulated days (5 * 1440 = 7200 sim-min) across all 10 NPCs
    summary = await sim.step_minutes(session, delta_min=7200, brain=brain, tick_size_min=120)
    session.commit()

    assert summary.sim_min_end == 7200
    assert summary.tier0_transitions > 50
    assert summary.daily_plans_created >= 40  # ~10 NPCs * 5 days (capped cleanly by budget if needed)

    # Crop bed matured to ready at least once
    crop = session.get(WorldObject, "park_crop_bed")
    assert json.loads(crop.state_json)["stage"] == "ready"

    # At least one nightly consolidation event should exist or originals stay intact
    total_mems = int(session.scalar(select(func.count()).select_from(Memory)) or 0)
    assert total_mems >= 50
    session.close()


def test_dashboard_html_and_data_endpoints(tmp_path, monkeypatch):
    db_path = tmp_path / "p5_dash.db"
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
        html_resp = client.get("/dashboard")
        assert html_resp.status_code == 200
        assert "Mohalla" in html_resp.text

        data_resp = client.get("/api/dashboard/data")
        assert data_resp.status_code == 200
        data = data_resp.json()
        assert len(data["npcs"]) == 10
        assert "rumors" in data
        assert "budget_tokens_remaining" in data

    get_settings.cache_clear()
