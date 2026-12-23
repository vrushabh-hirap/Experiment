from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.fts import ensure_fts
from app.db.models import Base
from app.memory.importance import compute_importance
from app.memory.retrieval import MemoryRetriever
from app.memory.store import MemoryStore
from scripts.seed_db import seed_session


def _make_session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'mem.db'}", future=True)
    Base.metadata.create_all(engine)
    ensure_fts(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    return Session()


def test_importance_modifiers():
    base = compute_importance("greeting")
    assert base == 0.15
    boosted = compute_importance(
        "player_fact",
        goal_relevant=True,
        involves_player=True,
        first_meeting=True,
    )
    assert boosted == 1.0


def test_fts_retrieval_and_access_tracking(tmp_path):
    session = _make_session(tmp_path)
    seed_session(session)
    store = MemoryStore()
    retriever = MemoryRetriever()

    store.write(
        session,
        npc_id="doctor_01",
        text="The player said they are an engineer who fixes clinic machines.",
        sim_min=550,
        importance=0.75,
        people=["doctor_01", "player"],
    )
    store.write(
        session,
        npc_id="doctor_01",
        text="Watered the herb planter outside the clinic.",
        sim_min=560,
        importance=0.20,
        people=["doctor_01"],
    )
    session.commit()

    hits = retriever.search(
        session,
        npc_id="doctor_01",
        query_text="engineer clinic machine",
        current_sim_min=600,
        people=["player"],
        k=3,
    )
    assert hits
    assert "engineer" in hits[0].memory.text.lower()
    assert hits[0].memory.access_count == 1
    assert hits[0].memory.last_accessed_sim_min == 600
    session.close()
