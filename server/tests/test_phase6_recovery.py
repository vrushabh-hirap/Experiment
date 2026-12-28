from __future__ import annotations

import json
import sqlite3
import subprocess
import time
from pathlib import Path

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from app.config import SERVER_ROOT, get_settings
from app.db.fts import ensure_fts
from app.db.models import Base, Event, NPCState, SimMeta, WorldObject
from app.llm.providers.fake import FakeLLMProvider
from app.llm.router import LLMRouter
from app.sim.clock import SimClock
from app.sim.engine import SimEngine
from app.sim.recovery import checkpoint_wal, recover_on_startup
from app.sim.runtime import SimRuntime
from scripts.seed_db import seed_session


def _make_session(tmp_path, name: str = "p6.db"):
    engine = create_engine(f"sqlite:///{tmp_path / name}", future=True)
    Base.metadata.create_all(engine)
    ensure_fts(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    s = Session()
    seed_session(s)
    return engine, s


def test_recover_clears_expired_reservations_and_inflight_actions(tmp_path):
    engine, session = _make_session(tmp_path)

    # Expired reservation -> must be cleared
    cab = session.get(WorldObject, "medicine_cabinet")
    cab.reserved_by = "doctor_01"
    cab.reserved_until_sim_min = 500

    # Active future reservation -> must be preserved
    bench = session.get(WorldObject, "workshop_bench")
    bench.reserved_by = "leo"
    bench.reserved_until_sim_min = 900

    # In-flight move_to action + orphaned intent
    st = session.get(NPCState, "doctor_01")
    st.activity = "walking"
    st.current_intent = "inspect medicine_cabinet"
    st.current_action_json = json.dumps({
        "target": "medicine_cabinet",
        "place_id": "clinic_room_1",
        "tile_x": 26,
        "tile_y": 11,
    })
    session.commit()

    report = recover_on_startup(session, sim_min=540)
    session.commit()

    assert report.expired_reservations_cleared == 1
    assert report.inflight_actions_resolved == 1
    assert report.orphaned_intents_cleared == 1

    assert session.get(WorldObject, "medicine_cabinet").reserved_by is None
    assert session.get(WorldObject, "workshop_bench").reserved_by == "leo"

    st_after = session.get(NPCState, "doctor_01")
    assert st_after.place_id == "clinic_room_1"
    assert (st_after.tile_x, st_after.tile_y) == (26, 11)
    assert st_after.current_action_json is None
    assert st_after.current_intent is None
    assert st_after.activity == "idle"

    ev = session.scalar(select(Event).where(Event.type == "server_recovered"))
    assert ev is not None
    assert checkpoint_wal(engine) is True
    session.close()


async def test_offline_catchup_1h_8h_3d_gaps(tmp_path, monkeypatch):
    for label, gap_min, expected_delta in [
        ("1h", 60, 60),
        ("8h", 480, 480),
        ("3d", 4320, 4320),
        ("5d_capped", 7200, 4320),
    ]:
        sub = tmp_path / label
        sub.mkdir()
        db_path = sub / "mohalla.db"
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
            # Set speed=1.0 sim-min/sec so gap_min == gap_sec cleanly
            s.get(SimMeta, "sim_speed").value = "1.0"
            s.get(SimMeta, "paused").value = "false"
            s.add(SimMeta(key="last_wall_time", value=str(time.time() - gap_min)))
            s.commit()

        fake = FakeLLMProvider(
            name="groq",
            model="fake-offline",
            tier=2,
            handler=lambda _msgs: json.dumps({
                "priorities": ["Maintain routine"],
                "summary": "Offline plan.",
            }),
        )
        rt = SimRuntime(
            engine=SimEngine(clock=SimClock()),
            router_factory=lambda: LLMRouter(
                providers={"groq": fake},
                routing={"planning": ["groq"], "decision": ["groq"]},
            ),
        )
        await rt._offline_catchup()

        with session_mod.get_db() as s:
            after_min = SimClock().get_sim_min(s)
            assert after_min == 540 + expected_delta, (label, after_min, expected_delta)
            # Offline catch-up respects the 20-call cap from config/llm.yaml
            assert len(fake.calls) <= 20, (label, len(fake.calls))

    get_settings.cache_clear()


async def test_three_day_jump_rules_only_reproducibility(tmp_path):
    snapshots = []
    for run in range(2):
        engine, session = _make_session(tmp_path, f"repro_{run}.db")
        clock = SimClock()
        clock.set_sim_min(session, 540)
        sim = SimEngine(clock=clock)
        # brain=None -> deterministic rules-only offline span for 3 sim days
        await sim.step_minutes(
            session,
            delta_min=4320,
            brain=None,
            tick_size_min=60,
            mode="offline",
            offline=True,
            broadcast=False,
        )
        session.commit()
        states = sorted(
            (st.npc_id, st.place_id, st.activity, st.is_sleeping, st.needs_json)
            for st in session.scalars(select(NPCState))
        )
        ev_count = int(session.scalar(select(func.count()).select_from(Event)) or 0)
        snapshots.append((clock.get_sim_min(session), ev_count, states))
        session.close()
        engine.dispose()

    assert snapshots[0] == snapshots[1]


def test_backup_db_script_creates_verified_backup(tmp_path):
    engine, session = _make_session(tmp_path, "src.db")
    session.commit()
    session.close()
    engine.dispose()

    backup_dir = tmp_path / "backups"
    script = SERVER_ROOT / "scripts" / "backup_db.sh"
    res = subprocess.run(
        ["bash", str(script), str(tmp_path / "src.db"), str(backup_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Backup created and verified" in res.stdout
    backups = list(backup_dir.glob("mohalla-*.db"))
    assert len(backups) == 1
    conn = sqlite3.connect(str(backups[0]))
    assert conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
    conn.close()
