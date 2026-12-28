"""Seed database with initial places, NPCs, state, and starter memories."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml
from sqlalchemy.orm import Session

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import SERVER_ROOT, get_settings
from app.db.fts import ensure_fts
from app.db.models import (
    Base,
    Knowledge,
    Memory,
    NPC,
    NPCState,
    Place,
    Schedule,
    SimMeta,
    WorldObject,
)
from app.memory.store import format_sim_time
from app.db.session import get_db, get_engine

SEEDS_DIR = SERVER_ROOT / "seeds"


def seed_session(session: Session) -> None:
    places_file = SEEDS_DIR / "places.yaml"
    if places_file.exists():
        data = yaml.safe_load(places_file.read_text(encoding="utf-8")) or {}
        for p in data.get("places", []):
            if session.get(Place, p["id"]) is None:
                session.add(
                    Place(
                        id=p["id"],
                        name=p["name"],
                        type=p.get("type"),
                        parent_id=p.get("parent_id"),
                        rect_json=json.dumps(p.get("rect")) if p.get("rect") else None,
                        properties_json=json.dumps(p.get("properties", {})),
                    )
                )
        session.flush()

    cast_file = SEEDS_DIR / "cast.json"
    if cast_file.exists():
        cast = json.loads(cast_file.read_text(encoding="utf-8"))
        for npc_data in cast.get("npcs", []):
            existing_npc = session.get(NPC, npc_data["id"])
            if existing_npc is None:
                session.add(
                    NPC(
                        id=npc_data["id"],
                        name=npc_data["name"],
                        profession=npc_data["profession"],
                        age=npc_data.get("age"),
                        background=npc_data.get("background"),
                        traits_json=json.dumps(npc_data["traits"]),
                        values_json=json.dumps(npc_data["values"]),
                        fears_json=json.dumps(npc_data["fears"]),
                        speech_style=npc_data.get("speech_style"),
                        long_term_goals_json=json.dumps(npc_data["long_term_goals"]),
                        home_place_id=npc_data.get("home_place_id"),
                        work_place_id=npc_data.get("work_place_id"),
                        baseline_mood=npc_data.get("baseline_mood", "neutral"),
                        voice_id=npc_data.get("voice_id"),
                    )
                )
                session.flush()
            elif not existing_npc.voice_id and npc_data.get("voice_id"):
                existing_npc.voice_id = npc_data["voice_id"]
                session.flush()

            if session.get(NPCState, npc_data["id"]) is None:
                st = npc_data.get("initial_state", {})
                session.add(
                    NPCState(
                        npc_id=npc_data["id"],
                        place_id=st.get("place_id"),
                        tile_x=st.get("tile_x", 0),
                        tile_y=st.get("tile_y", 0),
                        facing=st.get("facing", "south"),
                        activity=st.get("activity", "idle"),
                        current_goal=st.get("current_goal"),
                        mood=st.get("mood", "neutral"),
                        mood_intensity=st.get("mood_intensity", 0.5),
                        needs_json=json.dumps(st.get("needs", {})),
                        inventory_json=json.dumps(st.get("inventory", {})),
                        is_sleeping=0,
                        updated_sim_min=540,
                    )
                )
                for mem in npc_data.get("initial_memories", []):
                    session.add(
                        Memory(
                            npc_id=npc_data["id"],
                            type=mem["type"],
                            sim_min=mem["sim_min"],
                            sim_time_text=mem["sim_time_text"],
                            people_json=json.dumps(mem.get("people", [])),
                            location_id=mem.get("location_id"),
                            text=mem["text"],
                            importance=mem["importance"],
                            emotion=mem.get("emotion", "neutral"),
                            source_type="direct",
                            confidence=1.0,
                            last_accessed_sim_min=mem["sim_min"],
                        )
                    )

    objects_file = SEEDS_DIR / "objects.yaml"
    if objects_file.exists():
        obj_data = yaml.safe_load(objects_file.read_text(encoding="utf-8")) or {}
        for o in obj_data.get("objects", []):
            if session.get(WorldObject, o["id"]) is None:
                session.add(
                    WorldObject(
                        id=o["id"],
                        name=o["name"],
                        type=o.get("type"),
                        place_id=o.get("place_id"),
                        tile_x=o.get("tile_x"),
                        tile_y=o.get("tile_y"),
                        state_json=json.dumps(o.get("state", {})),
                        owner_npc_id=o.get("owner_npc_id"),
                        affordances_json=json.dumps(o.get("affordances", [])),
                    )
                )
        session.flush()

    schedules_file = SEEDS_DIR / "schedules.yaml"
    if schedules_file.exists():
        sched_data = yaml.safe_load(schedules_file.read_text(encoding="utf-8")) or {}
        for npc_id, entries in sched_data.get("schedules", {}).items():
            if session.get(NPC, npc_id) is None:
                continue
            existing = session.query(Schedule).filter(Schedule.npc_id == npc_id).count()
            if existing == 0:
                for entry in entries:
                    session.add(
                        Schedule(
                            npc_id=npc_id,
                            day_type=entry.get("day_type", "all"),
                            start_min=int(entry["start_min"]),
                            end_min=int(entry["end_min"]),
                            activity=entry["activity"],
                            place_id=entry.get("place_id"),
                            priority=int(entry.get("priority", 5)),
                        )
                    )
        session.flush()

    knowledge_file = SEEDS_DIR / "knowledge.yaml"
    if knowledge_file.exists():
        know_data = yaml.safe_load(knowledge_file.read_text(encoding="utf-8")) or {}
        for k in know_data.get("knowledge", []):
            npc_id = k.get("npc_id")
            fact_key = k.get("fact_key")
            if not npc_id or not fact_key or session.get(NPC, npc_id) is None:
                continue
            existing = (
                session.query(Knowledge)
                .filter(Knowledge.npc_id == npc_id, Knowledge.fact_key == fact_key)
                .first()
            )
            if existing is not None:
                continue
            learned = int(k.get("learned_sim_min", 540))
            session.add(
                Knowledge(
                    npc_id=npc_id,
                    fact_key=fact_key,
                    description=k.get("description") or fact_key,
                    category=k.get("category", "general"),
                    confidence=float(k.get("confidence", 0.95)),
                    hops=int(k.get("hops", 0)),
                    source_type=k.get("source_type", "observation"),
                    source_npc_id=k.get("source_npc_id"),
                    learned_sim_min=learned,
                    learned_time_text=format_sim_time(learned),
                    last_updated_sim_min=learned,
                    active=1,
                )
            )
        session.flush()

    defaults = {
        "sim_min": "540",
        "sim_speed": "10.0",
        "paused": "false",
        "world_version": "1",
    }
    for k, v in defaults.items():
        if session.get(SimMeta, k) is None:
            session.add(SimMeta(key=k, value=v))

    session.commit()


def main() -> None:
    settings = get_settings()
    engine = get_engine()
    Base.metadata.create_all(engine)
    ensure_fts(engine)
    with get_db() as session:
        seed_session(session)
    print(f"Seeded database at {settings.db_file}")


if __name__ == "__main__":
    main()
